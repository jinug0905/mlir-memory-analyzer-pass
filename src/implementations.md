# Implementation notes

How the analyzer works, from a PyTorch model to a memory report. For setup and usage, see the
[README](../README.md).

```text
PyTorch model
    |  scripts/export_model.py            (torch.export + FxImporter)
    v
data/<model>_b<batch>.mlir                (torch dialect IR)
    |  build/peak-mem-opt --torch-peak-memory
    v
tensor sizes -> shared memory -> liveness -> peak memory
```

| File | Role |
|---|---|
| `scripts/export_model.py` | PyTorch model to torch dialect IR |
| `src/peak-mem-opt.cpp` | command-line tool that loads the IR and runs passes |
| `src/PeakMemoryPass.h` | declares `registerPeakMemoryPass()` |
| `src/PeakMemoryPass.cpp` | the analysis |
| `scripts/measure_cuda.py` | measures the same models on a GPU |

## 1. Export

`scripts/export_model.py` does four things:

1. **Build the model** with `weights=None` and `eval()`. Memory depends on shapes, not on weight
   values, so nothing is downloaded.
2. **Trace it** with `torch.export.export`, which records one static graph for the given input shape.
3. **Rewrite it** with `run_decompositions({})`. This turns in-place ops into ops that return new
   values, as the IR requires (see [Findings](../README.md#findings)).
4. **Import it** with torch-mlir's `fx.export_and_import`. `decomposition_table={}` stops the importer
   from breaking ops into smaller ones.

The text is written with `get_asm(large_resource_limit=16)`, which leaves weight data out of the file.
Weight shapes stay in the types, which is all the analysis needs.

## 2. The IR

The model becomes one function. Shortened from ResNet-18:

```mlir
func.func @main(%arg0: !torch.vtensor<[1,3,224,224],f32>) -> !torch.vtensor<[1,1000],f32> {
  %0 = torch.vtensor.literal(...) : !torch.vtensor<[64,3,7,7],f32>   // a weight
  %int2 = torch.constant.int 2                                       // not a tensor
  %1 = torch.prim.ListConstruct %int2, %int2_0 : ... -> !torch.list<int>
  %4 = torch.aten.conv2d %arg0, %0, ... -> !torch.vtensor<[1,64,112,112],f32>
  ...
}
```

Three properties make the analysis possible:

- **Types carry shape and dtype**, so a tensor's size is known without running anything.
- **SSA values** are defined once and never change, and each one keeps a list of its users.
- **The function is one straight block**, so the order of ops is a valid execution order.

Ops without their own definition in the dialect appear as `torch.operator`, with the real name in an
attribute. ResNet-18's batch norm is one:

```mlir
%9:3 = torch.operator "torch.aten._native_batch_norm_legit_no_training"(...)
         -> (!torch.vtensor<[1,64,112,112],f32>, !torch.vtensor<[0],f32>, !torch.vtensor<[0],f32>)
```

It returns three tensors. In inference mode the last two are empty.

ResNet-18 has 459 ops, and most of them do not compute tensors:

| Op | Count |
|---|---:|
| `torch.constant.*` | 221 |
| `torch.vtensor.literal` (weights) | 102 |
| `torch.prim.ListConstruct` | 66 |
| `torch.aten.conv2d` | 20 |
| `torch.aten._native_batch_norm_legit_no_training` | 20 |
| `torch.aten.relu` | 17 |
| `torch.aten.add.Tensor` | 8 |
| `view`, `max_pool2d`, `linear`, `adaptive_avg_pool2d` | 1 each |
| `func.return` | 1 |

## 3. Tool and build

**Tool.** `peak-mem-opt` is a small version of `mlir-opt` built on `MlirOptMain`. It registers the
`func` and `torch` dialects, which is what lets MLIR parse the IR, and registers the pass.

**Build.**

- This repo is a standalone CMake project that uses the MLIR built inside `torch-mlir/build`, so the
  versions match and the torch-mlir build is left as it is.
- torch-mlir does not export CMake targets, so its libraries are linked by path. The torch dialect also
  needs `MLIRCastInterfaces`, `MLIRDialectUtils` and `MLIRSparseTensorDialect`.
- LLVM is built without C++ RTTI, so this project uses `-fno-rtti` too.

## 4. The pass

`PeakMemoryPass` is an `OperationPass<func::FuncOp>` with the command-line name `torch-peak-memory`. It
only reads the IR, so it ends with `markAllAnalysesPreserved()`.

It has one option, off by default:

```text
--torch-peak-memory="reuse-inplace=true"
```

An `Option` member cannot be copied automatically, and MLIR copies passes, so the pass defines a copy
constructor.

### 4.1 Checks and numbering

The pass first rejects what it cannot analyze: a function with more than one block, or an op with a
nested region (control flow).

It then numbers the ops in block order:

```text
ops      index -> op
opIndex  op    -> index
```

No sorting is needed. MLIR requires every value to be defined before it is used, so inside a single
block the existing order is already a topological order.

### 4.2 Tensor sizes

`getTensorBytes` computes:

```text
bytes = number of elements x bytes per element
```

- Bytes per element is the bit width rounded up to whole bytes, so `i1` (bool) takes 1 byte, as in
  PyTorch.
- A complex type counts both parts.
- If any dimension or the dtype is unknown, the function returns `std::nullopt`. The pass then emits a
  warning and counts the tensor as unknown, so a missing size never makes the total look smaller
  without notice.

Example: a `[1,64,112,112]` tensor of `f32` is 802,816 elements x 4 bytes = 3.06 MiB.

Ints, floats, lists and `none` are not tensor types and are not counted. They are small host-side
values, not GPU tensor memory.

### 4.3 Three kinds of memory

| Kind | How it is recognized | Lifetime |
|---|---|---|
| Inputs | function arguments | whole run |
| Weights and buffers | results of `torch.vtensor.literal` | whole run |
| Activations | every other tensor result that needs new memory | from its op to its last use |

```text
total peak = inputs + weights + peak activations
```

Only activations take part in liveness.

### 4.4 Shared memory

In SSA form every result is a new value, but not every value is new memory. Before liveness, the pass
collects the ops whose results live in memory that already exists into a set, `sharing`.

**Views** are always in the set. They are recognized by name: `view`, `permute`, `transpose`,
`select`, `slice`, `unsqueeze`, `squeeze`, `expand`, `split`, `split_with_sizes`, `chunk`, `unbind`
and `ListUnpack`. `reshape` is left out because it sometimes copies.

**In-place ops** (`relu`, `add`, `hardswish`, `hardsigmoid`, `hardtanh`, `silu`) join the set only
with `reuse-inplace=true`, and only if all of these hold for the first operand:

| Condition | Why |
|---|---|
| same type as the result (shape and dtype) | the result fits exactly |
| its memory was allocated by an op | inputs and weights must not be overwritten |
| nothing uses that memory after this op | nobody can see the overwritten data |

`findMemoryOwner` answers "whose memory is this?" by walking back through `sharing` ops, along the
first operand, to the value that was really allocated:

```text
%x = conv(...)        <- owns the memory
%y = view(%x)
%z = transpose(%y)    findMemoryOwner(%z) returns %x
```

Ops in `sharing` allocate nothing and are counted as `reused` in the report.

### 4.5 Liveness

Memory must stay alive until the last op that can reach it, which may go through another value.
`findLastUse` starts from a value's users and keeps following whenever a user passes the memory on:

- a `ListConstruct` holds every tensor put in it (`torch.cat` reads its inputs through a list);
- a `sharing` op passes on the memory of its first operand.

```text
#5  %a = relu(%x)
#6  %b = view(%a)          follow %b
#7  %c = transpose(%b)     follow %c
#9  %d = mm(%c, %w)        new memory, stop

findLastUse(%a) = 9
```

- MLIR keeps the users of every value, so no backward pass over the graph is needed.
- A result that nothing reads dies at the op that creates it.
- The model output is used by `func.return`, the last op, so it stays alive until the end.

The pass does not store one entry per tensor. It only adds the tensor's size to `freedAfter[lastUse]`,
the number of bytes that die at that op.

### 4.6 Temporary memory

Some ops use memory that exists only while they run. It is not a value in the IR, so `getTempBytes`
computes it from the op itself. Currently it covers one op:

```text
max_pool2d:  number of output elements x 8 bytes
```

CUDA computes the `int64` position of every maximum even though `max_pool2d` returns only the values.

Temporary bytes take part in the peak check of their op and are never added to `liveBytes`, so there is
nothing to free.

### 4.7 Finding the peak

For each op, in order:

1. **Allocate** every tensor result that needs new memory (`liveBytes += bytes`).
2. **Record** `liveBytes` plus temporary bytes, with the index and op name, if this is a new peak.
3. **Free** `freedAfter[index]`.

Allocating before freeing matters: while an op runs, its inputs and outputs both exist.

The start of ResNet-18 with `reuse-inplace=true`, in MiB:

| Op | Allocates | Temporary | Live at peak check | Frees | Left after |
|---|---|---|---:|---|---:|
| #12 conv | 3.06 | | 3.06 | nothing | 3.06 |
| #19 batch norm | 3.06 | | **6.12** | conv, 3.06 | 3.06 |
| #20 relu | nothing (in place) | | 3.06 | nothing | 3.06 |
| #34 max pool | 0.77 | 1.53 | 5.36 | batch norm, 3.06 | 0.77 |

The pass visits the ops once to find shared memory and once to add up bytes. Liveness follows the users
of each activation, and its views, to the end of each chain.

### 4.8 Reading the report

Each non-empty allocation gets one line:

```text
#19   torch.aten._native_batch_norm_legit_no_training   3.06 MiB  last use #20    live   6.12 MiB
 |                        |                                 |               |                |
 op index              op name                             size       where it dies   live right after allocating it
```

An op with temporary memory gets a second line, marked `temporary`, whose `live` value includes it.

The summary lists inputs, weights, peak activations (with the op where the peak happens), the sum of
all activations if nothing were freed, the total peak, the number of tensors that needed no new memory,
and the number of unknown tensors.

## 5. Known gaps

- **Op lists by name.** Views and in-place candidates are hand-written lists, so an op missing from them
  is treated as allocating.
- **`reshape`.** It is always counted as new memory, although it often returns a view.
- **In-place reuse.** The export removes whether the model wrote `inplace=True` or `+=`, so the option
  assumes it wherever it is safe.
- **Memory outside the IR.** Only max pooling's buffer is modeled. Temporary memory in convolutions is
  the main reason the peaks are lower than CUDA's (see [section 7](#7-comparison-with-cuda)). Allocator
  rounding and caching and the CUDA context are not modeled either.
- **Execution order.** The pass assumes ops run in the order of the IR and that a tensor is freed right
  after its last use. Eager Python frees a tensor when its last reference is dropped, which can be later.

## 6. Verification

- **Weights:** for AlexNet, MobileNetV3-small, ResNet-18, ResNet-50, ResNet-101 and VGG16 the reported
  weight size equals PyTorch's parameters plus buffers (leaving out `num_batches_tracked`, which is not
  used in inference). To check ResNet-18:

  ```bash
  python -c "import torchvision; m=torchvision.models.resnet18(); print(sum(t.numel()*t.element_size() for n,t in m.state_dict().items() if not n.endswith('num_batches_tracked'))/2**20)"
  ```

- **Peak activations:** with views and in-place reuse, peaks and totals matched a separate calculation
  written in Python on the `torch.export` graph, for AlexNet, MobileNetV3-small, ResNet-18, ResNet-50
  and VGG16 in both modes. That check was made before temporary memory was added.
- **Max pooling:** the pass matches CUDA's per-layer peak for the pooling layer of ResNet-18 and the
  three of AlexNet.
- **Real memory:** the checks of the arithmetic do not show what a GPU really uses. That is covered in
  the next section.

## 7. Comparison with CUDA

### 7.1 How it is measured

`scripts/measure_cuda.py` builds the same model and input shape as the export script and uses
PyTorch's allocator counters:

| Step | Purpose |
|---|---|
| `baseline = memory_allocated()` after moving model and input to the GPU | weights + input |
| `reset_peak_memory_stats()` before the forward pass | start a new peak |
| forward pass under `inference_mode()` | no autograd graph keeps activations alive |
| `max_memory_allocated() - baseline` | peak activations |

It runs the model twice, to see whether the first run includes one-time setup memory. With `--layers`,
forward hooks on every layer without sublayers print `peak` (highest use while the layer ran) and
`after` (use when it finished, while its input and output are both still referenced). So `after`
corresponds to the pass's `live` column, and `peak - after` is temporary memory.

Allocated memory is used on purpose. Reserved memory and `nvidia-smi` also count the allocator's cache.

### 7.2 Results

Batch 1, 224×224, MiB. RTX 4080 SUPER, PyTorch `2.17.0.dev20261222+cu132`.

| Model | Weights + input: pass / CUDA | Pass | Pass (in-place) | CUDA |
|---|---:|---:|---:|---:|
| `alexnet` | 233.65 / 234.03 | 1.48 | 1.27 | 4.22 |
| `mobilenet_v3_small` | 10.32 / 10.38 | 1.72 | 1.72 | 1.91 |
| `resnet18` | 45.20 / 45.26 | 6.12 | 6.12 | 11.48 |
| `resnet50` | 98.26 / 98.30 | 9.19 | 9.19 | 11.44 |
| `resnet101` | 170.91 / 171.23 | 9.19 | 9.19 | 11.44 |
| `vgg16` | 528.36 / 529.62 | 24.50 | 24.50 | 36.89 |

The first and second runs gave identical peaks for all six. Weights and input differ by at most
1.3 MiB, probably from the allocator rounding block sizes.

What views and in-place reuse change is mostly the sum of all activations, not the peak:

| Model | Sum without reuse | Sum with in-place reuse | Tensors reused |
|---|---:|---:|---:|
| `alexnet` | 4.14 | 2.26 | 8 |
| `mobilenet_v3_small` | 16.95 | 11.90 | 49 |
| `resnet18` | 31.40 | 19.72 | 26 |
| `resnet50` | 143.28 | 85.57 | 66 |
| `resnet101` | 214.87 | 124.62 | 134 |
| `vgg16` | 109.36 | 57.65 | 16 |

The start of ResNet-18 next to the pass:

| Layer | CUDA peak | CUDA after | Pass | Pass (in-place) |
|---|---:|---:|---:|---:|
| `conv1` | 3.06 | 3.06 | 3.06 | 3.06 |
| `bn1` | 6.12 | 6.12 | 6.12 | 6.12 |
| `relu` | 3.06 | 3.06 | 6.12 | 3.06 |
| `maxpool` | 5.36 | 3.83 | 5.36 | 5.36 |

### 7.3 Causes of the differences

**Temporary memory in convolutions.** Single convolutions, measured on their own (one-off experiment),
MiB:

| Channels in → out, kernel, input size | Input | Weights | Temporary |
|---|---:|---:|---:|
| 64 → 64, 3×3, 224×224 | 12.25 | 0.14 | 12.39 |
| 64 → 192, 5×5, 27×27 | 0.18 | 1.17 | 1.35 |
| 512 → 512, 3×3, 7×7 | 0.10 | 9.00 | 10.10 |
| 3 → 64, 7×7 stride 2, 224×224 | 0.57 | 0.04 | 0.00 |
| 64 → 256, 1×1, 56×56 | 0.77 | 0.06 | 0.00 |
| 576 → 576, 5×5 depthwise, 7×7 | 0.11 | 0.05 | 0.00 |

"Input + weights" is often close but is not a formula: it depends on which kernel the backend picks
(one 1×1 case, 2048 → 512, needed 2.11 MiB). Turning cuDNN off changes the numbers a lot (VGG16's peak
goes from 36.89 to 142.88 MiB).

**Index buffer in max pooling.** The extra memory equals one `int64` per output element: 1.53 MiB for
ResNet-18's `1×64×56×56` output, and 6.12 MiB for VGG16's first pooling layer. The IR has no value
for it; the pass adds it as temporary memory (section 4.6).

**In-place ReLU.** `ReLU(inplace=True)` allocates nothing on the GPU. Without `reuse-inplace=true` the
pass counts a second tensor there.

**Older measurements.** The TorchScript project measured with PyTorch 2.10. VGG16 (36.89) matches
exactly, but AlexNet (8.19 then, 4.22 now) and MobileNetV3-small (8.14 then, 1.91 now) do not. The
reason has not been investigated.

## 8. Compared with the TorchScript version

Peak activations, MiB. The TorchScript numbers are the ones its README reports; they are about the size
of the weights, which it counted as activations.

| Model | TorchScript analyzer | This pass (in-place) | CUDA |
|---|---:|---:|---:|
| `alexnet` | 233.08 | 1.27 | 4.22 |
| `mobilenet_v3_small` | 9.75 | 1.72 | 1.91 |
| `resnet50` | 97.69 | 9.19 | 11.44 |
| `resnet101` | 170.34 | 9.19 | 11.44 |
| `vgg16` | 527.79 | 24.50 | 36.89 |

| TorchScript version | This version |
|---|---|
| `torch.jit.trace` | `torch.export` + FxImporter |
| shape propagation run by the analyzer | shapes already in the types |
| `named_parameters` and `named_buffers` | `torch.vtensor.literal` results |
| `topo` and `nodeIdx` | `ops` and `opIndex` |
| `compute_last_use_indices` | `findLastUse` over `getUsers()` |
| `liveSet` | `freedAfter` |
| unknown shapes skipped silently | warning and an unknown count |
| alias handling listed as a next step | views, lists and optional in-place reuse |
