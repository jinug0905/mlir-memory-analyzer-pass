# MLIR Peak Memory Analyzer

An MLIR analysis pass that estimates the peak inference memory of PyTorch models **without running
them on a GPU**. The model is exported to the [torch-mlir](https://github.com/llvm/torch-mlir) `torch`
dialect, and a C++ pass works out which tensors are alive at each point of the graph.

This is an MLIR rewrite of my earlier
[TorchScript-based analyzer](https://github.com/jinug0905/Pytorch_Static_Memory_Analyzer-Desktop_version).

```text
PyTorch model
    |  scripts/export_model.py            (torch.export + FxImporter)
    v
torch dialect IR (.mlir)
    |  peak-mem-opt --torch-peak-memory   (C++ pass)
    v
memory report
```

> **Status:** work in progress. Compared with CUDA measurements, the weights match closely, but the
> pass **underestimates peak activation memory** (see [Pass vs. CUDA](#pass-vs-cuda)).

## What it can do

- Compute the size of every tensor from its static shape and dtype.
- Separate **inputs**, **weights** (including buffers) and **activations**.
- Run **liveness analysis**: find the last op that uses each activation.
- Let **views** share their input's memory, and optionally model **in-place reuse**
  (`reuse-inplace=true`).
- Add the **temporary memory** that max pooling uses while it runs.
- Report the **peak activation memory**, the op where it happens, and the total peak.
- Warn about tensors with unknown shape or dtype instead of silently skipping them.

Output for ResNet-18 (batch 1, 224×224), shortened:

```text
function @main
#12   torch.aten.conv2d                                 3.06 MiB  last use #19    live   3.06 MiB
#19   torch.aten._native_batch_norm_legit_no_training   3.06 MiB  last use #20    live   6.12 MiB
#20   torch.aten.relu                                   3.06 MiB  last use #34    live   6.12 MiB
#34   torch.aten.max_pool2d                             0.77 MiB  last use #77    live   3.83 MiB
#34   torch.aten.max_pool2d                             1.53 MiB  temporary       live   5.36 MiB
...
inputs:      0.57 MiB
weights:     44.63 MiB in 102 tensors
activations: 6.12 MiB at the peak, op #19 torch.aten._native_batch_norm_legit_no_training
             (31.40 MiB if nothing were freed)
total peak:  51.33 MiB
reused:      1 tensors needed no new memory
unknown:     0 tensors
```

## Pass vs. CUDA

Batch 1, 224×224, all values in MiB. CUDA numbers come from PyTorch's allocator
(`torch.cuda.max_memory_allocated`) on an RTX 4080 SUPER with PyTorch `2.17.0.dev20261222+cu132`.
"Pass" and "Pass (in-place)" are peak activations without and with `reuse-inplace=true`. The latter
follows how these torchvision networks run (activations such as ReLU work in place), although it is not
always nearer to CUDA while convolution memory is missing.

| Model | Weights + input: pass / CUDA | Pass | Pass (in-place) | CUDA | In-place / CUDA |
|---|---:|---:|---:|---:|---:|
| `alexnet` | 233.65 / 234.03 | 1.48 | 1.27 | 4.22 | 30% |
| `mobilenet_v3_small` | 10.32 / 10.38 | 1.72 | 1.72 | 1.91 | 90% |
| `resnet18` | 45.20 / 45.26 | 6.12 | 6.12 | 11.48 | 53% |
| `resnet50` | 98.26 / 98.30 | 9.19 | 9.19 | 11.44 | 80% |
| `resnet101` | 170.91 / 171.23 | 9.19 | 9.19 | 11.44 | 80% |
| `vgg16` | 528.36 / 529.62 | 24.50 | 24.50 | 36.89 | 66% |

- **Weights and inputs** agree within 1.3 MiB.
- **Activations** are lower in the pass, mainly because convolutions use temporary memory while they
  run, which never appears as a value in the IR (see [Findings](#where-cuda-uses-more-memory)).

### Compared with my earlier analyzer

Peak activations in MiB. The earlier numbers are the ones its README reports; CUDA is the measurement
above.

| Model | TorchScript analyzer | This pass (in-place) | CUDA |
|---|---:|---:|---:|
| `alexnet` | 233.08 | 1.27 | 4.22 |
| `mobilenet_v3_small` | 9.75 | 1.72 | 1.91 |
| `resnet50` | 97.69 | 9.19 | 11.44 |
| `resnet101` | 170.34 | 9.19 | 11.44 |
| `vgg16` | 527.79 | 24.50 | 36.89 |

The earlier analyzer counted weights as activations, so its activation peak came out about the size of
the weights. In the torch dialect, weights are `torch.vtensor.literal` ops and are easy to separate.

## Setup

### Requirements

Developed and tested on Ubuntu 26.04 with:

| Tool | Version |
|---|---|
| Python | 3.14 |
| Clang / LLD | 21.1 |
| CMake | 4.2 |
| Ninja | 1.13 |
| ccache | 4.12 |

```bash
sudo apt install git cmake ninja-build clang lld ccache python3-dev python3-venv
```

The analysis needs no GPU; only the optional comparison with CUDA does. Building torch-mlir (which includes LLVM and MLIR) takes about 50 GB of disk space.

### 1. Get the sources

The two repositories must sit next to each other:

```bash
git clone https://github.com/jinug0905/mlir-memory-analyzer-pass.git pytorch-analyzer
git clone https://github.com/llvm/torch-mlir
```

Check out the torch-mlir commit this project is built against, and its LLVM submodule:

```bash
cd torch-mlir
git checkout 7d5b120fba4ff73390d7dead9654f1eb007c8740
git submodule update --init --depth=1 --progress externals/llvm-project
```

### 2. Python environment

Still inside `torch-mlir/`:

```bash
python3 -m venv mlir_venv
source mlir_venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r pytorch-requirements.txt -r build-requirements.txt -r torchvision-requirements.txt
```

This installs CPU builds of PyTorch and torchvision. The pinned versions are nightly builds, which
PyTorch eventually removes from its index; if the install fails for that reason, a newer torch-mlir
commit (and possibly small code changes) is needed.

### 3. Build torch-mlir

Still inside `torch-mlir/`, with `mlir_venv` active:

```bash
bash ../pytorch-analyzer/scripts/configure-torch-mlir.sh
cmake --build build
```

The first build compiles LLVM and MLIR, so it takes a while. StableHLO is turned off.

### 4. Build the analyzer

```bash
cd ../pytorch-analyzer
cmake -GNinja -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_LINKER_TYPE=LLD
cmake --build build
```

If torch-mlir is somewhere else, add `-DTORCH_MLIR_DIR=/path/to/torch-mlir` to the first command.

### 5. CUDA environment (optional)

Only needed to compare with real GPU memory. From the repository root, in a new terminal:

```bash
python3 -m venv cuda_venv
source cuda_venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --pre torch==2.17.0.dev20261222 torchvision==0.30.0.dev20261222 \
  --index-url https://download.pytorch.org/whl/nightly/cu132
```

## Usage

Run these from the repository root.

**1. Export a model.** Needs `mlir_venv` active and `PYTHONPATH` set (once per terminal):

```bash
source ../torch-mlir/mlir_venv/bin/activate
export PYTHONPATH="$PWD/../torch-mlir/build/tools/torch-mlir/python_packages/torch_mlir"
python scripts/export_model.py --model resnet18 --batch 1
```

This writes `data/resnet18_b1.mlir`. `--model` takes a torchvision model name.

**2. Analyze it.**

```bash
build/peak-mem-opt --torch-peak-memory data/resnet18_b1.mlir -o /dev/null
```

The report goes to stderr. `-o /dev/null` hides the unchanged IR that the tool would otherwise print.

To let ops such as ReLU and add overwrite an input that is not used again:

```bash
build/peak-mem-opt --torch-peak-memory="reuse-inplace=true" data/resnet18_b1.mlir -o /dev/null
```

**3. Measure on the GPU** (with `cuda_venv`):

```bash
cuda_venv/bin/python scripts/measure_cuda.py --model resnet18
cuda_venv/bin/python scripts/measure_cuda.py --model resnet18 --layers   # per layer
```

**4. Compare several models at once.** First export them:

```bash
T=$(realpath ../torch-mlir)
for m in resnet18 resnet50 resnet101 alexnet vgg16 mobilenet_v3_small; do
  PYTHONPATH=$T/build/tools/torch-mlir/python_packages/torch_mlir \
    $T/mlir_venv/bin/python scripts/export_model.py --model $m
done
```

Then print the pass and CUDA results side by side:

```bash
printf '%-20s %10s %10s %10s %10s %10s\n' model pass-w+in cuda-w+in pass-act pass-inpl cuda-act
for m in resnet18 resnet50 resnet101 alexnet vgg16 mobilenet_v3_small; do
  p=$(build/peak-mem-opt --torch-peak-memory data/${m}_b1.mlir -o /dev/null 2>&1)
  r=$(build/peak-mem-opt --torch-peak-memory="reuse-inplace=true" data/${m}_b1.mlir -o /dev/null 2>&1)
  c=$(cuda_venv/bin/python scripts/measure_cuda.py --model $m)
  pw=$(echo "$p" | awk '/^inputs:|^weights:/ {s+=$2} END {printf "%.2f", s}')
  pa=$(echo "$p" | awk '/^activations:/ {print $2}')
  ra=$(echo "$r" | awk '/^activations:/ {print $2}')
  cw=$(echo "$c" | awk '/^weights \+ input:/ {print $4}')
  ca=$(echo "$c" | awk '/warmed up/ {print $4}')
  printf '%-20s %10s %10s %10s %10s %10s\n' $m $pw $cw $pa $ra $ca
done
```

## Project structure

```text
compiler-project/
├── pytorch-analyzer/              this repo
│   ├── CMakeLists.txt             builds peak-mem-opt
│   ├── scripts/
│   │   ├── configure-torch-mlir.sh
│   │   ├── export_model.py        PyTorch model -> torch dialect IR
│   │   └── measure_cuda.py        GPU memory of the same models
│   ├── src/
│   │   ├── implementations.md     implementation notes
│   │   ├── PeakMemoryPass.h
│   │   ├── PeakMemoryPass.cpp     the analysis pass
│   │   └── peak-mem-opt.cpp       command-line tool that runs the pass
│   ├── data/                      exported .mlir files (not in Git)
│   ├── build/                     build output (not in Git)
│   └── cuda_venv/                 CUDA PyTorch, optional (not in Git)
└── torch-mlir/                    cloned separately (not in Git)
    ├── mlir_venv/
    └── build/
```

How the pass works is described in [src/implementations.md](src/implementations.md).

## Findings

### What `run_decompositions({})` changes

`scripts/export_model.py` calls `program.run_decompositions({})` before importing the graph into MLIR.
The `{}` is an empty set of "break this op into these smaller ops" rules. It is not an empty model input,
and the call only rewrites the graph at export time: it reserves no memory for running the model.

The graph still changes. ResNet-18, before and after the call:

| Before | After |
|---|---|
| 17 `relu_` | 17 `relu` |
| 8 `add_` | 8 `add` |
| 20 `batch_norm` | 20 `_native_batch_norm_legit_no_training` |
| 1 `flatten` | 1 `view` |

### In-place ops look like new allocations

```text
relu_(x)      overwrites x, no new memory
y = relu(x)   returns a new tensor
```

A `!torch.vtensor` in the torch dialect is a value that never changes, so `relu_` is not allowed on it
(the IR fails verification). The rewrite turns `relu_` into `relu` and `add_` into `add`.

As a result the IR **looks like** it needs more memory than eager PyTorch uses. For the first ReLU in
ResNet-18, counting input and output separately gives 2 x 3.06 MiB (about 6.1 MiB), while eager mode
holds only 3.06 MiB (the CUDA measurement confirms this).

**For the analysis pass:** views always share memory. In-place reuse is an assumption about the
original eager model, so it is an option, `reuse-inplace=true`. On ResNet-18 it leaves the peak at
6.12 MiB but lowers the sum of all activations from 31.40 to 19.72 MiB.

### Where CUDA uses more memory

Measured layer by layer with `scripts/measure_cuda.py --layers`:

- **Convolutions** often need temporary memory. For many 3×3 and 5×5 convolutions it is about the size
  of the input plus the weights: in VGG16, 24.50 + 12.39 = 36.89 MiB. Depthwise and most 1×1
  convolutions needed none. The pass does not model this yet.
- **Max pooling** allocates an index buffer while it runs (8 bytes per output element). In ResNet-18
  that is 1.53 MiB on top of the 3.83 MiB it keeps. The pass models this, and its 5.36 MiB matches
  CUDA, as do the three pooling layers of AlexNet.
- **One-time setup** was not a factor: the first and the warmed-up runs gave identical peaks.

## Limitations

- **Activation peaks are underestimated**, by 10% to 70% on the models above (with in-place reuse).
- **Temporary memory** is modeled only for `max_pool2d`, not for convolutions.
- **Views and in-place ops** are recognized from hand-written lists of op names. `reshape` is always
  counted as a new tensor, although it often shares memory.
- **In-place reuse is assumed**, not read from the model: export removes that information.
- **Allocator behavior** (rounding, caching) and the CUDA context are not modeled.
- **Static, straight-line graphs only:** shapes must be known, and control flow is rejected.
- The export and measurement scripts handle **torchvision image models with a 224×224 input**.

## Future work

1. Model temporary memory in convolutions (see the notes below).
2. Accept other input shapes and user-defined models in the scripts.
3. Try more model families, such as transformers, and larger batch sizes.
4. Add tests with small hand-written `.mlir` files.
5. Write the per-op memory timeline to a file (for example JSON) so it can be plotted.

### Notes on convolution memory

This is the largest gap left: the CUDA peaks of ResNet-18 (`layer4.1.conv2`) and AlexNet
(`features.8`) are both at convolutions.

What the measurements so far suggest, on an RTX 4080 SUPER with cuDNN:

| Convolution | Temporary memory |
|---|---|
| many 3×3 and 5×5 with multiple channels | about input + weights |
| depthwise, most 1×1, and the first 7×7 of ResNet | none |

It is not a single formula:

- Some cases do not fit, for example a 2048 → 512 1×1 convolution that needed 2.11 MiB.
- The amount depends on the kernel the backend picks. Turning cuDNN off raises VGG16's peak from 36.89
  to 142.88 MiB.
- Other GPUs, PyTorch or cuDNN versions, batch sizes and input shapes may behave differently.

Possible approaches:

1. **Rule of thumb:** add input + weights for non-depthwise 3×3 and 5×5 convolutions. Simple, but it
   needs checking against every layer of each model.
2. **Measured table:** run each distinct convolution (channels, kernel, stride, groups, input size) on
   the target GPU and let the pass read the result. Closer to reality, but it needs a GPU and only
   holds for that setup.
3. **Upper and lower bound:** report the peak both without and with the rule of thumb, so the
   uncertainty is visible.
