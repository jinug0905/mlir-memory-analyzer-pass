# MLIR Peak Memory Analyzer

An MLIR pass that estimates peak inference memory of PyTorch models.

## Project Structure

```text
compiler-project/
├── pytorch-analyzer/              this repo
│   ├── CMakeLists.txt             builds peak-mem-opt
│   ├── scripts/
│   │   ├── configure-torch-mlir.sh
│   │   └── export_model.py        PyTorch model -> torch dialect IR
│   ├── src/
│   │   ├── PeakMemoryPass.h
│   │   ├── PeakMemoryPass.cpp     the analysis pass
│   │   └── peak-mem-opt.cpp       command-line tool that runs the pass
│   ├── data/                      exported .mlir files (not in Git)
│   └── build/                     build output (not in Git)
└── torch-mlir/                    cloned separately (not in Git)
    ├── mlir_venv/
    └── build/
```

## Setup

Built against llvm/torch-mlir commit `7d5b120fba`.

## Implementation v1 (First MLIR pass)

The current version lists every op in an exported model. It does not compute memory yet.

```text
PyTorch model
    |  scripts/export_model.py            (torch.export + FxImporter)
    v
data/<model>_b<batch>.mlir                (torch dialect IR)
    |  build/peak-mem-opt --torch-peak-memory
    v
list of ops
```

### Export

`scripts/export_model.py` turns a torchvision model into torch dialect IR.

- The model is created with `weights=None`, because memory depends on shapes and not on weight values.
- `run_decompositions({})` rewrites the graph into the value form the IR requires (see Findings).
- `decomposition_table={}` stops the importer from breaking ops into smaller ones.
- Weight data is left out of the file (`large_resource_limit=16`). Weight shapes stay in the types.

### Tool and pass

- **Tool** (`peak-mem-opt.cpp`): a small version of `mlir-opt`. It registers the `func` and `torch`
  dialects, which is what lets MLIR read the IR, and registers the pass.
- **Pass** (`PeakMemoryPass.cpp`): runs on each `func.func` and visits its ops with `walk()`.
- Ops without their own definition appear as `torch.operator`, so the pass reads the real name from
  the op's `name` attribute.
- The pass only reads the IR, so it calls `markAllAnalysesPreserved()`.

### Build

- This repo is a standalone CMake project that uses the MLIR built inside `torch-mlir/build`, so the
  versions match and the torch-mlir build is left as it is.
- torch-mlir does not export CMake targets, so its libraries are linked by path. The torch dialect also
  needs `MLIRCastInterfaces`, `MLIRDialectUtils` and `MLIRSparseTensorDialect`.
- LLVM is built without C++ RTTI, so this project uses `-fno-rtti` too.

### Running it

Export (with `torch-mlir/mlir_venv` active):

```bash
export PYTHONPATH="$PWD/../torch-mlir/build/tools/torch-mlir/python_packages/torch_mlir"
python scripts/export_model.py --model resnet18
```

Build:

```bash
cmake -GNinja -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_LINKER_TYPE=LLD
cmake --build build
```

Run:

```bash
build/peak-mem-opt --torch-peak-memory data/resnet18_b1.mlir -o /dev/null
```

### Result for ResNet-18

459 ops in total:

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

### Not done yet

1. Compute tensor sizes and count weights separately.
2. Run liveness analysis and report peak memory.
3. Handle views and in-place reuse.
4. Compare against measurements from PyTorch's CUDA allocator.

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
holds only 3.06 MiB.

**For the analysis pass:** it has to account for this reuse, along with views such as `view`, or it
will overestimate peak memory.
