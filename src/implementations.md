# Implementation v1 (First MLIR pass)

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

## Export

`scripts/export_model.py` turns a torchvision model into torch dialect IR.

- The model is created with `weights=None`, because memory depends on shapes and not on weight values.
- `run_decompositions({})` rewrites the graph into the value form the IR requires (see [Findings](../README.md#findings)).
- `decomposition_table={}` stops the importer from breaking ops into smaller ones.
- Weight data is left out of the file (`large_resource_limit=16`). Weight shapes stay in the types.

## Tool and pass

- **Tool** (`peak-mem-opt.cpp`): a small version of `mlir-opt`. It registers the `func` and `torch`
  dialects, which is what lets MLIR read the IR, and registers the pass.
- **Pass** (`PeakMemoryPass.cpp`): runs on each `func.func` and visits its ops with `walk()`.
- Ops without their own definition appear as `torch.operator`, so the pass reads the real name from
  the op's `name` attribute.
- The pass only reads the IR, so it calls `markAllAnalysesPreserved()`.

## Build

- This repo is a standalone CMake project that uses the MLIR built inside `torch-mlir/build`, so the
  versions match and the torch-mlir build is left as it is.
- torch-mlir does not export CMake targets, so its libraries are linked by path. The torch dialect also
  needs `MLIRCastInterfaces`, `MLIRDialectUtils` and `MLIRSparseTensorDialect`.
- LLVM is built without C++ RTTI, so this project uses `-fno-rtti` too.

## Running it

Run these from the repository root.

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

## Result for ResNet-18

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

## Not done yet

1. Compute tensor sizes and count weights separately.
2. Run liveness analysis and report peak memory.
3. Handle views and in-place reuse.
4. Compare against measurements from PyTorch's CUDA allocator.
