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

> **Status:** work in progress. The estimates have **not yet been validated against CUDA
> measurements**, and some memory sharing is not modeled yet (see [Limitations](#limitations)).

## What it can do

- Compute the size of every tensor from its static shape and dtype.
- Separate **inputs**, **weights** (including buffers) and **activations**.
- Run **liveness analysis**: find the last op that uses each activation.
- Report the **peak activation memory**, the op where it happens, and the total peak.
- Warn about tensors with unknown shape or dtype instead of silently skipping them.

Output for ResNet-18 (batch 1, 224×224), shortened:

```text
function @main
#12   torch.aten.conv2d                                 3.06 MiB  last use #19    live   3.06 MiB
#19   torch.aten._native_batch_norm_legit_no_training   3.06 MiB  last use #20    live   6.12 MiB
#20   torch.aten.relu                                   3.06 MiB  last use #34    live   6.12 MiB
#34   torch.aten.max_pool2d                             0.77 MiB  last use #77    live   3.83 MiB
...
inputs:      0.57 MiB
weights:     44.63 MiB in 102 tensors
activations: 6.12 MiB at the peak, op #19 torch.aten._native_batch_norm_legit_no_training
             (31.40 MiB if nothing were freed)
total peak:  51.33 MiB
unknown:     0 tensors
```

Current estimates for some torchvision models (batch 1, 224×224, in MiB):

| Model | Weights | Peak activations | Total peak |
|---|---:|---:|---:|
| `alexnet` | 233.08 | 1.48 | 235.13 |
| `mobilenet_v3_small` | 9.75 | 1.72 | 12.04 |
| `resnet18` | 44.63 | 6.12 | 51.33 |
| `resnet50` | 97.69 | 9.19 | 107.46 |
| `resnet101` | 170.34 | 9.19 | 180.11 |
| `vgg16` | 527.79 | 24.50 | 552.87 |

Total peak = inputs (0.57) + weights + peak activations.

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

No GPU is needed. Building torch-mlir (which includes LLVM and MLIR) takes about 50 GB of disk space.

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

## Project structure

```text
compiler-project/
├── pytorch-analyzer/              this repo
│   ├── CMakeLists.txt             builds peak-mem-opt
│   ├── scripts/
│   │   ├── configure-torch-mlir.sh
│   │   └── export_model.py        PyTorch model -> torch dialect IR
│   ├── src/
│   │   ├── implementations.md     implementation notes
│   │   ├── PeakMemoryPass.h
│   │   ├── PeakMemoryPass.cpp     the analysis pass
│   │   └── peak-mem-opt.cpp       command-line tool that runs the pass
│   ├── data/                      exported .mlir files (not in Git)
│   └── build/                     build output (not in Git)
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
holds only 3.06 MiB.

**For the analysis pass:** it has to account for this reuse, along with views such as `view`, or it
will overestimate peak memory.

## Limitations

- **Not validated yet.** No comparison with PyTorch's CUDA allocator has been made with this version.
- **In-place ops and views** are counted as new allocations.
- **Lists:** a tensor put in a list (as for `torch.cat`) is treated as dead once the list is built, so
  its memory is released too early and the peak can be underestimated.
- **Only tensors in the IR are counted.** Library scratch space, allocator rounding and caching, and
  the CUDA context are not modeled.
- **Static, straight-line graphs only:** shapes must be known, and control flow is rejected.
- The export script handles **torchvision image models with a 224×224 input**.

## Future work

1. Compare the estimates with CUDA measurements (`torch.cuda.max_memory_allocated`), layer by layer.
2. Handle views and aliasing, including in-place reuse.
3. Keep tensors alive while a list holds them.
4. Accept other input shapes and user-defined models in the export script.
5. Try more model families, such as transformers.
6. Add tests with small hand-written `.mlir` files.
7. Write the per-op memory timeline to a file (for example JSON) so it can be plotted.
