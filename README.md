# MLIR Peak Memory Analyzer

An MLIR pass that estimates peak inference memory of PyTorch models.

## Project Structure

```text
Compiler project/
├── pytorch-analyzer/
│   ├── .gitignore/
│   ├── README.md
├── torch-mlir/
│   ├── mlir_venv/
```

## Setup

Built against llvm/torch-mlir commit `7d5b120fba`.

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
