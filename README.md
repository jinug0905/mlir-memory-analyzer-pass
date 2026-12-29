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
