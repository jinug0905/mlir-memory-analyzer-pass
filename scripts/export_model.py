"""Export a torchvision model to torch-dialect MLIR."""
import argparse
from pathlib import Path

import torch
import torchvision
from torch_mlir import fx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--out_dir", default="data")
    args = ap.parse_args()

    # Only shapes matter for memory, so no pretrained weights are downloaded.
    model = torchvision.models.get_model(args.model, weights=None).eval()
    x = torch.randn(args.batch, 3, 224, 224)

    program = torch.export.export(model, (x,))
    
    # {} is an empty set of "break this op into smaller ones" rules.
    # The call still rewrites the graph: relu_/add_ become relu/add, which
    # return new values as the IR requires, and batch_norm and flatten
    # become lower-level ops.
    program = program.run_decompositions({})
    module = fx.export_and_import(program, decomposition_table={})

    # Leave weight data out of the file; their shapes stay in the types.
    text = module.operation.get_asm(large_resource_limit=16)

    out = Path(args.out_dir) / f"{args.model}_b{args.batch}.mlir"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
