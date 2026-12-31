"""Measure the GPU memory a torchvision model uses for one inference."""
import argparse

import torch
import torchvision


def mib(n):
    return n / 2**20


def peak_above(model, x, baseline):
    """Run the model once; return the highest memory use above `baseline`."""
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        out = model(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


def per_layer(model, x, baseline):
    """Print the memory used inside and after every layer without sublayers."""
    def before(module, inputs):
        torch.cuda.reset_peak_memory_stats()

    def after(name):
        def hook(module, inputs, output):
            peak = torch.cuda.max_memory_allocated() - baseline
            live = torch.cuda.memory_allocated() - baseline
            print(f"{name:32s} {type(module).__name__:20s} {mib(peak):7.2f} {mib(live):7.2f}")
        return hook

    handles = []
    for name, module in model.named_modules():
        if not list(module.children()):
            handles.append(module.register_forward_pre_hook(before))
            handles.append(module.register_forward_hook(after(name)))

    print(f"{'layer':32s} {'type':20s} {'peak':>7s} {'after':>7s}  (MiB above baseline)")
    with torch.inference_mode():
        model(x)
    for handle in handles:
        handle.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--layers", action="store_true", help="also show each layer")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA not available"

    # Same model and input shape as scripts/export_model.py.
    model = torchvision.models.get_model(args.model, weights=None).eval().to("cuda")
    x = torch.randn(args.batch, 3, 224, 224, device="cuda")

    # Everything on the GPU before the forward pass: weights, buffers and input.
    baseline = torch.cuda.memory_allocated()

    first = peak_above(model, x, baseline)
    warmed = peak_above(model, x, baseline)

    print(f"=== {args.model} b{args.batch} ===")
    print(f"weights + input:  {mib(baseline):8.2f} MiB")
    print(f"peak, first run:  {mib(first):8.2f} MiB above that")
    print(f"peak, warmed up:  {mib(warmed):8.2f} MiB above that")

    if args.layers:
        per_layer(model, x, baseline)


if __name__ == "__main__":
    main()