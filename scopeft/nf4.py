"""Exercise NF4 quantization and backward on the research Pascal card."""

import json


def main():
    import bitsandbytes as bnb
    import torch

    capability = torch.cuda.get_device_capability()
    if capability != (6, 1):
        raise RuntimeError("this feasibility check targets Pascal sm_61")

    torch.manual_seed(42)
    layer = bnb.nn.Linear4bit(
        512, 512, bias=False, compute_dtype=torch.float32, quant_type="nf4"
    ).cuda()
    weight = layer.weight
    if weight.dtype != torch.uint8 or weight.quant_state.quant_type != "nf4":
        raise RuntimeError("expected packed NF4 weights on CUDA")

    inputs = torch.randn(2, 512, device="cuda", requires_grad=True)
    layer(inputs).square().mean().backward()
    torch.cuda.synchronize()
    if not torch.isfinite(inputs.grad).all() or inputs.grad.norm().item() == 0:
        raise RuntimeError("NF4 backward did not produce a usable gradient")
    print(
        json.dumps(
            {
                "nf4_sm61": True,
                "torch": torch.__version__,
                "bitsandbytes": bnb.__version__,
                "cuda": torch.version.cuda,
            }
        )
    )


if __name__ == "__main__":
    main()
