"""Compute with the 4-bit weights of a GGUF file."""

import numpy as np
import torch
from gguf import GGMLQuantizationType
from gguf.quants import Q4_K, dequantize
from torch import nn

SUPER = 256  # weights in a block of Q4_K and Q6_K


class Product(torch.autograd.Function):
    """Multiply with a weight that is unpacked twice instead of kept."""

    @staticmethod
    def forward(ctx, given, layer):  # pyright: ignore
        ctx.layer = layer
        return given @ layer.dense().T

    @staticmethod
    def backward(ctx, change):  # pyright: ignore
        return change @ ctx.layer.dense(), None


class BlockLinear(nn.Linear):
    """A frozen linear layer. Each weight is number * scale - offset.

    The numbers have 4 bits in Q4_K, two in a byte, and 8 bits in Q6_K. There
    is one scale for 32 weights, or for 16.
    """

    scale: torch.Tensor
    offset: torch.Tensor | None

    def __init__(self, rows, columns, numbers, scale, offset=None):
        super().__init__(columns, rows, bias=False, device="meta")
        # PEFT puts its matrices on the device of the weight.
        self.weight = nn.Parameter(numbers, requires_grad=False)
        self.register_buffer("scale", scale, persistent=False)
        self.register_buffer("offset", offset, persistent=False)

    def dense(self):
        """Return all weights in FP32."""
        numbers = self.weight
        if self.offset is None:
            weights = numbers.view(*self.scale.shape[:-1], -1).float()
            return weights.mul_(self.scale).view(self.out_features, -1)
        pairs = numbers.view(self.out_features, -1, 1, 32)
        weights = torch.cat((pairs & 15, pairs >> 4), 2).float()
        weights = weights.mul_(self.scale).sub_(self.offset)
        return weights.view(self.out_features, -1)

    def forward(self, given):
        return Product.apply(given, self)


def _q4_k(blocks, rows, columns):
    steps = blocks[:, :4].copy().view(np.float16).astype(np.float32)
    scales, offsets = Q4_K.get_scale_min(blocks[:, 4:16])
    shape = rows, columns // 64, 2, 1
    return BlockLinear(
        rows,
        columns,
        torch.from_numpy(blocks[:, 16:].copy()).view(rows, -1),
        torch.from_numpy(steps[:, :1] * scales).view(shape),
        torch.from_numpy(steps[:, 1:] * offsets).view(shape),
    )


def _q6_k(blocks, rows, columns):
    low = blocks[:, :128].reshape(-1, 2, 1, 64)
    low = np.concatenate((low & 15, low >> 4), 2).reshape(-1, 256)
    high = blocks[:, 128:192].reshape(-1, 2, 1, 32)
    high = [high >> bits & 3 for bits in (0, 2, 4, 6)]
    high = np.concatenate(high, 2).reshape(-1, 256)
    scales = blocks[:, 192:208].copy().view(np.int8).astype(np.float32)
    step = blocks[:, 208:].copy().view(np.float16).astype(np.float32)
    numbers = (low | high << 4).astype(np.int8) - np.int8(32)
    return BlockLinear(
        rows,
        columns,
        torch.from_numpy(numbers).view(rows, -1),
        torch.from_numpy(step * scales).view(rows, columns // 16, 1),
    )


KINDS = {
    GGMLQuantizationType.Q4_K: _q4_k,
    GGMLQuantizationType.Q6_K: _q6_k,
}


def layer(tensor):
    """Return the linear layer that computes with the blocks of a tensor."""
    columns, rows = map(int, tensor.shape)
    if columns % SUPER:
        raise ValueError(f"a block of {tensor.name} has parts of two rows")
    blocks = tensor.data.reshape(rows * columns // SUPER, -1)
    return KINDS[tensor.tensor_type](blocks, rows, columns)


def dense(tensor, rows=slice(None)):
    """Return the weights in FP32, or only some rows of a table."""
    return torch.from_numpy(
        dequantize(tensor.data[rows], tensor.tensor_type).copy()
    )
