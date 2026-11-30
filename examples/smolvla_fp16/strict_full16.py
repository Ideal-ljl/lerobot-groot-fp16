"""Explicit half-rounding operations for the inference-only full16 experiment."""

import math
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import torch
import torch.nn.functional as functional
from torch import Tensor

from examples.smolvla_fp16.force_fp16 import FP16TensorCompute, full_fp16


def tree_reduce(x: Tensor, dims: Sequence[int], keepdim: bool, mean: bool) -> Tensor:
    if x.ndim == 0:
        return x
    axes = sorted(d % x.ndim for d in (dims or range(x.ndim)))
    other = [d for d in range(x.ndim) if d not in axes]
    count = math.prod(x.shape[d] for d in axes)
    shape = [x.shape[d] for d in other]
    values = x.permute(other + axes).reshape(*shape, count)
    if count == 0:
        result = x.new_full(shape, float("nan") if mean else 0)
    else:
        # Zero padding also carries the unpaired last element into the next level.
        pad = (1 << (count - 1).bit_length()) - count
        if pad:
            values = functional.pad(values, (0, pad))
        while values.shape[-1] > 1:
            values = values[..., 0::2] + values[..., 1::2]
        result = values.squeeze(-1)
        if mean:
            result = result / count
    if keepdim:
        result = result.reshape([1 if d in axes else x.shape[d] for d in range(x.ndim)])
    return result


def softmax16(x: Tensor, dim: int, safe: bool = False) -> Tensor:
    if x.numel() == 0:
        return x.clone()
    peak = x.amax(dim=dim, keepdim=True)
    exponent = (x - peak).exp()
    probabilities = exponent / tree_reduce(exponent, [dim], True, False)
    if safe:
        probabilities = probabilities.masked_fill(peak == -math.inf, 0)
    return probabilities.contiguous()


def layer_norm16(
    x: Tensor, normalized_shape: Sequence[int], weight: Tensor | None, bias: Tensor | None, eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    dims = list(range(x.ndim - len(normalized_shape), x.ndim))
    scale = x.abs().amax(dims, keepdim=True)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    scaled = x / scale
    mean = tree_reduce(scaled, dims, True, True)
    centered = scaled - mean
    variance = tree_reduce(centered.square(), dims, True, True)
    inv = (variance + (torch.full_like(scale, math.sqrt(eps)) / scale).square()).rsqrt()
    y = centered * inv
    if weight is not None:
        y = y * weight
    if bias is not None:
        y = y + bias
    # Native layer_norm returns a dense output even for strided vision embeddings.
    return y.contiguous(), mean * scale, inv / scale


def resize_axis(x: Tensor, axis: int, length: int, corners: bool, scale: float | None) -> Tensor:
    source = x.size(axis)
    if source == length and scale in (None, 1.0):
        return x
    pos = torch.arange(length, device=x.device, dtype=torch.float16)
    if corners:
        pos = pos * ((source - 1) / max(1, length - 1))
    else:
        pos = (pos + 0.5) * (source / length if scale is None else 1 / scale) - 0.5
    pos = pos.clamp(0, source - 1)
    lower = pos.long()
    upper = (lower + 1).clamp_max(source - 1)
    shape = [1] * x.ndim
    shape[axis] = length
    fraction = (pos - lower.to(pos.dtype)).reshape(shape)
    return x.index_select(axis, lower) * (1 - fraction) + x.index_select(axis, upper) * fraction


_torch_interpolate = functional.interpolate


class Full16Ops(FP16TensorCompute):
    def __init__(self) -> None:
        super().__init__()
        self.replaced: Counter = Counter()

    def execute(self, func: Callable, args: tuple, kwargs: dict) -> Any:
        op = str(func)
        if not args or not isinstance(args[0], Tensor) or args[0].dtype != torch.float16:
            return func(*args, **kwargs)
        x, *rest = args
        if op in {"aten.sum.default", "aten.sum.dim_IntList", "aten.mean.default", "aten.mean.dim"}:
            if kwargs.get("dtype") not in (None, torch.float16):
                return func(*args, **kwargs)
            result = tree_reduce(
                x, rest[0] if rest else [], len(rest) > 1 and rest[1], op.startswith("aten.mean")
            )
        elif op in {"aten._softmax.default", "aten._safe_softmax.default"}:
            result = softmax16(x, rest[0], op == "aten._safe_softmax.default")
        elif op == "aten.native_layer_norm.default":
            result = layer_norm16(*args, **kwargs)
        elif op == "aten.silu.default":
            z = (-x.abs()).exp()
            sigmoid = torch.where(x >= 0, torch.ones_like(z), z) / (1 + z)
            result = x * sigmoid
        elif op == "aten.gelu.default":
            if kwargs.get("approximate", "none") == "tanh":
                activation = ((x + 0.044715 * ((x * x) * x)) * math.sqrt(2 / math.pi)).tanh()
            else:
                activation = (x / math.sqrt(2)).erf()
            result = (x * 0.5) * (1 + activation)
        elif op == "aten.upsample_bilinear2d.default":
            size, corners, *scales = rest
            sh, sw = (scales + [None, None])[:2]
            result = resize_axis(resize_axis(x, -1, size[1], corners, sw), -2, size[0], corners, sh)
        else:
            return func(*args, **kwargs)
        self.replaced[op] += 1
        return result

    def softmax(
        self, input: Tensor, dim: int, _stacklevel: int = 3, dtype: torch.dtype | None = None
    ) -> Tensor:
        self.replaced["functional.softmax"] += 1
        return softmax16(input.half(), dim)

    def layer_norm(
        self,
        input: Tensor,
        normalized_shape: Sequence[int],
        weight: Tensor | None = None,
        bias: Tensor | None = None,
        eps: float = 1e-5,
    ) -> Tensor:
        self.replaced["functional.layer_norm"] += 1
        return layer_norm16(input.half(), normalized_shape, weight, bias, eps)[0]

    def interpolate(
        self,
        input: Tensor,
        size: int | Sequence[int] | None = None,
        scale_factor: float | Sequence[float] | None = None,
        mode: str = "nearest",
        align_corners: bool | None = None,
        recompute_scale_factor: bool | None = None,
        antialias: bool = False,
    ) -> Tensor:
        if mode != "bilinear" or input.ndim != 4 or not input.is_floating_point():
            return _torch_interpolate(
                input, size, scale_factor, mode, align_corners, recompute_scale_factor, antialias
            )
        if antialias:
            raise NotImplementedError("The full16 two-pass bilinear implementation requires antialias=False")
        if (size is None) == (scale_factor is None):
            raise ValueError("Specify either size or scale_factor")
        if size is None:
            sh, sw = (scale_factor, scale_factor) if isinstance(scale_factor, (int, float)) else scale_factor
            height, width = math.floor(input.size(-2) * sh), math.floor(input.size(-1) * sw)
            if recompute_scale_factor:
                sh = sw = None
        else:
            height, width = (size, size) if isinstance(size, int) else size
            sh = sw = None
        self.replaced["functional.interpolate.bilinear"] += 1
        image = resize_axis(input.half(), -1, width, bool(align_corners), sw)
        return resize_axis(image, -2, height, bool(align_corners), sh)

    def attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        *,
        scale: float | None = None,
        enable_gqa: bool = False,
    ) -> Tensor:
        if dropout_p:
            raise ValueError("full16 attention supports inference with dropout disabled")
        if enable_gqa:
            repeats = query.shape[-3] // key.shape[-3]
            key = key.repeat_interleave(repeats, -3)
            value = value.repeat_interleave(repeats, -3)
        scores = (query @ key.transpose(-1, -2)) * (query.shape[-1] ** -0.5 if scale is None else scale)
        if is_causal:
            mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).tril()
            scores = scores.masked_fill(~mask, -math.inf)
        if attn_mask is not None:
            scores = (
                scores.masked_fill(~attn_mask, -math.inf)
                if attn_mask.dtype == torch.bool
                else scores + attn_mask
            )
        self.replaced["scaled_dot_product_attention"] += 1
        return softmax16(scores, -1, safe=True) @ value


@contextmanager
def precision_context(mode: str) -> Iterator[FP16TensorCompute]:
    if mode == "forcefp16":
        with full_fp16() as audit:
            yield audit
    elif mode == "full16":
        ops = Full16Ops()
        with (
            full_fp16(ops),
            patch.object(functional, "softmax", ops.softmax),
            patch.object(functional, "layer_norm", ops.layer_norm),
            patch.object(functional, "interpolate", ops.interpolate),
            patch.object(functional, "scaled_dot_product_attention", ops.attention),
        ):
            yield ops
    else:
        raise ValueError(f"Unknown precision mode {mode!r}")
