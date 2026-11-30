"""Numerical controls that distinguish full16 from tensor-only Force FP16."""

import pytest
import torch
import torch.nn.functional as functional

from examples.smolvla_fp16.strict_full16 import precision_context


def test_adjacent_half_reduction_and_integer_preservation():
    # 2048 + 1 rounds back to 2048 before the pair is added to -2048.
    x = torch.tensor([[2048, 1, -2048]], dtype=torch.float16)
    with precision_context("forcefp16"):
        assert x.sum().item() == 1
    with precision_context("full16") as audit:
        assert x.sum().item() == 0
        assert x.mean(dim=-1, keepdim=True).shape == (1, 1)
        assert torch.tensor([1, 2, 3]).sum().item() == 6
        assert audit.replaced["aten.sum.default"] == 1


def test_scaled_layernorm_and_masked_attention():
    original = functional.scaled_dot_product_attention
    x = torch.tensor([30000.0, -30000.0, 30000.0, -30000.0]).half()
    q = torch.eye(2).half().view(1, 1, 2, 2)
    mask = torch.tensor([[True, False], [False, False]])
    with precision_context("full16") as audit:
        assert torch.equal(functional.layer_norm(x, (4,)), torch.tensor([1.0, -1.0, 1.0, -1.0]))
        value = functional.scaled_dot_product_attention(q, q, q, attn_mask=mask)
        assert torch.equal(value.flatten(), torch.tensor([1.0, 0.0, 0.0, 0.0]))
        assert audit.replaced["functional.layer_norm"] == 1
        strided = torch.arange(24).half().reshape(1, 4, 6).transpose(1, 2)
        assert functional.layer_norm(strided, (4,)).is_contiguous()
        assert torch.equal(functional.softmax(q, dim=-1).argmax(-1), q.argmax(-1))
        assert audit.replaced["functional.softmax"] == 1
        assert audit.replaced["scaled_dot_product_attention"] == 1
    assert functional.scaled_dot_product_attention is original


@pytest.mark.parametrize("shape", [(3, 3), (4, 4)])
def test_two_pass_resize(shape):
    x = torch.arange(4, dtype=torch.float16).reshape(1, 1, 2, 2)
    expected = functional.interpolate(x.float(), size=shape, mode="bilinear", align_corners=False)
    with precision_context("full16") as audit:
        result = functional.interpolate(x, size=shape, mode="bilinear", align_corners=False)
        assert audit.replaced["functional.interpolate.bilinear"] == 1
    torch.testing.assert_close(result.float(), expected, atol=0.003, rtol=0)
