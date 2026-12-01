import pytest
import torch

from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import _apply_rotary_qk


def _reference(x, cos, sin):
    even, odd = x[..., ::2], x[..., 1::2]
    real = even * cos[..., ::2] - odd * sin[..., 1::2]
    imag = even * sin[..., 1::2] + odd * cos[..., ::2]
    return torch.stack((real, imag), dim=-1).flatten(-2).to(x.dtype)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None, reason="requires CUDA"
)
@pytest.mark.parametrize("frequency_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 257, 40, 128), (2, 19, 5, 128)])
@torch.inference_mode()
def test_fused_rotary_qk_matches_eager_bits(monkeypatch, frequency_dtype, shape):
    from sglang.multimodal_gen.runtime.wan21_vsr import transformer_wan as wan

    def unexpected_fallback(*args):
        pytest.fail("contiguous CUDA inference must exercise the fused kernel")

    monkeypatch.setattr(wan, "_apply_rotary_eager", unexpected_fallback)
    generator = torch.Generator(device="cuda").manual_seed(17)
    q, k = [
        torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
        for _ in range(2)
    ]
    # Distinct angles in each channel also check even/odd frequency indexing.
    angles = torch.randn((1, shape[1], 1, shape[-1]), generator=generator, device="cuda")
    cos, sin = angles.cos().to(frequency_dtype), angles.sin().to(frequency_dtype)
    for out, x in zip(_apply_rotary_qk(q, k, cos, sin), (q, k)):
        assert torch.equal(out.view(torch.int16), _reference(x, cos, sin).view(torch.int16))


def test_rotary_fallback_preserves_gradients_and_strides():
    q = torch.randn(1, 2, 3, 16, requires_grad=True)[..., ::2]
    k = torch.randn_like(q, requires_grad=True)
    cos, sin = (torch.randn(1, 2, 1, 8) for _ in range(2))
    outputs = _apply_rotary_qk(q, k, cos, sin)
    refs = [_reference(x, cos, sin) for x in (q, k)]
    assert all(torch.equal(out, ref) for out, ref in zip(outputs, refs))
    gradient = torch.autograd.grad(sum(x.sum() for x in outputs), (q, k))
    expected = torch.autograd.grad(sum(x.sum() for x in refs), (q, k))
    for actual, ref in zip(gradient, expected):
        torch.testing.assert_close(actual, ref)
