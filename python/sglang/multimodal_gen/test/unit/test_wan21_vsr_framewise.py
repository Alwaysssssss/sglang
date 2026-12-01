import pytest
import torch

from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import (
    _gated_residual,
    _modulate,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("shape", [(2, 3, 5, 129), (1, 2, 17, 5120)])
@torch.no_grad()
def test_framewise_matches_eager_bits(shape, monkeypatch):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires Ampere or newer")
    from sglang.multimodal_gen.runtime.wan21_vsr import framewise_kernel

    # A middle frame slice also exercises nonzero offsets and the stride over
    # the six different modulation parameters in each frame.
    b, f, _, c = shape
    gen = torch.Generator(device="cuda").manual_seed(819)
    table = torch.randn((b, f + 1, 6, 1, c), device="cuda", generator=gen)
    shift, scale, gate = table[:, 1:].unbind(2)[:3]
    norm = torch.randn(shape, device="cuda", generator=gen)
    residual, update = [
        torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=gen)
        for _ in range(2)
    ]
    calls = []
    original = framewise_kernel.framewise_affine

    def record(*args, modulation):
        calls.append(modulation)
        return original(*args, modulation=modulation)

    monkeypatch.setattr(framewise_kernel, "framewise_affine", record)
    expected_modulation = (norm * (1 + scale) + shift).bfloat16()
    expected_residual = (residual.float() + update.float() * gate).bfloat16()
    for got, expected in (
        (_modulate(norm, scale, shift, torch.bfloat16), expected_modulation),
        (_gated_residual(residual, update, gate), expected_residual),
        (_gated_residual(residual, update, gate, cast_update=True), expected_residual),
    ):
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
    assert calls == [True, False, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_separate_fp32_product_rounds_before_cancellation():
    y = torch.full((1, 1, 3, 32), 1.5, device="cuda", dtype=torch.bfloat16)
    scale = torch.full((1, 1, 1, 32), 2 / 3, device="cuda")
    residual = -torch.ones_like(y)
    # 1.5 * float32(2/3) rounds to 1 before adding -1. An FMA gives 2**-25.
    for got in (
        _gated_residual(residual, y, scale),
        _modulate(y.float(), scale - 1, -torch.ones_like(scale), y.dtype),
    ):
        assert torch.equal(got.view(torch.int16), torch.zeros_like(got, dtype=torch.int16))


def test_framewise_gradients_and_noncontiguous_layout():
    x, y = [torch.randn(2, 3, 4, 10, requires_grad=True)[..., ::2] for _ in range(2)]
    gate = torch.randn(2, 3, 1, 5, requires_grad=True)
    actual = _gated_residual(y, _modulate(x, gate, gate, x.dtype), gate)
    expected = y + (x * (1 + gate) + gate) * gate
    assert torch.equal(actual, expected)
    actual_grads = torch.autograd.grad(actual.sum(), (x, y, gate))
    expected_grads = torch.autograd.grad(expected.sum(), (x, y, gate))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)
