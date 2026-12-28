# SPDX-License-Identifier: Apache-2.0
import torch
import viditq_extension.fused as fused_kernels
from torch import nn
from viditq_extension.nn.base import QuantParams
from viditq_extension.nn.qlinear import (
    W8A8OBF16LinearDynamicInputScale,
    W8A8OF16LinearDynamicInputScale,
)


class W8A8OF16LinearDynamicInputScaleE2E(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = True,
        weight_sym: bool = False,
    ):
        """
        support weight asymmetric, activation symmetric
        """
        super().__init__()
        self.q_liner = W8A8OF16LinearDynamicInputScale(
            in_features=in_features,
            out_features=out_features,
            has_bias=has_bias,
            weight_sym=weight_sym,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        weight_sym: bool = False,
        init_only: bool = False,
    ):
        q_linear = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            has_bias=linear.bias is not None,
            weight_sym=weight_sym,
        )

        q_linear.q_liner.__from_liner__(
            linear=linear, weight_sym=weight_sym, init_only=init_only
        )
        return q_linear

    @torch.compiler.disable()
    def forward(self, input: torch.Tensor):
        assert input.dtype == torch.float16
        assert input.ndim == 2 or input.ndim == 3
        shape = input.shape
        if input.ndim == 3:
            input = input.reshape(-1, input.shape[-1])
        quant_params = QuantParams(
            len(input),
            has_sum_input=True,
            device=input.device,
            dtype=input.dtype,
        )

        input_q = fused_kernels.quant_sum(
            input.contiguous(), quant_params.sum_input, quant_params.scale_input
        )

        output = self.q_liner(input=input_q, quant_params=quant_params)
        return output.view(*shape[:-1], self.q_liner.out_features)


class W8A8BF16LinearDynamicInputScaleE2E(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = True,
        weight_sym: bool = False,
    ):
        """
        support weight asymmetric, activation symmetric
        """
        super().__init__()
        self.q_liner = W8A8OBF16LinearDynamicInputScale(
            in_features=in_features,
            out_features=out_features,
            has_bias=has_bias,
            weight_sym=weight_sym,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        weight_sym: bool = False,
        init_only: bool = False,
    ):
        q_linear = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            has_bias=linear.bias is not None,
            weight_sym=weight_sym,
        )

        q_linear.q_liner.__from_liner__(
            linear=linear, weight_sym=weight_sym, init_only=init_only
        )
        return q_linear

    @torch.compiler.disable()
    def forward(self, input: torch.Tensor):
        assert input.dtype == torch.bfloat16
        assert input.ndim == 2 or input.ndim == 3
        shape = input.shape
        if input.ndim == 3:
            input = input.reshape(-1, input.shape[-1])
        quant_params = QuantParams(
            len(input),
            has_sum_input=True,
            device=input.device,
            dtype=input.dtype,
        )

        input_q = fused_kernels.quant_sum_bf16(
            input.contiguous(), quant_params.sum_input, quant_params.scale_input
        )

        output = self.q_liner(input=input_q, quant_params=quant_params)
        return output.view(*shape[:-1], self.q_liner.out_features)


def W8A8OHalfLinearDynamicInputScaleE2E(
    model: nn.Module, weight_sym_quant=True, name="", via_device=None
) -> W8A8BF16LinearDynamicInputScaleE2E | W8A8OF16LinearDynamicInputScaleE2E:
    if isinstance(
        model, (W8A8BF16LinearDynamicInputScaleE2E, W8A8OF16LinearDynamicInputScaleE2E)
    ):
        return model
    elif isinstance(model, torch.nn.Linear):
        quant_model = None
        device, dtype = model.weight.device, model.weight.dtype
        via_device = device if via_device is None else via_device
        if (
            model.in_features <= 8192
            and model.in_features % 64 == 0  # %64==0
            and model.in_features >= 2048
            and model.out_features % 128 == 0  # %128==0
        ):
            if dtype == torch.bfloat16:
                quant_model = W8A8BF16LinearDynamicInputScaleE2E.from_linear(
                    model.to(device=via_device), weight_sym=weight_sym_quant
                )
            elif dtype == torch.float16:
                quant_model = W8A8OF16LinearDynamicInputScaleE2E.from_linear(
                    model.to(device=via_device), weight_sym=weight_sym_quant
                )
            else:
                print(f"skip Linear with dtype={dtype}, name={name}")

        if quant_model is not None:
            return quant_model.to(device=device)
        else:
            return model

    for child_name, module in model.named_children():
        if child_name == "":
            continue

        model.register_module(
            child_name,
            W8A8OHalfLinearDynamicInputScaleE2E(
                module, weight_sym_quant, child_name, via_device=via_device
            ),
        )
    return model
