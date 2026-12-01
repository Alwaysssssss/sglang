"""LoRA fine-tuning helpers for the Wan transformer (train_lh.py --lora_rank > 0).

Layout of a LoRA run:
  - every linear of attn1 / attn2 (incl. the I2V image k/v) and the FFN gets a LoRA
    adapter (PEFT, via diffusers' `PeftAdapterMixin.add_adapter`);
  - a few small modules are trained in FULL (`DEFAULT_FULL_TRAIN_MODULES`): the 36-ch
    patch embedding, the condition embedder, the adaLN tables, the output projection and
    the affine norms. Together they are ~0.25B params, far below the LoRA weights;
  - everything else (base linear weights) stays frozen.

Checkpoints store only the trainable tensors (`adapter_model.safetensors`, PEFT names,
e.g. `blocks.0.attn1.to_q.lora_A.default.weight`) plus `lora_config.json`. A merged,
plain diffusers transformer (`W + alpha/r * B @ A`, original key names) is exported at
the end of training, or offline with tools/merge_lora.py — infer.py loads either kind
of `transformer/` dir unchanged.
"""

import json
import os
import re

import torch

ADAPTER_CONFIG_NAME = "lora_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"

# Module-name suffixes (PEFT matches `name == t or name.endswith("." + t)`).
DEFAULT_TARGET_MODULES = (
    "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
    "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
    "attn2.add_k_proj", "attn2.add_v_proj",
    "ffn.net.0.proj", "ffn.net.2",
)
# A parameter is fully trained when one of its dot-separated name segments starts with
# one of these. "norm" covers norm2 (cross-attn) and the q/k RMSNorms.
DEFAULT_FULL_TRAIN_MODULES = (
    "patch_embedding", "condition_embedder", "scale_shift_table", "proj_out", "norm",
)

_LORA_A = re.compile(r"^(?P<prefix>.+)\.lora_A\.(?P<adapter>[^.]+)\.weight$")


def is_full_train_param(name, patterns):
    if ".lora_" in name or ".base_layer." in name:
        return False
    return any(seg.startswith(p) for seg in name.split(".") for p in patterns)


def apply_lora(transformer, rank, alpha, target_modules, full_train_modules):
    """Freeze `transformer`, inject LoRA adapters and unfreeze the full-train modules.

    Returns a dict of trainable-parameter counts for logging.
    """
    from peft import LoraConfig

    transformer.requires_grad_(False)
    transformer.add_adapter(LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=0.0, init_lora_weights=True,
        target_modules=list(target_modules),
    ))
    n_lora = n_full = 0
    for name, p in transformer.named_parameters():
        if ".lora_" in name:
            p.requires_grad_(True)
            n_lora += p.numel()
        elif is_full_train_param(name, full_train_modules):
            p.requires_grad_(True)
            n_full += p.numel()
    n_lora_layers = sum(1 for n, _ in transformer.named_parameters() if _LORA_A.match(n))
    if n_lora_layers == 0:
        raise ValueError(f"LoRA target_modules {list(target_modules)} matched no layer")
    return {"lora_params": n_lora, "full_params": n_full, "lora_layers": n_lora_layers,
            "total_params": sum(p.numel() for p in transformer.parameters())}


def trainable_state_dict(model):
    """CPU copies of the trainable tensors, keyed by their (PEFT) parameter names."""
    return {n: p.detach().contiguous().cpu() for n, p in model.named_parameters() if p.requires_grad}


def merge_lora_state_dict(base_sd, adapter_sd, scale):
    """Fold `adapter_sd` into `base_sd` (both CPU) and return a plain state dict.

    `base_sd` may use either the original names (`x.weight`) or PEFT-wrapped ones
    (`x.base_layer.weight`); the result always uses the original names. Non-LoRA keys of
    `adapter_sd` (the full-train modules) overwrite the base values. `base_sd` is emptied
    as it is consumed, so replaced weights are freed instead of held twice (14B model).
    """
    out = {}
    for k in list(base_sd):
        v = base_sd.pop(k)
        if ".lora_" not in k:
            out[k.replace(".base_layer.", ".")] = v
    for k, v in adapter_sd.items():
        m = _LORA_A.match(k)
        if m:
            prefix, adapter = m.group("prefix"), m.group("adapter")
            b = adapter_sd[f"{prefix}.lora_B.{adapter}.weight"]
            w = out[f"{prefix}.weight"]
            out[f"{prefix}.weight"] = (w.float() + scale * (b.float() @ v.float())).to(w.dtype)
        elif ".lora_" not in k:
            key = k.replace(".base_layer.", ".")
            if key not in out:
                raise KeyError(f"adapter tensor {k} has no counterpart in the base weights")
            out[key] = v.to(out[key].dtype)
    return out


def save_adapter(save_dir, adapter_sd, config):
    from safetensors.torch import save_file

    os.makedirs(save_dir, exist_ok=True)
    save_file(adapter_sd, os.path.join(save_dir, ADAPTER_WEIGHTS_NAME), metadata={"format": "pt"})
    with open(os.path.join(save_dir, ADAPTER_CONFIG_NAME), "w") as f:
        json.dump(config, f, indent=1)


def load_adapter(adapter_dir):
    from safetensors.torch import load_file

    with open(os.path.join(adapter_dir, ADAPTER_CONFIG_NAME)) as f:
        config = json.load(f)
    return load_file(os.path.join(adapter_dir, ADAPTER_WEIGHTS_NAME)), config


def load_transformer_state_dict(transformer_dir):
    """Read a diffusers `transformer/` dir (single or sharded safetensors) to CPU."""
    from safetensors.torch import load_file

    index = os.path.join(transformer_dir, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
    else:
        files = ["diffusion_pytorch_model.safetensors"]
    sd = {}
    for name in files:
        sd.update(load_file(os.path.join(transformer_dir, name)))
    return sd


def lora_scale(config):
    return float(config["alpha"]) / float(config["rank"])


# ── full-parameter state → LoRA base ─────────────────────────────────────────
TRAINING_STATE_NAME = "training_state.json"


def read_training_state(state_dir):
    path = os.path.join(state_dir, TRAINING_STATE_NAME)
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def state_kind(state_dir):
    """'lora' or 'full' for a `<output_dir>/state/<tag>` dir written by train_lh.py.

    New checkpoints record `train_mode` in training_state.json. Older ones don't: they
    count as LoRA when the sibling export `<output_dir>/<tag>/lora` exists (LoRA saves
    always write it), otherwise as full fine-tuning.
    """
    mode = read_training_state(state_dir).get("train_mode")
    if mode in ("lora", "full"):
        return mode
    state_dir = os.path.abspath(state_dir.rstrip("/"))
    tag = os.path.basename(state_dir)
    output_dir = os.path.dirname(os.path.dirname(state_dir))
    return "lora" if os.path.isdir(os.path.join(output_dir, tag, "lora")) else "full"


def full_state_export_dir(state_dir):
    """The diffusers export (`<output_dir>/<tag>/transformer`) written next to a full
    state, or None if it is missing (e.g. deleted by hand)."""
    state_dir = os.path.abspath(state_dir.rstrip("/"))
    tag = os.path.basename(state_dir)
    export = os.path.join(os.path.dirname(os.path.dirname(state_dir)), tag, "transformer")
    if os.path.isfile(os.path.join(export, "config.json")) and (
            os.path.isfile(os.path.join(export, "diffusion_pytorch_model.safetensors"))
            or os.path.isfile(os.path.join(export, "diffusion_pytorch_model.safetensors.index.json"))):
        return export
    return None


def link_or_reference(src_dir, dst_dir):
    """Hard-link every file of `src_dir` into `dst_dir` (no extra disk) so the base
    survives the source run pruning its exports. Returns `dst_dir`, or `src_dir`
    itself when hard links are impossible (different filesystem)."""
    os.makedirs(dst_dir, exist_ok=True)
    try:
        for name in os.listdir(src_dir):
            src, dst = os.path.join(src_dir, name), os.path.join(dst_dir, name)
            if os.path.isfile(src) and not os.path.exists(dst):
                os.link(src, dst)
        return dst_dir
    except OSError:
        return src_dir


def consolidate_zero_state(state_dir, out_dir, config_src_dir, dtype=torch.bfloat16):
    """Rebuild a plain diffusers transformer from a DeepSpeed ZeRO checkpoint (the fp32
    master weights inside `state_dir`). Slow and memory-hungry (~56 GB fp32 for 14B,
    run on ONE process); only used when the regular export is gone."""
    from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
    from safetensors.torch import save_file

    tag = "pytorch_model" if os.path.isdir(os.path.join(state_dir, "pytorch_model")) else None
    sd = get_fp32_state_dict_from_zero_checkpoint(state_dir, tag=tag)
    sd = {(k[len("module."):] if k.startswith("module.") else k): v.to(dtype).contiguous()
          for k, v in sd.items()}
    os.makedirs(out_dir, exist_ok=True)
    save_file(sd, os.path.join(out_dir, "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
    import shutil
    shutil.copy(os.path.join(config_src_dir, "config.json"), os.path.join(out_dir, "config.json"))
    return out_dir
