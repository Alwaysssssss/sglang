"""Validate the fixed student before loading large weights."""

import hashlib
import json
from pathlib import Path


def build_model_args(model_path, config):
    from . import model

    if not config.lora_dir or not config.base_transformer:
        raise ValueError("Wan21 VSR requires lora_dir and explicit base_transformer")
    recipe = Path(config.train_args or Path(config.lora_dir).parent / "train_args.json")
    required = [
        recipe,
        Path(config.lora_dir) / "lora_config.json",
        Path(config.lora_dir) / "adapter_model.safetensors",
        Path(config.base_transformer) / "transformer/config.json",
    ]
    required += [
        Path(model_path) / name / "config.json"
        for name in ("vae", "text_encoder", "image_encoder")
    ]
    for path in required:
        if not path.is_file():
            raise ValueError(f"Required model/recipe file is missing: {path}")
    shape = json.loads(required[3].read_text())
    for key, expected in dict(
        in_channels=36,
        out_channels=16,
        num_layers=40,
        num_attention_heads=40,
        attention_head_dim=128,
        patch_size=[1, 2, 2],
    ).items():
        if shape.get(key) != expected:
            raise ValueError(
                f"Invalid teacher {key}: {shape.get(key)!r}, expected {expected}"
            )
    args = model.parse_args(
        [
            "--model_path",
            model_path,
            "--lora_dir",
            config.lora_dir,
            "--base_transformer",
            config.base_transformer,
            "--train_args",
            str(recipe),
            "--input",
            "unused",
            "--output",
            "unused",
        ]
    )
    if config.precision not in ("bf16", "bfloat16"):
        raise ValueError("The validated Wan21 student uses bf16")
    if config.vae_precision not in ("bf16", "bfloat16"):
        raise ValueError("The validated Wan21 VAE uses bf16")
    if config.vae_tiling or config.vae_sp:
        raise ValueError("Use vae_stream_tiling; generic VAE tiling/SP is unsupported")
    if config.image_encoder_precision != "fp32":
        raise ValueError("The validated CLIP encoder uses fp32")
    if config.text_encoder_precisions not in (("bf16",), ("bfloat16",)):
        raise ValueError("The validated T5 encoder uses bf16")
    if config.flow_shift is not None:
        raise ValueError("Wan21 VSR uses the recipe's bridge grid, not flow_shift")
    for name, allowed in (
        ("vae_cache_offload", ("auto", "none", "cpu")),
        ("vae_stream_tiling", ("none", "decode")),
    ):
        value = getattr(config, name)
        if value not in allowed:
            raise ValueError(f"Unsupported {name}: {value}")
        setattr(args, name, value)
    for name in ("vae_tile", "vae_tile_overlap", "infer_chunk_tokens"):
        setattr(args, name, getattr(config, name))
    if args.infer_chunk_tokens < 0:
        raise ValueError("infer_chunk_tokens must be nonnegative")
    if (
        args.vae_tile < 16
        or args.vae_tile % 8
        or args.vae_tile_overlap % 8
        or not 0 < args.vae_tile_overlap <= args.vae_tile // 2
    ):
        raise ValueError("Invalid VAE tile/overlap")
    args.res_bucket = "2k"
    model.resolve_recipe(args)
    fixed = dict(
        clip_len=33,
        n_prefix_latents=2,
        prefix_in_x=True,
        prefix_timestep_zero=True,
        bridge_sigma0=0.6,
        max_sequence_length=512,
        sampler="euler",
        sparse_attn="sta",
        num_inference_steps=3,
        step_grid="custom",
    )
    for name, expected in fixed.items():
        if getattr(args, name) != expected:
            raise ValueError(
                f"Unsupported student recipe {name}={getattr(args, name)!r}"
            )
    if list(model.parse_step_bs(args.step_bs)) != [1, 0.5, 0.25, 0]:
        raise ValueError("Expected bridge grid [1, .5, .25, 0]")

    def digest(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()

    args.checkpoint_identity = dict(
        model="wan21-vsr-14b",
        model_path=str(Path(model_path).resolve()),
        base_transformer=str(Path(config.base_transformer).resolve()),
        lora_dir=str(Path(config.lora_dir).resolve()),
        adapter_sha256=digest(required[2]),
        recipe_sha256=digest(recipe),
        teacher_config_sha256=digest(required[3]),
    )
    return args
