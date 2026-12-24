VRAM_MANAGEMENT_MODULE_MAPS = {
    "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_text_encoder.WanTextEncoder": {
        "torch.nn.Linear": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedLinear",
        "torch.nn.Embedding": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_text_encoder.T5RelativeEmbedding": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_text_encoder.T5LayerNorm": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
    },
    "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_vae.WanVideoVAE38": {
        "torch.nn.Linear": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedLinear",
        "torch.nn.Conv2d": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_vae.RMS_norm": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_vae.CausalConv3d": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_vae.Upsample": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "torch.nn.SiLU": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "torch.nn.Dropout": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
    },
    "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_dit_lip_sync.LipSyncModel": {
        "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.audio_modules.AudioProjModule": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedNonRecurseModule",
        "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_dit_lip_sync.MLP": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_dit_lip_sync.DiTBlock": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedNonRecurseModule",
        "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_dit_lip_sync.Head": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "torch.nn.Linear": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedLinear",
        "torch.nn.Conv3d": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "torch.nn.LayerNorm": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "sglang.multimodal_gen.runtime.lipsync.diffsynth.models.wan_video_dit_lip_sync.RMSNorm": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
        "torch.nn.Conv2d": "sglang.multimodal_gen.runtime.lipsync.diffsynth.core.vram.layers.AutoWrappedModule",
    },
}
