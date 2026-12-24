from pathlib import Path
import os

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from .utils import load_audio
from .whisper import load_model


CHECKPOINTS_DIR = Path(__file__).resolve().parents[2] / "checkpoints"
DEFAULT_WHISPER_PATH = str(CHECKPOINTS_DIR / "whisper" / "large-v2.pt")
DEFAULT_WAV2VEC_PATH = str(CHECKPOINTS_DIR / "wav2vec2-base-960h")


def get_audio_feature_cache_path(audio_path: str, model_type: str):
    stem, _ = os.path.splitext(audio_path)
    return f"{stem}-{model_type}.npy"


def resample_audio_feature(audio_feat, ori_fps, tgt_fps):
    ori_num_frames = audio_feat.shape[0]
    resample_interval = ori_fps // tgt_fps
    resample_index = np.arange(0, ori_num_frames, resample_interval)
    resample_index = np.round(resample_index).astype(int)
    return audio_feat[resample_index]


class AudioBaseProcessor(nn.Module):
    def __init__(
        self,
        num_frames=77,
        audio_feat_window_size=0,
        aud_feature_fps=50,
        embedding_num_layers=1,
        sample_rate=16000,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.audio_feat_window_size = audio_feat_window_size
        self.embedding_num_layers = embedding_num_layers
        self.aud_feature_fps = aud_feature_fps
        self.latent_frames = (num_frames - 1) // 4 + 1
        self.token_frames = self.latent_frames
        self.sample_rate = sample_rate

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def crop_overlap_audio_window(self, audio_feat, start_index=0, frame_times=None):
        if frame_times is not None:
            times = np.asarray(frame_times, dtype=np.float64)
            if times.shape != (self.num_frames,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                raise ValueError("frame_times must contain one finite, increasing time per frame")
            # Four video frames per token, two queries per frame. The first
            # token includes three history frames extrapolated before the window.
            first_step, last_step = times[1] - times[0], times[-1] - times[-2]
            extended = np.concatenate((times[0] + np.arange(-3, 0) * first_step, times, [times[-1] + last_step]))
            queries = []
            for token in range(self.token_frames):
                start = 0 if token == 0 else 4 + (token - 1) * 4
                starts = extended[start:start + 4]
                ends = extended[start + 1:start + 5]
                queries.append(np.stack((starts, (starts + ends) / 2), axis=1).reshape(-1))
            feature = rearrange(audio_feat[:, -self.embedding_num_layers:, :], "f n c -> f (c n)")
            if len(feature) == 0:
                raise ValueError("audio features cannot be empty")
            coordinates = np.asarray(queries) * self.aud_feature_fps
            # Preserve exact legacy integer coordinates on a 25 fps timeline.
            nearest = np.rint(coordinates)
            coordinates = np.where(np.abs(coordinates - nearest) < 1e-9, nearest, coordinates)
            positions = torch.as_tensor(coordinates, dtype=torch.float64, device=feature.device).clamp(0, len(feature) - 1)
            lower = positions.floor().long()
            upper = (lower + 1).clamp(max=len(feature) - 1)
            weight = (positions - lower).to(feature.dtype).unsqueeze(-1)
            return feature[lower] * (1 - weight) + feature[upper] * weight
        raise ValueError("frame_times is required for lip-sync audio sampling")


class WhisperProcessor(AudioBaseProcessor):
    def __init__(
        self,
        model_path=DEFAULT_WHISPER_PATH,
        device="cpu",
        num_frames=77,
        audio_feat_window_size=0,
        aud_feature_fps=50,
        embedding_num_layers=1,
        sample_rate=16000,
    ):
        super().__init__(
            num_frames=num_frames,
            audio_feat_window_size=audio_feat_window_size,
            aud_feature_fps=aud_feature_fps,
            embedding_num_layers=embedding_num_layers,
            sample_rate=sample_rate,
        )
        self.model = load_model(model_path, device)
        self.model_type = model_path.split("/")[-1].split(".")[0]

    @torch.no_grad()
    def _audio2feat(self, audio_path: str):
        # output: f, l, c
        result = self.model.transcribe(audio_path)
        embed_list = []
        for emb in result["segments"]:
            encoder_embeddings = emb["encoder_embeddings"]
            encoder_embeddings = encoder_embeddings.transpose(0, 2, 1, 3)
            encoder_embeddings = encoder_embeddings.squeeze(0)
            start_idx = int(emb["start"])
            end_idx = int(emb["end"])
            emb_end_idx = int((end_idx - start_idx) / 2)
            embed_list.append(encoder_embeddings[:emb_end_idx])
        concatenated_array = torch.from_numpy(np.concatenate(embed_list, axis=0))
        concatenated_array = concatenated_array.cpu().detach()
        concatenated_array = concatenated_array.to(dtype=torch.float32)
        return concatenated_array

    def audio2feat(self, audio_path, use_cache=False):
        # cached feature: f, l, c
        if not use_cache:
            audio_feat = self._audio2feat(audio_path)
            audio_feat = resample_audio_feature(audio_feat, self.aud_feature_fps, 50)
            return audio_feat

        wav2vec_path = get_audio_feature_cache_path(audio_path, self.model_type)
        if os.path.isfile(wav2vec_path):
            try:
                audio_feat = np.load(wav2vec_path).astype(np.float32)
                audio_feat = torch.from_numpy(audio_feat)
            except Exception as e:
                print(f"{type(e).__name__} - {e} - {wav2vec_path}")
                if os.path.exists(wav2vec_path):
                    os.remove(wav2vec_path)
                audio_feat = self._audio2feat(audio_path)
                np.save(wav2vec_path, audio_feat.cpu().numpy())
        else:
            print(f"Caching to {wav2vec_path}")
            audio_feat = self._audio2feat(audio_path)
            np.save(wav2vec_path, audio_feat.cpu().numpy())
        audio_feat = resample_audio_feature(audio_feat, self.aud_feature_fps, 50)
        return audio_feat


class Wav2VecProcessor(AudioBaseProcessor):
    def __init__(
        self,
        model_path=DEFAULT_WAV2VEC_PATH,
        device="cpu",
        num_frames=77,
        audio_feat_window_size=0,
        aud_feature_fps=50,
        embedding_num_layers=1,
        sample_rate=16000,
    ):
        super().__init__(
            num_frames=num_frames,
            audio_feat_window_size=audio_feat_window_size,
            aud_feature_fps=aud_feature_fps,
            embedding_num_layers=embedding_num_layers,
            sample_rate=sample_rate,
        )

        try:
            self.model = Wav2Vec2Model.from_pretrained(model_path, local_files_only=True).to(device=device)
        except Exception as e:
            print(f"{type(e).__name__} - {e} - {model_path}")
            print(f"Failed to load wav2vec model from {model_path}. Model will be downloaded from huggingface.")
            self.model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(device=device)

        self.model.feature_extractor._freeze_parameters()
        self.model_type = model_path.split("/")[-1].split(".")[0]
        self.wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_path, local_files_only=True)

    @torch.no_grad()
    def _audio2feat(self, audio_path: str):
        # output: f, l, c
        if isinstance(audio_path, np.ndarray):
            audio = audio_path
        else:
            audio = load_audio(audio_path)

        audio_feature = np.squeeze(self.wav2vec_feature_extractor(audio, sampling_rate=self.sample_rate).input_values)
        audio_feature = torch.from_numpy(audio_feature).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            embeddings = self.model(audio_feature, output_hidden_states=True)
        assert len(embeddings) > 0, "Fail to extract audio embedding"
        embeddings = embeddings.hidden_states
        embeddings = torch.stack(embeddings, dim=1).squeeze(0)
        embeddings = rearrange(embeddings, "l f c -> f l c")
        embeddings = embeddings.cpu().detach()
        embeddings = embeddings.to(dtype=torch.float32)
        return embeddings

    def audio2feat(self, audio_path, use_cache=False):
        # cached feature: f, l, c
        if not use_cache:
            audio_feat = self._audio2feat(audio_path)
            audio_feat = resample_audio_feature(audio_feat, self.aud_feature_fps, 50)
            return audio_feat

        wav2vec_path = get_audio_feature_cache_path(audio_path, self.model_type)
        if os.path.isfile(wav2vec_path):
            try:
                audio_feat = np.load(wav2vec_path).astype(np.float32)
                audio_feat = torch.from_numpy(audio_feat)
            except Exception as e:
                print(f"{type(e).__name__} - {e} - {wav2vec_path}")
                if os.path.exists(wav2vec_path):
                    os.remove(wav2vec_path)
                audio_feat = self._audio2feat(audio_path)
                np.save(wav2vec_path, audio_feat.cpu().numpy())
        else:
            print(f"Caching to {wav2vec_path}")
            audio_feat = self._audio2feat(audio_path)
            np.save(wav2vec_path, audio_feat.cpu().numpy())
        audio_feat = resample_audio_feature(audio_feat, self.aud_feature_fps, 50)
        return audio_feat
