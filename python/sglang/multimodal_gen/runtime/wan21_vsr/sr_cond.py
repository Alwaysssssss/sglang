"""SR conditioning for autoregressive Wan2.1-I2V chunks (shared by train and infer).

Everything that decides what the DiT sees lives here, so train_sr_ar.py and
infer_sr_ar.py build byte-identical inputs. Do not re-implement any of it inline.

LATENT STREAM AND WINDOWS (clip_len=33 -> windows of 9 latents, n_prefix=2)
---------------------------------------------------------------------------
The Wan VAE is causal: latent 0 encodes pixel frame 0 alone, latent j>=1 encodes
frames 4j-3..4j. Inference encodes the whole LQ as ONE continuous latent stream and
decodes the output the same way (wan21/stream_vae.StreamingVAE: chunk by chunk, the
causal caches carried across calls, so memory never grows with the video). The
DiT runs on windows of 9 latents of that stream:

    stream latent   0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 ...
    window 0        [0 ................ 8]                    no prefix / reference
    window 1                      [7 8 | 9 ............ 15]   history = window 0's
    window 2                                     [14 15 | 16 ...  latents 7, 8 as output

Window k >= 1 starts n_prefix latents before the first latent not generated yet,
and those n_prefix slots hold the previous window's OUTPUT latents as they are: no
decode -> re-encode, the handoff is exact and costs nothing. Windows advance by
9 - n_prefix latents (28 / 24 frames). The last window simply ends at the end of
the stream (fewer latents; the DiT takes any frame count), so nothing is ever
time-reflected (plan_windows).

Every window but the first therefore starts on a 4-frame GROUP latent with causal
encoder context in front, and that context matters: measured on the real VAE, a clip
cut from the middle of a video differs from the same frames' latents in a long stream
by ~30% (rel. RMS) at its first latent, ~17% at its 9th, and only converges after ~15
latents (the encoder's causal field). Training therefore puts the window at the tail
of a clip_len + 4C frame clip (C = --carry_context_latents, 16) and starts carry
windows at stream latent U{window - n_prefix .. C}: from exactly where inference
window 1 starts to the steady state of later windows. First-window samples
(prefix 0 / 1) encode the clip's last clip_len frames as latents 0..8.

MODEL INPUT (36 ch, the native Wan2.1-I2V layout -- no architecture change)
--------------------------------------------------------------------------
    cat([x_t(16), mask(4), y(16)], dim=1)

    x_t   noisy latents, all window latents
    mask  1 on all 4 channels of the prefix latents, 0 elsewhere (build_cond_mask)
          -- what the I2V packing of a frame mask gives for whole prefix latents
    y     per latent frame: the HQ prefix where mask = 1, the LQ where mask = 0
          (build_condition_latents). LQ = VAE(LQ upsampled to the HR size).

In native I2V, y is the known frames where mask = 1 and VAE(zeros) where mask = 0
("nothing known"). Here the mask = 0 frames carry the LQ instead, so the mask
now separates "trusted HQ, continue it" from "degraded hint, restore it". The
pathway and the weights are the pretrained ones; only what mask = 0 means is new,
and that is learned in fine-tuning (patch_embedding stays a full-train module so
it can be learned directly at the input). Exported checkpoints are therefore
plain 36-ch Wan2.1-I2V transformers.

Unlike Helios (a T2V base that concatenates history frames along TIME into the
16-ch x, with no channel conditioning at all), the prefix enters twice here: in
y through the I2V pathway, and clean in x_t (prefix_in_x below), which is the
Helios part.

n_prefix=0 (first chunk) gives mask=0 and y = LQ everywhere.

PREFIX KINDS (clean prefix = 0 / 1 / 5 / 9 pixel frames = 0 / 1 / 2 / 3 latents)
--------------------------------------------------------------------------------
    0          first window, no reference: restore from the LQ alone
    1 latent   first window with a REFERENCE: frame 0 super-resolved by something
               else (an image-SR model, a manual pick), pinned like an I2V image
               (encoded on its own as stream latent 0), with its own blur / sharpen
               / tone and latent-noise knobs (--ref_*)
    2 / 3      later windows: CARRY prefix, the previous window's last 2 / 3 output
               latents (8 / 12 frames). Their error is the model's own, in latent
               space: trained as GT latents + pixel blur / sharpen / tone before
               encoding + latent noise (--prefix_*)

Unlike first-frame editing, the reference here must agree with LQ frame 0 in
content -- it only fixes the texture the rest of the clip continues from.

BRIDGE FLOW (training target and sampler)
-----------------------------------------
The path does not start from pure noise but from the LQ, partly re-noised:

    start = (1 - s0) * lq + s0 * eps                  s0 = --bridge_sigma0 (0.8)
    x(b)  = b * start + (1 - b) * hq                  bridge coordinate b: 1 -> 0
    t     = 1000 * s0 * b                             what the DiT is told
    v     = (start - hq) / s0                         velocity per unit of s = s0 * b

x(b) carries exactly s0 * b of noise, the same amount as Wan's path at noise level
s = s0 * b, so t is the honest Wan timestep; only the clean part slides from the LQ
(at b = 1) to the HQ (at b = 0). Inference starts at x = start, which needs only
the LQ, so train and test agree at the first step -- unlike SDEdit (noise the LQ to
s0, then run a model trained on hq <-> eps), whose first input never occurs in
training. The sampler is Euler in s: x += v * s0 * (b_{i+1} - b_i), and hq is
estimated at any step as x - s * v (the `ratio` readout).

`--flow_shift` reshapes the steps on b, NOT the start: b = shift(u), u uniform on
[0, 1], so the first step is always exactly s0. (Truncating a shifted [0, 1]
schedule would put the start at shift*s0 / (1 + (shift-1)*s0), 0.88 for 5 / 0.6.)
s0 = 1 recovers plain flow matching from noise.

TIMESTEP SAMPLING (training, sample_bridge_coord). Default `logit_normal`:
b = sigmoid(N(mean, std)), mean -0.3 / std 1 -> median b 0.43, P(b < 0.3) = 29%,
P(b > 0.8) = 5%. The old `uniform_shift` (b = shift5(u)) put 56% of the samples
above b = 0.8 and only 8% below 0.3. That suits generation, where high noise decides
the layout; in SR the layout is given by the LQ (it is even in the start) and the
hard part is the texture, decided at low noise. With logit_normal, training does
not use --flow_shift; the sampler picks its own grid (infer_sr_ar.py, default 2).

s0 = 0.8 is measured, then pushed up on purpose (scripts_offline/measure_bridge_sigma0.py).
The LQ's degradation residual w (the part of lq - hq not explained by shrinking hq)
is covered by the noise overall from s0* ~0.37-0.40 (Real-ESRGAN, with or without
codec) and ~0.19-0.35 (clean shrink) across x4-x32, max 0.52 per clip (5 clips,
RES=mix 2K tier, antialiased degradation). s0* barely grows with the factor, so a
fixed s0 serves every tier; mid / high latent frequencies have ample margin at 0.6.
The LOW latent frequencies (large regions lacking texture) are what is left: at x32
their residual / noise ratio is ~2.8 at 0.6 and ~1.0 at 0.8. 0.8 also leaves room
to redraw the structural errors of generated drafts, which this residual does not
measure (Open-H3-Regenerate starts at 0.91). The earlier x4-only measurement gave
0.6.

RELATIVE ROPE
-------------
Every chunk is indexed 0..8 along time, whatever its position in the video, so
the RoPE positions never leave the trained range. That is Helios' relative RoPE
for free; nothing else needs to be done as long as no caller accumulates a
global frame index into `temporal_ids`.

PREFIX IN X (default) -- why, and why NOT per-token timestep
------------------------------------------------------------
Two independent switches, deliberately decoupled:

`prefix_in_x` (DEFAULT ON) replaces the prefix latents of x_t with the clean
(optionally corrupted) prefix, and drops the loss there. This is Helios'
"history is clean, never denoised" and it is what makes chunking work:

  native I2V (prefix only in y)   the prefix slots of x_t hold noise that the
                                  model must denoise INTO the prefix. Frames
                                  5..32 therefore attend, at every step, to the
                                  model's current *estimate* of the handoff
                                  frames -- the true prefix reaches them only
                                  indirectly, through y. The estimate is also
                                  thrown away afterwards, so the capacity spent
                                  regenerating it is wasted.
  prefix in x (this default)      frames 5..32 attend to the literal clean
                                  prefix at every step. Train and inference see
                                  the same thing, and the handoff is exact.

`prefix_timestep_zero` (DEFAULT ON) gives the prefix frames timestep 0, the last
piece of Helios' "history is clean": the prefix is never noised and never
denoised (pinned every step, zero loss), and t=0 tells the modulation so instead
of dressing clean frames up as noise level t. It is a per-FRAME timestep
(per_frame_timestep -> (B, F)): the blocks broadcast a (B, F, 1, C) modulation
over each frame's tokens, so it costs nothing at any resolution -- unlike the
per-TOKEN timestep of Wan2.2-TI2V, whose (B, seq, 6, 5120) fp32 table is 8 GiB
per block at 2K. The mask still marks the same frames; t=0 makes the two signals
agree.

RoPE is not touched by any of this: every frame keeps its temporal index 0..8
(prefix 0..n-1, generated n..8), exactly as in pretraining. y has no positions of
its own -- it is channel-concatenated onto the x_t tokens of the same frame.

Either way the prefix ALSO stays in y: that is the pathway the pretrained I2V
weights already know.

WHAT THIS DOES AND DOES NOT FIX
-------------------------------
It makes the 5-frame handoff exact, so texture propagates chunk -> chunk by
chaining. It does NOT give long-range identity: the same object 500 frames
apart only shares what the LQ pins plus whatever survived the chain. Helios
needs its mid/long-term memory for that; here the LQ bounds the drift, so a
short prefix is the trade we take.
"""

import os

import torch
import torch.nn.functional as F

LATENT_CH = 16
I2V_IN_CH = 36           # x(16) + mask(4) + y(16)
SR_IN_CH = I2V_IN_CH     # SR uses the native layout unchanged

# SR clips have no captions, so one fixed prompt conditions every sample. It is
# encoded once at startup and reused, which also means it costs nothing to make it
# descriptive. Phrased as what the OUTPUT should look like (Wan's T5 conditioning is
# positive-only here -- there is no CFG at train time and the negative branch is
# unused), and kept generic so it never fights the content of a particular clip.
DEFAULT_SR_PROMPT = (
    "A high quality, high resolution video with sharp focus and crisp, well-defined edges. "
    "Fine surface detail and texture are clearly resolved, with natural skin tones, accurate "
    "colors and realistic lighting. Motion is smooth and temporally stable, free of blur, "
    "noise, banding and compression artifacts. Professionally shot, photorealistic, "
    "highly detailed."
)


def prefix_pixel_frames(n_prefix_lat):
    """Pixel frames covered by the first `n_prefix_lat` latents of a causal-VAE clip."""
    return 0 if n_prefix_lat <= 0 else 1 + 4 * (n_prefix_lat - 1)


def num_latent_frames(n_pixel):
    if (n_pixel - 1) % 4 != 0:
        raise ValueError(f"clip length must be 4k+1, got {n_pixel}")
    return (n_pixel - 1) // 4 + 1


def build_prefix_mask(batch_size, n_pixel, n_prefix_pix, h_lat, w_lat, device, dtype):
    """(B, 4, F_lat, h, w) I2V mask: 1 on the first `n_prefix_pix` pixel frames.

    Same packing as Wan I2V / VideoEdit build_cond_masks: pixel frame 0 is repeated
    x4 so the F+3 frames fold into groups of 4 channels per latent frame.
    """
    mask = torch.zeros(batch_size, 1, n_pixel, h_lat, w_lat, device=device, dtype=torch.float32)
    mask[:, :, :n_prefix_pix] = 1.0
    mask = torch.cat([mask[:, :, 0:1].repeat_interleave(4, dim=2), mask[:, :, 1:]], dim=2)
    f_lat = mask.shape[2] // 4
    mask = mask.view(batch_size, f_lat, 4, h_lat, w_lat).permute(0, 2, 1, 3, 4).contiguous()
    return mask.to(dtype)


def build_cond_mask(batch_size, n_lat, n_prefix_lat, h_lat, w_lat, device, dtype):
    """(B, 4, n_lat, h, w) mask: 1 on the first `n_prefix_lat` latents, all 4 channels.

    The I2V packing (build_prefix_mask) of a pixel mask covering whole latents, for
    any window -- also one whose latent 0 is a 4-frame group, not a single frame.
    """
    mask = torch.zeros(batch_size, 4, n_lat, h_lat, w_lat, device=device, dtype=dtype)
    mask[:, :, :n_prefix_lat] = 1
    return mask


def build_condition_latents(prefix_latents, lq_latents, n_prefix_lat):
    """y: the HQ prefix on the first `n_prefix_lat` latent frames, the LQ after.

    `lq_latents` is the whole clip's LQ (B, 16, F_lat, h, w); `prefix_latents`
    holds at least `n_prefix_lat` frames -- the prefix pixels encoded on their own,
    which the causal VAE makes identical to the clip's leading latents. Splicing
    (not encoding cat[prefix, lq] as one video) keeps the LQ latents free of HQ
    context, so they are the same whether a prefix exists or not.
    """
    y = lq_latents.clone()
    if n_prefix_lat > 0:
        y[:, :, :n_prefix_lat] = prefix_latents[:, :, :n_prefix_lat].to(y.dtype)
    return y


def build_model_input(noisy_latents, mask, y_latents, *, previous_input=None):
    """Pack a step, optionally refreshing the previous step of the same window."""
    if previous_input is not None:
        # The prefix mask and conditioning latents stay fixed for this window.
        # copy_ converts FP32 bridge values directly into the packed DiT dtype.
        previous_input[:, :noisy_latents.shape[1]].copy_(noisy_latents)
        return previous_input
    return torch.cat([noisy_latents, mask, y_latents], dim=1)


def shift_sigmas(u, shift):
    """Wan's sigma shift, applied to the bridge coordinate: u in [0, 1] -> b in [0, 1]."""
    return shift * u / (1 + (shift - 1) * u)


def bridge_sigmas(num_steps, shift):
    """(num_steps + 1,) bridge coordinates b from 1 down to 0 (shifted, endpoints exact)."""
    return shift_sigmas(torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64), shift).float()


def bridge_sigmas_logit_normal(num_steps, mean, std):
    """(num_steps + 1,) bridge coordinates 1 -> 0 at equal probability mass of the
    training draw b = sigmoid(N(mean, std)): every step spans the same share of the
    training samples, so the steps sit where the model was trained most. The
    endpoints are exact (the start is always s0)."""
    q = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)[1:-1]
    inner = torch.sigmoid(mean + std * torch.distributions.Normal(0.0, 1.0).icdf(q))
    one = torch.ones(1, dtype=torch.float64)
    return torch.cat([one, inner, one * 0]).float()


def sample_bridge_coord(mode, *, shift=5.0, logit_mean=-0.3, logit_std=1.0, lo=0.0, hi=1.0):
    """One training draw of the bridge coordinate b (see TIMESTEP SAMPLING).

    `uniform_shift`: u uniform on (lo, hi], b = shift(u) (never exactly 0).
    `logit_normal` : b = lo + (hi - lo) * sigmoid(N(logit_mean, logit_std)).
    """
    if mode == "logit_normal":
        return lo + (hi - lo) * torch.sigmoid(logit_mean + logit_std * torch.randn(())).item()
    if mode == "uniform_shift":
        u = lo + (hi - lo) * (1.0 - torch.rand(()).item())
        return float(shift_sigmas(u, shift))
    raise ValueError(f"unknown timestep sampling {mode!r}")


def bridge_start(lq_latents, noise, sigma0):
    """Where every bridge path starts: the LQ, re-noised to `sigma0`."""
    return (1 - sigma0) * lq_latents + sigma0 * noise


def bridge_point(start, hq_latents, b):
    """x(b) = b * start + (1 - b) * hq."""
    return b * start + (1 - b) * hq_latents


def bridge_target(start, hq_latents, sigma0):
    """Velocity per unit of s = sigma0 * b: (start - hq) / sigma0."""
    return (start.float() - hq_latents.float()) / sigma0


def bridge_timestep(b, sigma0):
    """The Wan timestep of bridge coordinate b: 1000 * sigma0 * b (= noise level x 1000)."""
    return 1000.0 * sigma0 * b


def bridge_x0(latents, v, b, sigma0):
    """The endpoint (b = 0) the velocity `v` points at from x(b): x - sigma0 * b * v."""
    return latents.float() - (sigma0 * b) * v.float()


def parse_step_bs(spec):
    """'1,0.5,0.25' -> (K + 1,) bridge coordinates 1 -> 0 (b, NOT noise levels; the
    noise level of step i is sigma0 * b_i). Must start at 1 (the bridge start) and
    decrease; 0 is appended."""
    bs = [float(x) for x in str(spec).replace(" ", "").split(",") if x]
    if not bs or abs(bs[0] - 1.0) > 1e-9:
        raise ValueError(f"step grid {spec!r} must start at b = 1 (the bridge start)")
    if bs[-1] == 0.0:
        bs = bs[:-1]
    if any(not 0 < b <= 1 for b in bs) or any(b2 >= b1 for b1, b2 in zip(bs, bs[1:])):
        raise ValueError(f"step grid {spec!r} must be strictly decreasing in (0, 1]")
    return torch.tensor(bs + [0.0], dtype=torch.float32)


SAMPLERS = ("euler", "renoise")


def bridge_step(latents, v, b, b_next, sigma0, sampler="euler", lq_latents=None, generator=None, *, fused=False):
    """One sampler step on the bridge from b to b_next (float32 out).

    euler   : x + v * sigma0 * (b_next - b) -- the ODE step every multi-step model uses.
    renoise : x0 = x - sigma0 * b * v, then back onto the bridge at b_next with FRESH
              noise: b_next * ((1 - sigma0) * lq + sigma0 * eps') + (1 - b_next) * x0.
              The few-step (DMD-distilled) sampler: eps' is independent of x0, so every
              step's input has the marginal the bridge was trained on (re-using the old
              eps would correlate the input noise with the model's own error).
    At b_next = 0 both return x0.
    """
    if sampler == "euler":
        if (fused and not torch.is_grad_enabled() and latents.is_cuda
                and latents.is_contiguous() and latents.ndim == 5 and latents.numel()
                and latents.dtype == torch.float32 and v.shape == latents.shape
                and v.device == latents.device and v.dtype in (torch.bfloat16, torch.float32)):
            from .framewise_kernel import euler_step

            return euler_step(latents, v, sigma0 * (b_next - b))
        return latents + v.float() * (sigma0 * (b_next - b))
    if sampler != "renoise":
        raise ValueError(f"unknown sampler {sampler!r} (choices: {SAMPLERS})")
    x0 = bridge_x0(latents, v, b, sigma0)
    if b_next <= 0:
        return x0
    noise = torch.randn(x0.shape, generator=generator, device=x0.device, dtype=torch.float32)
    return bridge_point(bridge_start(lq_latents.float(), noise, sigma0), x0, b_next)


def per_frame_timestep(t, batch_size, n_lat, n_prefix_lat):
    """(B, n_lat) timesteps: `t` on every latent frame, 0 on the prefix frames.

    WanTransformer3DModel broadcasts a (B, frames) timestep over each frame's tokens.
    """
    t = torch.as_tensor(t).reshape(-1)[:1]
    ts = t.expand(batch_size, n_lat).clone()
    ts[:, :n_prefix_lat] = 0
    return ts


def count_tokens(n_lat, h_lat, w_lat, patch_size=(1, 2, 2)):
    """DiT sequence length of one chunk (what attention is O(n^2) in)."""
    p_t, p_h, p_w = patch_size
    return (n_lat // p_t) * (h_lat // p_h) * (w_lat // p_w)


def frame_loss_weights(n_lat, n_prefix_lat, prefix_weight, device):
    """Per-latent-frame loss weights: `prefix_weight` on the prefix, 1 elsewhere."""
    w = torch.ones(n_lat, device=device, dtype=torch.float32)
    w[:n_prefix_lat] = prefix_weight
    return w


def weighted_frame_mse(pred, target, weights):
    """MSE averaged per latent frame, then combined with `weights` (sum-normalised)."""
    per_frame = (pred.float() - target.float()).pow(2).mean(dim=(0, 1, 3, 4))  # (F,)
    return (per_frame * weights).sum() / weights.sum().clamp_min(1e-8)


# ── VAE helpers (normalized latent space, matching VideoEdit vae_encode_normalized) ──

def _latent_stats(vae, like):
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(like.device, like.dtype)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(like.device, like.dtype)
    return mean, std


@torch.no_grad()
def vae_encode(vae, video_bcfhw, dtype):
    """(B, 3, F, H, W) pixels in [-1, 1] -> normalized latents (B, 16, F_lat, H/8, W/8)."""
    video_bcfhw = video_bcfhw.to(device=vae.device, dtype=vae.dtype)
    latents = vae.encode(video_bcfhw).latent_dist.mode()
    mean, std = _latent_stats(vae, latents)
    return ((latents - mean) / std).to(dtype)


@torch.no_grad()
def vae_decode(vae, latents):
    """Normalized latents -> (B, 3, F, H, W) pixels in [-1, 1] (float32, clamped)."""
    latents = latents.to(device=vae.device, dtype=vae.dtype)
    mean, std = _latent_stats(vae, latents)
    video = vae.decode(latents * std + mean, return_dict=False)[0]
    return video.float().clamp(-1, 1)


# ── Text / CLIP conditioning ──

@torch.no_grad()
def encode_prompt(tokenizer, text_encoder, prompt, max_sequence_length, device, dtype):
    """Mirror of WanPipeline._get_t5_prompt_embeds (positive prompt only)."""
    if isinstance(prompt, str):
        prompt = [prompt]
    prompt = [" ".join(p.split()) for p in prompt]
    text_inputs = tokenizer(
        prompt, padding="max_length", max_length=max_sequence_length, truncation=True,
        add_special_tokens=True, return_attention_mask=True, return_tensors="pt",
    )
    input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
    seq_lens = mask.gt(0).sum(dim=1).long()
    embeds = text_encoder(input_ids.to(device), mask.to(device)).last_hidden_state
    embeds = embeds.to(dtype=dtype, device=device)
    embeds = [u[:v] for u, v in zip(embeds, seq_lens)]
    return torch.stack(
        [torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in embeds],
        dim=0,
    )


@torch.no_grad()
def encode_clip_frame(image_encoder, image_processor, frame_bchw, device, dtype):
    """CLIP penultimate hidden state of (B, 3, H, W) frames in [-1, 1].

    The SR model always takes CLIP from LQ frame 0 of the chunk (train and infer),
    so the image tokens never depend on whether a prefix exists.
    """
    from PIL import Image

    images = [
        Image.fromarray(((f.float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
                        .permute(1, 2, 0).cpu().numpy())
        for f in frame_bchw
    ]
    inputs = image_processor(images=images, return_tensors="pt").to(device)
    if os.environ.get("SGLANG_WAN21_VSR_CLIP_EARLY_EXIT") == "1" and not image_encoder.training:
        vision = image_encoder.vision_model
        hidden = vision.pre_layrnorm(vision.embeddings(inputs.pixel_values))
        for layer in vision.encoder.layers[:-1]:
            hidden = layer(hidden, None, None, output_attentions=vision.config.output_attentions)[0]
        image = hidden.to(dtype=dtype, device=device)
        image_encoder.vsr_early_exit_calls = getattr(image_encoder, "vsr_early_exit_calls", 0) + 1
        return image
    out = image_encoder(**inputs, output_hidden_states=True)
    return out.hidden_states[-2].to(dtype=dtype, device=device)


# ── Window plan (inference, on the latent stream) ──

def stream_latents(num_frames):
    """Latents of a `num_frames` stream; the tail is padded up to 4k+1 frames."""
    return 1 + -(-(num_frames - 1) // 4)


def latent_frames(j):
    """[lo, hi): the pixel frames of stream latent j."""
    return (0, 1) if j == 0 else (4 * j - 3, 4 * j + 1)


def plan_windows(n_stream_lat, window_lat=9, n_prefix_lat=2, first_prefix_lat=0):
    """[(start, n_prefix), ...]: latent windows [start, min(start + window_lat, L)).

    Window 0 starts at 0 with 0 prefix latents, or 1 (the reference keyframe). Window
    k >= 1 starts `n_prefix_lat` latents before the first latent not generated yet;
    those are history (the previous output, pinned). The last one is just shorter.
    """
    if not 2 <= n_prefix_lat < window_lat:
        raise ValueError(f"carry prefix of {n_prefix_lat} latents does not fit a {window_lat}-latent window")
    if first_prefix_lat not in (0, 1):
        raise ValueError(f"first window prefix must be 0 or 1 latent (reference), got {first_prefix_lat}")
    plan = [(0, first_prefix_lat)]
    done = min(window_lat, n_stream_lat)
    while done < n_stream_lat:
        plan.append((done - n_prefix_lat, n_prefix_lat))
        done = min(done - n_prefix_lat + window_lat, n_stream_lat)
    return plan


def window_new_latents(plan, n_stream_lat, window_lat=9):
    """[(lo, hi), ...]: the stream latents each window outputs. Window 0 outputs from
    latent 0 (a reference slot is decoded as frame 0); window k >= 1 from its first
    non-history latent."""
    return [(start if i == 0 else start + p, min(start + window_lat, n_stream_lat))
            for i, (start, p) in enumerate(plan)]


def window_write_frames(plan, num_frames, window_lat=9):
    """[(lo, hi), ...]: the pixel frames each window writes (padded tail cut off)."""
    out = []
    for lo, hi in window_new_latents(plan, stream_latents(num_frames), window_lat):
        out.append((latent_frames(lo)[0], min(latent_frames(hi - 1)[1], num_frames)))
    return out


def seam_frames(plan, num_frames, window_lat=9):
    """First frame each window >= 1 writes; (f - 1, f) is a window seam."""
    return [lo for lo, _ in window_write_frames(plan, num_frames, window_lat)[1:]]


def resize_pixels(video_bcfhw, size, mode="bicubic"):
    """Spatially resize (B, C, F, H, W) to `size` = (H, W)."""
    b, c, f, h, w = video_bcfhw.shape
    x = video_bcfhw.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
    x = F.interpolate(x, size=size, mode=mode, align_corners=False if mode in ("bilinear", "bicubic") else None)
    return x.reshape(b, f, c, *size).permute(0, 2, 1, 3, 4)
