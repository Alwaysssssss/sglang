import os
import subprocess

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image


def make_pingpong_indices(n: int, target_length: int):
    assert n >= 1, "num_frames must be >= 1"
    if target_length <= n:
        return list(range(target_length))
    if n == 1:
        return [0] * target_length
    period = 2 * (n - 1)
    indices = []
    for index in range(target_length):
        remainder = index % period
        indices.append(remainder if remainder < n else period - remainder)
    return indices


def pil_list_to_tensor01(video):
    return torch.stack(
        [
            torch.from_numpy(np.array(frame.convert("RGB")))
            .permute(2, 0, 1)
            .to(torch.float32)
            / 255.0
            for frame in video
        ],
        dim=0,
    )


def tensor01_to_pil_list(video):
    video = video.clamp(0, 1).mul(255).to(torch.uint8).cpu().numpy()
    return [Image.fromarray(frame.transpose(1, 2, 0)) for frame in video]


def color_correction(
    generated_video, source_video, epsilon=1e-7, global_align=True, diff_threshold=0.07
):
    """
        - 扩散模型生成的视频颜色可能与原视频有偏差（偏色、过亮/过暗）
        - 嘴部区域变化大，但背景/脸部其他区域应该保持一致
        作用：对生成视频进行颜色校正，使其颜色分布与参考视频（源视频）保持一致。
        本质就是均值-方差匹配，两个图像分布[\mu_1, \sigma_1]和[\mu_2, \sigma_2], [[(img1-\mu_1) / \sigma_1] + \mu_2] * \sigma_2

    global_align:
        - True（默认）：把所有帧的"相似区域"像素池化到一起，算出一组 mu/std，
          整段视频套用同一组参数。帧与帧之间不会出现校正强度跳变。
        - False：逐帧各自算 mu/std（旧行为）。每帧更贴合自身内容，
          但参数逐帧变动会在画面上表现为闪烁。
    diff_threshold: 判为"相似区域"的逐像素差异阈值（默认 0.07）。
    """
    generated_video = pil_list_to_tensor01(generated_video)
    source_video = pil_list_to_tensor01(source_video)

    frame_num, channel_num, height, width = generated_video.shape
    abs_diff = torch.abs(generated_video - source_video)
    mean_diff = torch.mean(abs_diff, dim=1)
    mask = mean_diff < diff_threshold  # 差异小于阈值的区域认为是"相似区域"
    adjusted = torch.zeros_like(generated_video)

    if global_align:
        # 收集所有帧的掩码像素，池化后算一组全局统计量
        masked_generated_list = []
        masked_source_list = []
        for frame_id in range(frame_num):
            frame_mask = mask[frame_id]
            if not torch.any(frame_mask):
                continue
            channel_mask = frame_mask.unsqueeze(0).expand(channel_num, height, width)
            masked_generated_list.append(
                generated_video[frame_id][channel_mask].view(channel_num, -1)
            )
            masked_source_list.append(
                source_video[frame_id][channel_mask].view(channel_num, -1)
            )

        if masked_generated_list:
            pooled_generated = torch.cat(masked_generated_list, dim=1)
            pooled_source = torch.cat(masked_source_list, dim=1)
            mean_generated = pooled_generated.mean(dim=1)[:, None, None]
            mean_source = pooled_source.mean(dim=1)[:, None, None]
            std_generated = pooled_generated.std(dim=1)[:, None, None]
            std_source = pooled_source.std(dim=1)[:, None, None]
            std_ratio = torch.sqrt(
                (std_source**2 + epsilon) / (std_generated**2 + epsilon)
            )
            # 整段视频共用这一组参数
            adjusted = (generated_video - mean_generated) * std_ratio + mean_source
        else:
            # 没有任何一帧存在相似区域，无从校正，原样返回
            adjusted = generated_video.clone()
        return tensor01_to_pil_list(adjusted)

    for frame_id in range(frame_num):
        generated_frame = generated_video[frame_id]
        source_frame = source_video[frame_id]
        frame_mask = mask[frame_id]
        if torch.any(frame_mask):
            channel_mask = frame_mask.unsqueeze(0).expand(channel_num, height, width)
            masked_generated = generated_frame[channel_mask].view(channel_num, -1)
            masked_source = source_frame[channel_mask].view(channel_num, -1)
            mean_generated = masked_generated.mean(dim=1)[
                :, None, None
            ]  # 生成视频RGB均值
            mean_source = masked_source.mean(dim=1)[:, None, None]  # 源视频RGB均值
            std_generated = masked_generated.std(dim=1)[
                :, None, None
            ]  # 生成视频RGB标准差
            std_source = masked_source.std(dim=1)[:, None, None]  # 源视频RGB标准差
            std_ratio = torch.sqrt(
                (std_source**2 + epsilon) / (std_generated**2 + epsilon)
            )
            adjusted_frame = (
                generated_frame - mean_generated
            ) * std_ratio + mean_source
            """
            - 计算两视频在相似区域的均值和标准差
            - 对生成视频进行线性变换：先去均值，再按标准差比例缩放，最后加上源视频均值
            - 这使生成视频的颜色分布（亮度、对比度）与源视频匹配
            """
        else:
            adjusted_frame = generated_frame.clone()
        adjusted[frame_id] = adjusted_frame

    return tensor01_to_pil_list(adjusted)


def concat_pil_videos_horizontally(*videos):
    lengths = [len(video) for video in videos]
    assert len(set(lengths)) == 1, f"Length mismatch: {lengths}"
    merged_video = []
    for frames in zip(*videos):
        frames = [frame.convert("RGB") for frame in frames]
        width = sum(frame.width for frame in frames)
        height = max(frame.height for frame in frames)
        merged_frame = Image.new("RGB", (width, height))
        offset_x = 0
        for frame in frames:
            merged_frame.paste(frame, (offset_x, 0))
            offset_x += frame.width
        merged_video.append(merged_frame)
    return merged_video


def normalize_blend_edge(edge, height, width):
    max_edge = max(1, min(height, width) // 2 - 1)
    edge = max(1, min(edge, max_edge))
    if edge % 2 == 0:
        edge = edge + 1 if edge < max_edge else edge - 1
    return max(1, edge)


def build_blurred_border_mask(
    height, width, edge_up, edge_down, edge_left, edge_right, blur_kernel_size
):
    blur_kernel_size = normalize_blend_edge(blur_kernel_size, height, width)
    mask = np.ones([height, width], dtype=np.float32)
    mask[edge_up : height - edge_down, edge_left : width - edge_right] = 0
    mask = cv2.blur(mask, (blur_kernel_size, blur_kernel_size))
    mask = cv2.blur(mask, (blur_kernel_size, blur_kernel_size))
    return mask[:, :, np.newaxis]


def apply_edge_mask(
    img_generated,
    img_reference,
    edge_margin,
    blur_kernel_size,
    is_up_all=False,
    is_below_all=False,
    is_left_all=False,
    is_right_all=False,
):
    height, width = img_generated.shape[:2]
    edge_margin = max(0, min(edge_margin, min(height, width) // 2 - 1))
    edge_up = 0 if is_up_all else edge_margin
    edge_down = 0 if is_below_all else edge_margin
    edge_left = 0 if is_left_all else edge_margin
    edge_right = 0 if is_right_all else edge_margin

    mask = build_blurred_border_mask(
        height,
        width,
        edge_up=edge_up,
        edge_down=edge_down,
        edge_left=edge_left,
        edge_right=edge_right,
        blur_kernel_size=blur_kernel_size,
    )
    mask = np.concatenate((mask, mask, mask), axis=2)

    blended = img_generated * (1 - mask) + img_reference * mask
    blended[blended > 255] = 255
    blended[blended < 0] = 0
    return blended.astype(np.uint8)


def apply_inner_edge_mask(img_generated, img_reference, pixel_margin):
    height, width = img_generated.shape[:2]
    mask = build_blurred_border_mask(
        height,
        width,
        edge_up=pixel_margin,
        edge_down=pixel_margin,
        edge_left=pixel_margin,
        edge_right=pixel_margin,
        blur_kernel_size=33,
    )
    mask = np.concatenate((mask, mask, mask), axis=2)

    blended = img_generated * (1 - mask) + img_reference * mask
    blended[blended > 255] = 255
    blended[blended < 0] = 0
    return blended.astype(np.uint8)


def blend_crop_video_with_ref(video, ref_video_frames, replace_border_latents_width):
    pixel_margin = replace_border_latents_width * 16
    num_frames = min(len(video), len(ref_video_frames))
    blended_frames = []
    for frame_idx in range(num_frames):
        generated_frame = np.array(video[frame_idx].convert("RGB"), dtype=np.float32)
        ref_frame = np.array(
            ref_video_frames[frame_idx].convert("RGB"), dtype=np.float32
        )
        blended_frame = apply_inner_edge_mask(generated_frame, ref_frame, pixel_margin)
        blended_frames.append(Image.fromarray(blended_frame))
    return blended_frames


def paste_video_back(video, raw_video_frames, bboxes):
    num_frames = min(len(video), len(raw_video_frames), len(bboxes))
    result_frames = []
    for frame_idx in range(num_frames):
        generated_frame = np.array(video[frame_idx].convert("RGB"), dtype=np.uint8)
        raw_frame = np.array(
            raw_video_frames[frame_idx].convert("RGB"), dtype=np.uint8
        ).copy()
        x1, y1, x2, y2 = bboxes[frame_idx]
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        height, width = raw_frame.shape[:2]
        left, top = max(0, x1), max(0, y1)
        right, bottom = min(width, x2), min(height, y2)
        if bbox_w <= 0 or bbox_h <= 0 or left >= right or top >= bottom:
            result_frames.append(Image.fromarray(raw_frame))
            continue
        resized_generated = cv2.resize(generated_frame, (bbox_w, bbox_h))
        edge_margin = max(0, min(8, min(bbox_h, bbox_w) // 2 - 1))
        mask = build_blurred_border_mask(
            bbox_h, bbox_w,
            edge_up=0 if y1 <= 0 else edge_margin,
            edge_down=0 if y2 >= height else edge_margin,
            edge_left=0 if x1 <= 0 else edge_margin,
            edge_right=0 if x2 >= width else edge_margin,
            blur_kernel_size=17,
        )
        crop = np.s_[top - y1:bottom - y1, left - x1:right - x1]
        generated_region = resized_generated[crop].astype(np.float32)
        mask = mask[crop]
        original_region = raw_frame[top:bottom, left:right].astype(np.float32)
        blended_region = generated_region * (1 - mask) + original_region * mask
        raw_frame[top:bottom, left:right] = np.clip(blended_region, 0, 255).astype(np.uint8)
        result_frames.append(Image.fromarray(raw_frame))
    return result_frames


def _frames_to_even_arrays(output_video):
    """PIL frame list -> list of RGB uint8 arrays, edge-padded to even H/W (libx264)."""
    video_frames = [np.array(frame.convert("RGB")) for frame in output_video]
    if len(video_frames) > 0:
        height, width = video_frames[0].shape[:2]
        target_height = height + (height % 2)
        target_width = width + (width % 2)
        if target_height != height or target_width != width:
            padded_frames = []
            for frame in video_frames:
                pad_h = target_height - frame.shape[0]
                pad_w = target_width - frame.shape[1]
                padded_frames.append(
                    np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
                )
            video_frames = padded_frames
    return video_frames


def save_pil_video(frames, output_path, fps=None, timeline=None):
    """Write a list of PIL frames to an mp4 (libx264), no audio track."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if timeline is not None:
        from sglang.multimodal_gen.runtime.lipsync.timeline import encode_video
        return encode_video(frames, output_path, timeline)
    if fps is None:
        raise ValueError("video_timeline_required")
    video_frames = _frames_to_even_arrays(frames)
    imageio.mimsave(
        output_path, video_frames, fps=fps, codec="libx264", macro_block_size=None
    )


def cut_audio_segment(src_audio_path, dst_audio_path, start_sec, duration_sec):
    """Extract ``[start_sec, start_sec + duration_sec]`` from ``src`` into a 16k mono wav.

    Seeking is done *after* ``-i`` so the cut is sample-accurate, matching the
    audio window (``start_idx``) that actually drove the generation.
    """
    os.makedirs(os.path.dirname(dst_audio_path) or ".", exist_ok=True)
    assert src_audio_path is not None and os.path.exists(
        src_audio_path
    ), f"audio path not found: {src_audio_path}"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostats",
            "-i",
            src_audio_path,
            "-ss",
            f"{start_sec:.6f}",
            "-t",
            f"{duration_sec:.6f}",
            "-ac",
            "1",
            "-ar",
            "16000",
            dst_audio_path,
        ],
        check=True,
    )


def mux_video_with_audio(video_path, audio_path, output_path, duration=None):
    """Mux an existing (silent) mp4 with an audio file into ``output_path``."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    assert audio_path is not None and os.path.exists(
        audio_path
    ), f"audio path not found: {audio_path}"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostats",
            "-copyts",
            "-i",
            video_path,
            "-i",
            audio_path,
            # Video is already encoded (save_pil_video) — stream-copy it;
            # a re-encode at crf 0 would inflate the file size several-fold.
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            *(["-af", "apad", "-t", str(duration)] if duration is not None else []),
            output_path,
        ],
        check=True,
    )


def save_video_with_audio(output_video, audio_path, sample_name, output_dir, *, timeline):
    os.makedirs(output_dir, exist_ok=True)
    temp_video_path = f"{output_dir}/{sample_name}_tmp.mp4"
    final_video_path = f"{output_dir}/{sample_name}.mp4"

    save_pil_video(output_video, temp_video_path, timeline=timeline)

    assert audio_path is not None and os.path.exists(
        audio_path
    ), f"audio path not found: {audio_path}"
    mux_video_with_audio(temp_video_path, audio_path, final_video_path, duration=timeline.end)
    if os.path.exists(temp_video_path):
        os.remove(temp_video_path)
    return final_video_path
