# SPDX-License-Identifier: Apache-2.0
"""Feed finalized H3 windows to one native PyAV encoder, in original order."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from queue import Full, Queue
from time import perf_counter
from types import SimpleNamespace

import torch


def _uint8(vae, chunk):
    # Match MiniMaxH3VideoVAE._run_decode followed by _video_to_uint8_frames.
    rgb = vae.postprocess(chunk.to(vae.sensitive_layer_dtype)).float()
    frames = rgb[0].permute(1, 2, 3, 0)
    return (frames * 255.0).round().to(torch.uint8).contiguous()


def _stage(frames, stream):
    cpu = torch.empty_like(frames, device="cpu", pin_memory=True)
    stream.wait_stream(torch.cuda.current_stream(frames.device))
    with torch.cuda.stream(stream):
        cpu.copy_(frames, non_blocking=True)
        frames.record_stream(stream)
        return cpu, stream.record_event()


def _frames(queue, audio):
    # encode_video requests the sample rate when opening the container, then
    # reads the waveform only after consuming and flushing the H.264 stream.
    while True:
        item = queue.get()
        if item is None:
            raise RuntimeError("H3 stopped decoding before the audio was available")
        if isinstance(item, torch.Tensor):
            audio.waveform = item
            return
        frames, copied = item
        copied.synchronize()
        yield frames


def _send(queue, writer, item):
    while not writer.done():
        try:
            queue.put(item, timeout=0.05)
            return
        except Full:
            pass
    # Never block indefinitely on a full queue after a codec or I/O failure.
    writer.result()
    raise RuntimeError("H3 media encoder exited before all chunks arrived")


def run_decoder(runner, decoder, video_rows, audio_rows):
    """Run H3 unpacking and audio decode normally, intercepting only RGB chunks."""
    from lightx2v.utils.ltx2_media_io import encode_video

    media = runner.parallel_vae
    info = runner.input_info
    path = info.save_result_path
    if (
        info.return_result_tensor
        or not path
        or Path(path).suffix.lower() != ".mp4"
        or (torch.distributed.is_initialized() and torch.distributed.get_rank() != 0)
        or not media.decoders
    ):
        return decoder(video_rows, audio_rows)
    # Single producer on the caller CUDA stream, one bounded D2H queue and one
    # writer. Never submit CUDA Graph work to the codec thread.
    queue = Queue(maxsize=2)
    audio = SimpleNamespace(sampling_rate=runner.audio_vae.sampling_rate)
    expected = runner.request_num_frames
    writer = stream = None
    count = 0
    with ThreadPoolExecutor(max_workers=1) as pool:

        def submit(chunk):
            nonlocal stream, writer, count
            if writer is None:
                stream = torch.cuda.Stream(device=chunk.device)
                writer = pool.submit(
                    encode_video,
                    video=_frames(queue, audio),
                    audio=audio,
                    output_path=path,
                    fps=int(runner.config.get("fps", 24)),
                    video_chunks_number=(expected - media.vae.frame_overlap)
                    // media.vae.clip_length
                    + 1,
                    video_codec_options=runner.config.get("video_codec_options"),
                    show_progress=False,
                )
            frames = _uint8(media.vae, chunk)
            _send(queue, writer, _stage(frames, stream))
            count += len(frames)

        if media.stream_chunk is not None:
            raise RuntimeError("A video stream is already active")
        media.stream_chunk = submit
        try:
            video, waveform = decoder(video_rows, audio_rows)
            if writer is None:
                # Unsupported temporal tails use the full native decoder.
                return video, waveform
            if video is not None or count != expected:
                raise RuntimeError(f"Streamed {count} H3 frames, expected {expected}")
            # Only the tail of the save is additive to the decoder wall time.
            start = perf_counter()
            _send(queue, writer, waveform[0].float().cpu())
            writer.result()
            runner.save_media_s = perf_counter() - start
            media.stats["streamed_frames"] = (
                media.stats.get("streamed_frames", 0) + count
            )
            return None, waveform
        except BaseException:
            # The writer has already waited for every copy in the success
            # path. On cancellation or failure unblock it, drain outstanding
            # transfers and retain the first error if cleanup also fails.
            if writer is not None and not writer.done():
                with suppress(Exception):
                    _send(queue, writer, None)
            if stream is not None:
                with suppress(Exception):
                    stream.synchronize()
            raise
        finally:
            media.stream_chunk = None
