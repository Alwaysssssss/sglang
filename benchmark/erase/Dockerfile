ARG BASE_IMAGE=hub.imgo.tv/argon/video_inpainting:0.2.7-slim
FROM ${BASE_IMAGE}
# Keep the CUDA 12.4 model interpreter and the CUDA 13 controller isolated.
COPY --from=controller / /sglang/controller/
COPY --from=storage / /sglang/storage/
# Avoid synchronous huge-page compaction for the large NumPy frame buffers
# when multiple video workers decode 1440p clips at once.
ENV PYTHONPATH=/sglang/python:/sglang/storage \
    PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
    NUMPY_MADVISE_HUGEPAGE=0
RUN /sglang/controller/bin/python3 -c 'import minio, fastapi, torch; print(torch.__version__)' \
    && /opt/conda/bin/python -c 'import torch, flash_attn; print(torch.__version__)'
# The base image also serves legacy applications. Remove their distributed
# runtimes before loading any part of the erase pipeline.
RUN /opt/conda/bin/python -m pip uninstall -y ray xfuser yunchang \
    && /opt/conda/bin/python -c 'from importlib.util import find_spec; assert not any(find_spec(m) for m in ("ray","xfuser","yunchang","xdit")); import sageattention, flash_attn, viditq_extension'
COPY --from=ffmpeg /ffmpeg /ffprobe /opt/ffmpeg-7.1/
RUN /opt/ffmpeg-7.1/ffmpeg -version | grep -F "ffmpeg version 7.1" \
    && /opt/ffmpeg-7.1/ffprobe -version | grep -F "ffprobe version 7.1"
COPY --from=dmd / /sglang/dmd_deps/
RUN PYTHONPATH=/sglang/dmd_deps /sglang/controller/bin/python3 -sP -c \
    'import pandas; from transformers import AutoTokenizer, UMT5EncoderModel; from diffusers import AutoencoderKLWan, WanTransformer3DModel'
COPY python/ /sglang/python/
RUN /opt/conda/bin/python -m compileall -q /sglang/python/sglang/multimodal_gen/runtime/erase
# Cache the controller imports used by both the HTTP and scheduler processes.
# This also checks the explicit pipeline registration without GPUs or weights.
RUN PYTHONDONTWRITEBYTECODE= /sglang/controller/bin/python3 -c \
    'from sglang.multimodal_gen.runtime.launch_server import launch_server; from sglang.multimodal_gen.registry import get_pipeline_class; assert get_pipeline_class("VideoErasePipeline") is not None'
COPY benchmark/erase/ /sglang/benchmark/erase/
WORKDIR /sglang
ENTRYPOINT ["/sglang/controller/bin/python3", "-u", "/sglang/benchmark/erase/serve.py"]
