ARG SAM3_BASE_IMAGE=lmsysorg/sglang:v0.5.10@sha256:f3558f08ca2b8c6148049767334538413efa00a73c0419f5b122b546bc0e2f23
FROM ${SAM3_BASE_IMAGE}
WORKDIR /work

# The framework image supplies the matching torch, sglang-kernel and FFmpeg.
RUN python3 -m pip install --no-cache-dir \
        iopath==0.1.10 pycocotools==2.0.11 ftfy==6.3.1 boto3==1.43.102 minio==7.2.20 \
    && ffmpeg -version >/dev/null \
    && python3 -c 'import iopath, pycocotools.mask, ftfy, boto3, minio; from torchcodec.decoders import VideoDecoder'

# A new named volume inherits this directory's mode for the host UID.
RUN install -d -m 1777 /state

ENV PYTHONPATH=/work/python
COPY python/sglang/ python/sglang/
COPY scripts/sam3_alignment.py scripts/sam3_get_task.py scripts/
COPY LICENSE ./
COPY --chmod=755 docker/sam3/serve.sh ./
ENTRYPOINT ["/work/serve.sh"]
