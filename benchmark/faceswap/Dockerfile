ARG BASE_IMAGE=faceswap-l40s:vsr-zy-v1
FROM $BASE_IMAGE
COPY deps/ /opt/faceswap-storage/
ENV AWS_REQUEST_CHECKSUM_CALCULATION=WHEN_REQUIRED \
    AWS_RESPONSE_CHECKSUM_VALIDATION=WHEN_REQUIRED
RUN PYTHONPATH=/opt/faceswap-storage /opt/conda/bin/python -c 'import boto3, httpx, pydantic' \
    && ffmpeg -version >/dev/null && ffprobe -version >/dev/null
