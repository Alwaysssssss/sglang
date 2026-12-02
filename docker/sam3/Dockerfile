ARG SAM3_BASE_IMAGE=vsr3:20261117
FROM ${SAM3_BASE_IMAGE}
WORKDIR /work
COPY .local/ .local/
COPY python/sglang/ python/sglang/
COPY scripts/sam3_alignment.py scripts/
COPY LICENSE docker/sam3/serve.sh ./
ENTRYPOINT ["/work/serve.sh"]
