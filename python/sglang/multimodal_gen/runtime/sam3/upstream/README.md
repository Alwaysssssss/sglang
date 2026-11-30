# SAM 3 inference sources for SGLang

This package contains the inference dependency tree, BPE vocabulary and license from the local SAM 3 checkout at revision `ae8591cc61ee4582f8ba7b0ed07f78de376e2462`. That revision includes the video predictor's native mask-seeding, forced tracking and cache-eviction changes. Full weights are supplied at deployment time.

CUDA inference uses the original model and predictor. CPU testing uses FP32 and CPU tensors for intermediate caches and transfers. The service adapter, HTTP contracts and pipeline live in SGLang. See [SAM3 serving and alignment](../../../../../../docs_always/add_new_mode/add_sam3/sam3-serving.md).
