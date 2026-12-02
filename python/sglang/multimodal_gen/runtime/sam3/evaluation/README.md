# SAM3 service evaluation

Run one named case through the existing HTTP service. There is no run-all mode.
All requests use `outputs: ["npz"]`: one `masks.npz` for an image, or a
`frames.zip` containing one NPZ per absolute video frame.

## Locations

- Versioned scripts and prompts: `python/sglang/multimodal_gen/runtime/sam3/evaluation/`.
- Existing inputs: `resources/sam3/assets/`; checkpoint: `resources/sam3/checkpoints/sam3.pt`.
- Measured runs: `resources/sam3/benchmarks/runs/`.
- Frozen reference runs: `resources/sam3/benchmarks/baselines/`.
- Personal Chinese notes: `resources/sam3/.docs/`.

Run the client on the server with access to the same input and output paths as
the service. The client needs HTTPX, NumPy, Pillow and OpenCV, but does not load
the model or initialize CUDA. Use the service environment after it is installed.

## Cases

| Performance case | Input and target | Frames |
|---|---|---:|
| `truck_concept_text` | Text `truck` | 1 |
| `truck_instance_box` | One box around the same truck | 1 |
| `bedroom_concept_person` | Text `person`, primary video baseline | 200 |
| `dancer_concept_person` | Text `person`, reconstructed `dancer.mp4` | 270 |
| `bedroom_instance_one_person` | Box around the boy, object ID 1 | 200 |
| `bedroom_instance_two_people` | Separate boxes around boy and girl, IDs 1 and 2 | 200 |

Coverage cases include a single point, positive/negative points, box plus points,
multiple image instances, concept example boxes, text plus an example box, and
a fixed video mask seed. Video coverage cases request `[0,16)` only. All prompts
are initialization prompts on frame zero; later manual corrections are excluded.
`cases.json` contains original-pixel coordinates and exact request parameters.

Performance defaults: one untimed warmup request, then 10 image or 3 video
requests. Coverage defaults: one warmup and one measured request. Override with
`--repeat` and `--warmup`. Model initialization and startup warmup belong to the
long-lived service, not each client invocation.

## Start the existing service

The following are commands for a **Linux server terminal** from the repository
root, in the installed SGLang environment. Check GPU 6 or 7 is idle before
starting a worker. The evaluation tools do not select or launch a GPU worker.

```bash
CUDA_VISIBLE_DEVICES=6 SGLANG_SAM3_BENCHMARK_METRICS=1 SGLANG_SAM3_OUTPUT_DIR=/data/cheze/sam3/resources/sam3/benchmarks/service_outputs sglang serve --model-path /data/cheze/sam3/resources/sam3/checkpoints/sam3.pt --num-gpus 1 --port 30000
```

The existing pipeline initializes image and video models, then warms all four
business suites on CUDA. Keep that worker alive and issue requests serially.
`SGLANG_SAM3_BENCHMARK_METRICS=1` enables the lightweight timing additions in
`benchmark_metrics.py`; the default is disabled. Restart the service after
changing the environment variable or source. The benchmark does not run a
profiler, add CUDA synchronization, or change the segmentation algorithm.

## Explicit examples

From the repository root, list cases or validate one input without HTTP/GPU:

```bash
python python/sglang/multimodal_gen/runtime/sam3/evaluation/bench_image.py --list-cases
python python/sglang/multimodal_gen/runtime/sam3/evaluation/bench_video.py --list-cases
python python/sglang/multimodal_gen/runtime/sam3/evaluation/bench_video.py --case bedroom_concept_person --dry-run
```

Run **one selected example** at a time:

```bash
python python/sglang/multimodal_gen/runtime/sam3/evaluation/bench_image.py --case truck_concept_text --label baseline --require-metrics
```

```bash
python python/sglang/multimodal_gen/runtime/sam3/evaluation/bench_image.py --case truck_instance_box_points --label baseline --require-metrics
```

```bash
python python/sglang/multimodal_gen/runtime/sam3/evaluation/bench_video.py --case bedroom_concept_person --label baseline --require-metrics
```

```bash
python python/sglang/multimodal_gen/runtime/sam3/evaluation/bench_video.py --case bedroom_instance_two_people --label baseline --require-metrics
```

Use `--url` for a different endpoint, `--repo-root` for a different checkout,
and `--output-root` for a different result root. A video POST acknowledgment is
not completion: the client waits for `succeeded`, with a default 50 ms status
poll interval. Timeouts attempt cancellation of only that invocation's unique
task ID and stop the run. Rejected or failed requests are not retried.

## What is measured

- `client_completion_observed_seconds`: request submission to image response or
  final successful video status response. Includes service queueing, output
  encoding and status polling. Excludes client artifact copying and validation.
- `runtime_seconds`: worker `SegmentationRun` creation through export. Includes
  preparation, session creation, segmentation, propagation and NPZ/ZIP export.
  Excludes later session cleanup, HTTP/scheduler queueing and metric assembly.
- `first_frame_ready_seconds`: same runtime origin to the first frame result
  reaching the output loop, before NPZ writing. Empty detection frames count.
  This is neither HTTP delivery nor a per-frame latency average.
- `stage_seconds`: host wall times for prepare, encode, segment, propagate and
  export. Propagate includes per-frame NPZ writing and ZIP finalization.
  `frame_write_seconds` is the included `sink.write` portion; do not add it again.
- `cuda_memory`: allocator bytes before the request and peak allocated/reserved
  bytes in this worker. They include its persistent image and video models.
  They are PyTorch allocator statistics, not total board memory from `nvidia-smi`.

The summary reports median/min/max and no p95 from three observations.
Video FPS is processed output frames divided by client completion time.
The first case warmup is excluded and saved separately. No model is reloaded
between repeats. For compile experiments record cold startup separately; these
defaults describe warmed performance only.

Video requests use the service's native asynchronous TorchCodec loader. Enabled
metrics check its actual settings. It overlaps decoding with inference but still
prefetches/caches the complete video; this is not a bounded frame buffer.

## Results and regression comparison

Each run has `case.json`, `manifest.json`, `summary.json`, untimed `warmup_*`
directories and measured `repeat_*` directories. Each attempt saves request,
response and measurements. The manifest records the checkout, SAM3 source tree
hash (including untracked Python/JSON), input/checkpoint hashes and case hash.
The first measured NPZ/ZIP is copied into the run by default; use
`--keep-artifacts all` to retain every repetition. Service-side artifacts remain
in the configured service output root; manage their retention separately.

The configured instance count describes initialized targets. Validation requires
their IDs on frame zero and rejects unrelated IDs later. Actual objects returned
per frame are recorded; the regression comparator checks the saved frame/ID
sequence and masks. Concept detections are counted rather than assumed to be two.

After reviewing one completed run, freeze it under a new name (never overwritten):

```bash
python python/sglang/multimodal_gen/runtime/sam3/evaluation/freeze_baseline.py --run /absolute/path/to/completed-run --name bedroom_concept_person_baseline_v1
```

Compare a candidate against that frozen reference:

```bash
python python/sglang/multimodal_gen/runtime/sam3/evaluation/compare.py --reference /data/cheze/sam3/resources/sam3/benchmarks/baselines/bedroom_concept_person_baseline_v1 --candidate /absolute/path/to/candidate-run --output /absolute/path/to/comparison.json
```

Defaults require identical masks, IDs/order, frames/order, boxes and scores.
The output includes per-object IoU, different pixels and maximum box/score
deltas. Explicit threshold flags support changes that intentionally alter
numerics. Exit codes: 0 passed, 1 mismatch/incomparable, 2 invalid input.
Run comparisons verify case, media, checkpoint and optional seed hashes.
Raw NPZ-to-NPZ or ZIP-to-ZIP comparison is also available, without provenance
checking. These comparisons measure consistency with a fixed implementation;
dataset accuracy metrics require separately supplied ground-truth annotations.

Summarize selected completed runs without launching inference:

```bash
python python/sglang/multimodal_gen/runtime/sam3/evaluation/summarize.py --runs /absolute/path/to/baseline-run /absolute/path/to/candidate-run --output resources/sam3/.docs/SAM3_benchmark_summary.md
```

## Video reconstruction and mask seed

`0001` is encoded once in numeric frame order, keeping the original directory:

```bash
python python/sglang/multimodal_gen/runtime/sam3/evaluation/prepare_video.py --frames resources/sam3/assets/videos/0001 --output resources/sam3/assets/videos/dancer.mp4 --fps 30 --expected-count 270
```

The FPS is a benchmark convention matching bedroom, not recovered source
metadata. OpenCV `mp4v` performs lossy MPEG-4 encoding; baseline and candidate
must consume this same frozen MP4. The accompanying `.conversion.json` records
the source-frame hashes, codec, dimensions and verified full decode count.
Existing outputs are never overwritten.

`bedroom_instance_mask` needs a fixed PNG generated from a reviewed, frozen
`bedroom_instance_one_person` run. This preparation uses saved arrays only:

```bash
python python/sglang/multimodal_gen/runtime/sam3/evaluation/make_seed.py --run /absolute/path/to/bedroom_instance_one_person-baseline --frame 0 --object-id 1 --output resources/sam3/assets/masks/bedroom_person1.png
```

Then select `--case bedroom_instance_mask` in `bench_video.py`. The seed hash is
recorded and must stay fixed when comparing optimization candidates.

## Tested server environment (2026-12-01)

The L40-4 validation used a Docker base image with isolated overlays under
`resources/sam3/environment/{deps,reused-cuda}`: Python 3.11.10, Torch 2.9.1
cu128, TorchCodec 0.9.1, sglang-kernel 0.4.1, FlashInfer 0.6.7.post2 and
Triton 3.5.1. It bound the current checkout at the same absolute path inside
the container, exposing port 30006 on localhost and physical GPU 6 as CUDA 0.

Exact launch arguments, the image digest, versions and logs are preserved in
`resources/sam3/benchmarks/test_20261130/`. Read the test-script guide in `resources/sam3/doc_chenze/`
for Docker reproduction when using this server; the native launch example
above assumes SGLang has already been installed in the active host environment.
All twelve coverage cases now produce nonempty target masks. The visual-only
video concept bug was fixed by retaining session visual conditioning across all
frame detections and keeping detection results enabled during propagation.
The two affected 16-frame cases were retested with one warmup and three measured
requests each. The full 200-frame visual-only case, late target arrival, reverse
propagation and session isolation also passed. All six original baseline NPZ
comparisons remained exact; their earlier performance statistics are retained.

The curated positive-target cases require nonempty initial masks through
`expect_nonempty_initial_masks`. Per-frame checks and repeat consistency for the
affected cases are stored in `resources/sam3/benchmarks/visual_fix_20261201/`.
The bug handoff is in `resources/sam3/doc_chenze/`; pre-fix records are retained in
the experiment's `before_fix/` directory. Test containers were removed and GPU 6
was released. The fixed visual conditioning currently supports one GPU.


## Compare the preserved checkout

`plain_runner.py` measures one explicitly chosen case using a persistent Owner.
Run it inside the matched Docker environment and mount the preserved checkout
read-only at its original absolute path. For example, from the repository root:

```bash
python python/sglang/multimodal_gen/runtime/sam3/evaluation/plain_runner.py --edition origin --case bedroom_concept_person --original-root /data/cheze/sam3_origin --output resources/sam3/benchmarks/manual_origin_bedroom
```

Use `--edition current` to measure the current `run_job` path directly. Each
invocation loads and warms image and video models once, then performs one case
warmup and 10 image or 3 video measurements. There is no default traversal.

The preserved version uses its own Owner, initial prompts and native predictor.
Its output is standardized to the same compressed NPZ/ZIP format using an
independent NumPy writer; legacy PNG, JSONL and per-frame area statistics are
excluded. The origin process does not import SGLang. `source_identity` records
the loaded code locations. `wall_seconds` includes session cleanup;
`runtime_seconds` ends after export. `native_next_seconds` measures only native
iterator advances and excludes result normalization and output writing.

The 2026-12-01 comparison records, launch commands and all three measured paths
are preserved in `resources/sam3/benchmarks/origin_comparison_20261201/`.
