# talknet (vendored)

Active-speaker detection (ASD) code vendored from
[MRzzm/TalkNet-ASD](https://github.com/MRzzm/TalkNet-ASD) (MIT license, see
`LICENSE.md`; parts of the S3FD detector trace back to
[joonson/syncnet_python](https://github.com/joonson/syncnet_python)).

Only the inference path is vendored; training code, data loaders and the
Columbia-ASD evaluation scripts were dropped.

## Files

| File | Upstream source | Changes |
| --- | --- | --- |
| `talknet.py` | `talkNet.py` | inference-only wrapper; device parameterised (no `.cuda()` hardcode); `loadParameters` uses `map_location` + `weights_only=False` (torch 2.6 default flip); training-only heads ignored |
| `talknet_model.py` | `model/talkNetModel.py` | renamed to avoid a top-level `model` package clash; relative imports |
| `loss.py` | `loss.py` | unchanged |
| `audioEncoder.py` | `model/audioEncoder.py` | unchanged |
| `visualEncoder.py` | `model/visualEncoder.py` | unchanged |
| `attentionLayer.py` | `model/attentionLayer.py` | unchanged |
| `s3fd/__init__.py` | `model/faceDetector/s3fd/__init__.py` | weight path is an explicit constructor arg; import-time gdown auto-download removed |
| `s3fd/nets.py` | `model/faceDetector/s3fd/nets.py` | unchanged |
| `s3fd/box_utils.py` | `model/faceDetector/s3fd/box_utils.py` | `np.int` → `int` (removed in numpy 1.24) |

## Weights

Downloaded at runtime by `lip_core/speaker_detection.py` (gdown) or preset
manually under `$LIP_TALKNET_DIR` / `$LIP_CHECKPOINTS_DIR/talknet`:

- `s3fd.pth` — gdown id `1KafnHz7ccT-3IyddBsL5yi2xGtxAKypt`
- `pretrain_TalkSet.model` — gdown id `1AbN9fCf9IexMxEKXLQY2KYBlb-IhSEea`
