"""CPU contract tests: no model, CUDA, or SGLang import is needed."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import httpx
import numpy as np
from pycocotools import mask as coco

EVALUATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVALUATION))
import common
import compare
import runner
from profile_v1 import TASKS
from rle_io import inspect_rle


def fixture(media="image"):
    masks = np.zeros((2, 8, 12), dtype=bool)
    masks[0, 2:6, 1:5] = True
    masks[1, 2:6, 7:11] = True
    objects = []
    for index, mask in enumerate(masks):
        rle = coco.encode(np.asfortranarray(mask, dtype=np.uint8))
        objects.append(
            {
                "id": index + 1,
                "bbox": [1 + 6 * index, 2, 5 + 6 * index, 6],
                "score": 0.9,
                "mask": {"size": [8, 12], "counts": rle["counts"].decode()},
            }
        )
    case = {
        "id": "cpu_fixture",
        "media": media,
        "expected_input": {"width": 12, "height": 8},
        "request": {
            "mode": "instance",
            "outputs": ["rle"],
            "objects": [{"id": 1}, {"id": 2}],
        },
        "expect_nonempty_initial_masks": True,
        "prompt_audit": {
            "objects": [
                {"id": 1, "positive_point": [2, 3]},
                {"id": 2, "positive_point": [8, 3]},
            ],
            "background_point": [0, 0],
        },
    }
    if media == "video":
        case["expected_input"].update(frames=2, fps=30)
        case["request"]["scenes"] = [[0, 2]]
        document = [
            {
                "frame": frame,
                "size": [8, 12],
                "counts": [
                    {
                        "object_id": obj["id"],
                        "bbox": obj["bbox"],
                        "score": obj["score"],
                        "mask": obj["mask"]["counts"],
                    }
                    for obj in objects
                ],
            }
            for frame in range(2)
        ]
    else:
        document = {"size": [8, 12], "objects": objects, "artifacts": {}}
    return case, document


class ProfileTests(unittest.TestCase):
    def test_exact_cross_product_and_signed_points(self):
        cases = common.load_cases(EVALUATION / "cases_v1.json")
        self.assertEqual(len(cases), 35)
        self.assertEqual(sum(c["media"] == "image" for c in cases.values()), 21)
        for task in TASKS:
            selected = [c for c in cases.values() if c["task"] == task]
            self.assertEqual(len(selected), 5)
            for case in selected:
                self.assertEqual(case["request"]["outputs"], ["rle"])
                if case["media"] == "video":
                    self.assertEqual(
                        case["request"]["scenes"],
                        [[0, case["expected_input"]["frames"]]],
                    )
                if task == "instance_box_posneg":
                    obj = case["request"]["objects"][0]
                    self.assertEqual(obj["point_labels"], [1, 0])
                    self.assertEqual(len(obj["points"]), 2)
                    other = cases[
                        case["id"].replace("instance_box_posneg", "instance_point")
                    ]
                    self.assertEqual(
                        obj["points"][0], other["request"]["objects"][0]["points"][0]
                    )

    def test_longest_path_maps_both_directions(self):
        maps = common.parse_path_maps(
            ["/work=/host/repo", "/results=/host/repo/resources/outputs"]
        )
        self.assertEqual(
            str(common.server_to_client("/results/a.json", maps)),
            "/host/repo/resources/outputs/a.json",
        )
        self.assertEqual(
            str(common.client_to_server("/host/repo/resources/outputs/a.json", maps)),
            "/results/a.json",
        )
        self.assertEqual(
            str(common.client_to_server("/host/repo/resources/assets/x.jpg", maps)),
            "/work/resources/assets/x.jpg",
        )

    def test_rle_roundtrip_and_rejected_wrong_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.json"
            case, document = fixture()
            common.write_json(path, document)
            self.assertEqual(
                inspect_rle(path, case, [0])["prompt_anchor_checks"], "passed"
            )
            wrong = copy.deepcopy(document)
            wrong["objects"][0]["mask"] = wrong["objects"][1]["mask"]
            common.write_json(path, wrong)
            with self.assertRaisesRegex(ValueError, "foreground"):
                inspect_rle(path, case, [0])

    def test_rle_regression_pixels_ids_and_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = Path(tmp) / "a.json", Path(tmp) / "b.json"
            _, document = fixture("video")
            common.write_json(left, document)
            common.write_json(right, document)
            self.assertTrue(compare.compare_paths(left, right)["passed"])
            reordered = copy.deepcopy(document)
            reordered[0]["counts"].reverse()
            common.write_json(right, reordered)
            self.assertFalse(compare.compare_paths(left, right)["passed"])
            common.write_json(right, document[:1])
            self.assertFalse(compare.compare_paths(left, right)["passed"])
            changed = copy.deepcopy(document)
            mask = coco.decode(
                {"size": [8, 12], "counts": changed[0]["counts"][0]["mask"].encode()}
            )
            mask[0, 0] = 1
            changed[0]["counts"][0]["mask"] = coco.encode(np.asfortranarray(mask))[
                "counts"
            ].decode()
            common.write_json(right, changed)
            self.assertEqual(
                compare.compare_paths(left, right)["metrics"]["different_pixels"], 1
            )

    def test_http_completion_polls_and_docker_artifact_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case, document = fixture("video")
            common.write_json(root / "masks.json", document)
            polls = []

            def transport(request):
                if request.method == "POST":
                    return httpx.Response(200, json={"code": 0, "msg": ""})
                polls.append(request.url.path)
                return httpx.Response(
                    200,
                    json=(
                        {"status": "running"}
                        if len(polls) == 1
                        else {
                            "status": "succeeded",
                            "frames": 2,
                            "artifacts": {"masks": "/results/masks.json"},
                        }
                    ),
                )

            attempt = root / "attempt"
            attempt.mkdir()
            with httpx.Client(
                base_url="http://fake", transport=httpx.MockTransport(transport)
            ) as client:
                row, artifact = runner.perform(
                    client,
                    case,
                    case["request"],
                    attempt,
                    10,
                    0.0001,
                    [(Path("/results"), root)],
                )
            self.assertEqual(row["status_polls"], 2)
            self.assertEqual(artifact, root / "masks.json")
            self.assertEqual(row["frames"], 2)
            self.assertFalse(list(root.rglob("*.npz")))

    def test_inline_image_and_freezing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            run.mkdir()
            case, document = fixture()
            with httpx.Client(
                base_url="http://fake",
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json=document)
                ),
            ) as client:
                _, artifact = runner.perform(
                    client, case, case["request"], run, 10, 0.001
                )
            manifest = {
                "schema_version": 1,
                "status": "completed",
                "case_id": "cpu_fixture",
                "case_sha256": "a" * 64,
                "input": {"sha256": "b" * 64},
                "checkpoint": {"sha256": "c" * 64},
                "artifacts": {"rle": artifact.name},
                "artifact_sha256": common.sha256(artifact),
            }
            common.write_json(run / "manifest.json", manifest)
            common.write_json(run / "summary.json", {"status": "completed"})
            subprocess.run(
                [
                    sys.executable,
                    str(EVALUATION / "freeze_baseline.py"),
                    "--run",
                    str(run),
                    "--name",
                    "fixture",
                    "--baseline-root",
                    str(root / "frozen"),
                ],
                check=True,
                capture_output=True,
            )
            self.assertTrue(
                compare.compare_paths(run, root / "frozen/fixture")["passed"]
            )


if __name__ == "__main__":
    unittest.main()
