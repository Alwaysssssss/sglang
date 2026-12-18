# SPDX-License-Identifier: Apache-2.0
"""Exercise service timing and historical baseline matching without CUDA."""

import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import summarize_parallel as summary
else:
    import summarize_parallel as summary


class TestParallelSummary(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "batch" / "job" / "metrics.json"
        self.path.parent.mkdir(parents=True)
        self.record = {
            "seed": 42,
            "size": [576, 1024],
            "launch": "launch-test",
            "pipeline_s": 70.05,
            "load_models_s": 20,
            "total_s": 100,
            "denoise": {
                "profile": "full",
                "model_evaluations": 29,
                "parallel": {"tp": 2, "sp": 1, "dit_s": 41, "peak_gib": [31, 29]},
            },
            "num_frames": 90,
        }
        self.refs = {
            90: {
                "cli": {
                    "job": self.root / "original",
                    "dit_s": 100,
                    "h3_s": 120,
                    "e2e_s": 200,
                }
            }
        }

    def read(self):
        self.path.write_text(json.dumps(self.record))
        return summary.summarize(self.path, self.refs, self.root, False)[0]

    def test_exclude_only_model_loading(self):
        log = self.root / "batch.log"
        log.write_text(
            "2026-12-15 00:00:10.000 [Profile] L2_Log Prepare DiT cost 0.02 seconds\n"
            "2026-12-15 00:01:02.000 [Profile] L2_Log Offload DiT cost 2 seconds\n"
            "2026-12-15 00:01:10.000 [Profile] L1_Log RUN pipeline cost 70 seconds\n"
        )
        r = self.read()
        self.assertEqual(r["e2e_s"], 80)
        self.assertEqual(r["cli_e2e_speedup"], 2.5)
        self.assertEqual(r["dit_s"], 50)
        self.assertEqual(r["cli_dit_speedup"], 2)

    def test_match_and_worker_fallback(self):
        self.record["size"] = [1024, 576]
        r = self.read()
        self.assertEqual(r["match"], "different_canvas")
        self.assertNotIn("cli_e2e_speedup", r)
        self.assertEqual(r["dit_s"], 41)
        self.assertIsNone(r["no_cache"])
        self.record["denoise"]["parallel"]["peak_gib"] = [31]
        with self.assertRaises(ValueError):
            self.read()

    def test_legacy_worker_profiles(self):
        p = self.path.parents[1] / "launch-test" / "startup.json"
        p.parent.mkdir()
        p.write_text('{"total_s": 107}')
        self.assertTrue(self.read()["no_cache"])
        p.write_text('{"total_s": 109, "schedule_steps": 29}')
        self.assertFalse(self.read()["no_cache"])
        self.record["execution"] = {"no_cache": True}
        self.assertTrue(self.read()["no_cache"])

    def test_transport(self):
        self.assertIsNone(self.read()["sp_transport"])
        self.assertIsNone(self.read()["sp_algorithm"])
        p = self.record["denoise"]["parallel"]
        p.update(tp=1, sp=2)
        self.assertEqual(self.read()["sp_transport"], "torch")
        self.assertEqual(self.read()["sp_algorithm"], "ulysses")
        p["transport"] = "p2p"
        self.assertEqual(self.read()["sp_transport"], "p2p")
        p["algorithm"] = "kv"
        self.assertEqual(self.read()["sp_algorithm"], "kv")
