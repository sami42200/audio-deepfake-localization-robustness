import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from robustness.decoder import decode, to_frame_scores
from robustness.evaluate import bootstrap, calibrate, event_counts, ranking, summarize
from robustness.inputs import ARMS, DF_ARENA, NOISE_SCORES, REVISION, Group, load_checkpoints


def example_group():
    fake = np.zeros(59)
    fake[20:22] = 0.92
    controls = np.zeros(59)
    scores = np.stack([fake, controls, controls])
    return Group("fixture", 20.0, 23.0, {"clean": scores, "noise_20db": scores.copy()})


class ReplayTests(unittest.TestCase):
    def test_overlapping_window_projection_and_hysteresis(self):
        scores = np.zeros(59)
        scores[20:22] = 0.92
        timeline = to_frame_scores(scores)
        np.testing.assert_array_equal(timeline[200:230], np.repeat([0.46, 0.92, 0.46], 10))
        self.assertEqual(decode(scores, "frame_hysteresis21", 0.80), [])
        scores[19:23] = 0.92
        self.assertEqual(decode(scores, "frame_hysteresis21", 0.80), [[20.0, 23.0]])

    def test_known_site_ranking_can_survive_without_event(self):
        group = example_group()
        metrics = summarize(event_counts([group], "clean", 0.80))
        ranks, detail = ranking([group], "clean")
        self.assertEqual(metrics["F1_fake"], 0.0)
        self.assertEqual(ranks["site_AUC"], 1.0)
        self.assertEqual(ranks["site_strictly_first"], 1)
        self.assertEqual(detail[0]["strongest_remote_peak"], 0.0)

    def test_calibration_and_paired_bootstrap(self):
        group = example_group()
        thresholds, budget, grid = calibrate([group])
        self.assertEqual(budget, 0.0)
        self.assertEqual(len(grid), 202)
        blocks = {
            (policy, condition): event_counts([group], condition, high)
            for policy, high in thresholds.items()
            for condition in ("clean", "noise_20db")
        }
        rows = list(bootstrap(blocks, draws=20))
        self.assertEqual(rows[0]["point"], 0)
        self.assertEqual(rows[0]["lower_95"], 0)
        self.assertEqual(rows[0]["upper_95"], 0)

    def test_checkpoint_layout_integrity_and_split_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "tdlmc_runtime"
            delta = root / "delta"
            calibration = root / "calibration"
            cal_ids = [f"cal{i:02}" for i in range(7)]
            test_ids = [f"test{i:02}" for i in range(20)]

            def save_json(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value), encoding="utf-8")

            def save_scores(path):
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, scores=np.zeros(59))

            split_path = runtime / "experiment_design/locked_ami_split.json"
            split = {"calibration_components": cal_ids, "locked_test_components": test_ids}
            save_json(split_path, split)
            save_json(calibration / "run_spec.json", {
                "model": DF_ARENA, "revision": REVISION, "calibration_components": cal_ids,
            })

            entries = []
            study = runtime / "ami_f5_locked_v1"
            for role, ids in (("calibration", cal_ids), ("locked_test", test_ids)):
                for component in ids:
                    prefix = f"{role}_{component}_meeting"
                    save_json(study / "audio" / f"{prefix}_construction.json", {
                        "site": {
                            "role": role, "component": component,
                            "insert_offset_s": 20.0, "insert_duration_s": 3.0,
                        },
                    })
                    for arm in ARMS:
                        name = f"{prefix}_{arm}.npz"
                        save_scores(study / "scores/df_arena" / name)
                        if role == "calibration":
                            save_scores(calibration / NOISE_SCORES / name)
                        else:
                            relative = Path("tdlmc_runtime/ami_f5_locked_v1/robustness_v1") / NOISE_SCORES / name
                            score_path = delta / relative
                            save_scores(score_path)
                            entries.append({
                                "path": relative.as_posix(),
                                "sha256": hashlib.sha256(score_path.read_bytes()).hexdigest(),
                            })
            save_json(delta / "sha256_index.json", {
                "version": "tdlmc_robustness_delta_v1", "stress_score_count": 240, "files": entries,
            })

            cal, test = load_checkpoints(runtime, delta, calibration)
            self.assertEqual([group.component for group in cal], cal_ids)
            self.assertEqual([group.component for group in test], test_ids)
            self.assertEqual(test[-1].scores["noise_20db"].shape, (3, 59))

            (delta / entries[-1]["path"]).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_checkpoints(runtime, delta, calibration)

            split["locked_test_components"][0] = cal_ids[0]
            save_json(split_path, split)
            with self.assertRaisesRegex(ValueError, "groups overlap"):
                load_checkpoints(runtime, delta, calibration)
