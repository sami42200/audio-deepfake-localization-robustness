"""Read the original Kaggle checkpoint layout without opening audio files."""

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

ARMS = ("fake", "real", "sham")
CONDITIONS = ("clean", "noise_20db")
DF_ARENA = "Speech-Arena-2025/DF_Arena_1B_V_1"
REVISION = "fb6ce85de12c2c5a509d89114adaf827dd75f49f"
NOISE_SCORES = Path("scores/df_arena/noise_20db")
STUDY = Path("ami_f5_locked_v1")


@dataclass(frozen=True)
class Group:
    component: str
    onset: float
    offset: float
    scores: dict[str, np.ndarray]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_vector(path, expected_hash=None):
    raw = path.read_bytes()
    if expected_hash is not None and hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"Score checksum mismatch: {path}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
        scores = np.asarray(saved["scores"], dtype=np.float64)
    if scores.shape != (59,) or not np.isfinite(scores).all():
        raise ValueError(f"Expected 59 finite scores in {path}")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError(f"Expected scores in [0, 1] in {path}")
    return scores


def group_ids(values, expected_size):
    if len(values) != expected_size or len(set(values)) != len(values):
        raise ValueError(f"Expected {expected_size} distinct group IDs")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in values):
        raise ValueError("Group IDs contain invalid filename characters")
    return values


def load_checkpoints(runtime, delta, noisy_calibration):
    split = read_json(runtime / "experiment_design/locked_ami_split.json")
    calibration_ids = group_ids(split["calibration_components"], 7)
    test_ids = group_ids(split["locked_test_components"], 20)
    if set(calibration_ids) & set(test_ids):
        raise ValueError("Calibration and locked-test groups overlap")
    spec = read_json(noisy_calibration / "run_spec.json")
    if (
        spec["model"] != DF_ARENA
        or spec["revision"] != REVISION
        or spec["calibration_components"] != calibration_ids
    ):
        raise ValueError("Noisy calibration run does not match the locked model and split")
    index = read_json(delta / "sha256_index.json")
    if index["version"] != "tdlmc_robustness_delta_v1" or index["stress_score_count"] != 240:
        raise ValueError("Unexpected robustness checkpoint index")
    hashes = {entry["path"]: entry["sha256"] for entry in index["files"]}
    study = runtime / STUDY

    def read_group(role, component):
        paths = sorted((study / "audio").glob(f"{role}_{component}_*_construction.json"))
        if len(paths) != 1:
            raise ValueError(f"Expected one construction record for {role}/{component}")
        site = read_json(paths[0])["site"]
        onset = float(site["insert_offset_s"])
        duration = float(site["insert_duration_s"])
        if site["component"] != component or site["role"] != role:
            raise ValueError(f"Construction record identity mismatch: {paths[0]}")
        if not np.isclose(duration, 3.0) or not 0 <= onset <= 60 - duration:
            raise ValueError(f"Unexpected reference interval: {paths[0]}")

        clean, noisy = [], []
        stem = paths[0].name.removesuffix("_construction.json")
        for arm in ARMS:
            filename = f"{stem}_{arm}.npz"
            clean.append(load_vector(study / "scores/df_arena" / filename))
            if role == "calibration":
                noisy.append(load_vector(noisy_calibration / NOISE_SCORES / filename))
            else:
                relative = Path("tdlmc_runtime") / STUDY / "robustness_v1" / NOISE_SCORES / filename
                noisy.append(load_vector(delta / relative, hashes[relative.as_posix()]))
        return Group(
            component, onset, onset + duration,
            dict(zip(CONDITIONS, (np.stack(clean), np.stack(noisy)))),
        )

    return (
        [read_group("calibration", component) for component in calibration_ids],
        [read_group("locked_test", component) for component in test_ids],
    )
