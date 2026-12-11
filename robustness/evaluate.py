"""Recompute the paired AMI experiment from its saved DF-Arena scores."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .decoder import CLIP_S, decode
from .inputs import CONDITIONS, load_checkpoints

ORIGINAL = 0.80
GRID = [i / 100 for i in range(1, 101)] + [None]
COUNT_FIELDS = (
    "TP", "FP_fake", "FN", "real_false_seconds", "sham_false_seconds",
    "real_false_events", "sham_false_events",
)


def event_counts(groups, condition, high):
    rows = []
    for group in groups:
        fake, real, sham = (
            [] if high is None else decode(scores, "frame_hysteresis21", high)
            for scores in group.scores[condition]
        )
        hit = 0
        for left, right in fake:
            overlap = max(0.0, min(right, group.offset) - max(left, group.onset))
            union = (right - left) + (group.offset - group.onset) - overlap
            if overlap / union >= 0.5:
                hit = 1
                break
        rows.append((
            hit, len(fake) - hit, 1 - hit,
            sum(right - left for left, right in real),
            sum(right - left for left, right in sham),
            len(real), len(sham),
        ))
    return np.asarray(rows, dtype=np.float64)


def summarize(counts):
    tp, fp, fn, real_seconds, sham_seconds, real_events, sham_events = counts.sum(axis=0)
    hours = len(counts) * CLIP_S / 3600
    f1_denominator = 2 * tp + fp + fn
    return {
        "TP": int(tp), "FP_fake": int(fp), "FN": int(fn),
        "precision_fake": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "F1_fake": 2 * tp / f1_denominator,
        "F1_all_triplets": 2 * tp / (f1_denominator + real_events + sham_events),
        "real_TFAR": real_seconds / (CLIP_S * len(counts)),
        "sham_TFAR": sham_seconds / (CLIP_S * len(counts)),
        "real_false_events": int(real_events),
        "sham_false_events": int(sham_events),
        "real_false_events_per_hour": real_events / hours,
        "sham_false_events_per_hour": sham_events / hours,
    }


def worst_false_time(metrics):
    return max(metrics["real_TFAR"], metrics["sham_TFAR"])


def calibrate(groups):
    budget = worst_false_time(summarize(event_counts(groups, "clean", ORIGINAL)))
    grid_rows = []
    selected = {"original": ORIGINAL}
    for condition, policy in zip(CONDITIONS, ("clean_cal", "noise_cal")):
        feasible = []
        for high in GRID:
            metrics = summarize(event_counts(groups, condition, high))
            worst = worst_false_time(metrics)
            allowed = worst <= budget + 1e-12
            grid_rows.append(dict(condition=condition, high=high, feasible=allowed, **metrics))
            if allowed:
                distance = abs(high - ORIGINAL) if high is not None else np.inf
                tie_break = high if high is not None else -1.0
                feasible.append(((metrics["F1_fake"], -worst, -distance, tie_break), high))
        selected[policy] = max(feasible, key=lambda trial: trial[0])[1]
    return selected, budget, grid_rows


def ranking(groups, condition):
    starts = np.arange(59)
    ends = starts + 2
    centers = starts + 1
    rows = []
    for group in groups:
        fake, _, sham = group.scores[condition]
        center_in = (centers >= group.onset) & (centers < group.offset)
        inside = (starts >= group.onset - 1e-8) & (ends <= group.offset + 1e-8)
        remote = (ends <= group.onset + 1e-8) | (starts >= group.offset - 1e-8)
        site_peak, remote_peak = fake[inside].max(), fake[remote].max()
        rows.append({
            "condition": condition, "component": group.component,
            "fake_known_site_peak": fake[center_in].max(),
            "sham_known_site_peak": sham[center_in].max(),
            "site_peak": site_peak, "strongest_remote_peak": remote_peak,
            "site_strictly_first": int(site_peak > remote_peak),
            "site_tied_for_first": int(site_peak == remote_peak),
        })
    fake = np.asarray([r["fake_known_site_peak"] for r in rows])
    sham = np.asarray([r["sham_known_site_peak"] for r in rows])
    comparisons = fake[:, None] - sham[None, :]
    summary = {
        "condition": condition,
        "groups": len(groups),
        "site_AUC": np.mean((comparisons > 0) + 0.5 * (comparisons == 0)),
        "site_strictly_first": sum(r["site_strictly_first"] for r in rows),
        "site_tied_for_first": sum(r["site_tied_for_first"] for r in rows),
    }
    return summary, rows


def bootstrap(blocks, seed=20261208, draws=10_000):
    keys = (
        ("original", "clean"), ("original", "noise_20db"),
        ("clean_cal", "noise_20db"), ("noise_cal", "noise_20db"),
    )
    data = np.stack([blocks[key] for key in keys])
    n = data.shape[1]

    def contrasts(indices):
        totals = data[:, indices, :].sum(axis=2)
        tp, fp, fn = (totals[..., i] for i in range(3))
        clean, noisy, clean_cal, noise_cal = 2 * tp / (2 * tp + fp + fn)
        return {
            "original_F1_noise_minus_clean": noisy - clean,
            "noisy_F1_gain_vs_clean_cal": noise_cal - clean_cal,
            "noisy_F1_gain_vs_original": noise_cal - noisy,
            "F1_above_half_recovery_target": noise_cal - (clean + noisy) / 2,
            "real_TFAR_change_vs_clean": (totals[3, :, 3] - totals[0, :, 3]) / (CLIP_S * n),
            "sham_TFAR_change_vs_clean": (totals[3, :, 4] - totals[0, :, 4]) / (CLIP_S * n),
        }

    samples = contrasts(np.random.default_rng(seed).integers(n, size=(draws, n)))
    point = contrasts(np.arange(n)[None, :])
    for name, values in samples.items():
        lower, upper = np.quantile(values, [0.025, 0.975])
        yield dict(contrast=name, point=point[name][0], lower_95=lower, upper_95=upper)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(runtime, delta, noisy_calibration, output):
    calibration, test = load_checkpoints(runtime, delta, noisy_calibration)
    policies, budget, grid = calibrate(calibration)
    blocks, metrics, counts, rank_summary, rank_detail = {}, [], [], [], []

    for policy, high in policies.items():
        for condition in CONDITIONS:
            block = blocks[policy, condition] = event_counts(test, condition, high)
            metrics.append(dict(policy=policy, condition=condition, high=high, **summarize(block)))
            for group, row in zip(test, block):
                counts.append(dict(policy=policy, condition=condition, component=group.component,
                                   **dict(zip(COUNT_FIELDS, row))))

    for condition in CONDITIONS:
        summary, detail = ranking(test, condition)
        rank_summary.append(summary)
        rank_detail.extend(detail)

    expected = np.array([[0.8293, 0.0117, 0.0117], [0.3333, 0.0433, 0.0433]])
    observed = [[r[key] for key in ("F1_fake", "real_TFAR", "sham_TFAR")] for r in metrics[:2]]
    np.testing.assert_allclose(observed, expected, rtol=0, atol=0.000051)
    np.testing.assert_allclose([r["site_AUC"] for r in rank_summary], [1.0, 0.99], rtol=0, atol=1e-8)
    if [r["site_strictly_first"] for r in rank_summary] != [19, 15]:
        raise ValueError("Within-meeting ranking differs from the reference run")
    np.testing.assert_allclose(budget, 18 / 420, rtol=0, atol=1e-12)
    if policies != {"original": 0.80, "clean_cal": 0.84, "noise_cal": 0.93}:
        raise ValueError(f"Unexpected frozen thresholds for the reference run: {policies}")

    output.mkdir(parents=True, exist_ok=False)
    (output / "frozen_thresholds.json").write_text(json.dumps({
        "thresholds": policies, "clean_calibration_budget": budget,
        "bootstrap_seed": 20261208, "bootstrap_draws": 10000,
    }, indent=2) + "\n", encoding="utf-8")
    tables = {
        "calibration_grid": grid, "locked_test_metrics": metrics, "locked_component_counts": counts,
        "ranking_summary": rank_summary, "ranking_by_component": rank_detail,
        "paired_bootstrap_contrasts": list(bootstrap(blocks)),
    }
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runtime", required=True, type=Path, help="Base checkpoint's tdlmc_runtime directory")
    cli.add_argument("--delta", required=True, type=Path, help="Directory containing sha256_index.json")
    cli.add_argument("--noisy-calibration", required=True, type=Path, help="tdlmc_noise_calibration_v1 directory")
    cli.add_argument("--output", required=True, type=Path, help="New directory for evaluation tables")
    args = cli.parse_args()
    run(args.runtime, args.delta, args.noisy_calibration, args.output)


if __name__ == "__main__":
    main()
