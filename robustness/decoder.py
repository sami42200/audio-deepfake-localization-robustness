"""Window-to-frame projection and decoding from the locked AMI runner."""

import numpy as np
from scipy.ndimage import median_filter

CLIP_S = 60
FPS = 10
WINDOW_S = 2


def to_frame_scores(window_scores):
    values = np.zeros(CLIP_S * FPS, dtype=np.float64)
    counts = np.zeros_like(values)

    for second, value in enumerate(window_scores):
        a = second * FPS
        b = (second + WINDOW_S) * FPS
        values[a:b] += float(value)
        counts[a:b] += 1

    # Cover the otherwise unscored final second.
    values[counts == 0] = float(window_scores[-1])
    counts[counts == 0] = 1

    return values / counts

def decode(scores, family, threshold):
    scores = np.asarray(scores, dtype=float)

    if family == "window_median21":
        scores = median_filter(
            scores, size=21, mode="nearest"
        )

    timeline = to_frame_scores(scores)

    if family in {
        "frame_median21",
        "frame_hysteresis21",
    }:
        timeline = median_filter(
            timeline, size=21, mode="nearest"
        )

    if family == "frame_hysteresis21":
        high = threshold
        low = max(0.0, high - 0.20)
        active = False
        labels = np.zeros(len(timeline), dtype=bool)

        for index, value in enumerate(timeline):
            if not active and value >= high:
                active = True
            elif active and value < low:
                active = False

            labels[index] = active
    else:
        labels = timeline >= threshold

    boundaries = np.diff(
        np.r_[False, labels, False].astype(int)
    )

    starts = np.flatnonzero(boundaries == 1)
    ends = np.flatnonzero(boundaries == -1)

    intervals = [
        [float(a / FPS), float(b / FPS)]
        for a, b in zip(starts, ends)
        if b > a
    ]

    return intervals
