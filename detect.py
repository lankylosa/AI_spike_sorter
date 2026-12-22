"""Spike detection and scoring on D1.

Spikes are found as peaks above k times the noise level in the band-pass
filtered signal. Each peak is then moved back by a fixed delay to estimate the
spike start, which is the quantity stored in `Index`.

Run this file directly to score the detector on D1 and see which spikes it
misses.
"""
import numpy as np
from scipy.signal import find_peaks

from graph_plot import load
from preprocess import bandpass

THRESHOLD_K = 4.0    # threshold = k * noise estimate
MIN_GAP = 10         # minimum samples between detected peaks
TOLERANCE = 50       # max error (samples) to count as a match


def detect_spikes(x, k=THRESHOLD_K, min_gap=MIN_GAP):
    """Return the estimated start index of each spike in filtered signal x."""
    # Noise level from the median absolute value, which the spikes barely
    # affect (0.6745 converts it to a standard deviation for Gaussian noise)
    sigma = np.median(np.abs(x)) / 0.6745
    peaks, _ = find_peaks(x, height=k * sigma, distance=min_gap)
    offset = 11  # samples from onset to peak (typical value, see classify.py)
    onsets = np.maximum(peaks - offset, 0)
    return onsets


def score(detected, truth, tolerance=TOLERANCE):
    """Return precision, recall, F1 and the timing errors of matched spikes."""
    detected = np.sort(detected)
    truth = np.sort(truth)
    used = np.zeros(len(detected), dtype=bool)
    errors = []

    for true_start in truth:
        distance = np.abs(detected - true_start).astype(float)
        distance[used] = np.inf          # each detection matches only once
        if distance.size and distance.min() <= tolerance:
            best = distance.argmin()
            used[best] = True
            errors.append(detected[best] - true_start)

    matches = len(errors)
    precision = matches / len(detected) if len(detected) else 0.0
    recall = matches / len(truth) if len(truth) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return precision, recall, f1, np.array(errors)


def main():
    d1 = load("D1")
    filtered = bandpass(d1["d"], 25, 2000)
    detected = detect_spikes(filtered)
    precision, recall, f1, errors = score(detected, d1["Index"].astype(int))

    print(f"Detected {len(detected)} of {len(d1['Index'])} spikes")
    print(f"Precision {precision:.3f}  Recall {recall:.3f}  F1 {f1:.3f}")
    if errors.size:
        print(f"Median timing error: {np.median(errors):.0f} samples")
        print(f"95% of errors within {np.percentile(np.abs(errors), 95):.0f} samples")

    # Diagnostic: which true spikes were missed, by class and by overlap
    truth = d1["Index"].astype(int)
    labels = d1["Class"].astype(int)
    order = np.argsort(truth)
    truth, labels = truth[order], labels[order]

    # Repeat the one-to-one matching, flagging the spikes with no match
    used = np.zeros(len(detected), dtype=bool)
    missed = np.ones(len(truth), dtype=bool)
    for i, t in enumerate(truth):
        distance = np.abs(detected - t).astype(float)
        distance[used] = np.inf
        best = distance.argmin()
        if distance[best] <= TOLERANCE:
            used[best] = True
            missed[i] = False

    # Distance from each spike to its nearest neighbouring spike
    gaps = np.diff(truth)
    nearest = np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf])

    print(f"Total missed: {missed.sum()}")
    for c in range(1, 6):
        print(f"Class {c}: {missed[labels == c].sum()} missed")
    for limit in (15, 30, 50):
        print(f"Missed with a neighbour within {limit} samples: "
              f"{(nearest[missed] <= limit).sum()}")


if __name__ == "__main__":
    main()
