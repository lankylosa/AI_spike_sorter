"""Simulated marker: noisy copies of D1 -> detect -> classify -> score.

Noise matched to a target recording is added to the labelled recording D1. The
pipeline is trained on the first 80% of D1's spikes and tested on the last 20%,
then scored like the coursework marker.

The "balanced score" is the F1 score of end-to-end precision (correct labels /
detections) and recall (correct labels / true spikes), so it penalises both
missed spikes and false detections. Differences below about 0.02 are noise.
"""
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from classify import ONSET_TO_PEAK, extract_peak_windows, make_model, true_peaks
from detect import detect_spikes
from graph_plot import load
from noise import noisy_copy
from preprocess import bandpass

TOLERANCE = 50   # assumed matching tolerance in samples (the marker's is unknown)


def match(detected, truth):
    """One-to-one matching; returns (truth index, detected index) pairs."""
    used = np.zeros(len(detected), dtype=bool)
    pairs = []
    for i, t in enumerate(truth):
        # Detections within the tolerance window around this true spike
        lo, hi = np.searchsorted(detected, [t - TOLERANCE, t + TOLERANCE + 1])
        free = [j for j in range(lo, hi) if not used[j]]
        if free:
            j = min(free, key=lambda j: abs(detected[j] - t))
            used[j] = True    # each detection can match only one spike
            pairs.append((i, j))
    return np.array(pairs, dtype=int).reshape(-1, 2)


def evaluate(name, low, high, k, augment=True, seed=1, min_gap=10,
             copies=3, model_factory=make_model, verbose=True):
    """Score the pipeline on the last 20% of D1, with noise matched to `name`.

    With `augment` False the model is trained on clean D1 instead of noisy
    copies. Returns the balanced score.
    """
    rng = np.random.default_rng(seed)
    d1 = load("D1")
    clean = d1["d"].astype(float)
    target = load(name)["d"].astype(float)

    # Sort spikes in time so the 80/20 split is chronological
    order = np.argsort(d1["Index"])
    starts = d1["Index"][order].astype(int)
    labels = d1["Class"][order].astype(int)
    cut = starts[int(0.8 * len(starts))]
    train = starts < cut

    # Train on the first 80% of spikes (clean, or on noisy copies)
    clean_x = bandpass(clean, low, high)
    peaks = true_peaks(clean_x, starts[train])
    signals = ([bandpass(noisy_copy(clean, target, rng), low, high)
                for _ in range(copies)] if augment else [clean_x])
    model = model_factory()
    model.fit(np.vstack([extract_peak_windows(s, peaks) for s in signals]),
              np.tile(labels[train], len(signals)))

    # Test on the last 20% of D1, with a fresh noise realisation
    test_x = bandpass(noisy_copy(clean, target, rng), low, high)
    index = detect_spikes(test_x, k=k, min_gap=min_gap)
    index = index[index >= cut]
    truth, truth_labels = starts[~train], labels[~train]
    pairs = match(index, truth)
    predicted = model.predict(extract_peak_windows(test_x, index + ONSET_TO_PEAK))

    # Score: correct labels against all detections (precision) and against all
    # true spikes (recall), combined into the balanced score
    correct = (truth_labels[pairs[:, 0]] == predicted[pairs[:, 1]]).sum()
    precision, recall = correct / len(index), correct / len(truth)
    balanced = 2 * precision * recall / (precision + recall)
    if verbose:
        print(f"{name} precision {len(pairs) / len(index):.3f}  recall "
              f"{len(pairs) / len(truth):.3f}  class acc {correct / len(pairs):.3f}  "
              f"balanced {balanced:.3f}")
    return balanced


def show(label, name, low, high, k, seeds=(1, 2), **kwargs):
    """Print the mean and spread of the balanced score over several seeds."""
    scores = [evaluate(name, low, high, k, seed=s, verbose=False, **kwargs)
              for s in seeds]
    print(f"{name} {label}: balanced {np.mean(scores):.3f} +/- {np.std(scores):.3f}")


if __name__ == "__main__":
    # Experiments run so far; enable one at a time. Each prints the mean and
    # spread of the balanced score over two noise seeds.

    # Compare more noisy copies, a larger MLP and an SVM (D5 and D6)
    for name in ("D5", "D6"):
        show("copies=6", name, 25, 700, 3.0, copies=6)
        show("big MLP", name, 25, 700, 3.0, model_factory=lambda: make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64),
                                            max_iter=500, random_state=0)))
        show("SVM", name, 25, 700, 3.0,
             model_factory=lambda: make_pipeline(StandardScaler(), SVC(C=5)))

