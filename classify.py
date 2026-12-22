"""Spike classifier: peak-aligned windows fed to a small neural network (MLP).

Each spike is cut out as a short window centred on its peak and classified into
one of the five neuron classes. Aligning on the peak, not the estimated start,
mattered: the start is estimated with a fixed delay that differs slightly
between classes, and the resulting shifts made classes 1/2 and 3/5 look alike.

Run this file directly for a quick check on clean D1. evaluate.py gives the
realistic, noise-matched validation.
"""
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detect import detect_spikes
from graph_plot import load
from noise import noisy_copy
from preprocess import bandpass

PEAK_PRE, PEAK_POST = 20, 50   # window around each spike peak (samples)
ONSET_TO_PEAK = 11             # must match the offset in detect.py
MATCH_TOLERANCE = 20           # max distance (samples) to match a detection
NOISY_COPIES = 3               # noisy versions of D1 used for training
CHECK_BAND = (25, 1000)        # band-pass (Hz) for the clean-data check in main()


def true_peaks(x, starts, search=30):
    """Peak of each true spike: the highest point just after its start."""
    padded = np.pad(x, (0, search), mode="edge")
    return starts + np.array([padded[s:s + search].argmax() for s in starts])


def extract_peak_windows(x, peaks):
    """Return one window per spike, centred on its peak.

    The signal is padded so spikes near either end still give full windows.
    """
    padded = np.pad(x, (PEAK_PRE, PEAK_POST), mode="edge")
    return padded[(peaks + PEAK_PRE)[:, None] + np.arange(-PEAK_PRE, PEAK_POST)]


def make_model():
    """Scaled inputs into a small neural network (two hidden layers)."""
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                      random_state=0))


def training_set(clean, target, starts, labels, low, high,
                 copies=NOISY_COPIES, seed=0):
    """Build training windows from D1 with noise matched to the target recording.

    Peak positions come from the clean filtered signal. Each copy adds a fresh
    noise realisation, then is filtered with the same band as the target.
    """
    rng = np.random.default_rng(seed)
    peaks = true_peaks(bandpass(clean, low, high), starts)
    windows = [extract_peak_windows(
                   bandpass(noisy_copy(clean, target, rng), low, high), peaks)
               for _ in range(copies)]
    return np.vstack(windows), np.tile(labels, copies)


def main():
    d1 = load("D1")
    x = bandpass(d1["d"], *CHECK_BAND)
    order = np.argsort(d1["Index"])
    starts = d1["Index"][order].astype(int)
    labels = d1["Class"][order].astype(int)
    peaks = true_peaks(x, starts)

    # Chronological split: first 80% for training, last 20% for validation
    split = int(0.8 * len(peaks))
    model = make_model()
    model.fit(extract_peak_windows(x, peaks[:split]), labels[:split])
    val_peaks, val_labels = peaks[split:], labels[split:]

    # Validation 1: windows cut at the true peaks (best case)
    y_pred = model.predict(extract_peak_windows(x, val_peaks))
    print(classification_report(val_labels, y_pred, digits=3))
    print(confusion_matrix(val_labels, y_pred))

    # Validation 2: windows cut at the detector's peaks (realistic case)
    detected_peaks = detect_spikes(x, min_gap=10) + ONSET_TO_PEAK
    nearest = np.array([detected_peaks[np.abs(detected_peaks - p).argmin()]
                        for p in val_peaks])
    keep = np.abs(nearest - val_peaks) <= MATCH_TOLERANCE
    y_det = model.predict(extract_peak_windows(x, nearest[keep]))
    print("Peak-aligned accuracy with detected positions:",
          (y_det == val_labels[keep]).mean())


if __name__ == "__main__":
    main()
