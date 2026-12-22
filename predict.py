"""Detect and classify spikes in D2-D6 and zip the results.

For each unlabelled recording:
  1. Train a neural network on D1 with noise added to match the recording,
     band-passed the same way as the recording.
  2. Band-pass the recording and detect spikes with an adaptive threshold.
  3. Cut a window around each detected peak and classify it.
  4. Save the spike positions (`Index`) and classes (`Class`) as D<n>.mat.

Output: a `Submission` folder of .mat files and `submission.zip`, both beside
this file.
"""
import zipfile
from pathlib import Path

import numpy as np
import scipy.io as spio

from classify import ONSET_TO_PEAK, extract_peak_windows, make_model, training_set
from detect import detect_spikes
from graph_plot import load
from preprocess import bandpass

# Per dataset: (low cut-off Hz, high cut-off Hz, threshold factor k).
# The upper cut-off falls as noise rises (chosen using evaluate.py).
SETTINGS = {
    "D2": (25, 1500, 3.0),
    "D3": (25, 1500, 3.0),
    "D4": (25, 1000, 3.0),
    "D5": (25, 700, 3.0),
    "D6": (25, 700, 3.0),
}
MIN_GAP = 10
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "Submission"


def main():
    OUT_DIR.mkdir(exist_ok=True)
    d1 = load("D1")
    clean = d1["d"].astype(float)
    train_starts = d1["Index"].astype(int)
    train_labels = d1["Class"].astype(int)

    with zipfile.ZipFile(HERE / "submission.zip", "w") as archive:
        for name, (low, high, k) in SETTINGS.items():
            raw_target = load(name)["d"].astype(float)

            # Train on D1 with noise matched to this recording, same band-pass
            windows, window_labels = training_set(
                clean, raw_target, train_starts, train_labels, low, high)
            model = make_model()
            model.fit(windows, window_labels)

            # Detect the spikes, then classify a window around each peak
            x = bandpass(raw_target, low, high)
            index = detect_spikes(x, k=k, min_gap=MIN_GAP)
            classes = model.predict(extract_peak_windows(x, index + ONSET_TO_PEAK))

            # Only Index and Class are saved (not the raw signal `d`)
            path = OUT_DIR / f"{name}.mat"
            spio.savemat(path, {"Index": index, "Class": classes})
            archive.write(path, f"{name}.mat")
            print(f"{name}: {len(index)} spikes, per class "
                  f"{np.bincount(classes, minlength=6)[1:]}")


if __name__ == "__main__":
    main()
