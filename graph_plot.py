"""Data loading and exploratory plots for the six recordings (D1-D6).

load() is used by every other module. Run this file directly to print summary
statistics and show four figures: the full traces, a zoomed view, the power
spectra, and the D1 spikes overlaid by class.

The data files are expected in a `Dataset` folder next to this file.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as spio
from scipy.signal import welch

FS = 25_000                      # sampling frequency (Hz)
DATA_DIR = Path(__file__).resolve().parent / "Dataset"
NAMES = [f"D{i}" for i in range(1, 7)]
ZOOM_START_S = 1.0               # start of zoomed view (s)
ZOOM_LENGTH_S = 0.1              # length of zoomed view (s)
PRE, POST = 10, 70               # samples shown before/after each spike start


def load(name):
    """Load one .mat file as a dictionary.

    Holds the raw signal `d`, and for D1 also the spike starts `Index` and
    their neuron classes `Class`.
    """
    return spio.loadmat(DATA_DIR / f"{name}.mat", squeeze_me=True)


def plot_traces(data, start, stop, title):
    """Plot samples start:stop of every recording on separate axes."""
    fig, axes = plt.subplots(len(data), 1, figsize=(14, 12), sharex=True)
    time = np.arange(start, stop) / FS
    for ax, (name, mat) in zip(axes, data.items()):
        ax.plot(time, mat["d"][start:stop], linewidth=0.6)
        ax.set_ylabel(f"{name} (mV)")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)
    fig.tight_layout()


def plot_spectra(data):
    """Compare the power spectral density of the recordings.

    The flat floor at high frequency is the noise level, which rises from D1
    to D6.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, mat in data.items():
        freqs, power = welch(mat["d"], fs=FS, nperseg=4096)
        ax.semilogy(freqs, power, label=name)
    ax.set(xlabel="Frequency (Hz)", ylabel="PSD (mV²/Hz)",
           title="Power spectra")
    ax.legend()
    fig.tight_layout()


def plot_classes(d, index, labels):
    """Overlay the D1 spikes of each class, with the class mean in black.

    The red dashed line marks `Index`, the start of each spike.
    """
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True)
    offsets = np.arange(-PRE, POST)
    for ax, cls in zip(axes, range(1, 6)):
        starts = index[labels == cls]
        # Drop spikes too close to either end for a full window
        starts = starts[(starts >= PRE) & (starts < len(d) - POST)]
        spikes = d[starts[:, None] + offsets]    # one row per spike
        ax.plot(offsets, spikes[:200].T, color="tab:blue", alpha=0.08)
        ax.plot(offsets, spikes.mean(axis=0), color="black", linewidth=2)
        ax.axvline(0, color="red", linestyle="--", linewidth=0.8)
        ax.set_title(f"Class {cls} (n={len(starts)})")
        ax.set_xlabel("Samples from Index")
    axes[0].set_ylabel("Amplitude (mV)")
    fig.tight_layout()


def main():
    """Print summary statistics and show the exploratory figures."""
    data = {name: load(name) for name in NAMES}

    for name, mat in data.items():
        d = mat["d"]
        print(f"{name}: samples={len(d)}, mean={d.mean():.3f}, "
              f"std={d.std():.3f}, min={d.min():.2f}, max={d.max():.2f}")

    n_samples = len(data["D1"]["d"])
    zoom_start = int(ZOOM_START_S * FS)
    zoom_stop = zoom_start + int(ZOOM_LENGTH_S * FS)

    plot_traces(data, 0, n_samples, "Full recordings")
    plot_traces(data, zoom_start, zoom_stop, "Zoomed view")
    plot_spectra(data)

    d1 = data["D1"]
    plot_classes(d1["d"], d1["Index"].astype(int), d1["Class"].astype(int))

    plt.show()


if __name__ == "__main__":
    main()
