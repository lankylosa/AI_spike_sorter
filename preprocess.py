"""Band-pass filtering used throughout the spike-sorting pipeline.

Run this file directly to compare the raw and filtered signals of all six
recordings over a short window.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

from graph_plot import FS, NAMES, load


def bandpass(signal, low=25, high=2000, order=3):
    """Zero-phase Butterworth band-pass (does not shift spikes in time).

    The low cut-off (Hz) removes baseline drift and the high cut-off (Hz)
    removes noise above the spike band. Forward-backward filtering (sosfiltfilt)
    keeps spikes aligned with the original signal, which matters because the
    spike start position is part of the answer.
    """
    sos = butter(order, [low, high], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, signal)


if __name__ == "__main__":
    low, high = 25, 2000                    # band to inspect (Hz)
    fig, axes = plt.subplots(len(NAMES), 1, figsize=(14, 12), sharex=True)
    start, stop = FS, int(1.1 * FS)         # samples shown (1.0 s to 1.1 s)
    time = np.arange(start, stop) / FS

    for ax, name in zip(axes, NAMES):
        raw = load(name)["d"]
        ax.plot(time, raw[start:stop], color="lightgrey", label="raw")
        ax.plot(time, bandpass(raw, low, high)[start:stop], linewidth=0.8,
                label="filtered")
        ax.set_ylabel(name)

    axes[0].legend()
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Band-pass {low}-{high} Hz")
    plt.tight_layout()
    plt.show()
