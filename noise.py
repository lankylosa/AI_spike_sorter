"""Noise matching: make clean D1 look as noisy as a target recording.

The unlabelled recordings (D2-D6) contain the same kinds of spike as D1 but
with more noise. To train a classifier that copes with that noise, a noisy
copy of D1 is built by adding white Gaussian noise until its noise level
matches the target recording's.
"""
import numpy as np
from scipy.signal import welch


def noise_sigma(x, fs=25000, f_min=5000):
    """White-noise level from the spectrum above f_min, where spikes have little energy."""
    freqs, psd = welch(x, fs=fs, nperseg=4096)
    # For white noise the one-sided PSD is flat, and variance = PSD * fs / 2
    return np.sqrt(psd[freqs > f_min].mean() * fs / 2)


def noisy_copy(clean, target, rng):
    """Copy of clean D1 with extra white noise matching the target's noise level.

    Independent noise variances add, so the extra noise needs the difference
    between the target's and the clean signal's variance (never negative).
    """
    extra = np.sqrt(max(noise_sigma(target) ** 2 - noise_sigma(clean) ** 2, 0))
    return clean + rng.normal(0, extra, size=clean.shape)
