"""Gait-phase estimation from the base motion signal.

On the real Go2 the instantaneous gait phase phi is NOT given: there is no oracle.
We must recover it from a measured base signal (vertical bob from IMU/odometry, or
torso pitch). The estimator is therefore what makes the gait-phase-conditioning
argument credible off-sim: band-pass the signal around the gait frequency, take the
analytic signal via the Hilbert transform, and read instantaneous phase from its
argument.

In simulation the true phase is known (Pose.phi), so we can validate the estimator
and report a circular phase RMSE -- the number that tells a reviewer the hardware
path is sound.

Functions
---------
estimate_phase(signal, fs, ...) -> phi in [0, 2pi)
to_bins(phi, k)                  -> integer bin index in [0, k)
circular_rmse(a, b)              -> RMS circular error, offset-aligned (rad)
dominant_frequency(signal, fs)   -> peak spectral frequency (Hz)
"""
from __future__ import annotations

from typing import Optional

import numpy as np

try:
    from scipy.signal import butter, filtfilt, hilbert, detrend
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - scipy expected, but degrade gracefully
    _HAVE_SCIPY = False


def dominant_frequency(signal: np.ndarray, fs: float) -> float:
    """Peak frequency of the (detrended) signal via rFFT, ignoring DC."""
    x = np.asarray(signal, float)
    x = x - x.mean()
    n = x.size
    if n < 4:
        return 0.0
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spec[0] = 0.0  # ignore DC
    return float(freqs[int(np.argmax(spec))])


def estimate_phase(signal: np.ndarray, fs: float,
                   f_center: Optional[float] = None,
                   bandwidth_frac: float = 0.6,
                   order: int = 2) -> np.ndarray:
    """Instantaneous gait phase in [0, 2pi) from a 1-D base signal.

    signal         : 1-D base motion (e.g. torso pitch or vertical bob), length T.
    fs             : sample rate (Hz).
    f_center       : gait frequency to band-pass around. If None, estimated from
                     the signal's dominant spectral peak.
    bandwidth_frac : half-bandwidth as a fraction of f_center.
    order          : Butterworth order.

    Falls back to a raw-Hilbert phase (no band-pass) when scipy is unavailable or
    the band-pass cannot be designed for the given fs/length.
    """
    x = np.asarray(signal, float).ravel()
    if x.size < 4:
        return np.zeros_like(x)

    if not _HAVE_SCIPY:
        xa = x - x.mean()
        analytic = _np_hilbert(xa)
        return np.mod(np.angle(analytic), 2 * np.pi)

    x = detrend(x)
    if f_center is None:
        f_center = dominant_frequency(x, fs)

    nyq = 0.5 * fs
    band = None
    if f_center > 0:
        lo = max(f_center * (1.0 - bandwidth_frac), 1e-3)
        hi = min(f_center * (1.0 + bandwidth_frac), nyq * 0.99)
        if hi > lo and lo / nyq < 1.0:
            band = (lo / nyq, hi / nyq)

    if band is not None:
        try:
            b, a = butter(order, band, btype="band")
            padlen = 3 * max(len(a), len(b))
            if x.size > padlen:
                x = filtfilt(b, a, x)
        except Exception:
            pass  # keep detrended signal; Hilbert below still gives a usable phase

    analytic = hilbert(x)
    return np.mod(np.angle(analytic), 2 * np.pi)


def _np_hilbert(x: np.ndarray) -> np.ndarray:
    """Analytic signal via FFT (scipy.signal.hilbert equivalent)."""
    n = x.size
    Xf = np.fft.fft(x)
    h = np.zeros(n)
    if n % 2 == 0:
        h[0] = h[n // 2] = 1
        h[1:n // 2] = 2
    else:
        h[0] = 1
        h[1:(n + 1) // 2] = 2
    return np.fft.ifft(Xf * h)


def to_bins(phi, k: int) -> np.ndarray:
    """Map phase(s) in [0,2pi) to integer bin indices in [0, k)."""
    phi = np.mod(np.asarray(phi, float), 2 * np.pi)
    width = 2 * np.pi / k
    idx = np.floor(phi / width).astype(int)
    return np.clip(idx, 0, k - 1)


def circular_rmse(a: np.ndarray, b: np.ndarray, align_offset: bool = True) -> float:
    """RMS circular error between two phase sequences (radians).

    The absolute phase origin is arbitrary (the Hilbert transform of a sine carries
    a constant +/- pi/2 offset), so by default we remove the best constant circular
    offset before scoring. This measures whether the estimator tracks the SHAPE of
    the phase ramp -- which is all that matters for binning.
    """
    a = np.mod(np.asarray(a, float), 2 * np.pi)
    b = np.mod(np.asarray(b, float), 2 * np.pi)
    diff = np.angle(np.exp(1j * (a - b)))            # wrapped to (-pi, pi]
    if align_offset:
        offset = np.angle(np.mean(np.exp(1j * (a - b))))
        diff = np.angle(np.exp(1j * (a - b - offset)))
    return float(np.sqrt(np.mean(diff ** 2)))
