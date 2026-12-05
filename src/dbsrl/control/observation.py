"""Observation features computed causally from the streaming device signal (vectorized over the batch).

beta power per step: causal 4th-order Butterworth 13-30 Hz band-pass (state carried between steps), mean square over
  the 100 ms step. Normalized by the patient's no-stimulation baseline -> Pb (reward and observation).
aperiodic features: Hann periodogram of the last 1 s, log10 power vs log10 frequency fitted by least squares over
  1-100 Hz excluding the beta band (13-30 Hz) and line noise (45-55 Hz): exponent = -slope, offset = intercept.
  This is the fixed-mode aperiodic model of the Phase 3 features (FOOOF 'fixed') without the peak fit, which is too
  slow at 10 Hz x 512 environments; the offset is reported relative to the calibration window (device-scale free).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

BETA = (13.0, 30.0)
_SOS = signal.butter(4, BETA, btype="bandpass", fs=1000.0, output="sos")
_F = np.fft.rfftfreq(1000, 1e-3)
_M = (_F >= 1) & (_F <= 100) & ~((_F >= 13) & (_F <= 30)) & ~((_F >= 45) & (_F <= 55))
_LF = np.log10(_F[_M]); _X = np.stack([np.ones_like(_LF), _LF], 1); _PINV = np.linalg.pinv(_X)
_HANN = np.hanning(1000)


class BetaFilter:
    def __init__(self, B: int):
        self.zi = np.zeros((_SOS.shape[0], B, 2))

    def power(self, y: np.ndarray) -> np.ndarray:
        out, self.zi = signal.sosfilt(_SOS, y, axis=1, zi=self.zi)
        return np.mean(out ** 2, axis=1)


def aperiodic(last_1s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = last_1s - last_1s.mean(1, keepdims=True)
    P = np.abs(np.fft.rfft(x * _HANN, axis=1)) ** 2
    lp = np.log10(P[:, _M] + 1e-30)
    coef = lp @ _PINV.T                                                    # (B, 2): intercept, slope
    return -coef[:, 1], coef[:, 0]
