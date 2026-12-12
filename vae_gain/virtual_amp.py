"""
A small, deterministic "virtual tube amp" with one gain knob.

It stands in for a real amp so we can build a dataset where the *only* thing
that changes between takes is the gain setting, with perfect alignment and no
noise. It is a block-based DSP chain (all numpy/scipy, no loops per sample):

    DI -> input coupling HPF -> bright cap (fades out as gain goes up)
       -> pre-gain (the knob, -6 dB .. +40 dB)
       -> triode stage 1 (asymmetric tanh, bias shifts with signal level)
       -> coupling HPF + Miller LPF
       -> triode stage 2 (opposite asymmetry)
       -> coupling HPF -> tone stack (fixed, mid scoop)
       -> push-pull power amp (symmetric tanh) with supply sag
       -> speaker cabinet (fixed resonant EQ + 5.5 kHz roll-off, optional)

The nonlinear part runs at `oversample` x the sample rate (linear-phase FIR
resampling, so no latency is added and aliasing stays below about -90 dB).
The gain can be a single number in [0, 1] or a per-sample array, so a knob
turn (automation) can be rendered too.

Everything that has memory (filters, envelope followers) keeps its state
between blocks, so results do not depend on the block size.
"""
import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# Small filter helpers (RBJ audio EQ cookbook biquads, as SOS rows)
# ---------------------------------------------------------------------------
def _sos(b, a):
    b = np.asarray(b, dtype=np.float64) / a[0]
    a = np.asarray(a, dtype=np.float64) / a[0]
    return np.hstack([b, a])[None, :]


def peaking(f0, gain_db, q, fs):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2 * q)
    c = np.cos(w0)
    return _sos([1 + alpha * A, -2 * c, 1 - alpha * A],
                [1 + alpha / A, -2 * c, 1 - alpha / A])


def low_shelf(f0, gain_db, fs, slope=1.0):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    c, s = np.cos(w0), np.sin(w0)
    alpha = s / 2 * np.sqrt((A + 1 / A) * (1 / slope - 1) + 2)
    sq = 2 * np.sqrt(A) * alpha
    return _sos([A * ((A + 1) - (A - 1) * c + sq), 2 * A * ((A - 1) - (A + 1) * c),
                 A * ((A + 1) - (A - 1) * c - sq)],
                [(A + 1) + (A - 1) * c + sq, -2 * ((A - 1) + (A + 1) * c),
                 (A + 1) + (A - 1) * c - sq])


def high_shelf(f0, gain_db, fs, slope=1.0):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    c, s = np.cos(w0), np.sin(w0)
    alpha = s / 2 * np.sqrt((A + 1 / A) * (1 / slope - 1) + 2)
    sq = 2 * np.sqrt(A) * alpha
    return _sos([A * ((A + 1) + (A - 1) * c + sq), -2 * A * ((A - 1) + (A + 1) * c),
                 A * ((A + 1) + (A - 1) * c - sq)],
                [(A + 1) - (A - 1) * c + sq, 2 * ((A - 1) - (A + 1) * c),
                 (A + 1) - (A - 1) * c - sq])


def highpass2(f0, q, fs):
    w0 = 2 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2 * q)
    c = np.cos(w0)
    return _sos([(1 + c) / 2, -(1 + c), (1 + c) / 2],
                [1 + alpha, -2 * c, 1 - alpha])


def hp1(fc, fs):
    return signal.butter(1, fc, "highpass", fs=fs, output="sos")


def lp1(fc, fs):
    return signal.butter(1, fc, "lowpass", fs=fs, output="sos")


class Filt:
    """A stateful SOS filter, so a long signal can be processed in blocks."""

    def __init__(self, *sos_parts):
        self.sos = np.vstack(sos_parts)
        self.zi = np.zeros((self.sos.shape[0], 2))

    def __call__(self, x):
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        return y


def resampling_fir(oversample, half_taps_per_phase=32, beta=8.6):
    """Linear-phase anti-imaging / anti-aliasing FIR used for up and down."""
    n = 2 * half_taps_per_phase * oversample + 1
    return signal.firwin(n, 0.9 / oversample, window=("kaiser", beta))


def _padded_slice(x, a, b):
    """x[a:b] with zeros where a or b fall outside x."""
    out = np.zeros(b - a, dtype=np.float64)
    lo, hi = max(a, 0), min(b, len(x))
    if hi > lo:
        out[lo - a:hi - a] = x[lo:hi]
    return out


# ---------------------------------------------------------------------------
# The amp
# ---------------------------------------------------------------------------
class VirtualAmp:
    # Knob law: pre-gain in dB is linear in the knob (like an audio-taper pot)
    GAIN_DB_MIN = -6.0
    GAIN_DB_MAX = 40.0
    BRIGHT_DB_MAX = 6.0          # bright-cap boost at gain 0, gone at gain 1

    def __init__(self, sr=44100, oversample=4, cab=False,
                 block=1 << 15, output_trim=None):
        self.sr = sr
        self.os = int(oversample)
        self.cab = cab
        self.block = int(block)
        # Fixed output level (same for every gain, so loudness differences
        # between gain settings are kept). Chosen so full gain peaks near -1 dBFS.
        if output_trim is None:
            output_trim = 0.45 if cab else 0.85
        self.output_trim = output_trim
        self.fir = resampling_fir(self.os)
        self.ctx = 2 * ((len(self.fir) // 2) // self.os + 1)   # base samples
        self.reset()

    # -- parameters as a dict (stored in the dataset metadata) --------------
    def describe(self):
        return {
            "sr": self.sr, "oversample": self.os, "cab": self.cab,
            "gain_db_range": [self.GAIN_DB_MIN, self.GAIN_DB_MAX],
            "bright_db_max": self.BRIGHT_DB_MAX,
            "output_trim": self.output_trim,
            "chain": "in-HPF 30Hz > bright shelf 1.5kHz (fades with gain) > "
                     "tight low shelf -4dB@250Hz > pre-gain > triode1 (asym tanh, "
                     "level-dependent bias) > HPF 60Hz + LPF 9kHz > triode2 x1.5 > "
                     "HPF 40Hz > tone stack (+1dB@120Hz, -6dB@600Hz, +2dB@2.5kHz) > "
                     "power amp (tanh, sag) > cab (HP 70Hz Q1.1, +3dB@120Hz, "
                     "-3dB@450Hz, +4dB@2.2kHz, LP 4th order 5.5kHz)",
        }

    def reset(self):
        fs = self.sr * self.os
        self.in_hp = Filt(hp1(30.0, fs))
        self.bright_hp = Filt(hp1(1500.0, fs))
        self.tight = Filt(low_shelf(250.0, -4.0, fs))
        self.env1 = Filt(lp1(12.0, fs))              # bias-shift follower
        self.cpl1 = Filt(hp1(60.0, fs), lp1(9000.0, fs))
        self.cpl2 = Filt(hp1(40.0, fs))
        self.tone = Filt(low_shelf(120.0, 1.0, fs),
                         peaking(600.0, -6.0, 0.5, fs),
                         high_shelf(2500.0, 2.0, fs))
        self.sag = Filt(lp1(3.0, fs))                # supply sag follower
        cab_parts = [highpass2(70.0, 1.1, fs),
                     peaking(120.0, 3.0, 1.2, fs),
                     peaking(450.0, -3.0, 1.0, fs),
                     peaking(2200.0, 4.0, 1.4, fs),
                     signal.butter(4, 5500.0, "lowpass", fs=fs, output="sos")]
        self.cabinet = Filt(*cab_parts) if self.cab else None

    # -- the nonlinear chain, oversampled rate, one block ---------------------
    def _chain(self, x, g):
        """x: block at the oversampled rate, g: scalar or array in [0, 1]."""
        x = self.in_hp(x)
        bright = 10 ** (self.BRIGHT_DB_MAX * (1.0 - g) ** 1.5 / 20) - 1.0
        x = x + bright * self.bright_hp(x)
        x = self.tight(x)
        u = 10 ** ((self.GAIN_DB_MIN + (self.GAIN_DB_MAX - self.GAIN_DB_MIN) * g) / 20) * x

        # Triode 1: grid conduction clips the top earlier (bias b > 0). Loud
        # playing shifts the bias (coupling-cap charging), so clipping
        # character depends on the recent signal level, not just this sample.
        b1 = 0.35 - 0.30 * np.tanh(0.5 * self.env1(np.abs(u)))
        y = np.tanh(u + b1) - np.tanh(b1)
        y = self.cpl1(y)

        # Triode 2: inverting stage, so the asymmetry flips.
        y = np.tanh(1.5 * y - 0.25) + np.tanh(0.25)
        y = self.cpl2(y)
        y = self.tone(y)

        # Push-pull power amp: symmetric, with slow supply sag (compression).
        p = 1.2 * y
        p = p / (1.0 + 0.4 * self.sag(np.abs(p)))
        y = np.tanh(p)
        if self.cabinet is not None:
            y = self.cabinet(y)
        return y

    # -- full signal -------------------------------------------------------
    def process(self, x, gain):
        """Render the amp for a whole mono signal at self.sr.

        gain: float in [0, 1], or an array with one value per input sample.
        Returns float64 array, same length as x. State is reset first, so the
        result is deterministic.
        """
        self.reset()
        x = np.asarray(x, dtype=np.float64)
        n, os_, B, C = len(x), self.os, self.block, self.ctx
        per_sample = np.ndim(gain) > 0
        if per_sample:
            gain = np.clip(np.asarray(gain, dtype=np.float64), 0.0, 1.0)
            assert gain.shape == x.shape, "gain array must match x"
        else:
            gain = float(np.clip(gain, 0.0, 1.0))

        y_os = np.empty(n * os_, dtype=np.float32)
        for s in range(0, n, B):
            e = min(s + B, n)
            seg = _padded_slice(x, s - C, e + C)
            up = signal.resample_poly(seg, os_, 1, window=self.fir.copy())
            up = up[C * os_:(C + e - s) * os_]
            g = np.repeat(gain[s:e], os_) if per_sample else gain
            y_os[s * os_:e * os_] = self._chain(up, g)

        y = np.empty(n, dtype=np.float64)
        for s in range(0, n, B):
            e = min(s + B, n)
            seg = _padded_slice(y_os, (s - C) * os_, (e + C) * os_)
            dn = signal.resample_poly(seg, 1, os_, window=self.fir.copy())
            y[s:e] = dn[C:C + e - s]
        return y * self.output_trim
