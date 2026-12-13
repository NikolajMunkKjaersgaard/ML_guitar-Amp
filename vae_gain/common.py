"""
Shared pieces for the gain experiments (step 2 baseline and step 3 VAE):
the conditioned GRU, the loss, multi-gain batching and streaming evaluation.
"""
import os

import numpy as np
import torch
import torch.nn as nn

from gain_dataset import GainDataset

PRE_EMPH = 0.85          # same pre-emphasis as NNGRU
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_DATA = os.path.join(REPO, "Data", "gain_dataset")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ConditionedGRU(nn.Module):
    """NNGRU (conv -> GRU -> linear, plus the residual from the input) with
    conditioning values fed in as extra input channels next to the audio.

    cond is (B, C) for one value per sequence, or (B, T, C) for a value per
    sample (a knob being turned). In step 2 cond is the gain itself; in step 3
    it is the VAE latent.

    One change from NNGRU: the conv pads on the left only (causal), so running
    block by block, as a plugin does, gives exactly the same output as one
    long pass. The parameter count is unchanged apart from the extra input.
    """

    def __init__(self, hidden=48, cond_dim=1, kernel_size=3, layers=1):
        super().__init__()
        self.cond_dim = cond_dim
        self.kernel_size = kernel_size
        self.pre_conv = nn.Conv1d(1 + cond_dim, hidden, kernel_size)
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x, cond, state=None):
        """x: (B, T, 1). Returns (y, state); pass state back in to stream."""
        B, T, _ = x.shape
        if cond.dim() == 2:
            cond = cond[:, None, :].expand(B, T, cond.shape[-1])
        inp = torch.cat([x, cond.to(x.dtype)], dim=-1).transpose(1, 2)  # (B, 1+C, T)
        h, ctx = (None, None) if state is None else state
        k = self.kernel_size - 1
        if k > 0:
            if ctx is None:
                ctx = inp.new_zeros(B, inp.shape[1], k)
            inp = torch.cat([ctx, inp], dim=2)
            ctx = inp[:, :, -k:]
        feats = self.pre_conv(inp).transpose(1, 2)                      # (B, T, H)
        out, h = self.gru(feats, h)
        return x + self.fc(out), (h, ctx)


# ---------------------------------------------------------------------------
# Loss and metric
# ---------------------------------------------------------------------------
def pre_emphasis(x, coeff=PRE_EMPH):
    return x[:, 1:] - coeff * x[:, :-1]


def balanced_esr(pred, target, energy):
    """ESR where each sequence is divided by the average energy of its gain.

    A plain batch ESR is dominated by the loud high-gain targets (21 dB louder
    than gain 0). Dividing by each gain's mean energy weights every gain
    equally, and unlike a per-sequence ESR it does not blow up on silence.
    pred, target: (B, T, 1); energy: (B,) mean pre-emphasised power per gain.
    """
    err = ((pre_emphasis(pred) - pre_emphasis(target)) ** 2).mean(dim=(1, 2))
    return (err / energy).mean()


def esr_np(pred, target, coeff=PRE_EMPH):
    """Whole-signal ESR with pre-emphasis, as reported by NNGRU."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    p = pred[1:] - coeff * pred[:-1]
    t = target[1:] - coeff * target[:-1]
    return float(np.sum((p - t) ** 2) / (np.sum(t ** 2) + 1e-12))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class MultiGainData:
    """All targets in one (G, N) float32 array; input in an (N,) array.

    The data is used as written by make_gain_dataset.py, with no extra
    normalisation, so every gain keeps its real loudness.
    """

    def __init__(self, root=DEFAULT_DATA):
        ds = GainDataset(root)
        self.meta = ds.meta
        self.sr = ds.sr
        self.gains = list(ds.gains)
        self.train_gains = list(ds.train_gains)
        self.holdout_gains = list(ds.holdout_gains)
        self.splits = {k: tuple(v) for k, v in ds.meta["splits"].items()}
        self.x = np.ascontiguousarray(ds.input(), dtype=np.float32)
        self.Y = np.empty((len(self.gains), len(self.x)), dtype=np.float32)
        for i, g in enumerate(self.gains):
            self.Y[i] = ds.target(g)
            ds._y.clear()                                   # keep one copy only
        self.sweep_x, self.sweep_curve, self.sweep_y = ds.sweep()
        self._X_t = torch.from_numpy(self.x)
        self._Y_t = torch.from_numpy(self.Y)
        a, b = self.splits["train"]
        y_tr = self.Y[:, a:b]
        pe = y_tr[:, 1:] - PRE_EMPH * y_tr[:, :-1]
        self.energy = torch.from_numpy((pe.astype(np.float64) ** 2).mean(axis=1)).float()

    def gain_index(self, g):
        return self.gains.index(round(float(g), 4))

    def sample(self, batch, seq_len, gain_ids, split="train", generator=None):
        """Random (input, target, gain index) segments from one time split."""
        a, b = self.splits[split]
        starts = torch.randint(a, b - seq_len, (batch,), generator=generator)
        pick = torch.randint(len(gain_ids), (batch,), generator=generator)
        gi = torch.as_tensor(gain_ids)[pick]
        idx = starts[:, None] + torch.arange(seq_len)[None, :]
        x = self._X_t[idx].unsqueeze(-1)
        y = self._Y_t[gi[:, None], idx].unsqueeze(-1)
        return x, y, gi

    def segment(self, split, seconds=None):
        a, b = self.splits[split]
        if seconds is not None:
            b = min(b, a + int(seconds * self.sr))
        return a, b


# ---------------------------------------------------------------------------
# Streaming inference and evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, x, cond, device, chunk=1 << 15):
    """Run the model block by block over long signals, carrying the state.

    x: (T,) array shared by every row, or (B, T) array with one row each.
    cond: (B, C) array (constant) or (B, T, C) array (per sample).
    Returns a (B, T) float32 array.
    """
    model.eval()
    x = torch.as_tensor(np.asarray(x, dtype=np.float32))
    cond = torch.as_tensor(np.asarray(cond, dtype=np.float32))
    B, T = cond.shape[0], x.shape[-1]
    out = np.empty((B, T), dtype=np.float32)
    state = None
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        if x.dim() == 1:
            xb = x[s:e].to(device)[None, :, None].expand(B, e - s, 1)
        else:
            xb = x[:, s:e, None].to(device)
        cb = cond[:, s:e] if cond.dim() == 3 else cond
        y, state = model(xb, cb.to(device), state)
        out[:, s:e] = y[..., 0].cpu().numpy()
    return out


def _cond_matrix(gains, cond_for_gain):
    return np.stack([np.asarray(cond_for_gain(g), dtype=np.float32).reshape(-1)
                     for g in gains])


def evaluate_gains(model, data, gains, split, device, cond_for_gain, seconds=None):
    """Honest ESR per gain: stream the whole time split from a zero state,
    exactly like the NNGRU test. cond_for_gain(g) -> conditioning vector.
    Returns ({gain: esr}, predictions of shape (len(gains), T))."""
    a, b = data.segment(split, seconds)
    pred = predict(model, data.x[a:b], _cond_matrix(gains, cond_for_gain), device)
    return {f"{g:.2f}": esr_np(pred[i], data.Y[data.gain_index(g), a:b])
            for i, g in enumerate(gains)}, pred


def evaluate_windows(model, data, gains, split, device, cond_for_gain,
                     n_windows=24, window=11025, warm=4096):
    """Fast ESR per gain, for checking every epoch.

    Scores n_windows short windows spread evenly over the time split (by
    default 24 x 0.25 s = 6 s per gain), run side by side as one batch. Each
    window gets `warm` samples of preceding audio to settle the GRU state;
    those samples are not scored.
    """
    a, b = data.splits[split]
    L = min(window, (b - a) // n_windows)
    starts = a + np.linspace(0, (b - a) - L, n_windows).astype(np.int64)
    idx = (starts[:, None] - warm) + np.arange(warm + L)[None, :]
    idx = np.clip(idx, 0, None)
    K, G = n_windows, len(gains)
    X = np.tile(data.x[idx], (G, 1))
    cond = np.repeat(_cond_matrix(gains, cond_for_gain), K, axis=0)
    pred = predict(model, X, cond, device, chunk=8192)[:, warm:]
    scored = idx[:, warm:]
    res = {}
    for i, g in enumerate(gains):
        p = pred[i * K:(i + 1) * K].astype(np.float64)
        t = data.Y[data.gain_index(g)][scored].astype(np.float64)
        pe_p = p[:, 1:] - PRE_EMPH * p[:, :-1]
        pe_t = t[:, 1:] - PRE_EMPH * t[:, :-1]
        res[f"{g:.2f}"] = float(((pe_p - pe_t) ** 2).sum() / ((pe_t ** 2).sum() + 1e-12))
    return res


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Step 3: VAE encoder and reference clips
# ---------------------------------------------------------------------------
class RefEncoder(nn.Module):
    """Reads short reference clips of (DI, amp output) taken at one setting
    and returns the mean and log-variance of that setting's latent.

    The clips come from other moments than the segment being reconstructed,
    so the only thing they share with it is the amp setting. With several
    clips per example (shape (B, R, L)) the features are averaged over clips.
    """

    def __init__(self, latent_dim=2, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 32, 15, stride=4, padding=7), nn.GELU(),
            nn.Conv1d(32, width, 15, stride=4, padding=7), nn.GELU(),
            nn.Conv1d(width, width, 15, stride=4, padding=7), nn.GELU(),
            nn.Conv1d(width, width, 15, stride=2, padding=7), nn.GELU())
        # + 2 level features: log RMS of the DI and of the amp output
        self.head = nn.Sequential(nn.Linear(2 * width + 2, width), nn.GELU(),
                                  nn.Linear(width, 2 * latent_dim))

    def forward(self, x_ref, y_ref):
        B, R, L = x_ref.shape
        inp = torch.stack([x_ref, y_ref], dim=2).reshape(B * R, 2, L)
        h = self.net(inp)
        level = torch.log(inp.pow(2).mean(-1) + 1e-8)                  # (B*R, 2)
        feat = torch.cat([h.mean(-1), h.std(-1), level], dim=1)
        feat = feat.reshape(B, R, -1).mean(1)
        mu, logvar = self.head(feat).chunk(2, dim=-1)
        return mu, logvar.clamp(-10.0, 5.0)


def kl_divergence(mu, logvar):
    """KL(q(z|refs) || N(0, I)) per example, summed over latent dims."""
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(-1)


def active_starts(data, split, length, hop=1024, min_rms_db=-40.0):
    """Start positions in a split where the DI is not silent for `length` samples."""
    key = (split, length)
    cache = data.__dict__.setdefault("_active", {})
    if key not in cache:
        a, b = data.splits[split]
        c = np.concatenate([[0.0], np.cumsum(data.x[a:b].astype(np.float64) ** 2)])
        s = np.arange(0, (b - a) - length, hop)
        rms = np.sqrt((c[s + length] - c[s]) / length)
        cache[key] = a + s[rms > 10 ** (min_rms_db / 20)]
    return cache[key]


def sample_refs(data, gain_idx, n_ref, length, split, generator=None):
    """n_ref reference clips per example, at each example's own gain.
    gain_idx: (B,) tensor of gain indices. Returns x_ref, y_ref of (B, n_ref, length)."""
    starts = torch.as_tensor(active_starts(data, split, length))
    B = gain_idx.shape[0]
    s = starts[torch.randint(len(starts), (B, n_ref), generator=generator)]
    idx = s[..., None] + torch.arange(length)
    return data._X_t[idx], data._Y_t[gain_idx[:, None, None], idx]
