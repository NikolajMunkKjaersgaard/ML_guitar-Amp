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
    conditioning values (the gain, or the VAE latent z).

    cond is (B, C) for one value per sequence, or (B, T, C) for a value per
    sample (a knob being turned).

    cond_mode says how the conditioning gets in:
      "concat"       extra input channels next to the audio (the step 2 model)
      "film"         an MLP turns cond into a scale and shift for the conv
                     features and for the GRU output (FiLM), so the model can
                     depend on cond non-linearly at every layer
      "concat+film"  both
    h0_from_cond starts the GRU state from a learned function of cond instead
    of zeros.
    input_drive multiplies the audio by exp(a . cond + b) before the conv, a
    learned pre-gain set by cond. The amp's knob is a pre-gain of -6 to +40 dB,
    and a gain that is exponential in cond is hard to build from additive
    inputs or a FiLM scale (Adam moves a weight by about lr per step), while
    here a and b only need to reach a few units. a and b start at 0, so the
    model starts as without it. The residual still adds the undriven input.
    (Tried in round 3 of the README: it did not help the VAE.)

    The conv pads on the left only (causal), so running block by block, as a
    plugin does, gives exactly the same output as one long pass.
    """

    def __init__(self, hidden=48, cond_dim=1, kernel_size=3, layers=1,
                 cond_mode="concat", h0_from_cond=False, film_hidden=64,
                 input_drive=False):
        super().__init__()
        assert cond_mode in ("concat", "film", "concat+film")
        self.cond_dim = cond_dim
        self.kernel_size = kernel_size
        self.hidden = hidden
        self.layers = layers
        self.concat = cond_mode in ("concat", "concat+film")
        self.use_film = cond_mode in ("film", "concat+film")
        self.pre_conv = nn.Conv1d(1 + (cond_dim if self.concat else 0), hidden, kernel_size)
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
        if self.use_film:
            self.film = nn.Sequential(nn.Linear(cond_dim, film_hidden), nn.Tanh(),
                                      nn.Linear(film_hidden, 4 * hidden))
            nn.init.zeros_(self.film[-1].weight)        # start as "no modulation"
            nn.init.zeros_(self.film[-1].bias)
        self.h0 = nn.Linear(cond_dim, layers * hidden) if h0_from_cond else None
        self.drive = nn.Linear(cond_dim, 1) if input_drive else None
        if self.drive is not None:
            nn.init.zeros_(self.drive.weight)
            nn.init.zeros_(self.drive.bias)

    def initial_state(self, cond, batch, device, dtype):
        if self.h0 is None:
            h = torch.zeros(self.layers, batch, self.hidden, device=device, dtype=dtype)
        else:
            c = cond if cond.dim() == 2 else cond[:, 0]
            h = torch.tanh(self.h0(c)).view(batch, self.layers, self.hidden).transpose(0, 1)
        ctx = torch.zeros(batch, self.pre_conv.in_channels, self.kernel_size - 1,
                          device=device, dtype=dtype)
        return h.contiguous(), ctx

    def forward(self, x, cond, state=None, reset=None):
        """x: (B, T, 1). Returns (y, state); pass state back in to stream.
        reset: optional (B,) bool tensor of rows to restart from the initial state."""
        B, T, _ = x.shape
        cond = cond.to(x.dtype)
        cond_t = cond[:, None, :].expand(B, T, cond.shape[-1]) if cond.dim() == 2 else cond
        if state is None:
            state = self.initial_state(cond, B, x.device, x.dtype)
        h, ctx = state
        if reset is not None and bool(reset.any()):
            h0, ctx0 = self.initial_state(cond, B, x.device, x.dtype)
            r = reset.to(x.device)
            h = torch.where(r[None, :, None], h0, h)
            ctx = torch.where(r[:, None, None], ctx0, ctx)
        x_in = x
        if self.drive is not None:                  # log gain, clamped to about +-52 dB
            x_in = x * torch.exp(self.drive(cond_t).clamp(-6.0, 6.0))
        inp = torch.cat([x_in, cond_t], dim=-1) if self.concat else x_in
        inp = inp.transpose(1, 2)                                       # (B, ch, T)
        k = self.kernel_size - 1
        if k > 0:
            inp = torch.cat([ctx, inp], dim=2)
            ctx = inp[:, :, -k:]
        feats = self.pre_conv(inp).transpose(1, 2)                      # (B, T, H)
        if self.use_film:
            g1, b1, g2, b2 = self.film(cond).chunk(4, dim=-1)
            if cond.dim() == 2:
                g1, b1, g2, b2 = (t[:, None, :] for t in (g1, b1, g2, b2))
            feats = feats * (1 + g1) + b1
        out, h = self.gru(feats, h.contiguous())
        if self.use_film:
            out = out * (1 + g2) + b2
        return x + self.fc(out), (h, ctx)


# ---------------------------------------------------------------------------
# Loss and metric
# ---------------------------------------------------------------------------
def pre_emphasis(x, coeff=PRE_EMPH):
    return x[:, 1:] - coeff * x[:, :-1]


def balanced_esr(pred, target, energy, mask=None):
    """ESR where each sequence is divided by the average energy of its gain.

    A plain batch ESR is dominated by the loud high-gain targets (21 dB louder
    than gain 0). Dividing by each gain's mean energy weights every gain
    equally, and unlike a per-sequence ESR it does not blow up on silence.
    pred, target: (B, T, 1); energy: (B,) mean pre-emphasised power per gain;
    mask: optional (B, T) weights (0 = ignore that sample, e.g. warm-up).
    """
    e = (pre_emphasis(pred) - pre_emphasis(target)) ** 2
    if mask is None:
        err = e.mean(dim=(1, 2))
    else:
        m = mask[:, 1:, None].to(e.dtype)
        err = (e * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1.0)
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

    def __init__(self, latent_dim=2, width=64, bound=0.0):
        super().__init__()
        self.bound = bound              # > 0 keeps the latent mean within +-bound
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
        if self.bound > 0:
            mu = self.bound * torch.tanh(mu / self.bound)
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


class StreamSampler:
    """Training batches for truncated backprop through time with the GRU
    state carried over between steps.

    Each of the `batch` rows walks through one random stretch of the train
    audio at one gain for `chunks` consecutive steps of `seq_len` samples,
    then jumps to a new random place and gain. Carrying the state lets the
    model learn slow behaviour (supply sag, bias shift) that is longer than one
    training segment. chunks=1 gives plain random segments with a fresh state
    every step (the step 2 setup).

    next() returns x, y (B, T, 1), gain indices (B,), fresh (B,) bool = rows
    that just jumped (their state must be reset and their first samples left
    out of the loss), and the reference-clip starts (B, n_ref) for each row,
    which stay fixed while the row stays at one gain.
    """

    def __init__(self, data, batch, seq_len, gain_ids, chunks=1, split="train",
                 n_ref=0, ref_len=0, seed=0):
        self.data, self.B, self.T, self.K = data, batch, seq_len, max(1, int(chunks))
        self.gain_ids = np.asarray(gain_ids)
        self.split = split
        self.n_ref, self.ref_len = n_ref, ref_len
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros(batch, dtype=np.int64)
        self.gi = np.zeros(batch, dtype=np.int64)
        self.left = np.zeros(batch, dtype=np.int64)
        self.fresh = np.zeros(batch, dtype=bool)
        self.ref = np.zeros((batch, max(1, n_ref)), dtype=np.int64)
        self._jump(np.arange(batch))

    def _jump(self, rows):
        a, b = self.data.splits[self.split]
        span = self.K * self.T
        n = len(rows)
        self.pos[rows] = self.rng.integers(a, b - span, n)
        self.gi[rows] = self.rng.choice(self.gain_ids, n)
        self.left[rows] = self.K
        self.fresh[rows] = True
        if self.n_ref:
            starts = active_starts(self.data, self.split, self.ref_len)
            self.ref[rows] = self.rng.choice(starts, (n, self.n_ref))

    def next(self):
        done = np.nonzero(self.left == 0)[0]
        if len(done):
            self._jump(done)
        idx = torch.from_numpy(self.pos[:, None] + np.arange(self.T)[None, :])
        gi = torch.from_numpy(self.gi.copy())
        x = self.data._X_t[idx].unsqueeze(-1)
        y = self.data._Y_t[gi[:, None], idx].unsqueeze(-1)
        fresh = torch.from_numpy(self.fresh.copy())
        self.fresh[:] = False
        self.pos += self.T
        self.left -= 1
        return x, y, gi, fresh, torch.from_numpy(self.ref.copy())

    def refs(self, ref_starts, gi):
        """Reference clips (B, n_ref, ref_len) at the given starts and gains."""
        idx = ref_starts[..., None] + torch.arange(self.ref_len)
        return self.data._X_t[idx], self.data._Y_t[gi[:, None, None], idx]
