# VAE gain experiment

Goal: find out whether a VAE can learn the space of gain settings of an amp, so
a control value can change the sound at inference time.

## Step 1: the multi-gain dataset

We have no recordings of a real amp at several gain settings, so
`make_gain_dataset.py` reamps your existing DI recording
(`Data/ML Guitar_ Initial_Data.wav`, the same input NNGRU trains on) through a
virtual tube amp (`virtual_amp.py`) at 11 gain settings. The gain knob is the
only thing that changes between targets: same DI, perfect alignment, no noise,
one fixed output level.

```bash
python vae_gain/make_gain_dataset.py --previews     # about 1.5 minutes, writes ~400 MB
```

Output goes to `Data/gain_dataset/` (ignored by git):

| File | What it is |
|---|---|
| `input.wav` | The DI, mono, 44.1 kHz, peak 0.9 |
| `target_gain_0.00.wav` … `target_gain_1.00.wav` | Amp output at each gain setting |
| `sweep_target.wav` | Test part of the DI with the knob turned slowly from 0 to 1 |
| `metadata.json` | Gains, held-out gains, splits, amp settings, per-gain stats |
| `preview/` | Short files to listen to (with `--previews`) |

Load it with `gain_dataset.py`:

```python
from gain_dataset import GainDataset
ds = GainDataset("../Data/gain_dataset")
x = ds.input("train"); y = ds.target(0.5, "train")
```

### Rules for training

- **Held-out gains 0.3 and 0.7 are never trained on.** They test whether the
  model can produce a setting it has not seen.
- Time splits match NNGRU: first 80% train, next 10% val, last 10% test.
  Use the test range for the final numbers, for every gain.
- Normalise all targets with one shared scale. Peak-normalising each target on
  its own (as `prepare_data()` does now) would throw away the loudness change
  that the gain knob causes.

### What the virtual amp does

DI → input high-pass → bright cap (treble boost that fades out as gain goes up)
→ pre-gain (the knob: −6 dB to +40 dB) → triode stage 1 (asymmetric
saturation whose bias shifts with recent playing level) → coupling high-pass
and 9 kHz low-pass → triode stage 2 (opposite asymmetry) → tone stack (fixed
mid scoop) → push-pull power amp with supply sag. The nonlinear part runs at 4x
oversampling. `--cab` adds a speaker-cabinet EQ; it is off by default because
it adds a large fixed filter that would raise every model's error and hide the
gain-related differences we want to measure.

### How hard is it? (test split, same pre-emphasised ESR as NNGRU)

| Gain | RMS (dBFS) | Crest (dB) | ESR vs previous gain | ESR of the average of its two neighbours |
|---|---|---|---|---|
| 0.0 | −30.9 | 21.7 | | |
| 0.1 | −26.9 | 19.8 | 0.151 | 0.0122 |
| 0.2 | −23.2 | 17.1 | 0.143 | 0.0088 |
| **0.3** | −20.0 | 15.6 | 0.128 | **0.0055** |
| 0.4 | −17.3 | 13.9 | 0.107 | 0.0039 |
| 0.5 | −15.2 | 12.3 | 0.082 | 0.0046 |
| 0.6 | −13.6 | 11.2 | 0.061 | 0.0063 |
| **0.7** | −12.3 | 10.4 | 0.055 | **0.0082** |
| 0.8 | −11.5 | 9.9 | 0.061 | 0.0097 |
| 0.9 | −10.9 | 9.5 | 0.070 | 0.0091 |
| 1.0 | −10.4 | 9.2 | 0.071 | |

The last column is the bar for the held-out gains: simply averaging the two
neighbouring outputs already gets ESR 0.0055 at gain 0.3 and 0.0082 at 0.7, so
a model only shows it has learned the knob if it beats that.

## Step 2: conditioned GRU baseline

```bash
cd vae_gain
python train_conditioned_gru.py            # about 20 minutes on 4 CPU cores
python train_conditioned_gru.py --quick    # 2 tiny epochs, to check it runs
```

Your NNGRU (conv, GRU, linear, residual) with the known gain value as an extra
input channel, using the best NNGRU hyperparameters (hidden 48, seq_len 512,
lr 0.0085, batch 32). It trains on the 9 train gains with an ESR that weights
every gain equally (otherwise the loud high-gain targets dominate). It writes
`runs/conditioned_gru/`: `model.pt`, `results.json` with val and test ESR per
gain, and test renders for gains 0, 0.3, 0.7 and 1 plus the knob sweep.

One change from NNGRU: the input conv pads on the left only, so the model is
fully causal and block-by-block streaming (as in JUCE) gives exactly the same
output as one long pass.

## Step 3: VAE

```bash
cd vae_gain
python train_vae.py                        # same budget as step 2
python train_vae.py --latent-dim 1 --beta 3e-3
```

- **Encoder** (`RefEncoder`): reads two short reference clips (DI plus amp
  output, 0.37 s each) taken at the same setting but from *other moments* than
  the segment being learned, so the only thing they can pass on is the amp
  setting. Outputs the mean and variance of a small latent z (2 numbers by
  default).
- **Decoder**: the step 2 GRU, conditioned on z instead of the gain value.
- **Loss**: the same balanced ESR plus beta times the KL term (warmed up over
  10 epochs), which keeps the latent space smooth. Gain labels are not used
  for training unless you pass `--supervise`, which ties z[0] to the gain.

After training it checks what the latent learned, using the labels only for
evaluation: the latent of every gain (including the held-out ones), whether
the main latent axis is ordered like the gain, the test ESR with z taken from
reference clips, the test ESR on held-out gains with z interpolated between
neighbouring settings (the "knob" case), and the knob sweep. If step 2 has been
run, its numbers are printed alongside. `latent_knob.json` maps a knob value
in [0, 1] to z, so the encoder can be dropped at inference.

## First results (CPU run, 60 epochs each)

Both models were trained here on 4 CPU cores with the default settings
(baseline about 22 minutes, VAE about 45 minutes). The checkpoints and full
results are in `pretrained/`. Test ESR per gain:

| Gain | Baseline | VAE, z from clips | VAE, z interpolated | VAE latent z[0] |
|---|---|---|---|---|
| 0.00 | 0.0042 | 0.0398 |  | −1.48 |
| 0.10 | 0.0035 | 0.0071 |  | −1.15 |
| 0.20 | 0.0033 | 0.0054 |  | −0.87 |
| **0.30** (held out) | 0.0029 | 0.0045 | 0.0066 | −0.64 |
| 0.40 | 0.0026 | 0.0034 |  | −0.45 |
| 0.50 | 0.0029 | 0.0042 |  | −0.27 |
| 0.60 | 0.0043 | 0.0061 |  | −0.11 |
| **0.70** (held out) | 0.0072 | 0.0085 | 0.0083 | +0.06 |
| 0.80 | 0.0120 | 0.0131 |  | +0.25 |
| 0.90 | 0.0204 | 0.0247 |  | +0.46 |
| 1.00 | 0.0405 | 0.0476 |  | +0.63 |

Knob sweep ESR: baseline 0.0106, VAE 0.0134.

What this says so far:

- **The VAE found the gain knob without labels.** The 2-D latent collapsed to
  one used dimension (z[1] stays within ±0.05). z[0] rises monotonically with
  gain (rank correlation 1.0), and the encoder puts the never-seen settings
  0.3 and 0.7 exactly between their neighbours.
- **Sound quality is a bit behind the supervised baseline** at the same
  budget (mean test ESR over train gains 0.0168 against 0.0104), and clearly
  worse at gain 0 (0.040 against 0.004). Scanning z at gain 0 shows the best
  possible z only gets to 0.031, so the decoder itself is the limit there. The
  likely cause is the noise the KL term adds to z during training, which blurs
  the conditioning where the output is most sensitive to it.
- **Held-out gains:** with z from clips the VAE beats the neighbour-average
  bar at 0.3 (0.0045 against 0.0055) and about matches it at 0.7 (0.0085
  against 0.0082). The baseline beats it at both (0.0029 and 0.0072).
  Interpolating z halfway between the neighbours does slightly worse than
  encoding clips, because equal steps in z are not exactly equal steps in gain.
- Both models were still improving at epoch 60, high gain is the hardest for
  both, and all numbers should drop with longer training.
