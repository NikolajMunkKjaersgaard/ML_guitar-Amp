# VAE gain experiment

Goal: find out whether a VAE can learn the space of gain settings of an amp, so
a control value can change the sound at inference time.

Latest results: [Tuning and architecture experiments](#tuning-and-architecture-experiments)
(the best VAE now matches the hidden-48 baseline, and the baseline at hidden
64 is still ahead).

## Try it out

```bash
cd vae_gain
pip install torch numpy scipy soundfile        # and optuna, for hpo.py
python make_gain_dataset.py                    # the dataset from your DI, about 1.5 minutes
python experiment.py --model vae --seed 0 --threads 2 --out runs/vae_h64_s0   # about 45 minutes
# 20 s of the DI through the model at four knob settings, plus the virtual amp for A/B
python render.py --run runs/vae_h64_s0 --input "../Data/ML Guitar_ Initial_Data.wav" \
    --start 60 --seconds 20 --knob 0,0.3,0.7,1 --reference
```

`render.py` writes WAV files to `vae_gain/tryout/` and works on any DI file.
`--sweep 0 1` turns the knob from 0 to 1 over the clip instead. For the VAE the
knob value picks z by interpolating between the latents of the train gains (in
`latent_knob.json`), so the encoder isn't needed. The input is normalised to a
peak of 0.9 like the training DI; see `python render.py --help` for the level
options. `--run pretrained/vae` works without training, but that is the first
step 3 model, which is clearly weaker, most of all at gain 0.

`experiment.py` also writes `runs/<name>/renders/`: `sweep_pred.wav` is the
knob turned from 0 to 1 over the 26 s test clip (compare it with
`Data/gain_dataset/sweep_target.wav`), and `test_pred_gain_0.30*.wav` and
`test_pred_gain_0.70*.wav` are the two settings the model never trained on.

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

## Tuning and architecture experiments

Everything here uses `experiment.py`, one script for the VAE and the baseline
with the same batching, learning-rate schedule (one-cycle cosine) and
evaluation, and `hpo.py` for the search. `experiment.py` replaces
`train_vae.py` and `train_conditioned_gru.py` for new runs, and its defaults
are now the tuned settings found below. ESR is the pre-emphasised test ESR as
above, and "mean" is over the 9 train gains.

```bash
cd vae_gain
# the VAE with the final settings (3 runs side by side with 2 threads each
# took about 45 minutes on a MacBook CPU)
python experiment.py --model vae --seed 0 --threads 2 --out runs/vae_h64_s0
# the baseline (gain value as input) on the same budget
python experiment.py --model gain --threads 2 --out runs/gain_h64
# the hyperparameter search: 4 workers with 1 thread each, can be stopped and resumed
python hpo.py --workers 4 --trials 27
python hpo.py --summary
```

At this model size the CPU beats Metal (`mps` was about 4 times slower than
the CPU on an M-series Mac), and several 1-thread or 2-thread runs side by
side get more done than one run on all cores.

### Hyperparameter search

Optuna (TPE sampler, median pruning) over the learning rate, hidden size, KL
weight β, latent size and reference clip length: 27 trials of 1,200 steps
(12 epochs of 100), scored by the best mean validation ESR. 18 were pruned
early. The five best:

| Trial | Val ESR | lr | Hidden | β | Latent dims | Ref clip (samples) |
|---|---|---|---|---|---|---|
| 2 | 0.0655 | 3.3e-3 | 48 | 1.8e-5 | 1 | 4096 |
| 8 | 0.0657 | 3.9e-3 | 48 | 2.4e-6 | 1 | 16384 |
| 6 | 0.0679 | 3.1e-3 | 64 | 1.2e-6 | 1 | 4096 |
| 10 | 0.0759 | 8.7e-3 | 32 | 4.3e-4 | 1 | 16384 |
| 4 | 0.0981 | 5.4e-3 | 32 | 3.6e-6 | 2 | 8192 |

- **A much smaller KL weight.** The top three use β of 2e-5 or less, 50 times
  below the step 3 default of 1e-3.
- **One latent dimension is enough.** The 2-D runs only ever used one direction
  and learned more slowly.
- **lr about 3e-3.** Above about 5e-3 most VAE trials were unstable, and
  1.5e-3 and below learned too slowly. The NNGRU value of 8.5e-3 is fine for
  the baseline but too high for the VAE.
- **Short reference clips** (4096 samples, 0.09 s) work as well as 16384.
- The search is noisy. Every run first sits on a plateau where the output is
  close to the dry input (ESR around 0.6) and leaves it after a varying number
  of epochs, so short-budget scores move a lot between seeds.

### Architecture ideas and what came of them

With the tuned settings the VAE trailed the baseline mostly at gains 0.9 and
1.0, and the GRU only ever saw 512 samples at a time. These are the ideas I
tried, each as an option of `experiment.py`:

| Idea | Option | Result at 6,000 steps |
|---|---|---|
| Carry the GRU state over 8 consecutive chunks (truncated BPTT), so it learns from longer context, as it runs in the plugin | `--tbptt-chunks 8` | Better at gains 0.2 to 0.6, worse from 0.7 up. The first try blew up at epoch 15, which led to the guards below |
| FiLM: a small MLP turns z into a scale and shift for the conv features and the GRU output | `--cond-mode concat+film` | No better |
| FiLM and truncated BPTT together | both | Worse at high gain |
| Wider GRU | `--hidden 64` | Best of the variants, by about the seed-to-seed spread (0.002) |
| Two GRU layers | `--layers 2` | Worse at high gain, and slower |
| Longer training sequences | `--seq-len 1024 --batch 16` | About the same |
| A learned pre-gain exp(a·z + b) on the input audio, like the amp's own pre-gain stage | `--input-drive` | Baseline: same mean, better held-out gains. VAE: worse, and one of two seeds drifts on long streams |
| Start the GRU state from z instead of zeros | `--h0-from-cond` | Implemented, not tested |

New training guards, on by default: a step whose loss jumps above 5 times the
recent average is skipped (`--spike-factor`), and if the validation ESR gets 3
times worse than the best, training goes back to the best weights
(`--recover-factor`). `--latent-bound` keeps the latent mean within a range
(off by default).

All runs below: 6,000 steps (60 epochs of 100), the tuned settings with
hidden 48, seed 0 unless noted. "Held-out" is the mean of gains 0.3 and 0.7
with z from reference clips. "z interpolated" gives 0.3 / 0.7 with z taken
halfway between the neighbouring settings.

| Run | Mean, train gains | Held-out | z interpolated | Gain 1.0 | Knob sweep |
|---|---|---|---|---|---|
| Tuned VAE | 0.0194 | 0.0091 | 0.0087 / 0.0099 | 0.0785 | 0.0170 |
| Tuned VAE, seed 1 | 0.0216 | 0.0091 | 0.0076 / 0.0107 | 0.0940 | 0.0186 |
| Truncated BPTT, 8 chunks | 0.0228 | 0.0165 | 0.0037 / 0.0166 | 0.0957 | 0.0197 |
| FiLM | 0.0217 | 0.0103 | 0.0060 / 0.0157 | 0.0929 | 0.0198 |
| FiLM and truncated BPTT | 0.0246 | 0.0084 | 0.0039 / 0.0119 | 0.1130 | 0.0193 |
| Hidden 64 | **0.0183** | 0.0081 | 0.0053 / 0.0104 | **0.0741** | 0.0174 |
| Two GRU layers | 0.0244 | 0.0083 | 0.0076 / 0.0102 | 0.1165 | 0.0189 |
| Sequences of 1024, batch 16 | 0.0213 | **0.0077** | 0.0064 / 0.0094 | 0.0957 | **0.0166** |
| Input drive | 0.0247 | 0.0098 | 0.0062 / 0.0131 | 0.0966 | 0.0231 |
| Input drive, seed 1 | 0.0726 | 0.0479 | 0.0077 / 0.0895 | 0.2251 | 0.1451 |
| Baseline (gain value) | 0.0184 | 0.0084 | | 0.0720 | 0.0175 |
| Baseline with input drive | 0.0187 | 0.0070 | | 0.0763 | 0.0172 |

The input drive learned a pre-gain range of only 11 to 16 dB (the real knob
spans 46 dB), so the GRU still does most of the work.

### Long runs (15,000 steps)

The tuned settings trained for 150 epochs of 100 steps (the step 3 run had
9,000 steps), with hidden 48 and 64, two seeds each for the VAE, and the
baseline on the same budget. Test ESR:

| Gain | Step 3 VAE | VAE h48 | VAE h48, seed 1 | VAE h64 | VAE h64, seed 1 | Baseline h48 | Baseline h64 |
|---|---|---|---|---|---|---|---|
| 0.00 | 0.0398 | 0.0084 | 0.0039 | 0.0036 | 0.0051 | 0.0049 | 0.0037 |
| 0.10 | 0.0071 | 0.0078 | 0.0073 | 0.0057 | 0.0038 | 0.0048 | 0.0033 |
| 0.20 | 0.0054 | 0.0054 | 0.0059 | 0.0037 | 0.0039 | 0.0041 | 0.0029 |
| **0.30** (held out) | 0.0045 | 0.0043 | 0.0058 | 0.0038 | 0.0050 | 0.0036 | 0.0025 |
| 0.40 | 0.0034 | 0.0037 | 0.0055 | 0.0031 | 0.0035 | 0.0031 | 0.0024 |
| 0.50 | 0.0042 | 0.0039 | 0.0045 | 0.0037 | 0.0030 | 0.0032 | 0.0026 |
| 0.60 | 0.0061 | 0.0048 | 0.0055 | 0.0049 | 0.0035 | 0.0038 | 0.0032 |
| **0.70** (held out) | 0.0085 | 0.0071 | 0.0069 | 0.0073 | 0.0068 | 0.0053 | 0.0051 |
| 0.80 | 0.0131 | 0.0135 | 0.0130 | 0.0120 | 0.0165 | 0.0095 | 0.0089 |
| 0.90 | 0.0247 | 0.0254 | 0.0263 | 0.0199 | 0.0379 | 0.0193 | 0.0153 |
| 1.00 | 0.0476 | 0.0491 | 0.0525 | 0.0345 | 0.0806 | 0.0385 | 0.0292 |
| Mean, train gains | 0.0168 | 0.0135 | 0.0138 | **0.0101** | 0.0175 | 0.0101 | **0.0080** |
| Mean, held-out gains | 0.0065 | 0.0057 | 0.0064 | 0.0055 | 0.0059 | 0.0045 | 0.0038 |
| Held-out, z interpolated | 0.0066 / 0.0083 | 0.0054 / 0.0070 | 0.0067 / 0.0072 | 0.0048 / 0.0079 | 0.0042 / 0.0068 | | |
| Knob sweep | 0.0134 | 0.0320 (see below) | 0.0136 | 0.0122 | 0.0145 | 0.0095 | 0.0086 |
| Best val ESR | | 0.0105 | 0.0121 | 0.0077 | 0.0116 | 0.0095 | 0.0070 |

The step 3 VAE is the first run above (2-D latent, β 1e-3, lr 5e-3). The
VAE h48 seed 0 run used 1 cloud CPU thread, the others a MacBook CPU with 2
threads each.

### What this says

- **The VAE finds the gain knob without labels, every time.** In all 15 VAE
  runs in these tables the latent is ordered exactly like the gain (rank
  correlation +1.0).
- **The smaller KL weight and longer training fixed the step 3 problems.**
  Mean test ESR went from 0.0168 to 0.0135 at the same size, and gain 0 from
  0.040 to between 0.004 and 0.008.
- **The best VAE matches the step 2 baseline.** Hidden 64, seed 0 reaches a
  mean of 0.0101, the same as the hidden-48 baseline, and beats the
  neighbour-average bar on both held-out gains, whether z comes from clips
  (0.0038 and 0.0073 against 0.0055 and 0.0082) or is interpolated (0.0048
  and 0.0079).
- **The baseline still leads on the same budget** (0.0080 at hidden 64), and
  nearly all of the gap is at gains 0.8 to 1.0, which dominate the mean for
  every model.
- **At high gain the seed matters more than any architecture change.** The
  hidden-64 VAE gave 0.035 at gain 1.0 with seed 0 and 0.081 with seed 1. The
  validation ESR picks the better seed (0.0077 against 0.0116) without
  touching the test split, so training 2 or 3 seeds side by side and keeping
  the best is the cheapest improvement. Of the architecture changes only the
  wider GRU helped.
- **More steps should still help.** Going from 6,000 to 15,000 steps took the
  VAE from 0.0194 to 0.0135 at hidden 48 and from 0.0183 to 0.0101 at hidden
  64 (seed 0 both times).
- **Two things to watch before the plugin.** The VAE h48 seed 0 run puts out
  a 1 s burst of spurious high-frequency output (likely self-oscillation) in
  the knob sweep, while the knob passes 0.92 to 0.95 over near-silent input.
  The last 2.6 s of the sweep, which contain the burst, hold 60% of its sweep
  error (0.0127 without them), while the fixed settings 0.9 and 1.0 are clean
  on the same passage, so the decoder can misbehave for z between the
  training settings. And the input drive seed 1 model looked fine on the
  0.25 s validation windows but drifts over a continuous 25 s pass (gain 1.0:
  ESR 0.08 when restarted every 0.5 s, 0.23 in one pass). Validation sees
  neither.

Next steps that follow from this: train on targets rendered with a slowly
moving knob, so the decoder sees z between the settings and z changing in
time, as a plugin knob does; add a long continuous pass and a knob sweep to
validation; and train a few seeds of the hidden-64 VAE for longer.
