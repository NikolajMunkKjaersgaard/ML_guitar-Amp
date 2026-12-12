"""
Build the multi-gain dataset for the VAE gain experiment.

Your own DI recording is "reamped" through VirtualAmp (virtual_amp.py) at a
grid of gain settings. Every target uses the same DI, the same fixed output
level and no noise, so the gain knob is the only thing that changes.

    python vae_gain/make_gain_dataset.py                  # defaults
    python vae_gain/make_gain_dataset.py --di "Data/my DI.wav" --cab

Output (default Data/gain_dataset/, which git ignores):
    input.wav                   the DI, mono, 44.1 kHz, peak 0.9
    target_gain_0.00.wav ...    one amp output per gain setting
    sweep_target.wav            test part of the DI with the knob turned 0 -> 1
    metadata.json               gains, held-out gains, splits, amp settings, stats
    preview/                    short listening files (with --previews)

Takes about 1.5 minutes and needs numpy, scipy and soundfile.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from virtual_amp import VirtualAmp  # noqa: E402

DI_CANDIDATES = ["Data/ML Guitar_ Initial_Data.wav",
                 "Data/ML_Guitar_Initial_Data.wav",
                 "Data/*Initial_Data*.wav"]


def find_di(path):
    if path:
        return path
    for pattern in DI_CANDIDATES:
        hits = sorted(glob.glob(os.path.join(REPO, pattern)))
        if hits:
            return hits[0]
    sys.exit("Could not find the DI recording. Pass it with --di path/to/DI.wav")


def load_di(path, sr):
    x, file_sr = sf.read(path, dtype="float64", always_2d=True)
    x = x.mean(axis=1)                                   # mono
    if file_sr != sr:
        g = np.gcd(int(file_sr), int(sr))
        x = signal.resample_poly(x, sr // g, file_sr // g)
    x = x - x.mean()
    return 0.9 * x / (np.abs(x).max() + 1e-12)          # peak 0.9


def esr(pred, target, coeff=0.85):
    """Same ESR with pre-emphasis as the NNGRU notebook."""
    p = pred[1:] - coeff * pred[:-1]
    t = target[1:] - coeff * target[:-1]
    return float(np.sum((p - t) ** 2) / (np.sum(t ** 2) + 1e-12))


def parse_list(s):
    return [round(float(v), 4) for v in s.split(",") if v.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--di", help="DI recording (default: the Initial_Data wav in Data/)")
    ap.add_argument("--out", default=os.path.join(REPO, "Data", "gain_dataset"))
    ap.add_argument("--gains", default=",".join(f"{i / 10:.1f}" for i in range(11)),
                    help="gain settings in [0, 1] (default 0.0,0.1,...,1.0)")
    ap.add_argument("--holdout", default="0.3,0.7",
                    help="gains that must never be trained on (interpolation test)")
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--oversample", type=int, default=4)
    ap.add_argument("--cab", action="store_true",
                    help="add a speaker-cabinet EQ (more realistic, harder to model)")
    ap.add_argument("--subtype", default="PCM_24", help="WAV subtype: PCM_16, PCM_24, FLOAT")
    ap.add_argument("--previews", action="store_true",
                    help="also write short listening files to <out>/preview/")
    args = ap.parse_args()

    gains = parse_list(args.gains)
    holdout = parse_list(args.holdout)
    missing = [g for g in holdout if g not in gains]
    if missing:
        sys.exit(f"--holdout values {missing} are not in --gains")
    os.makedirs(args.out, exist_ok=True)

    di_path = find_di(args.di)
    print(f"DI: {di_path}")
    x = load_di(di_path, args.sr)
    n = len(x)
    i_tr, i_va = int(0.8 * n), int(0.9 * n)              # same 80/10/10 as NNGRU
    te = slice(i_va, n)
    print(f"  {n:,} samples ({n / args.sr:.1f} s @ {args.sr} Hz)")
    sf.write(os.path.join(args.out, "input.wav"), x, args.sr, subtype=args.subtype)

    amp = VirtualAmp(sr=args.sr, oversample=args.oversample, cab=args.cab)
    targets, stats, test_parts = {}, {}, {}
    for g in gains:
        t0 = time.time()
        y = amp.process(x, g)
        name = f"target_gain_{g:.2f}.wav"
        peak = float(np.abs(y).max())
        if peak >= 1.0:
            print(f"  WARNING: gain {g:.2f} peaks at {peak:.3f} and will clip in "
                  f"{args.subtype}; use --subtype FLOAT")
        sf.write(os.path.join(args.out, name), y, args.sr, subtype=args.subtype)
        targets[f"{g:.2f}"] = name
        rms = float(np.sqrt(np.mean(y ** 2)))
        stats[f"{g:.2f}"] = {"peak_db": round(20 * np.log10(peak), 2),
                             "rms_db": round(20 * np.log10(rms), 2),
                             "crest_db": round(20 * np.log10(peak / rms), 2)}
        test_parts[g] = y[te].copy()
        print(f"  gain {g:.2f}: peak {stats[f'{g:.2f}']['peak_db']:6.1f} dBFS, "
              f"rms {stats[f'{g:.2f}']['rms_db']:6.1f} dBFS  ({time.time() - t0:.1f} s)")

    # How different neighbouring settings are (test split, NNGRU-style ESR).
    # "midpoint_esr" = ESR of the plain average of the two neighbours: a model
    # that truly interpolates the knob should beat this on held-out gains.
    for a, b in zip(gains[:-1], gains[1:]):
        stats[f"{b:.2f}"]["esr_vs_previous_gain"] = round(esr(test_parts[a], test_parts[b]), 5)
    for a, g, b in zip(gains[:-2], gains[1:-1], gains[2:]):
        avg = 0.5 * (test_parts[a] + test_parts[b])
        stats[f"{g:.2f}"]["midpoint_esr"] = round(esr(avg, test_parts[g]), 5)

    # Knob turn over the test part: gain goes linearly from 0 to 1.
    sweep_gain = np.linspace(0.0, 1.0, n - i_va)
    sweep = amp.process(x[te], sweep_gain)
    sf.write(os.path.join(args.out, "sweep_target.wav"), sweep, args.sr, subtype=args.subtype)

    meta = {
        "description": "DI reamped through vae_gain/virtual_amp.py at several gain settings",
        "sr": args.sr,
        "n_samples": n,
        "di_source": os.path.basename(di_path),
        "input": "input.wav",
        "input_normalisation": "mono, DC removed, peak 0.9",
        "targets": targets,
        "gains": gains,
        "train_gains": [g for g in gains if g not in holdout],
        "holdout_gains": holdout,
        "splits": {"train": [0, i_tr], "val": [i_tr, i_va], "test": [i_va, n]},
        "sweep": {"file": "sweep_target.wav", "input_range": [i_va, n],
                  "gain_start": 0.0, "gain_end": 1.0, "curve": "linear"},
        "amp": amp.describe(),
        "stats": stats,
        "rules": "Never train on holdout_gains. Never train on the val/test time "
                 "ranges for any gain. Use one normalisation for all targets "
                 "(do not peak-normalise each target separately).",
    }
    with open(os.path.join(args.out, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if args.previews:
        write_previews(x, amp, args, i_va, sweep)
    print(f"Done -> {args.out}")


def write_previews(x, amp, args, i_va, sweep):
    """4 s of the test part at five gain settings, plus the knob sweep."""
    out = os.path.join(args.out, "preview")
    os.makedirs(out, exist_ok=True)
    sr = args.sr
    win, pre = 4 * sr, sr // 2
    # pick the busiest 4 s of the test part
    frame_rms = [np.sqrt(np.mean(x[s:s + win] ** 2))
                 for s in range(i_va + pre, len(x) - win, sr // 4)]
    start = i_va + pre + int(np.argmax(frame_rms)) * (sr // 4)
    gap = np.zeros(int(0.4 * sr))
    parts = []
    for g in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = amp.process(x[start - pre:start + win], g)[pre:]
        parts += [y, gap]
    sf.write(os.path.join(out, "gain_steps_0_25_50_75_100.wav"),
             np.concatenate(parts), sr, subtype="PCM_16")
    sf.write(os.path.join(out, "di_excerpt.wav"), x[start:start + win], sr, subtype="PCM_16")
    sf.write(os.path.join(out, "gain_sweep.wav"), sweep, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
