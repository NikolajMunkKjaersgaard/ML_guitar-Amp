"""
Play a WAV file through a trained model at gain-knob settings of your choice.

    cd vae_gain
    # 20 s of the training DI at four knob settings, plus the virtual amp for A/B
    python render.py --run runs/vae_h64_s0 --input "../Data/ML Guitar_ Initial_Data.wav" \
        --start 60 --seconds 20 --knob 0,0.3,0.7,1 --reference
    # turn the knob from 0 to 1 over the clip
    python render.py --run runs/vae_h64_s0 --input my_di.wav --sweep 0 1

--run is a folder written by experiment.py (model.pt, plus latent_knob.json for
the VAE) or one of the folders in pretrained/. For the VAE the knob value is
turned into z by interpolating between the latents of the train gains, so the
encoder is not needed and knob 0.3 lands between gains 0.2 and 0.4 (0.3 itself
was never trained on). For the baseline the knob value is the gain itself.

The input is made mono, resampled to 44.1 kHz, DC-removed and normalised to a
peak of 0.9 over the whole file, as the training DI was. An amp model reacts
to input level, so a DI that is much hotter or quieter changes the sound:
--peak 0 keeps the file's own level and --trim-db adds gain on top.

--reference also renders the virtual amp (what the model learned to imitate) at
the same settings and prints the ESR between the two.

Outputs go to --out-dir (default tryout/): <input>_knob_0.30.wav,
<input>_knob_0.30_amp.wav, <input>_sweep_0.00-1.00.wav and so on.
"""
import argparse
import json
import os
import time

import numpy as np
import soundfile as sf
import torch
from scipy import signal

from common import DEFAULT_DATA, ConditionedGRU, esr_np, pick_device, predict

SR = 44100


def load_model(run, device):
    """Decoder plus a function knob -> conditioning values, for experiment.py
    runs and for the older train_vae.py / train_conditioned_gru.py files."""
    ck = torch.load(os.path.join(run, "model.pt"), map_location="cpu", weights_only=False)
    a = ck.get("args") or {}
    kind = ck.get("kind")
    if kind == "conditioned_gru":                       # train_conditioned_gru.py
        kind, cond_dim, state = "gain", ck.get("cond_dim", 1), ck["state_dict"]
    elif kind == "vae":
        cond_dim, state = a.get("latent_dim") or ck["latent_dim"], ck["decoder"]
    else:                                               # experiment.py --model gain
        kind, cond_dim, state = "gain", 1, ck["decoder"]
    dec = ConditionedGRU(hidden=a.get("hidden") or ck.get("hidden", 48), cond_dim=cond_dim,
                         kernel_size=ck.get("kernel_size", 3), layers=a.get("layers") or 1,
                         cond_mode=a.get("cond_mode") or "concat",
                         h0_from_cond=bool(a.get("h0_from_cond")),
                         input_drive=bool(a.get("input_drive")))
    dec.load_state_dict(state)
    dec.to(device).eval()

    if kind == "vae":
        with open(os.path.join(run, "latent_knob.json")) as f:
            lat = json.load(f)["train_gain_latents"]
        gains = sorted(lat, key=float)
        tg = np.array([float(g) for g in gains])
        M = np.array([lat[g] for g in gains], dtype=np.float64)

        def knob_to_cond(k):
            k = np.clip(np.atleast_1d(np.asarray(k, dtype=np.float64)), 0.0, 1.0)
            return np.stack([np.interp(k, tg, M[:, j]) for j in range(M.shape[1])],
                            -1).astype(np.float32)
    else:
        def knob_to_cond(k):
            k = np.clip(np.atleast_1d(np.asarray(k, dtype=np.float64)), 0.0, 1.0)
            return k[:, None].astype(np.float32)
    return dec, kind, knob_to_cond


def load_input(path, peak, trim_db):
    x, file_sr = sf.read(path, dtype="float64", always_2d=True)
    x = x.mean(axis=1)                                  # mono
    if file_sr != SR:
        g = np.gcd(int(file_sr), SR)
        x = signal.resample_poly(x, SR // g, int(file_sr) // g)
    x = x - x.mean()
    if peak > 0:
        x = peak * x / (np.abs(x).max() + 1e-12)
    return x * 10 ** (trim_db / 20)


def virtual_amp(data_dir):
    """The virtual amp with the settings the dataset was rendered with."""
    from virtual_amp import VirtualAmp
    amp = {}
    meta = os.path.join(data_dir, "metadata.json")
    if os.path.exists(meta):
        with open(meta) as f:
            amp = json.load(f).get("amp", {})
    else:
        print(f"No {meta}, using the default virtual amp settings")
    return VirtualAmp(sr=SR, oversample=amp.get("oversample", 4), cab=amp.get("cab", False),
                      output_trim=amp.get("output_trim"))


def write(path, y):
    peak = float(np.abs(y).max())
    if peak > 1.0:
        print(f"  note: {os.path.basename(path)} peaks at {peak:.2f} and is clipped")
    sf.write(path, np.clip(y, -1.0, 1.0), SR, subtype="PCM_24")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="folder with model.pt (and latent_knob.json)")
    ap.add_argument("--input", required=True, help="DI recording, any sample rate")
    ap.add_argument("--knob", default="0,0.5,1",
                    help="comma-separated knob values in [0, 1], one output file each")
    ap.add_argument("--sweep", nargs=2, type=float, metavar=("FROM", "TO"),
                    help="instead of --knob: turn the knob linearly over the clip")
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the file")
    ap.add_argument("--seconds", type=float, default=0.0, help="clip length (0 = to the end)")
    ap.add_argument("--peak", type=float, default=0.9,
                    help="normalise the whole file to this peak first (0 = keep its level)")
    ap.add_argument("--trim-db", type=float, default=0.0, help="extra input gain in dB")
    ap.add_argument("--reference", action="store_true",
                    help="also render the virtual amp and print the ESR against it")
    ap.add_argument("--data", default=DEFAULT_DATA,
                    help="dataset folder, for the virtual amp settings used with --reference")
    ap.add_argument("--out-dir", default="tryout")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="0 = PyTorch default")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    dec, kind, knob_to_cond = load_model(args.run, device)

    x = load_input(args.input, args.peak, args.trim_db)
    a = int(round(args.start * SR))
    b = len(x) if args.seconds <= 0 else min(len(x), a + int(round(args.seconds * SR)))
    x = x[a:b]
    if len(x) == 0:
        raise SystemExit("The clip is empty: check --start and --seconds")
    name = os.path.splitext(os.path.basename(args.input))[0].replace(" ", "_")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{kind} model from {args.run}, {len(x) / SR:.1f} s of {args.input}, "
          f"input peak {20 * np.log10(np.abs(x).max() + 1e-12):.1f} dBFS")
    amp = virtual_amp(args.data) if args.reference else None

    if args.sweep:
        k0, k1 = args.sweep
        jobs = [(f"sweep_{k0:.2f}-{k1:.2f}", np.linspace(k0, k1, len(x)))]
    else:
        jobs = [(f"knob_{k:.2f}", k) for k in (float(v) for v in args.knob.split(","))]

    for tag, knob in jobs:
        t0 = time.time()
        cond = knob_to_cond(knob)
        cond = cond if np.ndim(knob) == 0 else cond[None]   # (1, C) or (1, T, C)
        y = predict(dec, x, cond, device)[0]
        out = os.path.join(args.out_dir, f"{name}_{tag}.wav")
        write(out, y)
        line = f"{out}  ({time.time() - t0:.1f} s)"
        if amp is not None:
            ref = amp.process(x, np.clip(knob, 0.0, 1.0))
            write(os.path.join(args.out_dir, f"{name}_{tag}_amp.wav"), ref)
            line += f"  ESR against the virtual amp {esr_np(y, ref):.4f}"
        print(line)


if __name__ == "__main__":
    main()
