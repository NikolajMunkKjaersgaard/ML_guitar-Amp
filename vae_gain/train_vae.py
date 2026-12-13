"""
Step 3: a VAE over amp settings.

An encoder reads short reference clips (DI + amp output) from one setting and
squeezes them into a small latent z (2 numbers by default). The GRU from step 2
is the decoder: it gets the DI plus z instead of the gain value. The KL term
keeps the latent space smooth, so moving z between settings should give
in-between sounds. The gain labels are NOT used for training (unless you pass
--supervise); they are only used afterwards to check what the latent learned.

At inference you drop the encoder and set z directly: latent_knob.json maps a
knob value in [0, 1] to z.

    python vae_gain/train_vae.py                # full run
    python vae_gain/train_vae.py --quick        # short smoke test
    python vae_gain/train_vae.py --latent-dim 1 --beta 3e-3

Results go to vae_gain/runs/vae/: model.pt, results.json, latent_knob.json and
renders/. If the step 2 baseline has been run, its numbers are printed next to
the VAE's.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

from common import (DEFAULT_DATA, HERE, ConditionedGRU, MultiGainData, RefEncoder,
                    balanced_esr, esr_np, evaluate_gains, evaluate_windows,
                    kl_divergence, pick_device, predict, sample_refs)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "vae"))
    ap.add_argument("--baseline", default=os.path.join(HERE, "runs", "conditioned_gru",
                                                       "results.json"))
    ap.add_argument("--latent-dim", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-ref", type=int, default=2, help="reference clips per example")
    ap.add_argument("--ref-len", type=int, default=16384, help="samples per reference clip")
    ap.add_argument("--beta", type=float, default=1e-3, help="KL weight after warm-up")
    ap.add_argument("--kl-warmup", type=int, default=10, help="epochs to ramp beta up")
    ap.add_argument("--supervise", type=float, default=0.0,
                    help="weight of an optional loss tying z[0] to the gain (0 = off)")
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--weight-decay", type=float, default=1.7e-6)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--eval-seconds", type=float, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.steps, args.eval_seconds, args.kl_warmup = 2, 20, 5.0, 1
    return args


@torch.no_grad()
def encode_gains(enc, data, gains, split, n_clips, ref_len, device, seed=1234):
    """Latent mean per gain from n_clips reference clips of `split`.

    Every gain uses the same clip positions, so differences between gains
    come from the amp setting only. Also returns the spread (std) of the
    latent when each clip is encoded on its own.
    """
    enc.eval()
    mus, spread = {}, {}
    for g in gains:
        gen = torch.Generator().manual_seed(seed)
        gi = torch.full((1,), data.gain_index(g), dtype=torch.long)
        xr, yr = sample_refs(data, gi, n_clips, ref_len, split, gen)
        mu_set, _ = enc(xr.to(device), yr.to(device))
        mu_each, _ = enc(xr[0][:, None].to(device), yr[0][:, None].to(device))
        mus[g] = mu_set[0].cpu().numpy()
        spread[g] = mu_each.std(0).cpu().numpy()
    return mus, spread


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def latent_axis(mus, gains, fit_gains):
    """First principal direction of the latent means of fit_gains, oriented
    so that it increases with gain. Returns (mean, direction, projections)."""
    M = np.stack([mus[g] for g in fit_gains])
    mean = M.mean(0)
    _, _, vt = np.linalg.svd(M - mean, full_matrices=False)
    d = vt[0]
    proj = {g: float((mus[g] - mean) @ d) for g in gains}
    if np.corrcoef([proj[g] for g in fit_gains], fit_gains)[0, 1] < 0:
        d = -d
        proj = {g: -p for g, p in proj.items()}
    return mean, d, proj


def interp_latent(mus, train_gains, g):
    """Latent at gain g by straight-line interpolation between train gains."""
    tg = np.array(train_gains)
    M = np.stack([mus[t] for t in train_gains])
    return np.array([np.interp(g, tg, M[:, k]) for k in range(M.shape[1])], dtype=np.float32)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(os.path.join(args.out, "renders"), exist_ok=True)

    print(f"Device: {device}\nLoading {args.data} ...")
    data = MultiGainData(args.data)
    print(f"  train gains {data.train_gains}, held out {data.holdout_gains}")
    train_ids = [data.gain_index(g) for g in data.train_gains]
    gain_values = torch.tensor(data.gains, dtype=torch.float32, device=device)
    energy = data.energy.to(device)

    enc = RefEncoder(latent_dim=args.latent_dim).to(device)
    dec = ConditionedGRU(hidden=args.hidden, cond_dim=args.latent_dim).to(device)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    warmup = args.seq_len // 8

    best, best_state, best_epoch, wait, history = float("inf"), None, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        enc.train()
        dec.train()
        beta = args.beta * min(1.0, epoch / max(1, args.kl_warmup))
        t0, rec_sum, kl_sum = time.time(), 0.0, 0.0
        for _ in range(args.steps):
            x, y, gi = data.sample(args.batch, args.seq_len, train_ids)
            xr, yr = sample_refs(data, gi, args.n_ref, args.ref_len, "train")
            x, y, gi = x.to(device), y.to(device), gi.to(device)
            mu, logvar = enc(xr.to(device), yr.to(device))
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            pred, _ = dec(x, z)
            rec = balanced_esr(pred[:, warmup:], y[:, warmup:], energy[gi])
            kl = kl_divergence(mu, logvar).mean()
            loss = rec + beta * kl
            if args.supervise > 0:
                loss = loss + args.supervise * ((mu[:, 0] - (2 * gain_values[gi] - 1)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            rec_sum += rec.item()
            kl_sum += kl.item()

        mus, _ = encode_gains(enc, data, data.train_gains, "val", 8, args.ref_len, device)
        val = evaluate_windows(dec, data, data.train_gains, "val", device, lambda g: mus[g])
        val_mean = float(np.mean(list(val.values())))
        _, _, proj = latent_axis(mus, data.train_gains, data.train_gains)
        rho = spearman([proj[g] for g in data.train_gains], data.train_gains)
        sched.step(val_mean)
        history.append({"epoch": epoch, "rec": rec_sum / args.steps, "kl": kl_sum / args.steps,
                        "beta": beta, "val_mean_esr": val_mean, "latent_rank_corr": rho})
        flag = ""
        if val_mean < best - 1e-5:
            best, best_epoch, wait, flag = val_mean, epoch, 0, "  <-- best"
            best_state = {"enc": copy.deepcopy(enc.state_dict()),
                          "dec": copy.deepcopy(dec.state_dict())}
        else:
            wait += 1
        print(f"Epoch {epoch:3d}  rec {rec_sum / args.steps:.4f}  KL {kl_sum / args.steps:5.2f}"
              f"  beta {beta:.1e}  val mean ESR {val_mean:.4f}  latent order vs gain {rho:+.2f}"
              f"  {time.time() - t0:.0f}s{flag}", flush=True)
        if wait >= args.patience:
            print(f"Early stop, best epoch {best_epoch}")
            break

    enc.load_state_dict(best_state["enc"])
    dec.load_state_dict(best_state["dec"])

    # ---- What did the latent learn? (labels used only from here on) ----
    mus, spread = encode_gains(enc, data, data.gains, "val", 32, args.ref_len, device)
    mean, axis, proj = latent_axis(mus, data.gains, data.train_gains)
    rho_all = spearman([proj[g] for g in data.gains], data.gains)
    ordered = [proj[g] for g in data.gains]
    monotonic = bool(np.all(np.diff(ordered) > 0))
    print("\nLatent per gain (mean of 32 val clips; spread = std when clips are encoded one by one)")
    for g in data.gains:
        tag = "  held out" if g in data.holdout_gains else ""
        print(f"  gain {g:.2f}: z = {np.array2string(mus[g], precision=3)}  "
              f"spread {np.array2string(spread[g], precision=3)}  axis {proj[g]:+.3f}{tag}")
    print(f"Rank correlation of the main latent axis with gain: {rho_all:+.3f}"
          f" ({'monotonic' if monotonic else 'NOT monotonic'})")

    # ---- Reconstruction on the test split ----
    print("\nFinal evaluation (whole split, streamed from a zero state) ...")
    test_enc, pred_enc = evaluate_gains(dec, data, data.gains, "test", device,
                                        lambda g: mus[g], args.eval_seconds)
    z_interp = {g: interp_latent(mus, data.train_gains, g) for g in data.holdout_gains}
    test_int, pred_int = evaluate_gains(dec, data, data.holdout_gains, "test", device,
                                        lambda g: z_interp[g], args.eval_seconds)

    base = None
    if os.path.exists(args.baseline):
        with open(args.baseline) as f:
            base = json.load(f)["per_gain"]
    stats = data.meta["stats"]
    per_gain = {}
    head = f"{'gain':>5} {'VAE, z from clips':>18} {'VAE, z interpolated':>20}"
    head += f" {'baseline':>9}" if base else ""
    print(f"\nTest ESR\n{head} {'neighbour avg':>14}")
    for g in data.gains:
        k = f"{g:.2f}"
        held = g in data.holdout_gains
        row = {"test_esr_encoded": test_enc[k], "held_out": held,
               "latent": mus[g].tolist(), "latent_spread": spread[g].tolist(),
               "axis_position": proj[g], "neighbour_average_esr": stats[k].get("midpoint_esr")}
        if held:
            row["test_esr_interpolated"] = test_int[k]
            row["latent_interpolated"] = z_interp[g].tolist()
        per_gain[k] = row
        line = f"{k:>5} {test_enc[k]:18.4f} "
        line += f"{test_int[k]:20.4f}" if held else f"{'':>20}"
        if base:
            line += f" {base[k]['test_esr']:9.4f}" if k in base else f"{'':>10}"
        bar = stats[k].get("midpoint_esr")
        line += f" {bar:14.4f}" if (held and bar is not None) else ""
        print(line)

    # ---- Knob sweep: walk z along the train-gain latents following the gain curve ----
    sweep_x, curve, sweep_y = data.sweep_x, data.sweep_curve, data.sweep_y
    n = len(sweep_x) if args.eval_seconds is None else int(args.eval_seconds * data.sr)
    tg = np.array(data.train_gains)
    M = np.stack([mus[t] for t in data.train_gains])
    z_path = np.stack([np.interp(curve[:n], tg, M[:, k]) for k in range(M.shape[1])], -1)
    sweep_pred = predict(dec, sweep_x[:n], z_path[None].astype(np.float32), device)[0]
    sweep_esr = esr_np(sweep_pred, sweep_y[:n])
    print(f"\nKnob sweep 0 -> 1 ESR: {sweep_esr:.4f}")

    # ---- Save ----
    torch.save({"kind": "vae", "encoder": best_state["enc"], "decoder": best_state["dec"],
                "latent_dim": args.latent_dim, "hidden": args.hidden, "kernel_size": 3,
                "gains": data.gains, "train_gains": data.train_gains,
                "holdout_gains": data.holdout_gains, "args": vars(args)},
               os.path.join(args.out, "model.pt"))
    lo, hi = min(proj.values()), max(proj.values())
    knob = {"latent_dim": args.latent_dim,
            "how_to_use": "z = axis_mean + (axis_range[0] + k * (axis_range[1] - "
                          "axis_range[0])) * axis_direction, for a knob k in [0, 1]. "
                          "Or interpolate between train_gain_latents.",
            "axis_mean": mean.tolist(), "axis_direction": axis.tolist(),
            "axis_range": [lo, hi],
            "train_gain_latents": {f"{g:.2f}": mus[g].tolist() for g in data.train_gains}}
    with open(os.path.join(args.out, "latent_knob.json"), "w") as f:
        json.dump(knob, f, indent=2)
    a, _ = data.segment("test", args.eval_seconds)
    for i, g in enumerate(data.holdout_gains):
        j = data.gains.index(g)
        sf.write(os.path.join(args.out, "renders", f"test_pred_gain_{g:.2f}_from_clips.wav"),
                 pred_enc[j], data.sr, subtype="PCM_16")
        sf.write(os.path.join(args.out, "renders", f"test_pred_gain_{g:.2f}_interpolated.wav"),
                 pred_int[i], data.sr, subtype="PCM_16")
        sf.write(os.path.join(args.out, "renders", f"test_true_gain_{g:.2f}.wav"),
                 data.Y[j, a:a + pred_enc.shape[1]], data.sr, subtype="PCM_16")
    sf.write(os.path.join(args.out, "renders", "sweep_pred.wav"), sweep_pred, data.sr,
             subtype="PCM_16")

    train_mean = float(np.mean([test_enc[f"{g:.2f}"] for g in data.train_gains]))
    results = {"model": "vae", "best_epoch": best_epoch,
               "params_decoder": sum(p.numel() for p in dec.parameters()),
               "params_encoder": sum(p.numel() for p in enc.parameters()),
               "test_esr_mean_train_gains": train_mean,
               "test_esr_holdout_encoded": {f"{g:.2f}": test_enc[f"{g:.2f}"]
                                            for g in data.holdout_gains},
               "test_esr_holdout_interpolated": test_int,
               "latent_rank_corr_with_gain": rho_all, "latent_monotonic": monotonic,
               "sweep_esr": sweep_esr, "per_gain": per_gain, "history": history,
               "args": vars(args)}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nTest ESR, mean over train gains {train_mean:.4f}\nSaved {args.out}")


if __name__ == "__main__":
    main()
