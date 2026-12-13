"""
One training script for every model in the gain experiment, so all runs share
the same batching, schedule and evaluation.

    python experiment.py --model vae  --out runs/vae_tuned  [options]
    python experiment.py --model gain --out runs/gain_long  [options]

--model vae   z comes from reference clips through the encoder (no labels)
--model gain  the baseline: z is the gain value itself

The defaults are the tuned settings from the README (hyperparameter search,
then long training). Main options (defaults in parentheses):
  --hidden (64) --latent-dim (1) --lr (3.26e-3) --beta (1.82e-5) KL weight
  --epochs (150) --steps (100) per epoch --schedule cosine|plateau (cosine)
  --cond-mode concat|film|concat+film (concat)  how z enters the GRU
  --h0-from-cond        start the GRU state from z
  --input-drive         learned pre-gain exp(a.z + b) on the input audio
  --tbptt-chunks (1)    >1 carries the GRU state over that many steps
  --n-ref (2) --ref-len (4096) reference clips for the encoder
  --threads             CPU threads for PyTorch

hpo.py calls train() and final_evaluation() from here.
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
                    StreamSampler, balanced_esr, esr_np, evaluate_gains,
                    evaluate_windows, kl_divergence, pick_device, predict, sample_refs)


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["vae", "gain"], default="vae")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", default=None, help="default runs/<model>")
    ap.add_argument("--compare", default=None, help="results.json of a run to print next to this one")
    ap.add_argument("--latent-dim", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--cond-mode", default="concat", choices=["concat", "film", "concat+film"])
    ap.add_argument("--h0-from-cond", action="store_true")
    ap.add_argument("--input-drive", action="store_true",
                    help="multiply the input by a learned gain exp(a.z + b)")
    ap.add_argument("--enc-width", type=int, default=64)
    ap.add_argument("--latent-bound", type=float, default=0.0,
                    help="keep the latent mean within +-bound (0 = unbounded)")
    ap.add_argument("--spike-factor", type=float, default=5.0,
                    help="skip a step whose loss is this many times the recent average (0 = off)")
    ap.add_argument("--recover-factor", type=float, default=3.0,
                    help="if val ESR gets this many times worse than the best, go back to the "
                         "best weights (0 = off)")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tbptt-chunks", type=int, default=1)
    ap.add_argument("--n-ref", type=int, default=2)
    ap.add_argument("--ref-len", type=int, default=4096)
    ap.add_argument("--beta", type=float, default=1.82e-5)
    ap.add_argument("--kl-warmup", type=float, default=0.25,
                    help="fraction of the epochs over which beta ramps up")
    ap.add_argument("--lr", type=float, default=3.26e-3)
    ap.add_argument("--weight-decay", type=float, default=1.7e-6)
    ap.add_argument("--schedule", choices=["cosine", "plateau"], default="cosine")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--patience", type=int, default=0, help="early stop after N bad epochs (0 = off)")
    ap.add_argument("--val-clips", type=int, default=8)
    ap.add_argument("--eval-seconds", type=float, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="0 = PyTorch default")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    return ap


def finish_args(args):
    if args.quick:
        args.epochs, args.steps, args.eval_seconds = 2, 10, 5.0
    if args.out is None:
        args.out = os.path.join(HERE, "runs", args.model)
    return args


def build(args, device):
    cond_dim = args.latent_dim if args.model == "vae" else 1
    dec = ConditionedGRU(hidden=args.hidden, cond_dim=cond_dim, layers=args.layers,
                         cond_mode=args.cond_mode, h0_from_cond=args.h0_from_cond,
                         input_drive=getattr(args, "input_drive", False)).to(device)
    enc = RefEncoder(latent_dim=args.latent_dim, width=args.enc_width,
                     bound=getattr(args, "latent_bound", 0.0)).to(device) \
        if args.model == "vae" else None
    return enc, dec


@torch.no_grad()
def encode_gains(enc, data, gains, split, n_clips, ref_len, device, seed=1234):
    """Latent mean per gain from n_clips reference clips (same positions for
    every gain), plus its spread when clips are encoded one by one."""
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


def cond_table(args, enc, data, gains, split, n_clips, device):
    """Conditioning vector per gain: the gain itself, or the encoded latent."""
    if args.model == "gain":
        return {g: np.array([g], dtype=np.float32) for g in gains}, None
    return encode_gains(enc, data, gains, split, n_clips, args.ref_len, device)


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def latent_axis(mus, gains, fit_gains):
    """Main direction of the latent means, oriented to increase with gain."""
    M = np.stack([mus[g] for g in fit_gains])
    mean = M.mean(0)
    if M.shape[1] == 1:
        d = np.ones(1)
    else:
        _, _, vt = np.linalg.svd(M - mean, full_matrices=False)
        d = vt[0]
    proj = {g: float((mus[g] - mean) @ d) for g in gains}
    if np.corrcoef([proj[g] for g in fit_gains], fit_gains)[0, 1] < 0:
        d = -d
        proj = {g: -p for g, p in proj.items()}
    return mean, d, proj


def train(args, data, device, trial=None, log=print):
    """Train one model. Returns (best_val, best_state, history).

    Validation each epoch: ESR over 24 windows of the val split for every
    train gain, with z encoded from val clips (VAE) or the gain value."""
    torch.manual_seed(args.seed)
    train_ids = [data.gain_index(g) for g in data.train_gains]
    gain_values = torch.tensor(data.gains, dtype=torch.float32, device=device)
    energy = data.energy.to(device)
    enc, dec = build(args, device)
    params = list(dec.parameters()) + (list(enc.parameters()) if enc else [])
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * args.steps
    if args.schedule == "cosine":
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, total_steps=total, pct_start=max(0.05, 2.5 / total),
            anneal_strategy="cos", div_factor=10.0, final_div_factor=100.0)
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    sampler = StreamSampler(data, args.batch, args.seq_len, train_ids, args.tbptt_chunks,
                            n_ref=args.n_ref if enc else 0, ref_len=args.ref_len,
                            seed=args.seed)
    warmup = args.seq_len // 8
    kl_epochs = max(1.0, args.kl_warmup * args.epochs)
    state, eps = None, None
    ema, n_steps, recoveries = None, 0, 0
    spike = getattr(args, "spike_factor", 0.0)
    recover = getattr(args, "recover_factor", 0.0)
    best, best_state, best_epoch, wait, history = float("inf"), None, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        dec.train()
        if enc:
            enc.train()
        beta = args.beta * min(1.0, epoch / kl_epochs)
        t0, rec_sum, kl_sum, skipped = time.time(), 0.0, 0.0, 0
        for _ in range(args.steps):
            x, y, gi, fresh, ref_starts = sampler.next()
            x, y, gi_d, fresh_d = x.to(device), y.to(device), gi.to(device), fresh.to(device)
            if enc:
                xr, yr = sampler.refs(ref_starts, gi)
                mu, logvar = enc(xr.to(device), yr.to(device))
                if eps is None or args.tbptt_chunks == 1:
                    eps = torch.randn_like(mu)
                else:   # keep each row's noise while it stays at one gain
                    eps = torch.where(fresh_d[:, None], torch.randn_like(mu), eps)
                cond = mu + eps * (0.5 * logvar).exp()
                kl = kl_divergence(mu, logvar).mean()
            else:
                cond = gain_values[gi_d][:, None]
                kl = torch.zeros((), device=device)
            if args.tbptt_chunks > 1 and state is not None:
                state = tuple(s.detach() for s in state)
                pred, state = dec(x, cond, state, reset=fresh_d)
            else:
                pred, state = dec(x, cond)
            mask = torch.ones(x.shape[0], x.shape[1], device=device)
            mask[fresh_d, :warmup] = 0.0
            rec = balanced_esr(pred, y, energy[gi_d], mask)
            loss = rec + beta * kl
            lv = loss.item()
            n_steps += 1
            opt.zero_grad()
            if not np.isfinite(lv) or (spike and ema is not None and n_steps > 50
                                       and lv > spike * ema):
                skipped += 1            # a loss spike: skip this update
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                ema = lv if ema is None else 0.98 * ema + 0.02 * lv
            if args.schedule == "cosine":
                sched.step()
            rec_sum += rec.item()
            kl_sum += kl.item()

        conds, _ = cond_table(args, enc, data, data.train_gains, "val", args.val_clips, device)
        val = evaluate_windows(dec, data, data.train_gains, "val", device, lambda g: conds[g])
        val_mean = float(np.mean(list(val.values())))
        if not np.isfinite(val_mean):
            val_mean = 1e3
        recovered = False
        rho = None
        if enc:
            _, _, proj = latent_axis(conds, data.train_gains, data.train_gains)
            rho = spearman([proj[g] for g in data.train_gains], data.train_gains)
        if args.schedule == "plateau":
            sched.step(val_mean)
        history.append({"epoch": epoch, "rec": rec_sum / args.steps, "kl": kl_sum / args.steps,
                        "beta": beta, "lr": opt.param_groups[0]["lr"], "skipped_steps": skipped,
                        "recovered": recovered,
                        "val_mean_esr": val_mean, "val_esr": val, "latent_rank_corr": rho})
        flag = ""
        if val_mean < best - 1e-6:
            best, best_epoch, wait, flag = val_mean, epoch, 0, "  <-- best"
            best_state = {"dec": copy.deepcopy(dec.state_dict()),
                          "enc": copy.deepcopy(enc.state_dict()) if enc else None}
        else:
            wait += 1
            if recover and best_state is not None and val_mean > recover * best:
                dec.load_state_dict(best_state["dec"])     # training went off the rails:
                if enc:                                    # go back to the best weights
                    enc.load_state_dict(best_state["enc"])
                opt.state.clear()
                state, ema, recovered = None, None, True
                recoveries += 1
                history[-1]["recovered"] = True
        if log:
            extra = f"  KL {kl_sum / args.steps:5.2f}  latent order {rho:+.2f}" if enc else ""
            log(f"Epoch {epoch:3d}  rec {rec_sum / args.steps:.4f}{extra}  val mean ESR "
                f"{val_mean:.4f}  lr {opt.param_groups[0]['lr']:.1e}  {time.time() - t0:.0f}s{flag}"
                + (f"  skipped {skipped}" if skipped else "")
                + ("  RECOVERED best weights" if recovered else ""))
        if trial is not None:
            import optuna
            trial.report(best, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if args.patience and wait >= args.patience:
            if log:
                log(f"Early stop, best epoch {best_epoch}")
            break
    best_state["best_epoch"] = best_epoch
    return best, best_state, history


def interp_cond(conds, train_gains, g):
    tg = np.array(train_gains)
    M = np.stack([conds[t] for t in train_gains])
    return np.array([np.interp(g, tg, M[:, k]) for k in range(M.shape[1])], dtype=np.float32)


def final_evaluation(args, data, device, best_state, history, log=print):
    """Test-split numbers for every gain, held-out checks, knob sweep; saves
    model.pt, results.json (and latent_knob.json for the VAE) to args.out."""
    os.makedirs(os.path.join(args.out, "renders"), exist_ok=True)
    enc, dec = build(args, device)
    dec.load_state_dict(best_state["dec"])
    if enc:
        enc.load_state_dict(best_state["enc"])
    conds, spread = cond_table(args, enc, data, data.gains, "val", 32, device)
    test_esr, test_pred = evaluate_gains(dec, data, data.gains, "test", device,
                                         lambda g: conds[g], args.eval_seconds)
    results = {"model": args.model, "best_epoch": best_state["best_epoch"],
               "params_decoder": sum(p.numel() for p in dec.parameters()),
               "params_encoder": sum(p.numel() for p in enc.parameters()) if enc else 0,
               "args": vars(args), "history": history}
    per_gain = {f"{g:.2f}": {"test_esr": test_esr[f"{g:.2f}"],
                             "held_out": g in data.holdout_gains,
                             "neighbour_average_esr": data.meta["stats"][f"{g:.2f}"].get("midpoint_esr")}
                for g in data.gains}
    if enc:
        mean, axis, proj = latent_axis(conds, data.gains, data.train_gains)
        z_int = {g: interp_cond(conds, data.train_gains, g) for g in data.holdout_gains}
        test_int, pred_int = evaluate_gains(dec, data, data.holdout_gains, "test", device,
                                            lambda g: z_int[g], args.eval_seconds)
        for g in data.gains:
            k = f"{g:.2f}"
            per_gain[k].update({"latent": conds[g].tolist(), "latent_spread": spread[g].tolist(),
                                "axis_position": proj[g]})
            if g in data.holdout_gains:
                per_gain[k]["test_esr_interpolated"] = test_int[k]
        ordered = [proj[g] for g in data.gains]
        results["latent_rank_corr_with_gain"] = spearman(ordered, data.gains)
        results["latent_monotonic"] = bool(np.all(np.diff(ordered) > 0))
        lo, hi = min(proj.values()), max(proj.values())
        with open(os.path.join(args.out, "latent_knob.json"), "w") as f:
            json.dump({"latent_dim": args.latent_dim,
                       "how_to_use": "z = axis_mean + (axis_range[0] + k * (axis_range[1] - "
                                     "axis_range[0])) * axis_direction, for a knob k in [0, 1]. "
                                     "Or interpolate between train_gain_latents.",
                       "axis_mean": mean.tolist(), "axis_direction": axis.tolist(),
                       "axis_range": [lo, hi],
                       "train_gain_latents": {f"{g:.2f}": conds[g].tolist()
                                              for g in data.train_gains}}, f, indent=2)
        for i, g in enumerate(data.holdout_gains):
            sf.write(os.path.join(args.out, "renders", f"test_pred_gain_{g:.2f}_interpolated.wav"),
                     pred_int[i], data.sr, subtype="PCM_16")

    # Knob sweep over the test part: z follows the gain curve (through the
    # train-gain latents for the VAE, the gain itself for the baseline).
    sweep_x, curve, sweep_y = data.sweep_x, data.sweep_curve, data.sweep_y
    n = len(sweep_x) if args.eval_seconds is None else int(args.eval_seconds * data.sr)
    tg = np.array(data.train_gains)
    M = np.stack([conds[t] for t in data.train_gains])
    z_path = np.stack([np.interp(curve[:n], tg, M[:, k]) for k in range(M.shape[1])], -1)
    sweep_pred = predict(dec, sweep_x[:n], z_path[None].astype(np.float32), device)[0]
    results["sweep_esr"] = esr_np(sweep_pred, sweep_y[:n])
    sf.write(os.path.join(args.out, "renders", "sweep_pred.wav"), sweep_pred, data.sr,
             subtype="PCM_16")
    for g in data.holdout_gains:
        i = data.gains.index(g)
        sf.write(os.path.join(args.out, "renders", f"test_pred_gain_{g:.2f}.wav"),
                 test_pred[i], data.sr, subtype="PCM_16")

    results["per_gain"] = per_gain
    results["test_esr_mean_train_gains"] = float(np.mean(
        [per_gain[f"{g:.2f}"]["test_esr"] for g in data.train_gains]))
    results["test_esr_mean_holdout_gains"] = float(np.mean(
        [per_gain[f"{g:.2f}"]["test_esr"] for g in data.holdout_gains]))
    torch.save({"kind": args.model, "decoder": best_state["dec"], "encoder": best_state["enc"],
                "args": vars(args), "gains": data.gains, "train_gains": data.train_gains,
                "holdout_gains": data.holdout_gains}, os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    if log:
        other = None
        if args.compare and os.path.exists(args.compare):
            with open(args.compare) as f:
                other = json.load(f)["per_gain"]
        log(f"\n{'gain':>5} {'test ESR':>9}" + (f" {'compare':>9}" if other else "") +
            (f" {'z interp.':>10} {'latent axis':>11}" if enc else ""))
        for g in data.gains:
            k = f"{g:.2f}"
            row = per_gain[k]
            line = f"{k:>5} {row['test_esr']:9.4f}"
            if other:
                line += f" {other[k]['test_esr']:9.4f}" if k in other else f"{'':>10}"
            if enc:
                ti = row.get("test_esr_interpolated")
                line += f" {ti:10.4f}" if ti is not None else f"{'':>11}"
                line += f" {row['axis_position']:+11.3f}"
            line += "   held out" if row["held_out"] else ""
            log(line)
        log(f"mean test ESR, train gains {results['test_esr_mean_train_gains']:.4f}, held out "
            f"{results['test_esr_mean_holdout_gains']:.4f}, knob sweep {results['sweep_esr']:.4f}")
        if enc:
            log(f"latent rank correlation with gain {results['latent_rank_corr_with_gain']:+.3f}"
                f" ({'monotonic' if results['latent_monotonic'] else 'not monotonic'})")
    return results


def main():
    args = finish_args(get_parser().parse_args())
    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    print(f"Device: {device}, threads {torch.get_num_threads()}\nLoading {args.data} ...")
    data = MultiGainData(args.data)
    best, best_state, history = train(args, data, device,
                                      log=lambda s: print(s, flush=True))
    print(f"\nBest val mean ESR {best:.4f} at epoch {best_state['best_epoch']}. Final test ...")
    final_evaluation(args, data, device, best_state, history, log=lambda s: print(s, flush=True))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
