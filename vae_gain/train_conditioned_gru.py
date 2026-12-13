"""
Step 2: conditioned GRU baseline.

Your NNGRU with the known gain value fed in as an extra input channel. This is
the usual way to give a neural amp a gain knob, and it sets the bar the VAE
(step 3) has to match. It trains on the train gains only and is tested on
every gain, including the held-out 0.3 and 0.7, plus a slow knob sweep.

    python vae_gain/train_conditioned_gru.py            # full run
    python vae_gain/train_conditioned_gru.py --quick    # short smoke test

Defaults reuse the best NNGRU hyperparameters (hidden 48, seq_len 512,
lr 0.0085, weight decay 1.7e-6, batch 32). Results go to
vae_gain/runs/conditioned_gru/: model.pt, results.json and renders/.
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

from common import (DEFAULT_DATA, HERE, ConditionedGRU, MultiGainData, balanced_esr,
                    esr_np, evaluate_gains, evaluate_windows, pick_device, predict)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "conditioned_gru"))
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.0085)
    ap.add_argument("--weight-decay", type=float, default=1.7e-6)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=150, help="training steps per epoch")
    ap.add_argument("--patience", type=int, default=12, help="early stopping, in epochs")
    ap.add_argument("--eval-seconds", type=float, default=None,
                    help="limit the final test to this many seconds (default: all)")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="2 tiny epochs, to check it runs")
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.steps, args.eval_seconds = 2, 20, 5.0
    return args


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

    def cond_for_gain(g):
        return [g]

    model = ConditionedGRU(hidden=args.hidden, cond_dim=1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    warmup = args.seq_len // 8

    best, best_state, best_epoch, wait, history = float("inf"), None, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for _ in range(args.steps):
            x, y, gi = data.sample(args.batch, args.seq_len, train_ids)
            x, y, gi = x.to(device), y.to(device), gi.to(device)
            pred, _ = model(x, gain_values[gi][:, None])
            loss = balanced_esr(pred[:, warmup:], y[:, warmup:], energy[gi])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item()

        val = evaluate_windows(model, data, data.train_gains, "val", device, cond_for_gain)
        val_mean = float(np.mean(list(val.values())))
        sched.step(val_mean)
        history.append({"epoch": epoch, "train_loss": running / args.steps,
                        "val_mean_esr": val_mean, "val_esr": val})
        flag = ""
        if val_mean < best - 1e-5:
            best, best_state, best_epoch, wait, flag = (
                val_mean, copy.deepcopy(model.state_dict()), epoch, 0, "  <-- best")
        else:
            wait += 1
        worst = max(val, key=val.get)
        print(f"Epoch {epoch:3d}  train {running / args.steps:.4f}  val mean ESR {val_mean:.4f}"
              f"  (worst gain {worst}: {val[worst]:.4f})  lr {opt.param_groups[0]['lr']:.1e}"
              f"  {time.time() - t0:.0f}s{flag}", flush=True)
        if wait >= args.patience:
            print(f"Early stop, best epoch {best_epoch}")
            break

    model.load_state_dict(best_state)
    torch.save({"kind": "conditioned_gru", "state_dict": best_state,
                "hidden": args.hidden, "cond_dim": 1, "kernel_size": 3,
                "gains": data.gains, "train_gains": data.train_gains,
                "holdout_gains": data.holdout_gains, "args": vars(args)},
               os.path.join(args.out, "model.pt"))

    # ---- Final numbers: stream every gain over the whole val and test split ----
    print("\nFinal evaluation (whole split, streamed from a zero state) ...")
    val_esr, _ = evaluate_gains(model, data, data.gains, "val", device, cond_for_gain,
                                args.eval_seconds)
    test_esr, test_pred = evaluate_gains(model, data, data.gains, "test", device,
                                         cond_for_gain, args.eval_seconds)
    stats = data.meta["stats"]
    per_gain = {}
    print(f"\n{'gain':>5} {'val ESR':>9} {'test ESR':>9}   note")
    for g in data.gains:
        k = f"{g:.2f}"
        held = g in data.holdout_gains
        bar = stats[k].get("midpoint_esr")
        per_gain[k] = {"val_esr": val_esr[k], "test_esr": test_esr[k], "held_out": held,
                       "neighbour_average_esr": bar}
        note = ""
        if held:
            verdict = "beats" if test_esr[k] < bar else "does NOT beat"
            note = f"held out; {verdict} neighbour average ({bar:.4f})"
        print(f"{k:>5} {val_esr[k]:9.4f} {test_esr[k]:9.4f}   {note}")

    # ---- Knob sweep: turn the gain input slowly from 0 to 1 over the test part ----
    sweep_x, curve, sweep_y = data.sweep_x, data.sweep_curve, data.sweep_y
    n = len(sweep_x) if args.eval_seconds is None else int(args.eval_seconds * data.sr)
    sweep_pred = predict(model, sweep_x[:n], curve[None, :n, None], device)[0]
    sweep_esr = esr_np(sweep_pred, sweep_y[:n])
    print(f"\nKnob sweep 0 -> 1 ESR: {sweep_esr:.4f}")

    a, _ = data.segment("test", args.eval_seconds)
    for g in sorted(set([data.gains[0], *data.holdout_gains, data.gains[-1]])):
        i = data.gains.index(g)
        sf.write(os.path.join(args.out, "renders", f"test_pred_gain_{g:.2f}.wav"),
                 test_pred[i], data.sr, subtype="PCM_16")
        sf.write(os.path.join(args.out, "renders", f"test_true_gain_{g:.2f}.wav"),
                 data.Y[i, a:a + test_pred.shape[1]], data.sr, subtype="PCM_16")
    sf.write(os.path.join(args.out, "renders", "sweep_pred.wav"), sweep_pred, data.sr,
             subtype="PCM_16")

    train_mean = float(np.mean([test_esr[f"{g:.2f}"] for g in data.train_gains]))
    held_mean = float(np.mean([test_esr[f"{g:.2f}"] for g in data.holdout_gains]))
    results = {"model": "conditioned_gru", "best_epoch": best_epoch,
               "params": sum(p.numel() for p in model.parameters()),
               "test_esr_mean_train_gains": train_mean,
               "test_esr_mean_holdout_gains": held_mean,
               "sweep_esr": sweep_esr, "per_gain": per_gain,
               "history": history, "args": vars(args)}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nTest ESR, mean over train gains {train_mean:.4f}, over held-out gains "
          f"{held_mean:.4f}\nSaved {args.out}")


if __name__ == "__main__":
    main()
