"""
Hyperparameter search for the VAE (or the baseline) with Optuna, on short
training budgets.

    python hpo.py --workers 4 --trials 24            # run the search
    python hpo.py --summary                          # table of finished trials

Each trial trains for --epochs x --steps with a cosine learning-rate schedule
and is scored by its best val mean ESR over the train gains. The held-out gains
and the test split are never looked at. Weak trials are pruned early. Workers
run in parallel with one CPU thread each (on CPU that is about twice as fast as
one run on all cores) and share a journal file, so a search can be stopped
and resumed.

Search space (VAE): lr 1e-3..1.5e-2 (log), beta 1e-6..1e-3 (log),
hidden {32, 48, 64}, latent_dim {1, 2}, ref_len {4096, 8192, 16384}.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def storage(path):
    import optuna
    from optuna.storages.journal import JournalFileBackend
    return optuna.storages.JournalStorage(JournalFileBackend(path))


def suggest(trial, model):
    p = {"lr": trial.suggest_float("lr", 1e-3, 1.5e-2, log=True),
         "hidden": trial.suggest_categorical("hidden", [32, 48, 64])}
    if model == "vae":
        p["beta"] = trial.suggest_float("beta", 1e-6, 1e-3, log=True)
        p["latent_dim"] = trial.suggest_categorical("latent_dim", [1, 2])
        p["ref_len"] = trial.suggest_categorical("ref_len", [4096, 8192, 16384])
    return p


def worker(opts):
    import optuna
    import torch
    sys.path.insert(0, HERE)
    from common import MultiGainData, pick_device
    from experiment import finish_args, get_parser, train

    torch.set_num_threads(1)
    device = pick_device("cpu")
    data = MultiGainData(opts.data)
    study = optuna.create_study(
        study_name=opts.study, storage=storage(opts.journal), load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=opts.seed, n_startup_trials=8,
                                           constant_liar=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=5))

    def objective(trial):
        p = suggest(trial, opts.model)
        argv = ["--model", opts.model, "--epochs", str(opts.epochs), "--steps", str(opts.steps),
                "--kl-warmup", "0.25", "--seed", str(trial.number)]
        for k, v in p.items():
            argv += [f"--{k.replace('_', '-')}", str(v)]
        args = finish_args(get_parser().parse_args(argv))
        t0 = time.time()

        def log(s):
            print(f"[trial {trial.number}] {s}", flush=True)
        log(f"params {p}")
        best, state, history = train(args, data, device, trial=trial, log=log)
        trial.set_user_attr("best_epoch", state["best_epoch"])
        trial.set_user_attr("minutes", round((time.time() - t0) / 60, 1))
        last = history[-1]
        trial.set_user_attr("kl_last", last["kl"])
        trial.set_user_attr("latent_rank_corr_last", last["latent_rank_corr"])
        return best

    stop = optuna.study.MaxTrialsCallback(
        opts.trials, states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED))
    study.optimize(objective, callbacks=[stop])


def summary(opts):
    import optuna
    study = optuna.load_study(study_name=opts.study, storage=storage(opts.journal))
    rows = [t for t in study.trials if t.state.name in ("COMPLETE", "PRUNED")]
    rows.sort(key=lambda t: (t.value if t.value is not None else 9e9))
    keys = sorted({k for t in rows for k in t.params})
    print(f"{'#':>3} {'state':8} {'val ESR':>8} " + " ".join(f"{k:>10}" for k in keys)
          + f" {'epochs':>6} {'min':>5}")
    for t in rows:
        vals = " ".join(f"{t.params[k]:>10.3g}" if isinstance(t.params.get(k), float)
                        else f"{str(t.params.get(k)):>10}" for k in keys)
        ep = len(t.intermediate_values)
        print(f"{t.number:>3} {t.state.name:8} {t.value if t.value is not None else float('nan'):8.4f} "
              f"{vals} {ep:>6} {t.user_attrs.get('minutes', ''):>5}")
    done = [t for t in rows if t.state.name == "COMPLETE"]
    if done:
        best = min(done, key=lambda t: t.value)
        out = os.path.join(os.path.dirname(opts.journal), f"{opts.study}_best.json")
        with open(out, "w") as f:
            json.dump({"trial": best.number, "val_esr": best.value, "params": best.params,
                       "budget": {"epochs": opts.epochs, "steps": opts.steps}}, f, indent=2)
        print(f"\nBest: trial {best.number}, val ESR {best.value:.4f}, {best.params}\nSaved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["vae", "gain"], default="vae")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(HERE), "Data", "gain_dataset"))
    ap.add_argument("--study", default=None, help="default hpo_<model>")
    ap.add_argument("--journal", default=None, help="default runs/hpo/<study>.journal")
    ap.add_argument("--trials", type=int, default=24, help="total trials (all workers)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--summary", action="store_true")
    opts = ap.parse_args()
    opts.study = opts.study or f"hpo_{opts.model}"
    opts.journal = opts.journal or os.path.join(HERE, "runs", "hpo", f"{opts.study}.journal")
    os.makedirs(os.path.dirname(opts.journal), exist_ok=True)

    if opts.summary:
        return summary(opts)
    if opts.worker:
        return worker(opts)
    procs = []
    for i in range(opts.workers):
        log = open(os.path.join(os.path.dirname(opts.journal), f"{opts.study}_worker{i}.log"), "a")
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--seed", str(opts.seed + i)]
        for k in ("model", "data", "study", "journal", "trials", "epochs", "steps"):
            cmd += [f"--{k}", str(getattr(opts, k))]
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env={**os.environ, "OMP_NUM_THREADS": "1"}))
        time.sleep(2)
    for p in procs:
        p.wait()
    summary(opts)


if __name__ == "__main__":
    main()
