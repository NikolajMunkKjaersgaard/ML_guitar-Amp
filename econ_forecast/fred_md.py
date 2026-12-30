"""FRED-MD for inflation forecasting: download, clean, build the target, split.

    python econ_forecast/fred_md.py          # writes Data/fred_md/

Row t holds what is dated month t or earlier. The target for row t is inflation
over the following `horizon` months, so it lies entirely in the future.
"""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

VINTAGE = "2026-11"
SHA256 = "78456359a2be3cf62ccfeb3a9283063fd0865c415a4d8f1b71ab7d70d617f947"
URL = ("https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/"
       f"research/fred-md/monthly/{VINTAGE}-md.csv")
DATA_DIR = Path(__file__).resolve().parents[1] / "Data" / "fred_md"

PRICE = "CPIAUCSL"
HORIZON = 12
# Series that start later than this are dropped rather than back-filled.
LATEST_START = "1960-01-01"
# The first months are lost to differencing and to trailing 12-month inflation.
SAMPLE_START = "1960-03-01"


def download(path=None):
    """Fetch the pinned vintage once and verify that it is the expected file."""
    path = Path(path or DATA_DIR / f"{VINTAGE}-md.csv")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            path.write_bytes(r.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{path} is not the expected {VINTAGE} file ({digest})")
    return path


def load_raw(path):
    """Return (levels indexed by month, transformation code per series)."""
    raw = pd.read_csv(path)
    codes = raw.iloc[0, 1:].astype(float).astype(int)
    levels = raw.iloc[1:].dropna(how="all")
    levels.index = pd.DatetimeIndex(
        pd.to_datetime(levels.pop(raw.columns[0]), format="%m/%d/%Y"), name="month")
    return levels.astype(float), codes


def transform(x, code):
    """The FRED-MD authors' stationarity transformations."""
    if code == 1:
        return x
    if code == 2:
        return x.diff()
    if code == 3:
        return x.diff().diff()
    if code == 4:
        return np.log(x)
    if code == 5:
        return np.log(x).diff()
    if code == 6:
        return np.log(x).diff().diff()
    if code == 7:
        return x.pct_change(fill_method=None).diff()
    raise ValueError(f"unknown transformation code {code}")


def build(levels, codes, horizon=HORIZON):
    """Return (features, target), both in natural units and not yet scaled.

    Gaps in the features carry the last known value forward, never backward.
    Gaps in the target stay missing: we do not score against invented inflation.
    """
    keep = [c for c in levels
            if levels[c].loc[:LATEST_START].notna().any()
            and c != "UMCSENTx"]      # quarterly until 1978
    features = {c: transform(levels[c], codes[c]) for c in keep}
    log_price = 100 * np.log(levels[PRICE])
    features["infl_1m"] = 12 * log_price.diff()          # annualised, percent
    features["infl_12m"] = log_price.diff(12)            # percent
    features = pd.DataFrame(features).ffill().loc[SAMPLE_START:]

    target = (log_price.shift(-horizon) - log_price) * 12 / horizon
    target = target.rename(f"infl_next_{horizon}m").loc[SAMPLE_START:]
    return features, target


def split(features, target, train_end, eval_start, eval_end=None,
          horizon=HORIZON, clip=10.0):
    """Return ((x_train, y_train), (x_eval, y_eval)) with nothing leaking.

    A training row is used only if its target was complete by `train_end`.
    Evaluation targets must be complete by `eval_end`. Scaling (median and
    interquartile range, clipped at +/- `clip`) is fitted on months up to
    `train_end` only. Targets stay in percent. For models that need a window of
    past months, take it from the output of `scale`, which has every row.
    """
    train_end, eval_start = pd.Timestamp(train_end), pd.Timestamp(eval_start)
    if eval_start <= train_end:
        raise ValueError("eval_start must be after train_end")
    x = scale(features, train_end, clip)
    known = target.notna()
    done = target.index + pd.DateOffset(months=horizon)
    train = known & (done <= train_end)
    evaluate = known & (target.index >= eval_start)
    if eval_end is not None:
        evaluate &= done <= pd.Timestamp(eval_end)
    return (x[train], target[train]), (x[evaluate], target[evaluate])


def scale(features, train_end, clip=10.0):
    """Scale every row with statistics from months up to `train_end`."""
    past = features.loc[:train_end]
    iqr = past.quantile(0.75) - past.quantile(0.25)
    if (iqr <= 0).any():
        raise ValueError(f"no variation in {list(iqr.index[iqr <= 0])}")
    return ((features - past.median()) / iqr).clip(-clip, clip)


# Default periods. Validation is for tuning; test is for the final numbers only.
SPLITS = {
    "validation": dict(train_end="1999-12-01", eval_start="2000-01-01",
                       eval_end="2009-12-01"),
    "test": dict(train_end="2009-12-01", eval_start="2010-01-01"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    args = ap.parse_args()

    levels, codes = load_raw(download())
    features, target = build(levels, codes, args.horizon)
    features.join(target).to_csv(DATA_DIR / f"dataset_h{args.horizon}.csv")

    info = {
        "vintage": VINTAGE, "source": URL, "horizon_months": args.horizon,
        "months": [str(features.index[0].date()), str(features.index[-1].date())],
        "rows": len(features), "features": features.shape[1],
        "dropped_series": [c for c in levels if c not in features],
        "rows_with_target": int(target.notna().sum()),
        "missing_price_months": [str(d.date()) for d in
                                 levels.index[levels[PRICE].isna()]],
        "splits": {},
    }
    for name, s in SPLITS.items():
        (xt, yt), (xe, ye) = split(features, target, horizon=args.horizon, **s)
        info["splits"][name] = {
            part: {"rows": len(y), "first": str(y.index[0].date()),
                   "last": str(y.index[-1].date()),
                   "target_mean": round(y.mean(), 2), "target_sd": round(y.std(), 2),
                   "clipped_share": round(float((x.abs() >= 10).mean().mean()), 5)}
            for part, x, y in (("train", xt, yt), ("eval", xe, ye))}
    (DATA_DIR / f"summary_h{args.horizon}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
