"""python -m pytest econ_forecast/test_fred_md.py   (needs the downloaded file)"""
import numpy as np
import pandas as pd
import pytest

import fred_md as f


@pytest.fixture(scope="module")
def raw():
    return f.load_raw(f.download())


@pytest.fixture(scope="module")
def data(raw):
    return f.build(*raw)


def test_months_are_complete_and_features_have_no_gaps(raw, data):
    levels, _ = raw
    assert levels.index.equals(
        pd.date_range(levels.index[0], levels.index[-1], freq="MS"))
    assert np.isfinite(data[0].to_numpy()).all()


@pytest.mark.parametrize("cut", ["1985-06-01", "2008-09-01", "2025-10-01"])
def test_features_do_not_change_when_the_future_is_removed(raw, data, cut):
    levels, codes = raw
    past, _ = f.build(levels.loc[:cut], codes)
    pd.testing.assert_frame_equal(past, data[0].loc[:cut], check_freq=False)


def test_scaling_ignores_the_future(data):
    x = data[0]
    changed = x.copy()
    changed.loc["2010-01-01":] *= 1000
    end = "2009-12-01"
    pd.testing.assert_frame_equal(f.scale(x, end).loc[:end],
                                  f.scale(changed, end).loc[:end])


def test_target_is_the_next_twelve_months(raw, data):
    p = raw[0][f.PRICE]
    expected = 100 * np.log(p["2022-06-01"] / p["2021-06-01"])
    assert data[1]["2021-06-01"] == pytest.approx(expected)
    # The month with no published CPI must not become a made-up target.
    assert np.isnan(data[1]["2024-10-01"]) and np.isnan(data[1]["2025-10-01"])


@pytest.mark.parametrize("name", f.SPLITS)
def test_training_targets_end_before_evaluation_starts(data, name):
    s = f.SPLITS[name]
    (_, y_train), (_, y_eval) = f.split(*data, **s)
    assert y_train.index[-1] + pd.DateOffset(months=f.HORIZON) < y_eval.index[0]
    assert len(y_eval) > 100
