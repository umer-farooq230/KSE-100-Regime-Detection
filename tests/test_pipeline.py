"""Safety checks for the pipeline. Run from the repo root:  python -m pytest tests  (or python tests/test_pipeline.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("data", "features", "src"):
    sys.path.insert(0, str(ROOT / sub))

import evaluate as E  # noqa: E402
import process  # noqa: E402
import set_a_returns  # noqa: E402
import set_b_macro  # noqa: E402


def toy_prices(n=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=n)
    close = 1000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": 1e6})


def test_cleaning_drops_weekend_keeps_holiday_gap_nulls_floor():
    raw = toy_prices(30)
    sunday = raw.iloc[[5]].copy()
    sunday["date"] = pd.Timestamp("2010-01-10")  # a Sunday
    raw = pd.concat([raw, sunday]).sort_values("date").reset_index(drop=True)
    raw.loc[raw["date"] >= "2010-01-18", "date"] += pd.Timedelta(days=7)  # an 8-day exchange closure
    clean = process.process_ohlcv(raw)
    assert (clean["date"].dt.dayofweek < 5).all()
    assert clean["close"].notna().all() and (clean["gap_days"] > 5).any()  # gap flagged, close kept
    floor = process.process_ohlcv(raw.assign(date=pd.bdate_range("2008-09-01", periods=len(raw))[: len(raw)]))
    assert floor.loc[floor["price_floor_period"], "close"].isna().all()


def test_set_a_features_use_only_the_past():
    prices = process.process_ohlcv(toy_prices())
    full = set_a_returns.build_features(prices)
    for cut in (150, 250, 399):
        part = set_a_returns.build_features(prices.iloc[:cut])
        cols = set_a_returns.FEATURE_COLUMNS
        pd.testing.assert_frame_equal(full.iloc[:cut][cols].reset_index(drop=True), part[cols].reset_index(drop=True))


def test_macro_value_only_used_after_publication_lag():
    gmd = pd.DataFrame({"year": range(2000, 2011), "infl": range(100, 111), "USDfx": np.arange(1, 12) * 10.0,
                        "REER": 1.0, "CA_GDP": 1.0, "rGDP": np.arange(1, 12) * 10.0, "M2": np.arange(1, 12) * 10.0})
    days = pd.Series(pd.bdate_range("2004-01-01", "2006-12-31"))
    feats = set_b_macro.build_macro_features(gmd, days).set_index("date")
    assert feats.loc["2005-06-29", "macro_inflation"] == 103  # year 2003 known; 2004 not yet
    assert feats.loc["2005-07-01", "macro_inflation"] == 104  # 2004 published
    assert feats.loc["2005-12-30", "macro_inflation"] == 104
    assert feats.loc["2006-07-03", "macro_inflation"] == 105


def test_macro_forecast_years_are_never_used():
    gmd = pd.DataFrame({"year": range(2020, 2032), "infl": 1.0, "USDfx": 1.0, "REER": 1.0, "CA_GDP": 1.0,
                        "rGDP": 1.0, "M2": 1.0})
    assert set_b_macro.yearly_macro(gmd).index.max() == set_b_macro.LAST_ACTUAL_YEAR


def score(truth, pred, k=1, md=5):
    pred = np.array(pred)
    run = np.ones(len(pred), int)
    for t in range(1, len(pred)):
        run[t] = run[t - 1] + 1 if pred[t] == pred[t - 1] else 1
    return E.score_sequence(np.array(truth), E.confirmed(pred, run, k), md)


def test_scoring_delay_misses_and_false_alarms():
    truth = [0] * 10 + [2] * 15 + [0] * 15
    on_time = score(truth, truth)
    assert list(on_time[1]) == [0, 0] and on_time[2] == 0
    late = [0] * 13 + [2] * 12 + [0] * 15
    assert list(score(truth, late)[1]) == [3, 0]
    assert list(score(truth, late, k=3)[1]) == [5, 2]  # confirmation adds k-1 days
    flicker = list(truth)
    flicker[3] = 1
    assert score(truth, flicker, k=1)[2] == 2 and score(truth, flicker, k=3)[2] == 0
    stuck = score(truth, [0] * 40)[1]
    assert np.isnan(stuck[0]) and stuck[1] == 0  # never alarms: misses the move to 2, is 'already in' calm after


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
