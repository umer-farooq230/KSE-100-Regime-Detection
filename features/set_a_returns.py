"""Build Set A return/volatility features from processed OHLCV.

Input:  data/processed/ohlcv_clean.csv
Output: data/processed/set_a_returns.csv

Set A intentionally uses OHLCV-derived price behaviour only. Volume is retained
in the processed table for later feature sets, but is not used in Set A.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["log_return", "volatility_5", "volatility_21", "volatility_63"]


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    features = data[["date", "close", "gap_days", "ohlc_valid",
                     "price_floor_period"]].copy()
    features["log_return"] = np.log(features["close"]).diff()

    # A missing close marks an invalid row, excluded historical interval or
    # long calendar gap. Do not calculate a return across that interruption.
    invalid_current = features["close"].isna()
    invalid_previous = features["close"].shift().isna()
    features.loc[invalid_current | invalid_previous, "log_return"] = np.nan

    for window in (5, 21, 63):
        features[f"volatility_{window}"] = features["log_return"].rolling(
            window=window, min_periods=window
        ).std()

    features["feature_valid"] = (
        features[FEATURE_COLUMNS].notna().all(axis=1)
        & features["ohlc_valid"].fillna(False)
        & ~features["price_floor_period"].fillna(False)
    )
    return features


def main():
    parser = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--input", default=str(repo_root / "data/processed/ohlcv_clean.csv"))
    parser.add_argument("--output", default=str(repo_root / "data/processed/set_a_returns.csv"))
    args = parser.parse_args()

    data = pd.read_csv(args.input, parse_dates=["date"])
    features = build_features(data)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output, index=False)

    print(f"Feature rows: {len(features):,}")
    print(f"Usable rows: {int(features['feature_valid'].sum()):,}")
    print(f"Features: {FEATURE_COLUMNS}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
