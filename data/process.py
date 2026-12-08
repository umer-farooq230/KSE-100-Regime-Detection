"""Clean raw SCSTrade OHLCV data and save a consistent intermediate dataset.

Run from repository root:
    python -m data.process --input data/scstrade_historical_indices.csv
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

PRICE_FLOOR_START = "2008-08-28"
PRICE_FLOOR_END = "2008-12-15"


def load_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = ["date", "open", "high", "low", "close", "volume"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Raw CSV is missing required columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    numeric = ["open", "high", "low", "close", "volume", "change"]
    for col in numeric:
        if col in df:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", "", regex=False),
                errors="coerce",
            )

    df = df.dropna(subset=["date"]).sort_values("date")
    df = df.drop_duplicates("date", keep="last").reset_index(drop=True)
    return df


def process_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["ohlc_valid"] = (
        data[["open", "high", "low", "close"]].notna().all(axis=1)
        & (data[["open", "high", "low", "close"]] > 0).all(axis=1)
        & (data["high"] >= data[["open", "close", "low"]].max(axis=1))
        & (data["low"] <= data[["open", "close", "high"]].min(axis=1))
    )
    data["gap_days"] = data["date"].diff().dt.days
    data["price_floor_period"] = data["date"].between(
        PRICE_FLOOR_START, PRICE_FLOOR_END
    )

    # Keep source rows for auditability. Invalid OHLC rows remain in the file,
    # but close is nulled so downstream return features cannot use them.
    data.loc[~data["ohlc_valid"], "close"] = np.nan
    data.loc[data["price_floor_period"], "close"] = np.nan
    data.loc[data["gap_days"] > 5, "close"] = np.nan

    return data


def main():
    parser = argparse.ArgumentParser()
    # Resolve defaults from the repository root, not the shell's current
    # working directory. This works with both `python data/process.py` and
    # `python -m data.process`, including when launched from another folder.
    repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--input",
        default=str(repo_root / "data" / "scstrade_historical_indices.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(repo_root / "data" / "processed" / "ohlcv_clean.csv"),
    )
    args = parser.parse_args()

    raw = load_raw(args.input)
    processed = process_ohlcv(raw)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output, index=False)

    print(f"Rows: {len(processed):,}")
    print(f"Valid OHLC rows: {int(processed['ohlc_valid'].sum()):,}")
    print(f"Price-floor rows excluded from features: {int(processed['price_floor_period'].sum()):,}")
    print(f"Saved processed OHLCV to: {output}")


if __name__ == "__main__":
    main()
