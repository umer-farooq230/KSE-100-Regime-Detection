"""Exploratory analysis for the SCSTrade KSE-100 OHLCV file.

Run from the repository root:
    python eda.py --input data/scstrade_historical_indices.csv
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FLOOR_START, FLOOR_END = "2008-08-28", "2008-12-15"
ASYMMETRIC_START, ASYMMETRIC_END = "2008-06-23", "2008-08-27"


def load_ohlcv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().title() for c in df.columns]
    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in ["Open", "High", "Low", "Close", "Volume", "Change"]:
        if col in df:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", "", regex=False),
                errors="coerce",
            )
    return df.sort_values("Date").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/scstrade_historical_indices.csv")
    parser.add_argument("--output", default="results/eda")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = load_ohlcv(args.input)

    duplicate_dates = int(df["Date"].duplicated().sum())
    weekend_rows = int((df["Date"].dt.dayofweek >= 5).sum())
    gaps = df["Date"].diff().dt.days
    bad_ohlc = (
        (df["High"] < df[["Open", "Close", "Low"]].max(axis=1))
        | (df["Low"] > df[["Open", "Close", "High"]].min(axis=1))
        | (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
    )
    df["log_return"] = np.log(df["Close"] / df["Close"].shift())
    df["volatility_20"] = df["log_return"].rolling(20).std()
    df["volatility_60"] = df["log_return"].rolling(60).std()
    df["gap_days"] = gaps
    df["ohlc_anomaly"] = bad_ohlc
    df["price_floor_window"] = df["Date"].between(FLOOR_START, FLOOR_END)
    df["asymmetric_limit_window"] = df["Date"].between(ASYMMETRIC_START, ASYMMETRIC_END)

    summary = pd.Series({
        "rows": len(df),
        "date_start": df["Date"].min(),
        "date_end": df["Date"].max(),
        "duplicate_dates": duplicate_dates,
        "missing_values_total": int(df.isna().sum().sum()),
        "weekend_rows": weekend_rows,
        "ohlc_anomaly_rows": int(bad_ohlc.sum()),
        "zero_volume_rows": int((df["Volume"] == 0).sum()),
        "gaps_over_5_calendar_days": int((gaps > 5).sum()),
        "largest_calendar_gap_days": gaps.max(),
        "price_floor_window_rows": int(df["price_floor_window"].sum()),
        "asymmetric_limit_window_rows": int(df["asymmetric_limit_window"].sum()),
    })
    summary.to_csv(out / "data_quality_summary.csv", header=["value"])
    print(summary.to_string())

    # Price history and daily log returns.
    fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax[0].plot(df["Date"], df["Close"], lw=0.8)
    ax[0].set(title="KSE-100 close", ylabel="Index points")
    ax[1].plot(df["Date"], df["log_return"], lw=0.45)
    ax[1].axhline(0, color="black", lw=0.6)
    ax[1].set(title="Daily log returns", ylabel="Log return")
    fig.tight_layout()
    fig.savefig(out / "price_and_returns.png", dpi=160)
    plt.close(fig)

    # Volatility clustering: rolling standard deviation and absolute returns.
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["Date"], df["volatility_20"], lw=0.8, label="20-day volatility")
    ax.set(title="Rolling volatility", ylabel="Daily return standard deviation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "rolling_volatility.png", dpi=160)
    plt.close(fig)

    clean_returns = df["log_return"].dropna()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(clean_returns, bins=90, density=True)
    ax.set(title="Distribution of daily log returns", xlabel="Log return", ylabel="Density")
    fig.tight_layout()
    fig.savefig(out / "return_distribution.png", dpi=160)
    plt.close(fig)

    abs_returns = clean_returns.abs()
    acf = [abs_returns.autocorr(lag=lag) for lag in range(1, 41)]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(1, 41), acf)
    ax.axhline(0, color="black", lw=0.6)
    ax.set(title="Autocorrelation of absolute returns",
           xlabel="Trading-day lag", ylabel="Autocorrelation")
    fig.tight_layout()
    fig.savefig(out / "absolute_return_acf.png", dpi=160)
    plt.close(fig)

    # The two known 2008 distortions are highlighted, not silently repaired.
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["Date"], df["log_return"], lw=0.5)
    ax.axvspan(pd.Timestamp(ASYMMETRIC_START), pd.Timestamp(ASYMMETRIC_END),
               alpha=0.18, label="Asymmetric circuit-breaker window")
    ax.axvspan(pd.Timestamp(FLOOR_START), pd.Timestamp(FLOOR_END),
               alpha=0.18, label="Price-floor window (excluded from HMM fit)")
    ax.set(title="2008 data-quality windows", ylabel="Daily log return")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "2008_market_constraints.png", dpi=160)
    plt.close(fig)

    print(f"\nEDA outputs saved to: {out.resolve()}")
    print("Interpretation: HMMs are useful only if hidden states separate observable return/volatility behaviour and persist in sensible runs.")
    print("They stop adding useful structure when extra states mostly split the same distribution, produce near-identical state profiles, or create rapid label switching.")
    print("Use the HMM state-profile and timeline plots produced by process.py to check those conditions; a lower in-sample likelihood alone is not evidence of useful regimes.")


if __name__ == "__main__":
    main()
