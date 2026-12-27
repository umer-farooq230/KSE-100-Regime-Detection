"""Set B: Set A + macro features from the Global Macro Database (Pakistan, yearly).

Input:  data/GMD.xlsx, data/processed/set_a_returns.csv (for the trading calendar)
Output: data/processed/set_b_macro.csv   (date + macro features, one row per trading day)

Yearly numbers are not known during their own year, so each year's value is only used
from PUBLICATION_LAG_MONTHS after that year ends (default: from 1 July of the next year).
GMD rows flagged as forecasts (2026 onwards) are never used. GMD is a revised, hindsight
compilation, so this is still slightly optimistic about what was known in real time.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

PUBLICATION_LAG_MONTHS = 6
LAST_ACTUAL_YEAR = 2025
MACRO_COLUMNS = ["macro_inflation", "macro_rupee_depreciation", "macro_real_exchange_rate",
                 "macro_current_account", "macro_gdp_growth", "macro_money_growth"]


def yearly_macro(gmd: pd.DataFrame) -> pd.DataFrame:
    gmd = gmd[gmd["year"].notna()].copy()
    gmd["year"] = gmd["year"].astype(int)
    gmd = gmd[gmd["year"] <= LAST_ACTUAL_YEAR].set_index("year").sort_index()
    return pd.DataFrame({
        "macro_inflation": gmd["infl"],                              # % per year
        "macro_rupee_depreciation": gmd["USDfx"].pct_change() * 100,  # % rise in PKR per USD
        "macro_real_exchange_rate": gmd["REER"],                     # index, higher = stronger rupee
        "macro_current_account": gmd["CA_GDP"],                      # % of GDP
        "macro_gdp_growth": gmd["rGDP"].pct_change() * 100,
        "macro_money_growth": gmd["M2"].pct_change() * 100,
    })


def build_macro_features(gmd: pd.DataFrame, dates: pd.Series, lag_months: int = PUBLICATION_LAG_MONTHS) -> pd.DataFrame:
    yearly = yearly_macro(gmd)
    # first trading day each year's value may be used
    available = pd.to_datetime((yearly.index + 1).astype(str) + "-01-01") + pd.DateOffset(months=lag_months)
    yearly = yearly.set_axis(available.to_numpy()).rename_axis("date").reset_index()
    days = pd.DataFrame({"date": pd.to_datetime(dates).sort_values().unique()})
    return pd.merge_asof(days, yearly, on="date", direction="backward")  # latest value already published


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--gmd", default=str(root / "data/GMD.xlsx"))
    parser.add_argument("--calendar", default=str(root / "data/processed/set_a_returns.csv"))
    parser.add_argument("--output", default=str(root / "data/processed/set_b_macro.csv"))
    parser.add_argument("--lag-months", type=int, default=PUBLICATION_LAG_MONTHS)
    args = parser.parse_args()

    dates = pd.read_csv(args.calendar, parse_dates=["date"])["date"]
    features = build_macro_features(pd.read_excel(args.gmd), dates, args.lag_months)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False)
    print(f"Macro features: {len(features):,} days; "
          f"first day with all values: {features.dropna()['date'].min().date()}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
