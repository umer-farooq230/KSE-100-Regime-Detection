"""Does macro data help? The same classifiers with and without macro features, year by year.

Input:  data/processed/set_b_predictions.csv          price + macro features   (src/models.py --macro)
        data/processed/set_b_control_predictions.csv  price features only, same days and labelled days
Output: results/set_b/macro_vs_price_by_year.csv   one row per model, labels, year (seeds averaged)
        results/set_b/macro_summary.csv            pooled over all years, with and without macro
        results/set_b/macro_comparison.png

Both runs are scored at the same confirmation length k per model and label budget: the smallest k that keeps
false alarms within the target on the price-only control, so the macro run cannot influence its own setting.
"""
import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import evaluate as E

warnings.filterwarnings("ignore", category=RuntimeWarning)  # median of an empty set of detected changes
PRICE, MACRO = "#257de0", "#f47230"


def configs(df):
    for name in df.columns.drop(["date", "truth"]):
        model, labels, seed = name.split("|")
        yield name, model, int(labels), int(seed)


def operating_k(control):
    """Smallest k per (model, labels) whose false-alarm rate is within target, chosen on the control run."""
    rows = [E.score_config(control, name, durations=(E.MAIN_DURATION,)).assign(model=m, labels=n)
            for name, m, n, _ in configs(control)]
    mean = pd.concat(rows).groupby(["model", "labels", "k"])["false_alarms_per_100d"].mean().reset_index()
    ok = mean[mean["false_alarms_per_100d"] <= E.TARGET_FA].groupby(["model", "labels"])["k"].min()
    return {key: int(ok.get(key, max(E.CONFIRM_DAYS))) for key in mean.set_index(["model", "labels"]).index}


def score(df, label, kmap):
    yearly, pooled = [], []
    for name, model, labels, seed in configs(df):
        k = kmap[(model, labels)]
        base = {"features": label, "model": model, "labels": labels, "seed": seed, "k": k}
        pooled.append({**base, **E.score_config(df, name, [k], (E.MAIN_DURATION,)).iloc[0].to_dict(), **E.daily_f1(df, name)})
        for year, d in df.groupby(df["date"].dt.year):
            yearly.append({**base, "year": year, **E.score_config(d, name, [k], (E.MAIN_DURATION,)).iloc[0].to_dict(),
                           **E.daily_f1(d, name)})
    return pd.DataFrame(yearly), pd.DataFrame(pooled)


def bootstrap_ci(values, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (n, len(values))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def summarise(yearly, pooled):
    keys = ["model", "labels"]
    avg = yearly.groupby(["features", "year", *keys])["macro_f1"].mean().unstack("features").reset_index()
    avg["delta"] = avg["price_macro"] - avg["price_only"]
    rows = []
    for (model, labels), g in avg.groupby(keys):
        lo, hi = bootstrap_ci(g["delta"].to_numpy())
        p = pooled[(pooled["model"] == model) & (pooled["labels"] == labels)].groupby("features").mean(numeric_only=True)
        row = {"model": model, "labels": labels, "k": int(p["k"].iloc[0]), "years": len(g),
               "years_macro_better": int((g["delta"] > 0).sum()),
               "agreement_gain": g["delta"].mean(), "gain_ci_low": lo, "gain_ci_high": hi}
        for col in ("macro_f1", "median_delay", "miss_rate", "false_alarms_per_100d"):
            row[f"{col}_price_only"], row[f"{col}_price_macro"] = p.loc["price_only", col], p.loc["price_macro", col]
        rows.append(row)
    return pd.DataFrame(rows)


def plot(yearly, labels, output):
    g = yearly[yearly["labels"] == labels].groupby(["features", "year"])["macro_f1"].mean().unstack("features")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].plot(g.index, g["price_only"], "o-", color=PRICE, label="prices only")
    ax[0].plot(g.index, g["price_macro"], "o-", color=MACRO, label="prices + macro")
    ax[0].set(title=f"Agreement with the HMM labels, by year ({labels} labelled days per regime)",
              ylabel="macro-F1 (1 = identical), averaged over models")
    ax[0].legend(frameon=False)
    delta = g["price_macro"] - g["price_only"]
    ax[1].bar(delta.index, delta, color=np.where(delta >= 0, MACRO, PRICE))
    ax[1].axhline(0, color="#666666", lw=0.8)
    ax[1].set(title="Change from adding macro data (orange = helped, blue = hurt)", ylabel="difference in macro-F1")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color="#e6e6e6")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--macro", default=str(root / "data/processed/set_b_predictions.csv"))
    parser.add_argument("--control", default=str(root / "data/processed/set_b_control_predictions.csv"))
    parser.add_argument("--output", default=str(root / "results/set_b"))
    args = parser.parse_args()

    with_macro = pd.read_csv(args.macro, parse_dates=["date"])
    control = pd.read_csv(args.control, parse_dates=["date"])
    assert with_macro[["date", "truth"]].equals(control[["date", "truth"]]), "runs must cover the same days"

    kmap = operating_k(control)
    y0, p0 = score(control, "price_only", kmap)
    y1, p1 = score(with_macro, "price_macro", kmap)
    yearly, pooled = pd.concat([y0, y1], ignore_index=True), pd.concat([p0, p1], ignore_index=True)
    summary = summarise(yearly, pooled)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (yearly.groupby(["features", "year", "model", "labels"]).mean(numeric_only=True).drop(columns="seed")
     .reset_index().to_csv(out / "macro_vs_price_by_year.csv", index=False))
    summary.to_csv(out / "macro_summary.csv", index=False)
    plot(yearly, 20, out / "macro_comparison.png")

    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
