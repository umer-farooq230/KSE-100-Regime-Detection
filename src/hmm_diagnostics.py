"""Why three regimes? Fit the HMM with 2 to 6 states and show where extra states stop adding value.

Input:  data/processed/set_a_returns.csv
Output: results/set_a/hmm_state_count.csv, results/set_a/hmm_state_count.png

Three signals, each on the same features and the same fitting rules as src/hmm_baseline.py:
  fit        BIC: how well the model explains the data after a penalty for complexity
  stability  median length of a regime in days (very short regimes are noise, not market moods)
  distinct   how far apart neighbouring regimes are in volatility, in units of their own spread
             (below about 1 the two regimes mostly overlap and one is just a slice of the other)
"""
import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from hmm_baseline import FEATURE_COLUMNS, HOLE_DAYS, N_RESTARTS

logging.getLogger("hmmlearn").setLevel(logging.ERROR)
STATE_COUNTS = range(2, 7)
CHOSEN = 3
BLUE, ORANGE = "#257de0", "#f47230"


def fit(X, lengths, k):
    fits = [GaussianHMM(k, covariance_type="diag", n_iter=500, tol=1e-4, min_covar=1e-5,
                        random_state=42 + i).fit(X, lengths) for i in range(N_RESTARTS)]
    return max(fits, key=lambda m: m.score(X, lengths))


def diagnose(features):
    data = features[features["feature_valid"]]
    X = StandardScaler().fit_transform(data[FEATURE_COLUMNS])
    jumps = data["date"].diff().dt.days.to_numpy()[1:] > HOLE_DAYS
    lengths = np.diff(np.flatnonzero(np.r_[True, jumps, True]))
    vol = data["volatility_21"].to_numpy()
    rows = []
    for k in STATE_COUNTS:
        model = fit(X, lengths, k)
        states = model.predict(X, lengths)
        n_params = (k - 1) + k * (k - 1) + 2 * k * X.shape[1]
        runs = pd.Series(states).groupby((pd.Series(states) != pd.Series(states).shift()).cumsum()).size()
        stats = pd.DataFrame({"state": states, "vol": vol}).groupby("state")["vol"].agg(["mean", "std"]).sort_values("mean")
        gap = np.diff(stats["mean"]) / np.sqrt((stats["std"].iloc[:-1].to_numpy() ** 2 + stats["std"].iloc[1:].to_numpy() ** 2) / 2)
        rows.append({"states": k, "bic": -2 * model.score(X, lengths) + n_params * np.log(len(X)),
                     "median_regime_days": runs.median(), "regimes": len(runs),
                     "min_neighbour_separation": gap.min(), "smallest_state_share": np.bincount(states).min() / len(states)})
    return pd.DataFrame(rows)


def plot(result, output):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    panels = [("bic", "Fit (BIC, lower is better)", "Keeps improving: no point where it says 'stop'"),
              ("median_regime_days", "Median regime length (days)", "Regimes get shorter and shorter"),
              ("min_neighbour_separation", "Separation of closest neighbouring regimes",
               "Regimes start to overlap (below 1)")]
    for a, (col, ylabel, title) in zip(ax, panels):
        a.plot(result["states"], result[col], "o-", color=BLUE)
        a.plot(CHOSEN, result.loc[result["states"] == CHOSEN, col].iloc[0], "o", color=ORANGE, ms=10, zorder=3)
        a.set(xlabel="number of regimes (states)", ylabel=ylabel, title=title, xticks=list(STATE_COUNTS))
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color="#e6e6e6")
    ax[2].axhline(1, color="#666666", lw=0.8, ls="--")
    ax[0].annotate("our choice: 3", (CHOSEN, result.loc[result["states"] == CHOSEN, "bic"].iloc[0]),
                   xytext=(10, 18), textcoords="offset points", color=ORANGE)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(root / "data/processed/set_a_returns.csv"))
    parser.add_argument("--output", default=str(root / "results/set_a"))
    args = parser.parse_args()
    result = diagnose(pd.read_csv(args.input, parse_dates=["date"]))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "hmm_state_count.csv", index=False)
    plot(result, out / "hmm_state_count.png")
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
