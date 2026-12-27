"""Score detectors against the HMM answer key: delay, false alarms, misses, per-regime F1.

Input:  data/processed/set_a_predictions.csv   (from src/models.py)
Output: results/set_a/detector_scores.csv          every config, confirmation length and duration rule
        results/set_a/delay_at_fixed_false_alarms.csv   the headline table
        results/set_a/detector_comparison.png

Definitions (trading days; all scored inside one test year, never across a data hole):
  change     the answer key enters a regime that then lasts >= MIN_DURATION days
  alarm      the detector's confirmed regime switches (confirmed = new regime held for k days in a row)
  delay      days from a change to the first day the confirmed regime equals the new regime
             (0 if it is already there); searched for at most HORIZON days, or until the next change
  miss       a change never matched inside that window
  false alarm  an alarm into a regime with no change into it within [-EARLY, +HORIZON] days
The confirmation length k is the knob: longer k means fewer false alarms and later detection.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REGIMES = ["calm", "neutral", "violent"]
CONFIRM_DAYS = range(1, 11)
MIN_DURATIONS = (3, 5, 10)
MAIN_DURATION = 5
HORIZON, EARLY, GAP_DAYS = 21, 3, 14
TARGET_FA = 1.0  # false alarms per 100 trading days
COLORS = {"logreg": "#257de0", "random_forest": "#f47230", "gradient_boosting": "#00b894",
          "knn": "#f2a600", "vol_rule": "#ee7fac", "hmm_expanding": "#6a4ce2", "hmm_rolling": "#008a17"}


def sequences(df, name):
    """Contiguous (test year, no data hole) stretches of truth and one detector's predictions."""
    seg = (df["date"].diff().dt.days > GAP_DAYS).cumsum()
    for _, g in df.groupby([df["date"].dt.year, seg]):
        if g[name].notna().all():
            yield g["truth"].to_numpy(int), g[name].to_numpy(int)


def changes(truth, min_duration):
    start = np.flatnonzero(np.diff(truth)) + 1
    length = np.diff(np.append(start, len(truth)))
    keep = length >= min_duration
    return start[keep], truth[start[keep]]


def confirmed(pred, run, k):
    """Regime held for k days in a row; otherwise keep the previous confirmed regime."""
    ok = run >= k
    return pred[np.maximum.accumulate(np.where(ok, np.arange(len(pred)), 0))]


def score_sequence(truth, conf, min_duration):
    ev_t, ev_r = changes(truth, min_duration)
    delays = []
    for i, (c, r) in enumerate(zip(ev_t, ev_r)):
        end = min(c + HORIZON, ev_t[i + 1] if i + 1 < len(ev_t) else len(truth))
        hit = np.flatnonzero(conf[c:end] == r)
        delays.append(hit[0] if hit.size else np.nan)
    alarms = np.flatnonzero(np.diff(conf)) + 1
    false = sum(not any(conf[a] == r and c - EARLY <= a <= c + HORIZON for c, r in zip(ev_t, ev_r))
                for a in alarms)
    return ev_r, np.array(delays), false


def score_config(df, name, ks=CONFIRM_DAYS, durations=MIN_DURATIONS):
    rows = []
    for k in ks:
        for md in durations:
            regimes, delays, false, days = [], [], 0, 0
            for truth, pred in sequences(df, name):
                run = np.ones(len(pred), int)
                for t in range(1, len(pred)):
                    run[t] = run[t - 1] + 1 if pred[t] == pred[t - 1] else 1
                r, d, f = score_sequence(truth, confirmed(pred, run, k), md)
                regimes.append(r), delays.append(d)
                false, days = false + f, days + len(truth)
            regimes, delays = np.concatenate(regimes), np.concatenate(delays)
            row = {"k": k, "min_duration": md, "changes": len(delays), "miss_rate": np.isnan(delays).mean(),
                   "median_delay": np.nanmedian(delays), "false_alarms_per_100d": 100 * false / days}
            for i, regime in enumerate(REGIMES):
                d = delays[regimes == i]
                row[f"median_delay_{regime}"] = np.nanmedian(d) if (~np.isnan(d)).any() else np.nan
                row[f"miss_rate_{regime}"] = np.isnan(d).mean() if len(d) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def daily_f1(df, name):
    """Daily agreement with the answer key. Regimes absent from the truth (short windows) are left out."""
    ok = df[name].notna()
    truth, pred = df.loc[ok, "truth"].astype(int), df.loc[ok, name].astype(int)
    scores = f1_score(truth, pred, labels=[0, 1, 2], average=None, zero_division=0)
    present = np.isin([0, 1, 2], truth)
    return {"macro_f1": scores[present].mean(), **{f"f1_{r}": s if p else np.nan for r, s, p in zip(REGIMES, scores, present)}}


def fixed_false_alarm_table(scores):
    """Per detector and label budget: the smallest k whose false-alarm rate is within the target."""
    mean = scores.groupby(["model", "labels", "k", "min_duration"]).mean(numeric_only=True).reset_index()
    rows = []
    for (model, labels, md), g in mean.groupby(["model", "labels", "min_duration"]):
        ok = g[g["false_alarms_per_100d"] <= TARGET_FA].sort_values("k")
        best = ok.iloc[0] if len(ok) else None
        rows.append({"model": model, "labels": labels, "min_duration": md,
                     "k": np.nan if best is None else best["k"],
                     **({c: np.nan for c in ("median_delay", "miss_rate", "false_alarms_per_100d", "macro_f1")}
                        if best is None else best[["median_delay", "miss_rate", "false_alarms_per_100d", "macro_f1"]].to_dict())})
    return pd.DataFrame(rows)


def plot(scores, fixed, output):
    mean = scores[scores["min_duration"] == MAIN_DURATION].groupby(["model", "labels", "k"]).mean(numeric_only=True).reset_index()
    labels = sorted(mean.loc[mean["labels"] > 0, "labels"].unique())
    mid = labels[len(labels) // 2]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for model, color in COLORS.items():
        style = {"ls": "--"} if model.startswith("hmm") else {"marker": "o", "ms": 4}
        m = mean[mean["model"] == model]
        if model.startswith("hmm"):
            base = m[m["k"] == 1].iloc[0]
            ax[0].axhline(base["macro_f1"], color=color, lw=1.5, label=model, **style)
            g = m.sort_values("k")
        else:
            f1 = m[m["k"] == 1].sort_values("labels")
            ax[0].plot(f1["labels"], f1["macro_f1"], color=color, lw=1.5, label=model, **style)
            g = m[m["labels"] == mid].sort_values("k")
        ax[1].plot(g["false_alarms_per_100d"], g["median_delay"], color=color, lw=1.5, **style)
        ax[2].plot(g["false_alarms_per_100d"], g["miss_rate"], color=color, lw=1.5, **style)
    ax[0].set(xlabel="labelled days per regime", ylabel="macro-F1 vs HMM labels (raw daily)", xscale="log",
              xticks=labels, xticklabels=labels, title="Q1: how many labels are enough?")
    ax[0].minorticks_off()
    ax[1].set(xlabel="false alarms per 100 trading days", ylabel="median delay (days)",
              title=f"Q2: delay vs false alarms ({mid} labels/regime, k = 1..10)")
    ax[2].set(xlabel="false alarms per 100 trading days", ylabel="share of changes missed",
              title="Q2: misses vs false alarms")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color="#e6e6e6")
    ax[1].axvline(TARGET_FA, color="#999999", lw=0.8)
    ax[2].axvline(TARGET_FA, color="#999999", lw=0.8)
    ax[0].legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(root / "data/processed/set_a_predictions.csv"))
    parser.add_argument("--output", default=str(root / "results/set_a"))
    args = parser.parse_args()

    df = pd.read_csv(args.input, parse_dates=["date"])
    rows = []
    for name in df.columns.drop(["date", "truth"]):
        model, labels, seed = name.split("|")
        f1 = daily_f1(df, name)
        s = score_config(df, name).assign(model=model, labels=int(labels), seed=int(seed), **f1)
        rows.append(s)
    scores = pd.concat(rows, ignore_index=True)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "detector_scores.csv", index=False)
    fixed = fixed_false_alarm_table(scores)
    fixed.to_csv(out / "delay_at_fixed_false_alarms.csv", index=False)
    plot(scores, fixed, out / "detector_comparison.png")

    main_fixed = fixed[fixed["min_duration"] == MAIN_DURATION].drop(columns="min_duration")
    print(f"Median delay (days) at <= {TARGET_FA} false alarms per 100 days, changes lasting >= {MAIN_DURATION} days:")
    pd.set_option("display.width", 160)
    print(main_fixed.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
