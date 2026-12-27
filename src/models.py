"""Causal regime detectors trained on a few HMM-labelled days, walk-forward by year.

Input:  data/processed/set_a_labelled.csv      (from src/hmm_baseline.py)
Output: data/processed/set_a_predictions.csv   (one column per  model|labels_per_regime|seed)

For each test year, every detector sees only earlier data:
  - classifiers and the volatility rule learn from N labelled days per regime, drawn at random from the
    past (10 seeds), then label each test day from that day's own trailing features;
  - the two HMM baselines are refitted on the past with no labels, then filtered forward day by day.

Run:  python src/models.py             # development years
      python src/models.py --holdout   # last two years: run ONCE, after every setting is fixed

Macro comparison (Set B, see src/macro_comparison.py): add --macro data/processed/set_b_macro.csv to give
the classifiers the macro columns, and add --control for the same run without them. Both use only days that
have macro data, so they draw the same labelled days and differ in nothing but the macro columns.
"""
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logging.getLogger("hmmlearn").setLevel(logging.ERROR)

FEATURES = ["log_return", "volatility_5", "volatility_21", "volatility_63"]
LABELS_PER_REGIME = (5, 10, 20, 40)
SEEDS = range(10)
MIN_TRAIN_YEARS = 3
HOLDOUT_YEARS = 2
ROLLING_DAYS = 750   # B2b: HMM fitted on roughly the last three trading years
HMM_RESTARTS = 5
CONTEXT_DAYS = 21    # training days fed to the filter so it starts warm


def classifiers(seed):  # pure sklearn models, no deep learning (too little data)
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": RandomForestClassifier(100, min_samples_leaf=2, random_state=seed),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=seed),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
    }


def volatility_rule(sample, test):
    """B1: cut 21-day volatility halfway between the labelled days' regime medians."""
    medians = sample.groupby("regime_id")["volatility_21"].median().to_numpy()
    return np.digitize(test["volatility_21"], (medians[:-1] + medians[1:]) / 2)


def causal_hmm(train, test, rolling=None):
    """B2: HMM fitted on the past only; test days are filtered forward (never smoothed)."""
    fit = train.tail(rolling) if rolling else train
    scaler = StandardScaler().fit(fit[FEATURES])
    models = (GaussianHMM(3, covariance_type="diag", n_iter=500, tol=1e-4, min_covar=1e-5,
                          random_state=s).fit(scaler.transform(fit[FEATURES]))
              for s in range(HMM_RESTARTS))
    X_fit = scaler.transform(fit[FEATURES])
    model = max(models, key=lambda m: m.score(X_fit))
    rank = np.argsort(np.argsort(model.means_[:, FEATURES.index("volatility_21")]))  # state -> calm..violent

    context = train.tail(CONTEXT_DAYS)
    X = scaler.transform(pd.concat([context, test])[FEATURES])
    # posterior of the last day of a prefix uses data up to that day only
    probs = [model.predict_proba(X[: t + 1])[-1] for t in range(len(context), len(X))]
    return rank[np.argmax(probs, axis=1)]


def predict_block(train, test, features=FEATURES, baselines=True):
    out = {}
    if baselines:  # price-only references; identical with or without macro columns
        out = {"hmm_expanding|0|0": causal_hmm(train, test),
               "hmm_rolling|0|0": causal_hmm(train, test, ROLLING_DAYS)}
    counts = train["regime_id"].value_counts()
    for n in LABELS_PER_REGIME:
        if counts.min() < n:
            continue
        for seed in SEEDS:
            sample = train.groupby("regime_id").sample(n, random_state=seed)
            if baselines:
                out[f"vol_rule|{n}|{seed}"] = volatility_rule(sample, test)
            for name, model in classifiers(seed).items():
                out[f"{name}|{n}|{seed}"] = model.fit(sample[features], sample["regime_id"]).predict(test[features])
    return out


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(root / "data/processed/set_a_labelled.csv"))
    parser.add_argument("--output", default=None)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--macro", help="macro features CSV (features/set_b_macro.py)")
    parser.add_argument("--control", action="store_true", help="with --macro: same days, price features only")
    args = parser.parse_args()

    df = pd.read_csv(args.input, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    features, tag = FEATURES, "a"
    if args.macro:
        macro = pd.read_csv(args.macro, parse_dates=["date"])
        macro_cols = [c for c in macro.columns if c != "date"]
        df = df.merge(macro, on="date", how="left").dropna(subset=macro_cols).reset_index(drop=True)
        features = FEATURES if args.control else FEATURES + macro_cols
        tag = "b_control" if args.control else "b"
    cutoff = df["date"].max() - pd.DateOffset(years=HOLDOUT_YEARS)
    test_days = df[df["date"] > cutoff] if args.holdout else df[df["date"] <= cutoff]
    name = f"set_{tag}_predictions{'_holdout' if args.holdout else ''}.csv"
    output = Path(args.output or root / "data/processed" / name)

    blocks = []
    for year, test in test_days.groupby(test_days["date"].dt.year):
        train = df[df["date"] < test["date"].min()]
        if train.empty or train["date"].min() + pd.DateOffset(years=MIN_TRAIN_YEARS) > test["date"].min():
            continue
        block = pd.DataFrame({"date": test["date"].to_numpy(), "truth": test["regime_id"].to_numpy()})
        block = pd.concat([block, pd.DataFrame(predict_block(train, test, features, baselines=not args.macro))], axis=1)
        blocks.append(block)
        print(f"{year}: {len(test)} test days, trained on {len(train)}", flush=True)

    result = pd.concat(blocks, ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"{result.shape[1] - 2} detector configs x {len(result)} days -> {output}")


if __name__ == "__main__":
    main()
