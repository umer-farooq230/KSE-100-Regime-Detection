"""Fit the Set A full-history Gaussian HMM baseline.

This produces hindsight regime labels for use as research ground truth. It is
not a live/causal regime detector.

Input:  data/processed/set_a_returns.csv
Output: results/set_a/
"""
from pathlib import Path
import argparse
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = ["log_return", "volatility_5", "volatility_21", "volatility_63"]
REGIME_NAMES = ["calm", "neutral", "violent"]
N_RESTARTS = 10   # keep the best-likelihood fit: a single EM run can end in a worse optimum
HOLE_DAYS = 14    # a longer calendar gap between usable rows (the 2008 price floor) starts a new sequence


def fit_hmm(features: pd.DataFrame, random_state: int = 42):
    valid = features["feature_valid"].fillna(False)
    X = features.loc[valid, FEATURE_COLUMNS].to_numpy(dtype=float)
    if len(X) < 100:
        raise ValueError(f"Only {len(X)} valid rows; not enough observations for HMM.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Never let the HMM link days on either side of a data hole.
    jumps = features.loc[valid, "date"].diff().dt.days.to_numpy()[1:] > HOLE_DAYS
    lengths = np.diff(np.flatnonzero(np.r_[True, jumps, True]))

    fits = [
        GaussianHMM(n_components=3, covariance_type="diag", n_iter=500, tol=1e-4,
                    min_covar=1e-5, random_state=random_state + i).fit(X_scaled, lengths)
        for i in range(N_RESTARTS)
    ]
    model = max(fits, key=lambda m: m.score(X_scaled, lengths))
    states = model.predict(X_scaled, lengths)
    posterior = model.predict_proba(X_scaled, lengths)

    # Give arbitrary HMM state IDs stable economic names by mean 20-day volatility.
    mean_vol = pd.Series(
        features.loc[valid, "volatility_21"].to_numpy()
    ).groupby(states).mean()
    ordered_states = mean_vol.sort_values().index.tolist()
    state_to_regime = {
        state: REGIME_NAMES[rank] for rank, state in enumerate(ordered_states)
    }

    labelled = features.copy()
    labelled["hmm_state"] = pd.Series(pd.NA, index=labelled.index, dtype="Int64")
    labelled["hmm_regime"] = pd.NA
    labelled.loc[valid, "hmm_state"] = states
    labelled.loc[valid, "hmm_regime"] = [state_to_regime[s] for s in states]

    for state in range(3):
        labelled[f"posterior_state_{state}"] = np.nan
    labelled.loc[valid, [f"posterior_state_{i}" for i in range(3)]] = posterior

    return labelled, model, scaler, state_to_regime


def save_outputs(labelled, model, scaler, state_to_regime, output: Path, labelled_path: Path):
    output.mkdir(parents=True, exist_ok=True)
    labelled.to_csv(output / "hmm_ground_truth.csv", index=False)

    valid = labelled["hmm_regime"].notna()
    fitted = labelled.loc[valid]

    # Lean labelled table: the input for the models in src/models.py.
    lean = fitted[["date", "close", *FEATURE_COLUMNS, "hmm_regime"]].copy()
    lean["regime_id"] = lean["hmm_regime"].map({n: i for i, n in enumerate(REGIME_NAMES)})
    labelled_path.parent.mkdir(parents=True, exist_ok=True)
    lean.to_csv(labelled_path, index=False)
    profile = fitted.groupby("hmm_regime").agg(
        observations=("log_return", "size"),
        mean_return=("log_return", "mean"),
        return_std=("log_return", "std"),
        mean_volatility_21=("volatility_21", "mean"),
        median_volatility_21=("volatility_21", "median"),
    )
    profile.to_csv(output / "regime_profiles.csv")
    pd.DataFrame(
        model.transmat_,
        index=[f"state_{i}" for i in range(3)],
        columns=[f"state_{i}" for i in range(3)],
    ).to_csv(output / "transition_matrix.csv")

    fig, ax = plt.subplots(figsize=(14, 5))
    palette = {"calm": "tab:blue", "neutral": "tab:orange", "violent": "tab:red"}
    for regime, group in fitted.groupby("hmm_regime"):
        ax.scatter(group["date"], group["close"], s=5,
                   color=palette[regime], label=regime, alpha=0.8)
    ax.set(title="KSE-100: full-history HMM regimes (hindsight labels)",
           xlabel="Date", ylabel="Close")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "regime_timeline.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    fitted.boxplot(column="volatility_21", by="hmm_regime", ax=ax, grid=False)
    ax.set(title="21-day volatility by HMM regime",
           xlabel="HMM regime", ylabel="21-day volatility")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(output / "regime_volatility_profiles.png", dpi=160)
    plt.close(fig)

    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "feature_columns": FEATURE_COLUMNS,
            "state_to_regime": state_to_regime,
            "note": "Full-history Viterbi labels are hindsight-only ground truth.",
        },
        output / "hmm_model.joblib",
    )
    return profile


def main():
    parser = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--input", default=str(repo_root / "data/processed/set_a_returns.csv"))
    parser.add_argument("--output", default=str(repo_root / "results/set_a"))
    parser.add_argument("--labelled-output", default=str(repo_root / "data/processed/set_a_labelled.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    features = pd.read_csv(args.input, parse_dates=["date"])
    labelled, model, scaler, mapping = fit_hmm(features, args.seed)
    profile = save_outputs(labelled, model, scaler, mapping, Path(args.output), Path(args.labelled_output))
    print("HMM regime profile:")
    print(profile.round(6).to_string())
    print(f"Outputs saved to: {args.output}")
    print("Reminder: these full-history labels are a hindsight benchmark, not live predictions.")


if __name__ == "__main__":
    main()
