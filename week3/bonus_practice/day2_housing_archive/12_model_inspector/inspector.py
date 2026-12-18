"""Audit the Chapter 11 price model on a separate set of fictional listings."""
import hashlib
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "11_model_inference"
AUDIT = ROOT / "data/audit.csv"
FILE = ROOT / "artifacts/inspector-v1.joblib"
FEATURES = ["sqft", "bedrooms", "area"]
REPEATS = 10


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def versions():
    return {"Python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "NumPy": np.__version__, "pandas": pd.__version__, "Joblib": joblib.__version__}


def prepare(path=FILE):
    # Reuse the exact Chapter 11 recipe. No audit prices enter training.
    sys.path.insert(0, str(PREVIOUS))
    from housing import train, DATA

    path.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump({"pipeline": train(), "training": fingerprint(DATA / "homes.csv"),
                 "recipe": fingerprint(PREVIOUS / "housing.py"), "versions": versions()}, path)


def inspect_rows(model, homes):
    rows = homes.copy()
    rows["estimate_m"] = model.predict(rows[FEATURES])
    rows["miss_m"] = (rows.price_m - rows.estimate_m).abs()
    return rows


def by_area(rows):
    return rows.groupby("area").agg(homes=("miss_m", "size"), mae_m=("miss_m", "mean"))


def importance(model, homes, seed):
    # Negative MAE is a score where higher is better. A drop of 2 means
    # that shuffling this input added 2 million PKR to the average miss.
    result = permutation_importance(model, homes[FEATURES], homes.price_m,
                                    scoring="neg_mean_absolute_error",
                                    n_repeats=REPEATS, random_state=seed)
    return pd.DataFrame({"extra_mae_m": result.importances_mean,
                         "shuffle_sd_m": result.importances_std}, index=FEATURES)


def monitor(rows, larger=False, shift=0):
    # Reweight the stream by repeating large listings, without changing the model.
    now = rows.copy()
    if larger:
        large = rows[rows.sqft >= 1200]
        now = pd.concat([rows, large, large], ignore_index=True)
    now["price_m"] += shift
    now["miss_m"] = (now.price_m - now.estimate_m).abs()

    def summarize(frame):
        return [len(frame), 100 * (frame.sqft >= 1200).mean(), frame.miss_m.mean()]

    return pd.DataFrame([summarize(rows), summarize(now)], index=["Reference", "Simulation"],
                        columns=["listings", "large_pct", "mae_m"])


def card(bundle, rows, scores, seed, audit_hash):
    groups = by_area(rows)
    lines = [
        "# Model card · Inspector v1",
        "## Purpose and data",
        "Teach price estimation on fictional Karachi flats. Never use for valuations or lending.",
        "Chapter 11 recipe · 36 training homes · fill gaps, Min-Max scale numbers, encode area, average 3 neighbours.",
        "Inputs are square feet, bedrooms and area. Output is an estimated price in millions of PKR.",
        "## Independent audit",
        f"{len(rows)} new fictional homes · mean absolute error (MAE) {rows.miss_m.mean():.3f} million PKR.",
        *[f"- {area} · {int(row.homes)} homes · MAE {row.mae_m:.3f} million PKR"
          for area, row in groups.iterrows()],
        "## Feature importance",
        f"Increase in MAE after shuffling one column {REPEATS} times with seed {seed}, in millions of PKR.",
        *[f"- {field} · {row.extra_mae_m:+.3f} (shuffle standard deviation {row.shuffle_sd_m:.3f})"
          for field, row in scores.iterrows()],
        "## Limits and monitoring",
        "Four examples per area cannot establish fairness. Correlated inputs can hide importance.",
        "Shuffle effects measure reliance, not cause. The simulated batches are excluded from these results.",
        "Track the share of homes at least 1,200 sq ft. Recheck errors by area once prices arrive.",
        "Investigate gaps and collect more representative examples before changing the model.",
        "## Reproduction",
        "Run 01_prepare.py then 02_audit.py --seed " + str(seed) + " in the Chapter 12 folder.",
        f"- Training CSV SHA-256 · {bundle['training']}",
        f"- Training code SHA-256 · {bundle['recipe']}",
        f"- Audit CSV SHA-256 · {audit_hash}",
        f"- Training versions · {bundle['versions']}",
        f"- Audit versions · {versions()}",
    ]
    return "\n\n".join(lines) + "\n"
