"""ShopperIQ groups anonymous customer summaries for one 90-day period."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "data/shoppers.csv"
FEATURES = ["days_since_order", "orders", "spend_pkr"]
COLUMNS = ["shopper_id", *FEATURES]


def validate(frame):
    missing = [name for name in COLUMNS if name not in frame]
    if missing:
        raise ValueError("Missing columns " + ", ".join(missing))
    data = frame[COLUMNS].copy().reset_index(drop=True)
    ids = data.shopper_id.astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Use one row per shopper with a unique, nonempty ID.")
    data["shopper_id"] = ids
    for name in FEATURES:
        data[name] = pd.to_numeric(data[name], errors="coerce")
        if not np.isfinite(data[name]).all() or (data[name] < 0).any():
            raise ValueError(f"{name} needs a finite, nonnegative number on every row.")
    if (data.orders < 1).any() or (data.days_since_order > 89).any():
        raise ValueError("Include shoppers with at least one order in the last 90 days (day 0 to 89).")
    if (data[["orders", "days_since_order"]] % 1 != 0).any().any():
        raise ValueError("Use whole numbers for orders and days.")
    if len(data) < 3 or len(data[FEATURES].drop_duplicates()) < 2:
        raise ValueError("Use at least three shoppers and two distinct shopping patterns.")
    return data


def max_groups(data):
    # Silhouette needs fewer groups than shoppers. Equal rows cannot be separated.
    return min(8, len(data) - 1, len(data[FEATURES].drop_duplicates()))


def fit(data, k, scaled=True):
    if not 1 <= k <= max_groups(data):
        raise ValueError("Choose K within the available group range.")
    X = data[FEATURES].to_numpy(dtype=float)
    if scaled:
        X = StandardScaler().fit_transform(X)
    # Try ten starts and retain the one with the lowest squared distance total.
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(X)
    if len(np.unique(labels)) != k:
        raise ValueError("Too few distinct centres. Try a smaller K.")
    # Number groups by increasing average spend for display only.
    raw = data.assign(segment=labels)
    order = raw.groupby("segment").spend_pkr.mean().sort_values().index
    groups = {key: f"Group {i}" for i, key in enumerate(order, 1)}
    tagged = data.assign(segment=[groups[key] for key in labels])
    # Report interpretable means in the original units even after scaling.
    summary = tagged.groupby("segment")[FEATURES].mean()
    summary.insert(0, "shoppers", tagged.groupby("segment").size())
    # Bound the work for uploaded files. Include a member of every group.
    quality = None
    if k > 1:
        indices = np.arange(len(X))
        if len(indices) > 1500:
            mandatory = np.unique(labels, return_index=True)[1]
            remaining = np.setdiff1d(indices, mandatory)
            chosen = np.random.default_rng(42).choice(remaining, 1500 - k, replace=False)
            indices = np.r_[mandatory, chosen]
        quality = silhouette_score(X[indices], labels[indices])
    return tagged, summary, model.inertia_, quality


def diagnostics(data, scaled=True):
    scores = []
    for k in range(1, max_groups(data) + 1):
        _, _, inertia, silhouette = fit(data, k, scaled)
        scores.append({"K": k, "inertia": inertia, "silhouette": silhouette})
    return pd.DataFrame(scores)
