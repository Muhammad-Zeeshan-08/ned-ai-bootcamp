"""
Week 3, Day 2, Chapter 6: Unsupervised Learning & K-Means Clustering (15 Shoppers)
==================================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day2/06_kmeans_clustering/01_kmeans_basics.py

WHAT WE ARE TRYING TO DO HERE:
- Unsupervised learning has NO target column `y`: we discover natural groups from measurements.
- Use a small 15-shopper table (`monthly_spend_pkr`, `orders_90d`) you can inspect completely!
- Demo 1: Prove why scaling is CRITICAL for K-Means (rupees drown out order counts without scaling).
- Demo 2: Choose `k` using Elbow (inertia) and Silhouette score (-1 to +1).
- Demo 3: Profile discovered clusters back in ORIGINAL units (PKR & orders) with cautious interpretation.
"""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 15 fictional online shoppers (NO label column y!)
SHOPPERS = pd.DataFrame([
    {"shopper": "S01", "monthly_spend_pkr": 2500,  "orders_90d": 2},
    {"shopper": "S02", "monthly_spend_pkr": 3000,  "orders_90d": 3},
    {"shopper": "S03", "monthly_spend_pkr": 2800,  "orders_90d": 2},
    {"shopper": "S04", "monthly_spend_pkr": 3500,  "orders_90d": 4},
    {"shopper": "S05", "monthly_spend_pkr": 2200,  "orders_90d": 1},
    {"shopper": "S06", "monthly_spend_pkr": 12000, "orders_90d": 14},
    {"shopper": "S07", "monthly_spend_pkr": 13500, "orders_90d": 16},
    {"shopper": "S08", "monthly_spend_pkr": 11500, "orders_90d": 12},
    {"shopper": "S09", "monthly_spend_pkr": 14000, "orders_90d": 15},
    {"shopper": "S10", "monthly_spend_pkr": 12800, "orders_90d": 13},
    {"shopper": "S11", "monthly_spend_pkr": 28000, "orders_90d": 6},
    {"shopper": "S12", "monthly_spend_pkr": 31000, "orders_90d": 5},
    {"shopper": "S13", "monthly_spend_pkr": 26500, "orders_90d": 7},
    {"shopper": "S14", "monthly_spend_pkr": 29500, "orders_90d": 6},
    {"shopper": "S15", "monthly_spend_pkr": 33000, "orders_90d": 4},
])
FEATURES = ["monthly_spend_pkr", "orders_90d"]


def demo_1_scaling_matters_for_kmeans() -> None:
    """Compare K-Means on raw PKR vs StandardScaler so students see why scaling matters."""
    print("=== Demo 1: Why Scaling Matters for K-Means ===")
    X = SHOPPERS[FEATURES]

    raw_labels = KMeans(n_clusters=3, random_state=42, n_init="auto").fit_predict(X)
    scaled_pipe = Pipeline([
        ("scale", StandardScaler()),
        ("kmeans", KMeans(n_clusters=3, random_state=42, n_init="auto")),
    ])
    scaled_labels = scaled_pipe.fit_predict(X)

    print("Raw PKR clusters:    ", raw_labels.tolist())
    print("Scaled clusters:     ", scaled_labels.tolist())
    print("Note: Without scaling, PKR (~30,000) completely dominates orders_90d (~15) in Euclidean distance.")


def demo_2_elbow_and_silhouette() -> None:
    """Test k=2..5 and print both Inertia (elbow) and Silhouette score."""
    print("=== Demo 2: Choosing k with Elbow (Inertia) & Silhouette Score ===")
    X_scaled = StandardScaler().fit_transform(SHOPPERS[FEATURES])

    for k in [2, 3, 4, 5]:
        km = KMeans(n_clusters=k, random_state=42, n_init="auto").fit(X_scaled)
        sil = silhouette_score(X_scaled, km.labels_)
        print(f"  k={k} -> inertia={km.inertia_:6.2f} (lower = tighter) | silhouette={sil:.2f} (closer to 1 = cleaner)")


def demo_3_interpret_clusters_in_original_units() -> None:
    """Fit k=3 inside a Pipeline and summarize each segment in original PKR & order units."""
    print("=== Demo 3: Profile Clusters in Original Units (Cautious Interpretation) ===")
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("kmeans", KMeans(n_clusters=3, random_state=42, n_init="auto")),
    ])
    profiled = SHOPPERS.copy()
    profiled["cluster"] = pipe.fit_predict(SHOPPERS[FEATURES])

    summary = profiled.groupby("cluster")[FEATURES].mean().round(0)
    summary["count"] = profiled.groupby("cluster").size()
    print(summary.to_string())
    print("\nCaveat: Cluster numbers (0, 1, 2) are arbitrary labels, not rankings or ground truth.")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_scaling_matters_for_kmeans()
    # demo_2_elbow_and_silhouette()
    # demo_3_interpret_clusters_in_original_units()


if __name__ == "__main__":
    main()
