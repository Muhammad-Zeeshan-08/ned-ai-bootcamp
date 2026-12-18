"""
Week 3, Day 2, Chapter 7: Permutation Importance, Fairness, Privacy & Drift
=========================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day2/07_inference_and_responsible_ml/02_responsible_ml_audit.py

WHAT WE ARE TRYING TO DO HERE:
- Demo 1: Permutation Feature Importance (shuffle one column at a time and measure score drop).
- Demo 2: Subgroup Fairness Audit (check error rates by area/group, NOT just overall accuracy)
  + Privacy hygiene (drop PII like customer_name, phone, CNIC before training).
- Demo 3: Input Drift vs Performance Drift + When NOT to use ML (use deterministic rules!).
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import recall_score

# Tiny 12-row audit table across two zones (Zone A vs Zone B)
AUDIT_DATA = pd.DataFrame([
    {"customer_phone": "0300-111", "zone": "North", "distance_km": 2.0, "is_rainy": 0, "actual_late": 0, "pred_late": 0},
    {"customer_phone": "0300-112", "zone": "North", "distance_km": 3.5, "is_rainy": 0, "actual_late": 0, "pred_late": 0},
    {"customer_phone": "0300-113", "zone": "North", "distance_km": 6.0, "is_rainy": 1, "actual_late": 1, "pred_late": 1},
    {"customer_phone": "0300-114", "zone": "North", "distance_km": 7.5, "is_rainy": 1, "actual_late": 1, "pred_late": 1},
    {"customer_phone": "0300-115", "zone": "North", "distance_km": 2.5, "is_rainy": 0, "actual_late": 0, "pred_late": 0},
    {"customer_phone": "0300-116", "zone": "North", "distance_km": 8.0, "is_rainy": 1, "actual_late": 1, "pred_late": 1},
    {"customer_phone": "0300-201", "zone": "South", "distance_km": 2.0, "is_rainy": 0, "actual_late": 0, "pred_late": 0},
    {"customer_phone": "0300-202", "zone": "South", "distance_km": 3.0, "is_rainy": 0, "actual_late": 0, "pred_late": 0},
    {"customer_phone": "0300-203", "zone": "South", "distance_km": 5.5, "is_rainy": 1, "actual_late": 1, "pred_late": 0},
    {"customer_phone": "0300-204", "zone": "South", "distance_km": 6.5, "is_rainy": 1, "actual_late": 1, "pred_late": 0},
    {"customer_phone": "0300-205", "zone": "South", "distance_km": 7.0, "is_rainy": 1, "actual_late": 1, "pred_late": 1},
    {"customer_phone": "0300-206", "zone": "South", "distance_km": 2.8, "is_rainy": 0, "actual_late": 0, "pred_late": 0},
])


def demo_1_permutation_importance() -> None:
    """Measure how much validation accuracy drops when each feature is randomly shuffled."""
    print("=== Demo 1: Permutation Feature Importance (With Caveat) ===")
    features = ["distance_km", "is_rainy"]
    X = AUDIT_DATA[features]
    y = AUDIT_DATA["actual_late"]

    model = RandomForestClassifier(n_estimators=50, random_state=42).fit(X, y)
    imp = permutation_importance(model, X, y, n_repeats=10, random_state=42)
    for col, mean_drop in zip(features, imp.importances_mean):
        print(f"  Shuffling {col:<12} -> average score drop = {mean_drop:.3f}")
    print("Caveat: Importance shows what the model RELIED on, not real-world causation.")


def demo_2_subgroup_fairness_and_pii() -> None:
    """Check Recall per zone (North vs South) and demonstrate dropping PII columns."""
    print("=== Demo 2: Subgroup Fairness Check & Privacy (Drop PII) ===")

    # Privacy check: always drop personal identifiers before training!
    safe_cols = [c for c in AUDIT_DATA.columns if c != "customer_phone"]
    print("Dropped PII column 'customer_phone'. Safe columns:", safe_cols)

    overall_recall = recall_score(AUDIT_DATA["actual_late"], AUDIT_DATA["pred_late"])
    print(f"\nOverall Recall: {overall_recall:.0%}")
    for zone, group in AUDIT_DATA.groupby("zone"):
        z_recall = recall_score(group["actual_late"], group["pred_late"])
        print(f"  Zone {zone:<6} -> Recall = {z_recall:.0%} (n={len(group)} orders)")
    print("Notice: Overall recall (67%) hid a huge gap between North (100%) and South (33%)!")


def demo_3_drift_and_when_not_to_use_ml() -> None:
    """Contrast Input Drift vs Performance Drift and list when deterministic rules beat ML."""
    print("=== Demo 3: Data Drift vs Performance Drift & When NOT to Use ML ===")
    print("1) Input (Data) Drift:        Live inputs shift (e.g., monsoon doubles rain orders). Detectable IMMEDIATELY.")
    print("2) Performance Drift:         Actual errors rise over time. Requires waiting for DELAYED true labels.")
    print("\nWhen NOT to use ML (use plain Python if/else instead):")
    print("  - Delivery fee = distance_km * PKR 50 (exact business policy)")
    print("  - Age >= 18 verification or tax bracket calculation (deterministic rules)")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_permutation_importance()
    # demo_2_subgroup_fairness_and_pii()
    # demo_3_drift_and_when_not_to_use_ml()


if __name__ == "__main__":
    main()
