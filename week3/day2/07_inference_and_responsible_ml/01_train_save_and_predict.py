"""
Week 3, Day 2, Chapter 7: Save/Load Pipelines (joblib) & Pydantic Input Validation
==================================================================================
First-time setup (install packages once in your active .venv):
  pip install -r week3/requirements.txt

Run ONE focused demo at a time (uncomment the next demo inside main()):
  python week3/day2/07_inference_and_responsible_ml/01_train_save_and_predict.py

WHAT WE ARE TRYING TO DO HERE:
- Demo 1: Train a Pipeline once, save BOTH preprocessing + model into ONE `.joblib` file,
  then reload it cleanly with `joblib.load()` (never retrain at prediction time!).
- Demo 2: Validate incoming rows with **Pydantic** BEFORE calling `.predict()` so broken
  values (like negative distance or impossible scores) are rejected cleanly instead of
  producing silent garbage predictions.
"""

from pathlib import Path
import joblib
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ARTIFACT_PATH = Path(__file__).parent / "artifacts" / "loan_pipeline.joblib"

# Tiny 12-row training table for loan approval
TRAIN_LOANS = pd.DataFrame([
    {"income_k": 40,  "credit_score": 540, "approved": 0},
    {"income_k": 50,  "credit_score": 570, "approved": 0},
    {"income_k": 60,  "credit_score": 590, "approved": 0},
    {"income_k": 70,  "credit_score": 600, "approved": 0},
    {"income_k": 55,  "credit_score": 610, "approved": 0},
    {"income_k": 65,  "credit_score": 580, "approved": 0},
    {"income_k": 85,  "credit_score": 690, "approved": 1},
    {"income_k": 95,  "credit_score": 710, "approved": 1},
    {"income_k": 105, "credit_score": 725, "approved": 1},
    {"income_k": 115, "credit_score": 740, "approved": 1},
    {"income_k": 125, "credit_score": 760, "approved": 1},
    {"income_k": 90,  "credit_score": 705, "approved": 1},
])


class LoanRequest(BaseModel):
    """Schema contract enforced BEFORE any row reaches model.predict_proba()."""
    income_k: float = Field(..., gt=0, le=10_000)
    credit_score: int = Field(..., ge=300, le=850)


def demo_1_train_save_and_reload() -> None:
    """Train a StandardScaler + LogisticRegression pipeline, save with joblib, and reload."""
    print("=== Demo 1: Train Once -> joblib.dump() -> joblib.load() ===")
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    pipe.fit(TRAIN_LOANS[["income_k", "credit_score"]], TRAIN_LOANS["approved"])

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, ARTIFACT_PATH)
    print("Saved fitted pipeline to:", ARTIFACT_PATH)

    # Simulate a fresh inference process loading the saved artifact:
    reloaded = joblib.load(ARTIFACT_PATH)
    batch = pd.DataFrame([
        {"income_k": 48,  "credit_score": 560},
        {"income_k": 110, "credit_score": 735},
    ])
    probs = reloaded.predict_proba(batch)[:, 1]
    print("Reloaded pipeline predictions P(approved):", [round(float(p), 3) for p in probs])


def demo_2_pydantic_schema_validation() -> None:
    """Validate incoming requests with Pydantic so bad rows are caught before .predict()."""
    print("=== Demo 2: Pydantic Input Validation (Reject Bad Rows Cleanly) ===")
    if not ARTIFACT_PATH.exists():
        demo_1_train_save_and_reload()
    reloaded = joblib.load(ARTIFACT_PATH)

    incoming_rows = [
        {"income_k": 95,  "credit_score": 715},   # valid
        {"income_k": -20, "credit_score": 700},   # invalid: negative income!
        {"income_k": 80,  "credit_score": 9999},  # invalid: impossible credit score!
    ]
    for idx, raw in enumerate(incoming_rows, start=1):
        try:
            valid = LoanRequest(**raw)
            row_df = pd.DataFrame([valid.model_dump()])
            prob = float(reloaded.predict_proba(row_df)[0, 1])
            print(f"  Row {idx} VALID   -> {raw} -> P(approved) = {prob:.1%}")
        except ValidationError as err:
            first_msg = err.errors()[0]["msg"]
            print(f"  Row {idx} REJECTED -> {raw} -> Reason: {first_msg}")


def main() -> None:
    # Uncomment ONE demo at a time during class so terminal output stays clear:
    demo_1_train_save_and_reload()
    # demo_2_pydantic_schema_validation()


if __name__ == "__main__":
    main()
