"""One input contract for Streamlit, FastAPI and batch predictions."""
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from workshop import FIELDS, flag

ROOT = Path(__file__).resolve().parent
FILE = ROOT / "artifacts/churnguard.joblib"


class Account(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tenure_months: int = Field(ge=1, le=72)
    monthly_pkr: float | None = Field(ge=600, le=4000)
    contract: Literal["Monthly", "Annual", "Two-year"]
    autopay: Literal["Yes", "No"]
    tickets: int = Field(ge=0, le=10)
    previous_gb: int = Field(ge=0, le=150)
    current_gb: int = Field(ge=0, le=150)


def load():
    # Only open a trusted local artifact from train.py. Never load an uploaded model.
    return joblib.load(FILE)


def validate(frame):
    if set(frame.columns) != set(FIELDS) or not frame.columns.is_unique:
        raise ValueError("Use exactly these seven columns · " + ", ".join(FIELDS))
    if not 1 <= len(frame) <= 1000:
        raise ValueError("Send 1 to 1,000 rows.")
    clean = []
    for i, row in enumerate(frame.to_dict("records"), 1):
        if pd.isna(row["monthly_pkr"]):
            row["monthly_pkr"] = None
        try:
            clean.append(Account.model_validate(row).model_dump())
        except ValidationError as exc:
            issues = [f"{e['loc'][0]} · {e['msg']}" for e in exc.errors()]
            raise ValueError(f"Data row {i} · " + " / ".join(issues)) from exc
    data = pd.DataFrame(clean)
    data["monthly_pkr"] = data.monthly_pkr.astype(float)
    return data


def predict(bundle, frame):
    data = validate(frame)
    values = bundle["pipeline"].predict_proba(data)[:, 1]
    return pd.DataFrame({"row": range(1, len(data) + 1), "risk": values,
                         "review": flag(values, bundle["threshold"])})


def read_batch(source):
    import csv
    from io import StringIO

    raw = source.getvalue() if hasattr(source, "getvalue") else Path(source).read_bytes()
    if len(raw) > 1_000_000:
        raise ValueError("Use a CSV under 1 MB.")
    text = raw.decode("utf-8-sig")
    try:
        reader = csv.reader(StringIO(text), strict=True)
        header = next(reader, [])
        if len(header) != len(FIELDS) or set(header) != set(FIELDS):
            raise ValueError("Start with the seven headers in the template.")
        for i, row in enumerate(reader, 1):
            if len(row) != len(header):
                raise ValueError(f"Data row {i} · expected seven fields.")
    except csv.Error as exc:
        raise ValueError("Check CSV quotes and delimiters.") from exc
    return pd.read_csv(StringIO(text), keep_default_na=False, na_values=[""], nrows=1001)
