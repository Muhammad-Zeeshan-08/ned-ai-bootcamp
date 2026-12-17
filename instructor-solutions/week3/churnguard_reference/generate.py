"""Make a reproducible classroom snapshot. No real accounts or contact details."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"


def generate(n=10_000):
    rng = np.random.default_rng(42)
    contract = rng.choice(["Monthly", "Annual", "Two-year"], n, p=[.56, .29, .15])
    tenure = rng.integers(1, 73, n)
    fee = rng.integers(6, 41, n) * 100
    tickets = np.minimum(rng.poisson(1.1, n), 10)
    previous = rng.integers(2, 101, n)
    current = np.clip(previous + rng.integers(-30, 21, n), 0, 150)
    auto = rng.choice(["Yes", "No"], n)
    # A noisy teaching scenario. Some subscribers leave for unobserved reasons.
    signal = (-3.3 + 1.2 * (contract == "Monthly") + .9 * (tenure <= 12)
              + .48 * tickets + .05 * (previous - current) + .38 * (auto == "No")
              + .00035 * (fee - 2200) + .85 * ((tickets >= 3) & (current < previous)))
    churn = rng.binomial(1, 1 / (1 + np.exp(-signal)))
    rows = pd.DataFrame({
        "account_id": [f"CG{i:05}" for i in range(n)],
        "region": rng.choice(["North", "South", "Central"], n, p=[.2, .35, .45]),
        "tenure_months": tenure, "monthly_pkr": fee, "contract": contract,
        "autopay": auto, "tickets": tickets, "previous_gb": previous, "current_gb": current,
        "churn": churn,
        # A deliberate leakage trap. The billing system writes this AFTER cancellation.
        "closure_reason": np.where(churn, "Cancelled", "Open")
    })
    rows.loc[rng.choice(n, n // 25, replace=False), "monthly_pkr"] = np.nan
    return rows


if __name__ == "__main__":
    generate().to_csv(DATA / "accounts.csv", index=False)
