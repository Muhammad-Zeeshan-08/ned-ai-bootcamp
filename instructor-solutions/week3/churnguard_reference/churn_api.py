"""Optional HTTP service. Start after running train.py."""
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from service import Account, load, predict


@asynccontextmanager
async def lifespan(app):
    app.state.bundle = load()
    yield


app = FastAPI(title="ChurnGuard", lifespan=lifespan)


@app.post("/predict")
def score(account: Account):
    bundle = app.state.bundle
    result = predict(bundle, pd.DataFrame([account.model_dump()])).iloc[0]
    return {"risk": float(result.risk), "review": bool(result.review),
            "threshold": bundle["threshold"], "model": bundle["name"]}
