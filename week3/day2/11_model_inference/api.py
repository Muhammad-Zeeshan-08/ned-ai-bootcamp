"""PricePoint serves a locally trained pipeline. Run python 03_train_api.py first."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
VERSION = "homes-v1"
MODEL_FILE = ROOT / "artifacts" / f"{VERSION}.joblib"


class Home(BaseModel):
    # Match the classroom sample's supported ranges and known areas.
    model_config = ConfigDict(extra="forbid", strict=True)
    sqft: int = Field(ge=800, le=1600, examples=[1050])
    bedrooms: int = Field(ge=2, le=4, examples=[2])
    area: Literal["Clifton", "Gulshan", "PECHS"]


class Estimate(BaseModel):
    estimate_million_pkr: float
    model_version: str


def create_app(path: Path = MODEL_FILE):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup runs once per server process. Requests cannot choose a file.
        if not path.is_file():
            raise RuntimeError("Missing pipeline. Run python 03_train_api.py before starting the API.")
        pipeline = joblib.load(path)
        if list(getattr(pipeline, "feature_names_in_", [])) != list(Home.model_fields):
            raise RuntimeError("Wrong pipeline inputs. Run python 03_train_api.py.")
        app.state.pipeline = pipeline
        yield
        del app.state.pipeline

    app = FastAPI(title="PricePoint", version="1.0", lifespan=lifespan,
                  description="Educational price estimates using 36 fictional Karachi listings.")

    @app.get("/", include_in_schema=False)
    def demo():
        return RedirectResponse("/docs")

    @app.get("/health")
    def health():
        return {"status": "ready", "model_version": VERSION}

    @app.post("/predict", response_model=Estimate)
    def predict(home: Home, request: Request):
        # FastAPI validates the JSON before the handler runs.
        row = pd.DataFrame([home.model_dump()])
        price = request.app.state.pipeline.predict(row)[0]
        return Estimate(estimate_million_pkr=round(float(price), 3), model_version=VERSION)

    return app


app = create_app()
