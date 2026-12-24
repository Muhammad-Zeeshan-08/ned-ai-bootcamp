"""
Optional FastAPI endpoint for pretrained Transformer inference.
===============================================================
Run from the repository root:
  uvicorn api:app --app-dir week4/chapter-04-transformers-and-autocomplete/mini-project --reload

Install optional Transformer dependencies before starting the API.
"""
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pretrained_inference import generate_completion, load_pretrained_model


app = FastAPI(title="Week 4 Tiny Transformer Inference")


class CompletionRequest(BaseModel):
    """Validate a short text prompt before model inference."""
    prompt: str = Field(min_length=1, max_length=300)
    max_new_tokens: int = Field(default=24, ge=1, le=48)


@lru_cache(maxsize=1)
def get_model_bundle():
    """Load the tokenizer and model once for this API process."""
    return load_pretrained_model()


@app.get("/health")
def health():
    """Return a simple readiness response."""
    return {"status": "ok", "model": "sshleifer/tiny-gpt2"}


@app.post("/complete")
def complete(request: CompletionRequest):
    """Generate a short continuation and report inference metadata."""
    try:
        tokenizer, model, device = get_model_bundle()
        result = generate_completion(
            request.prompt,
            tokenizer,
            model,
            device,
            max_new_tokens=request.max_new_tokens,
        )
        return {
            "prompt": request.prompt,
            "continuation": result["continuation"],
            "input_shape": result["input_shape"],
            "output_shape": result["output_shape"],
            "latency_ms": result["latency_ms"],
            "device": str(device),
        }
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
