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


# Create the FastAPI application (interactive docs appear automatically at /docs).
app = FastAPI(title="Week 4 Tiny Transformer Inference")


class CompletionRequest(BaseModel):
    """Validate a short text prompt before model inference."""
    # Pydantic rejects empty or overly long prompts with HTTP 422 before the model runs.
    prompt: str = Field(min_length=1, max_length=300)
    max_new_tokens: int = Field(default=24, ge=1, le=48)


# lru_cache(maxsize=1) loads the pretrained weights once on the first request
# instead of reloading the model from disk on every HTTP call.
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
        # 1. Reuse the cached tokenizer, model, and device (CPU or GPU).
        tokenizer, model, device = get_model_bundle()
        # 2. Run inference on the validated prompt and measure latency.
        result = generate_completion(
            request.prompt,
            tokenizer,
            model,
            device,
            max_new_tokens=request.max_new_tokens,
        )
        # 3. Return the text continuation plus tensor shapes and timing for inspection.
        return {
            "prompt": request.prompt,
            "continuation": result["continuation"],
            "input_shape": result["input_shape"],
            "output_shape": result["output_shape"],
            "latency_ms": result["latency_ms"],
            "device": str(device),
        }
    except RuntimeError as error:
        # Return HTTP 503 (Service Unavailable) if optional model dependencies are missing.
        raise HTTPException(status_code=503, detail=str(error)) from error
