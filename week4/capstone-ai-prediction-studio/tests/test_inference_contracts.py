"""
AI Prediction Studio · Contract tests
=====================================
Run from the repository root:
  python -m pytest -q week4/capstone-ai-prediction-studio/tests
"""
from pathlib import Path
import sys

# Add the project folder explicitly so imports work from the repository root.
PROJECT_FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FOLDER))

from PIL import Image

from vision import validate_image_upload
from autocomplete import validate_prompt


def test_image_validation_accepts_a_real_image():
    """A valid in-memory RGB image should pass the upload check."""
    image = Image.new("RGB", (32, 32))
    assert validate_image_upload(image)


def test_image_validation_rejects_non_image_values():
    """A string or None must not be treated as an image."""
    assert not validate_image_upload(None)
    assert not validate_image_upload("not an image")


def test_prompt_validation_rejects_empty_text():
    """Whitespace-only text must be rejected before inference."""
    assert not validate_prompt("")
    assert not validate_prompt("   ")


def test_prompt_validation_accepts_a_short_prefix():
    """A normal autocomplete prefix should pass validation."""
    assert validate_prompt("machine learning")


# TODO: Add tests for checkpoint loading, prediction output schema and bad image sizes.
