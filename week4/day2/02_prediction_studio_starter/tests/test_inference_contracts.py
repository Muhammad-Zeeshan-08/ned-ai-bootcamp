"""
Class 5 · Image inference contract tests
========================================
Run from the repository root:
    python -m pytest -q week4/day2/02_prediction_studio_starter/tests

These tests check the input boundary without downloading a model checkpoint.
"""
from pathlib import Path
import sys

# Add the project folder so the local inference helper can be imported.
PROJECT_FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FOLDER))

from PIL import Image

from vision import validate_image_upload


def test_image_validation_accepts_a_real_image():
    """A normal RGB image should pass the upload check."""
    image = Image.new("RGB", (32, 32))
    assert validate_image_upload(image)


def test_image_validation_rejects_non_image_values():
    """A string or None must not be treated as an image."""
    assert not validate_image_upload(None)
    assert not validate_image_upload("not an image")


def test_image_validation_rejects_images_that_are_too_large():
    """The app rejects dimensions above its documented 2048-pixel limit."""
    oversized_image = Image.new("RGB", (2049, 10))
    assert not validate_image_upload(oversized_image)


# TODO (Class 5 extension): add one contract test of your own.
# For example, verify that a grayscale ("L") image or one sample PNG from
# week4/day2/02_prediction_studio_starter/sample_images/ passes validate_image_upload().
