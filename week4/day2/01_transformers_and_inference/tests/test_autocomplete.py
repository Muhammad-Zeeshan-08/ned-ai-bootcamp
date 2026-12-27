"""
Problem statement
Do our examples and attention rules still work after a code change?
These tests run without a saved model.

Run from the repository root with the Week 4 environment active.
python -m pytest -q week4/day2/01_transformers_and_inference/tests
"""

import sys
from pathlib import Path

import pytest
import torch

# The standalone scripts live in web. Make them available to pytest from the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web"))
from engines import followers, prefix_completion, word_prediction
from examples import REPAIR, STUDY, TEST, TRAIN, VALIDATION, WORDS
from transformer import TinyTransformer, encode


def test_examples():
    """The training examples and the slide numbers must agree."""
    assert not set(TRAIN).intersection(VALIDATION + TEST)
    assert not set(VALIDATION).intersection(TEST)
    assert len(WORDS) == 51
    assert encode(STUDY).tolist() == [[6, 7, 8, 9, 0]]
    assert prefix_completion(STUDY) == " learning"
    assert prefix_completion("I love machine") == ""
    assert followers(STUDY) == followers(REPAIR) == {"learning": 6, "today": 3, "vision": 2}


def test_future_words_are_hidden():
    """Changing a later word cannot change the scores at earlier positions."""
    model = TinyTransformer().eval()
    with torch.no_grad():
        scores, heads = model(encode(STUDY))
        changed, other_heads = model(encode("I am interested in learning"))
    assert scores.shape == (1, 5, 51)
    assert heads.shape == (1, 2, 5, 5)
    assert torch.count_nonzero(heads.triu(diagonal=1)) == 0
    torch.testing.assert_close(scores[:, :4], changed[:, :4])
    torch.testing.assert_close(heads.sum(dim=-1), torch.ones(1, 2, 5))


def test_output_is_a_separate_distribution():
    """The output gives one probability per possible word, including the end marker."""
    word, probabilities, heads = word_prediction(STUDY, TinyTransformer().eval(), 1.0, False)
    assert probabilities.shape == (51,)
    assert probabilities.sum().item() == pytest.approx(1)
    assert WORDS[probabilities.argmax().item()] == word


@pytest.mark.parametrize("prompt", ["", "unknown", "i " * 17, "<end>"])
def test_invalid_input(prompt):
    """The tiny model explains unsupported inputs before attempting prediction."""
    with pytest.raises(ValueError):
        encode(prompt)
