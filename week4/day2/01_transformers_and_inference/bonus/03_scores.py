"""
Optional bonus

Problem statement
After attention has mixed information from the earlier words, how does
our Transformer choose a word? First find the correct answer in a saved
sentence. Then try the final decision using three invented scores.

Run from the repository root with the Week 4 environment active.
python week4/day2/01_transformers_and_inference/bonus/03_scores.py
"""

# Counter keeps a separate count for each word we find.
from collections import Counter

import torch

import sys
from pathlib import Path

# This script lives in bonus. Look one folder up to find the same web
# package used by the three main lessons, even when running from the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web.examples import REPAIR, STUDY, TRAIN


def demo_1():
    """Build training questions by moving the answer one place to the right."""
    words = "i am interested in machine learning".split()
    # After the last word, the correct answer is a special token meaning stop.
    words.append("<end>")
    for position in range(1, len(words)):
        # Stop just before the answer. The model can only see the earlier words.
        earlier_words = words[:position]
        print("Input:", " ".join(earlier_words), "| correct next word:", words[position])


def demo_2():
    """Turn three example output scores into a next-word suggestion."""
    # Attention mixes information from the input. A separate output layer
    # uses that information to give each possible next token a score.
    # Here we supply three scores by hand. The tiny Transformer bonus runs the actual model.
    candidates = ["learning", "today", "vision"]
    scores = torch.tensor([3.0, 2.0, 1.0])
    print("\nTyped:", STUDY)
    # Softmax turns the scores into probabilities that add up to one.
    # dim=0 means we compare all entries in this one list.
    probabilities = torch.softmax(scores, dim=0)
    for index in range(len(candidates)):
        # item() gives us one Python number. Multiply by 100 to show a percentage.
        percent = probabilities[index].item() * 100
        print(candidates[index], "| score:", scores[index].item(), "| chance:", round(percent, 1), "%")
    # argmax gives the position of the largest probability. Use it to find the word.
    winner = probabilities.argmax().item()
    print("Suggestion:", candidates[winner])


def optional_counting_rule():
    """Count the next word after each occurrence of machine in our training text."""
    # No word has been counted yet. A new word starts at zero.
    counts = Counter()
    for sentence in TRAIN:
        words = sentence.split()
        # Stop one position early because we need a word to the right.
        for index in range(len(words) - 1):
            if words[index] == "machine":
                # Add one to the position to read the word just after machine.
                next_word = words[index + 1]
                # += 1 adds one more occurrence to this word's count.
                counts[next_word] += 1

    # Add the counts to find how many times we saw a word after machine.
    total = sum(counts.values())
    # most_common lists the most frequent words first.
    for word, count in counts.most_common():
        print(word, count, "out of", total, "=", round(100 * count / total, 1), "%")

    # Both prompts end in machine, so this rule returns the same winner.
    # Ask for one result, then take the first pair of word and count.
    winner, count = counts.most_common(1)[0]
    for prefix in [STUDY, REPAIR]:
        print(prefix, "→", winner)


demo_1()
demo_2()

# Optional comparison. This shortcut only counts words in saved sentences.
# It does not use embeddings or attention. Uncomment to compare both prompts.
# optional_counting_rule()
