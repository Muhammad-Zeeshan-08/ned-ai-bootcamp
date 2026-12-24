"""
Week 4, Chapter 4, Lesson 2: Predict the Next Token
==================================================
Run:
  python week4/day2/01_transformers_and_inference/02_next_token_prediction.py

A language model learns from many examples of a context and the token that
followed it. We start with counts before using a neural network.
"""
from collections import Counter, defaultdict


def build_next_character_counts(sentences):
    """Count which character follows each character in the teaching text."""
    # defaultdict(Counter) automatically creates a fresh frequency counter for each character.
    counts = defaultdict(Counter)
    for sentence in sentences:
        # '^' marks start-of-sentence and '$' marks end-of-sentence.
        padded_sentence = "^" + sentence.lower() + "$"
        # zip(s, s[1:]) pairs every character with the character right after it.
        for current, following in zip(padded_sentence, padded_sentence[1:]):
            counts[current][following] += 1
    return counts


def demo_1_count_following_characters() -> None:
    """Inspect the most common next character for a short context."""
    print("=== Demo 1: Character counts ===")
    sentences = [
        "machine learning",
        "machine vision",
        "machine intelligence",
    ]
    counts = build_next_character_counts(sentences)
    for character in "mach":
        print(repr(character), "is followed by:", counts[character].most_common(3))


def demo_2_predict_from_context() -> None:
    """Use the last character as a simple one-character context."""
    print("\n=== Demo 2: A tiny next-character baseline ===")
    sentences = ["cat", "car", "can", "cap"]
    counts = build_next_character_counts(sentences)
    # context[-1] looks ONLY at the last character ('a'), ignoring the earlier 'c'.
    context = "ca"
    next_character_options = counts[context[-1]]
    print("context:", context)
    print("possible next characters:", next_character_options.most_common())


def demo_3_limitations() -> None:
    """Show that a one-character context ignores earlier characters."""
    print("\n=== Demo 3: Context limitation ===")
    sentences = ["machine learning", "machine vision"]
    counts = build_next_character_counts(sentences)
    print("after 'e':", counts["e"].most_common())
    print("The same last character can appear in different words and contexts.")


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_count_following_characters()
    # demo_2_predict_from_context()
    # demo_3_limitations()


main()
