"""
Week 4, Chapter 4, Lesson 1: Tokenization and Sequence Length
============================================================
Run from the repository root:
  python week4/day2/01_transformers_and_inference/01_tokenization.py

WHAT IS TOKENIZATION?
- Neural networks only understand numbers, not raw text strings.
- A tokenizer splits text into pieces called tokens (characters here, or
  subwords like "learn" + "ing" in real LLMs) and maps each token to an
  integer ID from a fixed vocabulary table.
- Sequence length is simply how many tokens appear in one input.
"""


def demo_1_character_tokens() -> None:
    """Map each character to an integer ID."""
    print("=== Demo 1: Character tokens ===")
    text = "cat"
    # Build a sorted list of every unique character in the text -> ['a', 'c', 't'].
    vocabulary = sorted(set(text))
    # Map each character to a fixed integer ID (0, 1, 2, ...) so a neural network can read it.
    character_to_id = {
        character: index
        for index, character in enumerate(vocabulary)
    }
    # Encode the string into a list of integer token IDs.
    token_ids = [character_to_id[character] for character in text]
    print("text:", text)
    print("vocabulary:", vocabulary)
    print("token IDs:", token_ids)


def demo_2_decode_tokens() -> None:
    """Turn token IDs back into characters."""
    print("\n=== Demo 2: Decode tokens ===")
    vocabulary = ["a", "c", "t"]
    # Reverse lookup table: integer ID -> original character.
    id_to_character = {
        index: character
        for index, character in enumerate(vocabulary)
    }
    # Decode [1, 0, 2] back into "cat" by joining each looked-up character.
    token_ids = [1, 0, 2]
    decoded_text = "".join(id_to_character[token_id] for token_id in token_ids)
    print("IDs:", token_ids)
    print("decoded text:", decoded_text)


def demo_3_sequence_length() -> None:
    """Count the tokens in different text strings."""
    print("\n=== Demo 3: Sequence length ===")
    examples = ["cat", "machine learning", "neural networks learn"]
    for example in examples:
        print(repr(example), "has", len(example), "character tokens")


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_character_tokens()
    # demo_2_decode_tokens()
    # demo_3_sequence_length()


main()
