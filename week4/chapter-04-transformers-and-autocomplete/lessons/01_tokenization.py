"""
Week 4, Chapter 4, Lesson 1: Tokenization and Sequence Length
============================================================
Run:
  python week4/chapter-04-transformers-and-autocomplete/lessons/01_tokenization.py

A model does not receive the letters as words. A tokenizer converts text
into a sequence of IDs from a vocabulary.
"""


def demo_1_character_tokens() -> None:
    """Map each character to an integer ID."""
    print("=== Demo 1: Character tokens ===")
    text = "cat"
    vocabulary = sorted(set(text))
    character_to_id = {
        character: index
        for index, character in enumerate(vocabulary)
    }
    token_ids = [character_to_id[character] for character in text]
    print("text:", text)
    print("vocabulary:", vocabulary)
    print("token IDs:", token_ids)


def demo_2_decode_tokens() -> None:
    """Turn token IDs back into characters."""
    print("\n=== Demo 2: Decode tokens ===")
    vocabulary = ["a", "c", "t"]
    id_to_character = {
        index: character
        for index, character in enumerate(vocabulary)
    }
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


if __name__ == "__main__":
    main()
