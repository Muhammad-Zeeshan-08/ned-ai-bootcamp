"""
Class 4, Lesson 1: Tokenization (Plain Python -> Pretrained Model)
==================================================================
Install once if needed:
  python -m pip install -r week4/requirements-transformers.txt

Run from the repository root (with week4/.venv active):
  python week4/day2/01_transformers_and_inference/01_tokenization.py
"""


def demo_1_simple_word_ids() -> None:
    """Split one sentence at spaces and assign each word its index as an ID."""
    print("=== Demo 1: Simple word index IDs (plain Python) ===")
    sentence = "I am interested in machine"
    words = sentence.lower().split()

    # Give each word its position in the list: 0, 1, 2, 3, 4.
    vocab = {word: index for index, word in enumerate(words)}
    token_ids = [vocab[word] for word in words]

    print("Sentence:", sentence)
    print("Words:   ", words)
    print("Vocab:   ", vocab)
    print("IDs:     ", token_ids)
    print("Problem: What happens when a new word like 'unbelievable' or punctuation appears?")


def demo_2_pretrained_tokenizer() -> None:
    """Use Pythia-14M's real subword tokenizer on the same sentences plus a long word."""
    print("\n=== Demo 2: Real model tokenizer (EleutherAI/pythia-14m) ===")
    from pathlib import Path
    from transformers import AutoTokenizer

    local_dir = Path(__file__).resolve().parent / "models" / "pythia-14m"
    source = local_dir if local_dir.exists() else "EleutherAI/pythia-14m"
    # Load from the bundled repo folder when present (no download needed).
    try:
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-14m")
    examples = [
        "I am interested in machine",
        "I am repairing the machine",
        "unbelievable",
    ]
    for text in examples:
        # In GPT/Pythia byte-level BPE tokenizers, 'Ġ' marks a leading space (' ').
        # That lets the tokenizer remember spaces when converting IDs back into text.
        tokens = tokenizer.tokenize(text)
        token_ids = tokenizer(text)["input_ids"]
        print(f"\nText:   {text!r}")
        print(f"Tokens: {tokens}")
        print(f"IDs:    {token_ids}")
        print(f"Length: {len(token_ids)} tokens")


def main() -> None:
    demo_1_simple_word_ids()
    demo_2_pretrained_tokenizer()


main()
