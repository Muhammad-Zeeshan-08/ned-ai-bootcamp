"""
Week 4, Chapter 4, Lesson 3: Embeddings
======================================
Run from the repository root:
  python week4/day2/01_transformers_and_inference/03_embeddings.py

WHAT IS AN EMBEDDING?
- Token IDs like 1, 4, and 9 are arbitrary labels: ID 9 is not "bigger" or
  more similar to 8 than to 1.
- An embedding layer (nn.Embedding) is a learned lookup table that turns
  each integer token ID into a dense vector of decimals (for example, 4 or
  8 numbers). During training, tokens used in similar contexts learn similar
  vectors (just like the vectors you compared with cosine similarity in Week 2).
"""
import torch
from torch import nn


def demo_1_lookup_vectors() -> None:
    """Look up one vector for each token ID."""
    print("=== Demo 1: Embedding lookup ===")
    # nn.Embedding(12, 4) is a lookup table of 12 rows (one per vocab ID), 4 numbers per row.
    embedding_table = nn.Embedding(num_embeddings=12, embedding_dim=4)
    # What goes in: integer token IDs with shape [4].
    token_ids = torch.tensor([1, 4, 4, 9])
    # What comes out: one 4-number vector per token ID -> shape [4, 4].
    vectors = embedding_table(token_ids)
    print("token IDs:", token_ids.tolist())
    print("embedding shape:", vectors.shape)
    print("one token vector:", vectors[0])


def demo_2_same_id_same_vector() -> None:
    """Show that repeated token IDs select the same embedding row."""
    print("\n=== Demo 2: Repeated token ===")
    embedding_table = nn.Embedding(num_embeddings=12, embedding_dim=4)
    token_ids = torch.tensor([4, 4])
    vectors = embedding_table(token_ids)
    print("first vector:", vectors[0])
    print("second vector:", vectors[1])
    print("vectors equal:", torch.equal(vectors[0], vectors[1]))


def demo_3_sequence_of_embeddings() -> None:
    """Convert a batch of token sequences into a batch of vectors."""
    print("\n=== Demo 3: Embedding sequence ===")
    # What goes in: a batch of 2 sequences, 4 token IDs each -> shape [2, 4].
    embedding_table = nn.Embedding(num_embeddings=20, embedding_dim=8)
    token_ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    # What comes out: [batch=2, sequence_length=4, embedding_dim=8].
    vectors = embedding_table(token_ids)
    print("token shape:", token_ids.shape)
    print("embedding shape:", vectors.shape)


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_lookup_vectors()
    # demo_2_same_id_same_vector()
    # demo_3_sequence_of_embeddings()


main()
