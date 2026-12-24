"""
Week 4, Chapter 4, Lesson 3: Embeddings
======================================
Run:
  python week4/chapter-04-transformers-and-autocomplete/lessons/03_embeddings.py

An embedding is a trainable lookup table. Each token ID selects one row
of numbers. The network adjusts these numbers during training.
"""
import torch
from torch import nn


def demo_1_lookup_vectors() -> None:
    """Look up one vector for each token ID."""
    print("=== Demo 1: Embedding lookup ===")
    embedding_table = nn.Embedding(num_embeddings=12, embedding_dim=4)
    token_ids = torch.tensor([1, 4, 4, 9])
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
    embedding_table = nn.Embedding(num_embeddings=20, embedding_dim=8)
    token_ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    vectors = embedding_table(token_ids)
    print("token shape:", token_ids.shape)
    print("embedding shape:", vectors.shape)


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_lookup_vectors()
    # demo_2_same_id_same_vector()
    # demo_3_sequence_of_embeddings()


if __name__ == "__main__":
    main()
