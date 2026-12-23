"""
Week 4, Chapter 4, Lesson 4: Queries, Keys, Values and Multi-Head Attention
===========================================================================
Run:
  python week4/chapter-04-transformers-and-autocomplete/lessons/04_attention.py

Attention lets each token position combine information from other positions.
Query, key and value are three learned views of the same input vectors.
"""
import torch
from torch import nn
import torch.nn.functional as F


def demo_1_scaled_dot_product_attention() -> None:
    """Calculate attention weights and combine value vectors."""
    print("=== Demo 1: Scaled dot-product attention ===")
    torch.manual_seed(3)
    query = torch.randn(1, 4, 8)
    key = torch.randn(1, 4, 8)
    value = torch.randn(1, 4, 8)

    # Query and key similarity creates one score for each pair of positions.
    scores = query @ key.transpose(-2, -1)
    scores = scores / (query.shape[-1] ** 0.5)

    # Softmax turns scores into weights that add up to one per query position.
    attention_weights = F.softmax(scores, dim=-1)
    context = attention_weights @ value

    print("query shape:", query.shape)
    print("attention weight shape:", attention_weights.shape)
    print("context shape:", context.shape)
    print("weight row sums:", attention_weights.sum(dim=-1))


def demo_2_multi_head_attention() -> None:
    """Use several attention heads to learn different relationships."""
    print("\n=== Demo 2: Multi-head attention ===")
    batch_size = 2
    sequence_length = 5
    embedding_size = 32
    number_of_heads = 4

    attention = nn.MultiheadAttention(
        embed_dim=embedding_size,
        num_heads=number_of_heads,
        batch_first=True,
    )
    token_vectors = torch.randn(batch_size, sequence_length, embedding_size)
    output, weights = attention(
        token_vectors, token_vectors, token_vectors,
        need_weights=True,
        average_attn_weights=False,
    )
    print("input shape:", token_vectors.shape)
    print("output shape:", output.shape)
    print("per-head attention shape:", weights.shape)


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_scaled_dot_product_attention()
    # demo_2_multi_head_attention()


if __name__ == "__main__":
    main()
