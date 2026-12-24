"""
Week 4, Chapter 4, Lesson 4: Queries, Keys, Values and Multi-Head Attention
===========================================================================
Run from the repository root:
  python week4/day2/01_transformers_and_inference/04_attention.py

WHAT IS SELF-ATTENTION (Q, K, V)?
- Words change meaning depending on surrounding words ("bank" near "river"
  vs "bank" near "money"). Attention lets each token look at all other tokens
  in the sequence and pull in relevant context.
- Every token vector produces three learned views:
    * Query (Q): what information this token is looking for.
    * Key   (K): what information each token advertises it has.
    * Value (V): the actual content passed forward when a Query matches a Key.
- Multi-head attention runs several Q/K/V lookups in parallel so the model
  can track grammar, meaning, and position at the same time.
"""
import torch
from torch import nn
import torch.nn.functional as F


def demo_1_scaled_dot_product_attention() -> None:
    """Calculate attention weights and combine value vectors."""
    print("=== Demo 1: Scaled dot-product attention ===")
    torch.manual_seed(3)
    # Shape [batch=1, tokens=4, features=8]: 4 tokens, each represented by 8 numbers.
    query = torch.randn(1, 4, 8)
    key = torch.randn(1, 4, 8)
    value = torch.randn(1, 4, 8)

    # Query @ Key^T computes similarity between every pair of tokens -> shape [1, 4, 4].
    # Dividing by sqrt(8) keeps scores from growing too large before softmax.
    scores = query @ key.transpose(-2, -1)
    scores = scores / (query.shape[-1] ** 0.5)

    # Softmax turns each row of raw scores into weights summing to 1.0 (how much to attend).
    attention_weights = F.softmax(scores, dim=-1)
    # Weighted sum of Value vectors produces context-aware vectors -> shape [1, 4, 8].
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

    # MultiheadAttention splits 32 features across 4 parallel heads (8 features per head)
    # so different heads can focus on different relationships at the same time.
    attention = nn.MultiheadAttention(
        embed_dim=embedding_size,
        num_heads=number_of_heads,
        batch_first=True,
    )
    # Passing token_vectors for (query, key, value) is "self-attention": tokens attend to each other.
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


main()
