"""
Week 4, Chapter 4, Lesson 5: Position and Causal Transformer Blocks
==================================================================
Run:
  python week4/chapter-04-transformers-and-autocomplete/lessons/05_tiny_transformer.py

Attention alone does not tell the model which position a token occupies.
Transformers add positional information. A causal mask prevents a token
from looking at future positions when predicting the next token.
"""
import torch
from torch import nn


def demo_1_positional_information() -> None:
    """Add a position vector to each token embedding."""
    print("=== Demo 1: Positional information ===")
    batch_size = 2
    sequence_length = 6
    embedding_size = 16

    token_embeddings = torch.randn(batch_size, sequence_length, embedding_size)
    position_embedding = nn.Embedding(32, embedding_size)
    positions = torch.arange(sequence_length)
    position_vectors = position_embedding(positions)

    # Broadcasting adds the same position vectors to each example in the batch.
    model_input = token_embeddings + position_vectors
    print("token embeddings:", token_embeddings.shape)
    print("position vectors:", position_vectors.shape)
    print("model input:", model_input.shape)


def demo_2_causal_attention_mask() -> None:
    """Create a mask that blocks each position from seeing future tokens."""
    print("\n=== Demo 2: Causal mask ===")
    sequence_length = 5
    # torch.triu(..., diagonal=1) puts True above the main diagonal:
    # row i cannot attend to any column j > i (blocking future tokens).
    mask = torch.triu(
        torch.ones(sequence_length, sequence_length, dtype=torch.bool),
        diagonal=1,
    )
    print(mask.int())
    print("True values mark future positions that are blocked.")


def demo_3_transformer_encoder_shape() -> None:
    """Pass a batch of token vectors through a small Transformer encoder."""
    print("\n=== Demo 3: Transformer encoder ===")
    # One Transformer block combines multi-head self-attention + a 2-layer feed-forward network.
    layer = nn.TransformerEncoderLayer(
        d_model=32,          # Embedding size per token
        nhead=4,             # Number of parallel attention heads
        dim_feedforward=64,  # Hidden width of the per-token MLP inside the block
        batch_first=True,    # Input shape is [batch, sequence_length, d_model]
        dropout=0.0,
    )
    encoder = nn.TransformerEncoder(layer, num_layers=1)
    # What goes in: [2, 6, 32] token vectors + [6, 6] causal mask -> what comes out: [2, 6, 32].
    token_vectors = torch.randn(2, 6, 32)
    causal_mask = torch.triu(
        torch.ones(6, 6, dtype=torch.bool), diagonal=1
    )
    output = encoder(token_vectors, mask=causal_mask)
    print("input:", token_vectors.shape)
    print("output:", output.shape)


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_positional_information()
    # demo_2_causal_attention_mask()
    # demo_3_transformer_encoder_shape()


if __name__ == "__main__":
    main()
