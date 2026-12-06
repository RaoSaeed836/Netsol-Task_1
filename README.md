# Netsol Task 1 — Mini GPT

A character-level decoder-only Transformer (Mini GPT) implemented in PyTorch.

## Architecture

- **Token & Positional Embeddings:** Maps input character indices and sequence positions into `n_embd`-dimensional vectors.
- **Causal Self-Attention (`Head` & `MultiHeadAttention`):** Multi-head scaled dot-product attention with lower-triangular (`tril`) masking to prevent attending to future tokens.
- **Feed-Forward Network (`FeedForward`):** Two-layer MLP with ReLU activation and dropout.
- **Transformer Blocks (`Block`):** Pre-norm residual connections (`LayerNorm` before attention and feed-forward layers).
- **Language Modeling Head:** Final `LayerNorm` followed by a linear projection to vocabulary logits, trained with cross-entropy loss.

## Hyperparameters

| Parameter | Value | Description |
| --- | --- | --- |
| `batch_size` | `16` | Independent sequences processed in parallel |
| `block_size` | `32` | Maximum context length |
| `n_embd` | `64` | Embedding dimension |
| `n_head` | `4` | Number of attention heads |
| `n_layer` | `4` | Number of Transformer blocks |
| `learning_rate` | `1e-3` | AdamW learning rate |
| `max_iters` | `5000` | Training iterations |

## Usage

1. Place your training corpus in `input.txt` in the working directory (e.g., Tiny Shakespeare).
2. Open and run `mini_gpt.ipynb` in Jupyter or Google Colab.
