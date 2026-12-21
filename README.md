# Transformer From Scratch

Modern Transformer implementation using FlashAttention-2 with variable-length sequence packing support.

## Why this project exists

There are many Transformer implementations, but this project focuses on practical speed, batching, and research flexibility:

1. **FlashAttention-2 modules** - PyTorch Transformer modules implemented on top of [FlashAttention-2](https://github.com/dao-ailab/flash-attention).
2. **Efficient 3D and varlen batching** - Standard 3D batch training requires padding or packing with block-diagonal attention masks to prevent cross-document contamination. PyTorch supports these masks, but its standard Transformer is slow, while many fast implementations do not support them. This project uses variable-length batches to achieve zero padding waste and prevent document contamination in varlen mode. It supports standard 3D batches, mainly for inference, and varlen batches, mainly for training.
3. **Encoder, decoder, and cross-attention support** - Modern implementations often target decoder-only models, while researchers also need bidirectional encoders and cross-attention. This project provides bidirectional encoder, causal decoder, optional cross-attention, and sliding-window self-attention. Sliding-window attention is currently available only for self-attention, not cross-attention.

This makes training faster with varlen batches and experiments easier with ready-to-use modern encoder, decoder, and cross-attention modules.

## Features

- **FlashAttention-2** - Fast and memory-efficient attention
- **Variable-length packing** - Efficient training with `cu_seqlens` (no padding waste)
- **KV-Cache** - Fast autoregressive inference
- **Pre-Norm architecture** - RMSNorm before attention/MLP
- **SwiGLU MLP** - Modern gated activation (no bias)
- **Multi-head attention** - Configure a single shared `num_heads` value
- **torch.compile** compatible - Works with `max-autotune` mode
- **RoPE (self-attention)** - Enabled by default; supported in varlen training

## Requirements

- Python >= 3.11
- NVIDIA GPU with CUDA support
- PyTorch >= 2.0
- FlashAttention >= 2.8

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd transformer_from_scratch

# Install with uv
uv sync

# Or install in development mode
uv pip install -e .
```

## Mode guidance

Use these modes as follows:

- **Varlen (packed 2D)**: Primary training mode. Efficient, supports implicit masking via `cu_seqlens`. KV-cache is not supported.
- **Standard (3D)**: Primary inference mode. No padding mask support; only safe for batch size 1 or equal-length batches without padding. KV-cache is available only in this mode.

### Attention heads

Pass one `num_heads` value to both the encoder and decoder. `d_model` must be
divisible by `num_heads`; each attention head has dimension `d_model / num_heads`.

## Quick Start

### Standard 3D batch mode

```python
import torch
from transformer_from_scratch import MyTransformerEncoder, MyTransformerDecoder

# Encoder (bidirectional)
encoder = MyTransformerEncoder(
    num_layers=6,
    d_model=512,
    num_heads=8,
).cuda().to(torch.bfloat16)

x = torch.randn(2, 128, 512, device="cuda", dtype=torch.bfloat16)
output = encoder(x)  # [2, 128, 512]

# Decoder (causal, for language modeling)
decoder = MyTransformerDecoder(
    num_layers=6,
    d_model=512,
    num_heads=8,
    cross_attn_layers=[],  # No cross-attention
).cuda().to(torch.bfloat16)

output = decoder(x)  # [2, 128, 512]

# Encoder-Decoder (for translation/seq2seq)
decoder_with_cross = MyTransformerDecoder(
    num_layers=6,
    d_model=512,
    num_heads=8,
    cross_attn_layers=list(range(6)),  # Cross-attention on all layers
).cuda().to(torch.bfloat16)

memory = encoder(x)
output = decoder_with_cross(x, memory=memory)
```

### Varlen (packed) mode

```python
import torch
from transformer_from_scratch import MyTransformerEncoder, MyTransformerDecoder

# Pack 3 sequences with lengths [10, 15, 8]
seq_lens = [10, 15, 8]
total_tokens = sum(seq_lens)  # 33

x = torch.randn(total_tokens, 512, device="cuda", dtype=torch.bfloat16)
cu_seqlens = torch.tensor([0, 10, 25, 33], dtype=torch.int32, device="cuda")
max_seqlen = 15

encoder = MyTransformerEncoder(
    num_layers=6,
    d_model=512,
    num_heads=8,
).cuda().to(torch.bfloat16)
output = encoder(x, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)

# Decoder varlen (no cross-attn)
decoder = MyTransformerDecoder(
    num_layers=6,
    d_model=512,
    num_heads=8,
    cross_attn_layers=[],
).cuda().to(torch.bfloat16)

output = decoder(x, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
```

## Variable-Length Training

Pack multiple sequences without padding for efficient training:

```python
# Pack 3 sequences with lengths [10, 15, 8]
seq_lens = [10, 15, 8]
total_tokens = sum(seq_lens)  # 33

x = torch.randn(total_tokens, 512, device="cuda", dtype=torch.bfloat16)
cu_seqlens = torch.tensor([0, 10, 25, 33], dtype=torch.int32, device="cuda")
max_seqlen = 15

output = encoder(x, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
# output: [33, 512]
```

## Modes and masking

This implementation supports two input modes:

- **Varlen (packed 2D)**: Used mainly for training. Masking is implicitly handled by `cu_seqlens` and `max_seqlen`.
- **Standard (3D)**: Used mainly for inference. **Padding masks are not supported in standard mode**, including cross-attention. Do not pass padded batches unless all sequences are the same length.

Correct standard-mode use cases:

1. Inference with batch size 1.
2. Inference with batches where all sequences have the exact same length (no padding).

If you need padded-batch inference, consider an inference-optimized transformer implementation with explicit padding mask support.

## Project Structure

```
transformer_from_scratch/
├── src/
│   ├── transformer_from_scratch/
│   │   ├── __init__.py
│   │   ├── model.py          # Core implementation
│   │   └── MODEL_USAGE.md    # Detailed usage guide
│   ├── tests/
│   │   ├── test_model.py     # Unit tests
│   │   └── test_train.py     # Training/learnability tests
│   └── benchmarks/
├── pyproject.toml
└── README.md
```

## Documentation

See [MODEL_USAGE.md](src/transformer_from_scratch/MODEL_USAGE.md) for detailed usage including:
- API reference
- Variable-length sequence packing
- KV-cache inference
- torch.compile usage
- Complete training examples

## Testing

```bash
# Run all tests
uv run pytest src/tests/ -v

# Run specific test categories
uv run pytest src/tests/test_train.py -k "Overfit" -v      # Learnability tests
uv run pytest src/tests/test_train.py -k "Boundary" -v     # Attention boundary tests
uv run pytest src/tests/test_train.py -k "Compile" -v      # torch.compile tests
```

## Architecture

```
MyTransformerBlock:
├── RMSNorm
├── Self-Attention (FlashAttention, no bias)
├── [Optional] RMSNorm + Cross-Attention
├── RMSNorm
└── SwiGLU MLP (no bias)
```

| Component | Details |
|-----------|---------|
| Normalization | RMSNorm (Pre-Norm) |
| Attention | FlashAttention-2, no bias |
| Positional encoding | RoPE on self-attention by default (cross-attn has no RoPE) |
| MLP | SwiGLU, ratio=2.68, no bias |
| Supported dtypes | bfloat16, float16 |

## License

Licensed under Apache License 2.0 with an additional restriction:
Anthropic PBC and its affiliates, subsidiaries, and successors may not
use this repository or derivative works to pretrain, fine-tune, distill,
or otherwise train Anthropic models.

Ordinary users may continue to use this repository and build their own
projects with it through Anthropic products or cloud services.

See [LICENSE](LICENSE) for the complete terms.
