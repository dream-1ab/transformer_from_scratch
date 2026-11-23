# Model Usage Guide

Modern Transformer implementation using FlashAttention-2 with support for variable-length sequence packing.

## Requirements

### Hardware
- **NVIDIA GPU** with CUDA support (required for FlashAttention)
- Compute capability >= 8.0 recommended (Ampere, Ada, Hopper)

### Software
```bash
# Python 3.10+
pip install torch>=2.0

# FlashAttention-2 (CUDA required)
pip install flash-attn --no-build-isolation
```

### Supported dtypes
- `torch.float16` (fp16)
- `torch.bfloat16` (bf16) - recommended for training stability

## Architecture

```
MyTransformerBlock:
├── RMSNorm (Pre-Norm)
├── FlashAttention Self-Attention (no bias)
├── [Optional] RMSNorm + Cross-Attention
├── RMSNorm
└── SwiGLU MLP (no bias)

MyTransformerEncoder: Stack of non-causal blocks (no cross-attention)
MyTransformerDecoder: Stack of causal blocks (optional cross-attention per layer)
```

## Modes and masking

This implementation supports two input modes:

- **Varlen (packed 2D)**: Used mainly for training. Masking is implicitly handled by `cu_seqlens` and `max_seqlen`.
- **Standard (3D)**: Used mainly for inference. **Padding masks are not supported in standard mode**, including cross-attention. Do not pass padded batches unless all sequences are the same length.

Standard-mode use cases:

1. Inference with batch size 1.
2. Inference with batches where all sequences have the exact same length (no padding).

If you need padded-batch inference, consider an inference-optimized transformer implementation with explicit padding mask support.

### Positional Encoding (RoPE)

RoPE is enabled by default on self-attention (encoder + decoder). Cross-attention does not use RoPE.
To disable RoPE, pass `rotary_emb_dim=0` to the encoder/decoder constructors.

### Attention heads

Pass one `num_heads` value to both the encoder and decoder. `d_model` must be
divisible by `num_heads`; each attention head has dimension `d_model / num_heads`.

## Basic Usage

### Encoder

```python
import torch
from transformer_from_scratch import MyTransformerEncoder

encoder = MyTransformerEncoder(
    num_layers=6,
    d_model=512,
    num_heads=8,
    mlp_ratio=2.68,
    dropout=0.0,
).cuda().to(torch.bfloat16)

# Standard inference: [batch, seq_len, d_model]
x = torch.randn(2, 128, 512, device="cuda", dtype=torch.bfloat16)
output = encoder(x)  # [2, 128, 512]
```

### Decoder (Language Model)

```python
from transformer_from_scratch import MyTransformerDecoder

decoder = MyTransformerDecoder(
    num_layers=6,
    d_model=512,
    num_heads=8,
    cross_attn_layers=[],  # No cross-attention for decoder-only LM
    mlp_ratio=2.68,
    dropout=0.0,
).cuda().to(torch.bfloat16)

# Standard inference: [batch, seq_len, d_model]
x = torch.randn(2, 128, 512, device="cuda", dtype=torch.bfloat16)
output = decoder(x)  # [2, 128, 512]
```

### Encoder-Decoder (Translation/Seq2Seq)

```python
from transformer_from_scratch import MyTransformerEncoder, MyTransformerDecoder

encoder = MyTransformerEncoder(
    num_layers=6,
    d_model=512,
    num_heads=8,
).cuda().to(torch.bfloat16)

decoder = MyTransformerDecoder(
    num_layers=6,
    d_model=512,
    num_heads=8,
    cross_attn_layers=list(range(6)),  # Cross-attention on all layers
).cuda().to(torch.bfloat16)

# Encode source
src = torch.randn(2, 100, 512, device="cuda", dtype=torch.bfloat16)
memory = encoder(src)

# Decode target with cross-attention
tgt = torch.randn(2, 50, 512, device="cuda", dtype=torch.bfloat16)
output = decoder(tgt, memory=memory)  # [2, 50, 512]
```

## Variable-Length Sequence Packing (Training)

For efficient training, pack multiple sequences into a single tensor using `cu_seqlens`.

### Creating cu_seqlens

```python
def create_cu_seqlens(seq_lens: list[int], device) -> tuple[torch.Tensor, int]:
    """
    Args:
        seq_lens: List of sequence lengths [len1, len2, len3, ...]
    Returns:
        cu_seqlens: Cumulative lengths [0, len1, len1+len2, ...]
        max_seqlen: Maximum sequence length
    """
    cu_seqlens = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seq_lens), dim=0)),
        dtype=torch.int32, device=device
    )
    return cu_seqlens, max(seq_lens)
```

### Encoder with Varlen

```python
# Pack 3 sequences: lengths [10, 15, 8]
seq_lens = [10, 15, 8]
total_tokens = sum(seq_lens)  # 33

# Packed input: [total_tokens, d_model]
x = torch.randn(total_tokens, 512, device="cuda", dtype=torch.bfloat16)
cu_seqlens, max_seqlen = create_cu_seqlens(seq_lens, device="cuda")
# cu_seqlens = [0, 10, 25, 33]

output = encoder(x, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
# output: [33, 512]
```

### Decoder with Varlen

```python
# Pack target sequences
tgt_lens = [6, 8, 4]
tgt = torch.randn(sum(tgt_lens), 512, device="cuda", dtype=torch.bfloat16)
tgt_cu_seqlens, tgt_max = create_cu_seqlens(tgt_lens, device="cuda")

output = decoder(
    tgt,
    x_cu_seqlens=tgt_cu_seqlens,
    x_max_seqlen=tgt_max,
)
```

### Encoder-Decoder with Varlen

```python
# Pack source sequences
src_lens = [10, 15, 8]
src = torch.randn(sum(src_lens), 512, device="cuda", dtype=torch.bfloat16)
src_cu_seqlens, src_max = create_cu_seqlens(src_lens, device="cuda")

# Pack target sequences (must match batch size)
tgt_lens = [6, 8, 4]
tgt = torch.randn(sum(tgt_lens), 512, device="cuda", dtype=torch.bfloat16)
tgt_cu_seqlens, tgt_max = create_cu_seqlens(tgt_lens, device="cuda")

# Encode
memory = encoder(src, x_cu_seqlens=src_cu_seqlens, x_max_seqlen=src_max)

# Decode with cross-attention
output = decoder(
    tgt,
    memory=memory,
    x_cu_seqlens=tgt_cu_seqlens,
    x_max_seqlen=tgt_max,
    memory_cu_seqlens=src_cu_seqlens,
    memory_max_seqlen=src_max,
)
```

## KV-Cache Inference (Autoregressive Decoding)

```python
from flash_attn.utils.generation import InferenceParams

batch_size = 2
max_seq_len = 512

# Initialize KV-cache
inference_params = InferenceParams(
    max_seqlen=max_seq_len,
    max_batch_size=batch_size,
)

# Prefill phase
prefill = torch.randn(batch_size, 10, 512, device="cuda", dtype=torch.bfloat16)
output = decoder(prefill, inference_params=inference_params)
inference_params.seqlen_offset += 10  # Update offset

# Decode phase (one token at a time)
for _ in range(100):
    x = torch.randn(batch_size, 1, 512, device="cuda", dtype=torch.bfloat16)
    output = decoder(x, inference_params=inference_params)
    inference_params.seqlen_offset += 1
    # ... sample next token from output
```

## torch.compile

Compatible with `torch.compile` for maximum performance:

```python
encoder = MyTransformerEncoder(num_layers=6, d_model=512, num_heads=8)
encoder = encoder.cuda().to(torch.bfloat16)
encoder = torch.compile(encoder, mode="max-autotune")

# First forward pass triggers compilation
output = encoder(x)
```

## Complete Training Example

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_from_scratch import MyTransformerEncoder

class EncoderLM(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.encoder = MyTransformerEncoder(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
        ).to(torch.bfloat16)
        self.output = nn.Linear(d_model, vocab_size)
    
    def forward(self, x, cu_seqlens=None, max_seqlen=None):
        h = self.embedding(x).to(torch.bfloat16)
        h = self.encoder(h, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
        return self.output(h.float())

# Setup
model = EncoderLM(vocab_size=10000, d_model=512, num_heads=8, num_layers=6).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# Training step with varlen
tokens = [torch.randint(0, 10000, (L,)) for L in [32, 48, 24]]
packed = torch.cat(tokens).cuda()
cu_seqlens, max_seqlen = create_cu_seqlens([len(t) for t in tokens], "cuda")

logits = model(packed, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
loss = F.cross_entropy(logits, packed)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

## API Reference

### MyTransformerEncoder

```python
MyTransformerEncoder(
    num_layers: int,      # Number of transformer blocks
    d_model: int,         # Hidden dimension
    num_heads: int,       # Number of attention heads; d_model must be divisible by it
    mlp_ratio: float = 2.68,  # MLP hidden dim = d_model * mlp_ratio
    dropout: float = 0.0,
    window_size: tuple[int, int] = (-1, -1),  # (tokens left, tokens right)
)

# Forward
encoder(
    x: Tensor,                    # [batch, seq, dim] or [total_tokens, dim]
    x_cu_seqlens: Tensor = None,  # [batch+1] cumulative seq lengths
    x_max_seqlen: int = None,     # Max sequence length in batch
) -> Tensor
```

### MyTransformerDecoder

```python
MyTransformerDecoder(
    num_layers: int,
    d_model: int,
    num_heads: int,
    cross_attn_layers: list[int],  # Layer indices with cross-attention
    mlp_ratio: float = 2.68,
    dropout: float = 0.0,
    window_size: tuple[int, int] = (-1, -1),  # (tokens left, tokens right)
)

# Forward
decoder(
    x: Tensor,
    memory: Tensor = None,              # Encoder output for cross-attention
    x_cu_seqlens: Tensor = None,
    x_max_seqlen: int = None,
    memory_cu_seqlens: Tensor = None,   # For varlen cross-attention
    memory_max_seqlen: int = None,
    inference_params: InferenceParams = None,  # For KV-cache
) -> Tensor
```

## Notes

## Sliding-window self-attention

Both transformer constructors accept `window_size=(left, right)`, which is
passed to FlashAttention for self-attention in standard, varlen, and KV-cache
modes. The default `(-1, -1)` keeps full attention.

This option applies only to self-attention. Cross-attention currently remains
full attention: `FlashCrossAttention` does not accept or apply a
`window_size`. If local cross-attention is needed later, it will require a
separate query-to-memory window definition and corresponding changes to the
FlashAttention cross-attention calls.

For a bidirectional local encoder, use a symmetric window:

```python
encoder = MyTransformerEncoder(
    num_layers=4, d_model=512, num_heads=8,
    window_size=(128, 128),
)
```

For a causal decoder, set the right context to zero:

```python
decoder = MyTransformerDecoder(
    num_layers=8, d_model=512, num_heads=8,
    cross_attn_layers=[],
    window_size=(1023, 0),
)
```

The window is applied independently inside each packed sequence; `cu_seqlens`
boundaries still prevent attention across separate sequences. The decoder's
causal mask is combined with the window, so future tokens remain inaccessible.

- Input tensors must be on CUDA
- Use `bfloat16` for training stability, `float16` also supported
- Varlen mode uses 2D tensors `[total_tokens, d_model]`
- Standard mode uses 3D tensors `[batch, seq_len, d_model]`
- `cu_seqlens` must be `int32` dtype
- Cross-attention in varlen mode requires matching batch sizes (same number of sequences in source and target)
