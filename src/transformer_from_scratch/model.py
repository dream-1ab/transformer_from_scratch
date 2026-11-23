import math
import torch
import torch.nn as nn
from typing import Optional, List, Union, Any

# -----------------------------------------------------------------------------
# Imports & Type Definitions
# -----------------------------------------------------------------------------

# Ensure you have installed: pip install flash-attn --no-build-isolation
from flash_attn.modules.mlp import GatedMlp
from flash_attn import (
    flash_attn_func,
    flash_attn_kvpacked_func,
    flash_attn_varlen_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_with_kvcache,
)
from flash_attn.layers.rotary import RotaryEmbedding, apply_rotary_emb
from flash_attn.ops.triton.layer_norm import RMSNorm
from flash_attn.utils.generation import InferenceParams


class FlashSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        causal: bool,
        dropout: float,
        layer_idx: Optional[int],
        rotary_emb_dim: Optional[int],
        rotary_emb_base: float,
        rotary_emb_scale_base: Optional[float],
        rotary_emb_interleaved: bool,
        window_size: tuple[int, int] = (-1, -1),
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        if rotary_emb_dim is None:
            rotary_emb_dim = self.head_dim
        assert rotary_emb_dim <= self.head_dim, "rotary_emb_dim must be <= head_dim"
        if rotary_emb_dim > 0:
            assert rotary_emb_dim % 2 == 0, "rotary_emb_dim must be even"
        self.rotary_emb_dim = rotary_emb_dim
        self.causal = causal
        self.window_size = window_size
        self.dropout = dropout
        self.layer_idx = layer_idx
        self.softmax_scale = 1.0 / math.sqrt(self.head_dim)

        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.rotary_emb = None
        if self.rotary_emb_dim > 0:
            self.rotary_emb = RotaryEmbedding(
                self.rotary_emb_dim,
                base=rotary_emb_base,
                scale_base=rotary_emb_scale_base,
                interleaved=rotary_emb_interleaved,
            )

    def _get_rotary_cos_sin(self, max_seqlen: int, device: torch.device, dtype: torch.dtype):
        assert self.rotary_emb is not None
        if torch.compiler.is_compiling():
            return self._compute_rotary_cos_sin(max_seqlen, device, dtype)
        self.rotary_emb._update_cos_sin_cache(max_seqlen, device=device, dtype=dtype)
        cos = self.rotary_emb._cos_cached
        sin = self.rotary_emb._sin_cached
        if self.rotary_emb.scale is None:
            cos_k = cos
            sin_k = sin
        else:
            cos_k = self.rotary_emb._cos_k_cached
            sin_k = self.rotary_emb._sin_k_cached
        return cos, sin, cos_k, sin_k

    def _compute_rotary_cos_sin(
        self,
        max_seqlen: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.rotary_emb is not None
        inv_freq = self.rotary_emb.inv_freq
        if inv_freq.dtype != torch.float32:
            inv_freq = inv_freq.float()
        t = torch.arange(max_seqlen, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq.to(device))
        if self.rotary_emb.scale is None:
            cos = torch.cos(freqs).to(dtype)
            sin = torch.sin(freqs).to(dtype)
            return cos, sin, cos, sin

        power = (
            torch.arange(max_seqlen, dtype=self.rotary_emb.scale.dtype, device=device)
            - max_seqlen // 2
        ) / self.rotary_emb.scale_base
        scale = self.rotary_emb.scale.to(device=device) ** power.reshape(-1, 1)
        cos = (torch.cos(freqs) * scale).to(dtype)
        sin = (torch.sin(freqs) * scale).to(dtype)
        cos_k = (torch.cos(freqs) / scale).to(dtype)
        sin_k = (torch.sin(freqs) / scale).to(dtype)
        return cos, sin, cos_k, sin_k

    def _apply_rotary(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        max_seqlen: int,
        cu_seqlens: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin, cos_k, sin_k = self._get_rotary_cos_sin(max_seqlen, q.device, q.dtype)
        q = apply_rotary_emb(
            q,
            cos,
            sin,
            interleaved=self.rotary_emb.interleaved,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        k = apply_rotary_emb(
            k,
            cos_k,
            sin_k,
            interleaved=self.rotary_emb.interleaved,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        return q, k

    def _get_kv_cache(
        self,
        inference_params: InferenceParams,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        assert self.layer_idx is not None, "layer_idx is required for KV cache"
        max_batch = inference_params.max_batch_size
        max_seqlen = inference_params.max_seqlen
        cache = inference_params.key_value_memory_dict.get(self.layer_idx)
        expected_shape = (max_batch, max_seqlen, 2, self.num_heads, self.head_dim)
        if cache is None or cache.shape != expected_shape or cache.device != device or cache.dtype != dtype:
            cache = torch.empty(expected_shape, device=device, dtype=dtype)
            inference_params.key_value_memory_dict[self.layer_idx] = cache
        return cache[:batch_size]

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        inference_params: Optional[InferenceParams] = None,
    ) -> torch.Tensor:
        if cu_seqlens is not None:
            assert inference_params is None, "inference_params not supported with packed inputs"
            assert max_seqlen is not None, "max_seqlen required for packed inputs"
            total_tokens = x.shape[0]
            qkv = self.Wqkv(x).reshape(total_tokens, 3, self.num_heads, self.head_dim)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            if self.rotary_emb_dim > 0:
                q, k = self._apply_rotary(q, k, max_seqlen, cu_seqlens)
            attn_out = flash_attn_varlen_func(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                dropout_p=self.dropout if self.training else 0.0,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
                window_size=self.window_size,
            )
            return self.out_proj(attn_out.reshape(total_tokens, -1))

        batch, seqlen = x.shape[:2]
        qkv = self.Wqkv(x).reshape(batch, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        if inference_params is not None:
            kv_cache = self._get_kv_cache(inference_params, batch, x.device, q.dtype)
            k_cache = kv_cache[:, :, 0]
            v_cache = kv_cache[:, :, 1]
            cache_seqlens = (
                inference_params.lengths_per_sample
                if inference_params.lengths_per_sample is not None
                else inference_params.seqlen_offset
            )
            if isinstance(cache_seqlens, torch.Tensor) and cache_seqlens.dtype != torch.int32:
                cache_seqlens = cache_seqlens.to(torch.int32)
            if self.rotary_emb_dim > 0:
                rotary_cos, rotary_sin, _, _ = self._get_rotary_cos_sin(
                    inference_params.max_seqlen, x.device, x.dtype
                )
                attn_out = flash_attn_with_kvcache(
                    q,
                    k_cache,
                    v_cache,
                    k,
                    v,
                    rotary_cos=rotary_cos,
                    rotary_sin=rotary_sin,
                    cache_seqlens=cache_seqlens,
                    softmax_scale=self.softmax_scale,
                    causal=self.causal,
                    window_size=self.window_size,
                    rotary_interleaved=self.rotary_emb.interleaved,
                )
            else:
                attn_out = flash_attn_with_kvcache(
                    q,
                    k_cache,
                    v_cache,
                    k,
                    v,
                    cache_seqlens=cache_seqlens,
                    softmax_scale=self.softmax_scale,
                    causal=self.causal,
                )
            return self.out_proj(attn_out.reshape(batch, seqlen, -1))

        if self.rotary_emb_dim > 0:
            q, k = self._apply_rotary(q, k, seqlen, None)
        attn_out = flash_attn_func(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            softmax_scale=self.softmax_scale,
            causal=self.causal,
            window_size=self.window_size,
        )
        return self.out_proj(attn_out.reshape(batch, seqlen, -1))


class FlashCrossAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.softmax_scale = 1.0 / math.sqrt(self.head_dim)

        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wkv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        cu_seqlens_k: Optional[torch.Tensor] = None,
        max_seqlen_k: Optional[int] = None,
    ) -> torch.Tensor:
        if cu_seqlens is not None:
            assert max_seqlen is not None, "max_seqlen required for packed inputs"
            assert cu_seqlens_k is not None, "cu_seqlens_k required for packed inputs"
            assert max_seqlen_k is not None, "max_seqlen_k required for packed inputs"
            total_q = x.shape[0]
            total_k = memory.shape[0]
            q = self.Wq(x).reshape(total_q, self.num_heads, self.head_dim)
            kv = self.Wkv(memory).reshape(total_k, 2, self.num_heads, self.head_dim)
            attn_out = flash_attn_varlen_kvpacked_func(
                q,
                kv,
                cu_seqlens,
                cu_seqlens_k,
                max_seqlen,
                max_seqlen_k,
                dropout_p=self.dropout if self.training else 0.0,
                softmax_scale=self.softmax_scale,
                causal=False,
            )
            return self.out_proj(attn_out.reshape(total_q, -1))

        batch, seqlen = x.shape[:2]
        seqlen_k = memory.shape[1]
        q = self.Wq(x).reshape(batch, seqlen, self.num_heads, self.head_dim)
        kv = self.Wkv(memory).reshape(batch, seqlen_k, 2, self.num_heads, self.head_dim)
        attn_out = flash_attn_kvpacked_func(
            q,
            kv,
            dropout_p=self.dropout if self.training else 0.0,
            softmax_scale=self.softmax_scale,
            causal=False,
        )
        return self.out_proj(attn_out.reshape(batch, seqlen, -1))

class MyTransformerBlock(nn.Module):
    """
    Modern Transformer Block (2026 Standard).
    - RMSNorm (Pre-Norm)
    - FlashAttention (Bias=False, KV-Cache enabled via layer_idx)
    - SwiGLU (Bias=False)
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        layer_idx: Optional[int],  # <--- CRITICAL: Required for KV Cache indexing
        causal: bool = False,
        use_cross_attn: bool = False,
        mlp_ratio: float = 2.68,
        dropout: float = 0.0,
        rotary_emb_dim: Optional[int] = None,
        rotary_emb_base: float = 10000.0,
        rotary_emb_scale_base: Optional[float] = None,
        rotary_emb_interleaved: bool = False,
        window_size: tuple[int, int] = (-1, -1),
    ):
        super().__init__()
        self.use_cross_attn = use_cross_attn
        self.layer_idx = layer_idx

        # 1. Self Attention
        self.norm1 = RMSNorm(d_model, eps=5e-5)
        self.self_attn = FlashSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            causal=causal,
            dropout=dropout,
            layer_idx=layer_idx,
            rotary_emb_dim=rotary_emb_dim,
            rotary_emb_base=rotary_emb_base,
            rotary_emb_scale_base=rotary_emb_scale_base,
            rotary_emb_interleaved=rotary_emb_interleaved,
            window_size=window_size,
        )

        # 2. Cross Attention
        self.cross_attn: Optional[FlashCrossAttention] = None
        self.norm_cross: Optional[RMSNorm] = None
        if self.use_cross_attn:
            self.norm_cross = RMSNorm(d_model, eps=5e-5)
            # Note: We usually do NOT pass layer_idx to cross_attn because 
            # standard KV caching is for the autoregressive self-attention sequence.
            # Encoder states are typically static during decoding.
            self.cross_attn = FlashCrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
            )

        # 3. MLP (SwiGLU)
        self.norm2 = RMSNorm(d_model, eps=5e-5)
        self.mlp = GatedMlp(
            in_features=d_model,
            hidden_features=int(d_model * mlp_ratio),
            activation=nn.SiLU(),
            bias1=False,
            bias2=False,
            device=None
        )

    def forward(
        self, 
        layer_input: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        layer_input_cu_seqlens: Optional[torch.Tensor] = None,
        layer_input_max_seqlen: Optional[int] = None,
        memory_cu_seqlens: Optional[torch.Tensor] = None,
        memory_max_seqlen: Optional[int] = None,
        inference_params: Optional[InferenceParams] = None
    ) -> torch.Tensor:
        
        # --- Guards ---
        if layer_input.dim() == 2: # Varlen packing check
            assert layer_input_cu_seqlens is not None, "cu_seqlens required for packed 2D inputs"
            assert layer_input_max_seqlen is not None, "max_seqlen required for packed 2D inputs"

        # --- 1. Self Attention ---
        out = self.norm1(layer_input)
        out = self.self_attn(
            out, 
            cu_seqlens=layer_input_cu_seqlens, 
            max_seqlen=layer_input_max_seqlen,
            inference_params=inference_params
        )
        layer_input = layer_input + out

        # --- 2. Cross Attention ---
        if self.use_cross_attn:
            if layer_input.dim() == 2:
                assert memory is not None and memory_cu_seqlens is not None and memory_max_seqlen is not None, "Cross attention enabled but memory or memory_cu_seqlens or memory_max_seqlen is None"
            
            out = self.norm_cross(layer_input)
            out = self.cross_attn(
                out,
                memory=memory,
                cu_seqlens=layer_input_cu_seqlens,
                max_seqlen=layer_input_max_seqlen,
                cu_seqlens_k=memory_cu_seqlens,
                max_seqlen_k=memory_max_seqlen,
            )
            layer_input = layer_input + out

        # --- 3. MLP ---
        out = self.norm2(layer_input)
        out = self.mlp(out)
        layer_input = layer_input + out
        
        return layer_input

# -----------------------------------------------------------------------------
# Transformer Encoder
# -----------------------------------------------------------------------------
class MyTransformerEncoder(nn.Module):
    """
    Modes:
    - Varlen (2D packed): uses cu_seqlens/max_seqlen for implicit masking.
    - Standard (3D): no padding mask support; avoid padded batches.
    """
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 2.68, 
        dropout: float = 0.0,
        rotary_emb_dim: Optional[int] = None,
        rotary_emb_base: float = 10000.0,
        rotary_emb_scale_base: Optional[float] = None,
        rotary_emb_interleaved: bool = False,
        window_size: tuple[int, int] = (-1, -1),
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            MyTransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                # layer_idx=i,
                layer_idx=None,           #Are we need cache for encoder? no way? oh gemini...
                causal=False,
                use_cross_attn=False,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                rotary_emb_dim=rotary_emb_dim,
                rotary_emb_base=rotary_emb_base,
                rotary_emb_scale_base=rotary_emb_scale_base,
                rotary_emb_interleaved=rotary_emb_interleaved,
                window_size=window_size,
            )
            for i in range(num_layers) # <--- Iterate with index
        ])
        self.final_norm = RMSNorm(d_model, eps=5e-5)

    def forward(
        self, 
        x: torch.Tensor,
        x_cu_seqlens: Optional[torch.Tensor] = None,
        x_max_seqlen: Optional[int] = None
    ) -> torch.Tensor:
        
        assert x.dim() in [2, 3], f"Input shape must be [tokens, dim] or [batch, seq, dim], got {x.shape}"
        
        for layer in self.layers:
            layer: MyTransformerBlock
            x = layer(
                layer_input=x,
                layer_input_cu_seqlens=x_cu_seqlens, 
                layer_input_max_seqlen=x_max_seqlen,
            )
            
        x = self.final_norm(x)
        return x

# -----------------------------------------------------------------------------
# Transformer Decoder
# -----------------------------------------------------------------------------
class MyTransformerDecoder(nn.Module):
    """
    Modes:
    - Varlen (2D packed): uses cu_seqlens/max_seqlen for implicit masking.
    - Standard (3D): no padding mask support (including cross-attention); avoid padded batches.
    """
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        cross_attn_layers: List[int], 
        mlp_ratio: float = 2.68,
        dropout: float = 0.0,
        rotary_emb_dim: Optional[int] = None,
        rotary_emb_base: float = 10000.0,
        rotary_emb_scale_base: Optional[float] = None,
        rotary_emb_interleaved: bool = False,
        window_size: tuple[int, int] = (-1, -1),
    ):
        super().__init__()
        self.cross_attn_layers = cross_attn_layers
        # Strict Types Check
        assert isinstance(cross_attn_layers, list), "cross_attn_layers must be a list"
        assert all(isinstance(i, int) for i in cross_attn_layers), "cross_attn_layers elements must be ints"
        if len(cross_attn_layers) > 0:
            assert max(cross_attn_layers) < num_layers, "Cross attention layer index out of bounds"

        self.layers = nn.ModuleList([])
        
        for i in range(num_layers):
            should_use_cross = (i in cross_attn_layers)
            
            self.layers.append(
                MyTransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    layer_idx=i,        # <--- Pass index (0, 1, 2...)
                    causal=True,
                    use_cross_attn=should_use_cross,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    rotary_emb_dim=rotary_emb_dim,
                    rotary_emb_base=rotary_emb_base,
                    rotary_emb_scale_base=rotary_emb_scale_base,
                    rotary_emb_interleaved=rotary_emb_interleaved,
                    window_size=window_size,
                )
            )
            
        self.final_norm = RMSNorm(d_model, eps=5e-5)

    def forward(
        self, 
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        x_cu_seqlens: Optional[torch.Tensor] = None,
        x_max_seqlen: Optional[int] = None,
        memory_cu_seqlens: Optional[torch.Tensor] = None,
        memory_max_seqlen: Optional[int] = None,
        inference_params: Optional[InferenceParams] = None
    ) -> torch.Tensor:
        
        assert x.dim() in [2, 3], f"Input shape must be [tokens, dim] or [batch, seq, dim], got {x.shape}"
        if x.dim() == 2 and len(self.cross_attn_layers) > 0:
            assert memory is not None and memory_cu_seqlens is not None and memory_max_seqlen is not None, \
                "You must supply memory, memory_cu_seqlens, memory_max_seqlen for varlen mode with cross attention."
        
        for layer in self.layers:
            layer: MyTransformerBlock
            x = layer(
                layer_input=x, 
                memory=memory,
                layer_input_cu_seqlens=x_cu_seqlens,
                layer_input_max_seqlen=x_max_seqlen,
                memory_cu_seqlens=memory_cu_seqlens,
                memory_max_seqlen=memory_max_seqlen,
                inference_params=inference_params,
            )
            
        x = self.final_norm(x)
        return x
