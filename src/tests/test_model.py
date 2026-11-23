"""
Tests for MyTransformerEncoder, MyTransformerDecoder, and combined Encoder+Decoder.

Test modes:
- Training (varlen): 2D packed input [total_tokens, d_model] with cu_seqlens
- Inference (standard): 3D input [batch, seq_len, d_model] with optional KV-cache
"""
import pytest
import torch
from flash_attn.utils.generation import InferenceParams

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])
from transformer_from_scratch.model import MyTransformerEncoder, MyTransformerDecoder, MyTransformerBlock


# Skip all tests if CUDA is not available (FlashAttention requires CUDA)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available, FlashAttention requires CUDA"
)

# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture
def device():
    return torch.device("cuda")

@pytest.fixture
def dtype():
    return torch.float16  # FlashAttention typically uses fp16/bf16

@pytest.fixture
def model_config():
    """Small model config for testing."""
    return {
        "d_model": 64,
        "self_num_q_heads": 4,
        "self_num_kv_heads": 4,
        "cross_num_q_heads": 4,
        "cross_num_kv_heads": 4,
        "num_layers": 2,
        "mlp_ratio": 2.68,
        "dropout": 0.0,
    }


def create_cu_seqlens(seq_lens: list[int], device: torch.device) -> tuple[torch.Tensor, int]:
    """
    Create cu_seqlens tensor from a list of sequence lengths.
    
    Args:
        seq_lens: List of sequence lengths for each sample in the batch
        device: torch device
        
    Returns:
        cu_seqlens: Cumulative sequence lengths [0, len1, len1+len2, ...]
        max_seqlen: Maximum sequence length
    """
    cu_seqlens = torch.tensor([0] + list(torch.cumsum(torch.tensor(seq_lens), dim=0)), 
                               dtype=torch.int32, device=device)
    max_seqlen = max(seq_lens)
    return cu_seqlens, max_seqlen


# =============================================================================
# ENCODER TESTS
# =============================================================================

class TestEncoder:
    """Tests for MyTransformerEncoder."""
    
    def test_encoder_standard_inference(self, device, dtype, model_config):
        """Test encoder with standard 3D input [batch, seq_len, d_model]."""
        encoder = MyTransformerEncoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
            mlp_ratio=model_config["mlp_ratio"],
            dropout=model_config["dropout"],
        ).to(device).to(dtype)
        
        batch_size = 2
        seq_len = 16
        x = torch.randn(batch_size, seq_len, model_config["d_model"], 
                       device=device, dtype=dtype)
        
        with torch.no_grad():
            output = encoder(x)
        
        assert output.shape == x.shape, f"Expected shape {x.shape}, got {output.shape}"
        assert output.dtype == dtype
        assert not torch.isnan(output).any(), "Output contains NaN values"
    
    def test_encoder_varlen_training(self, device, dtype, model_config):
        """Test encoder with varlen packed 2D input [total_tokens, d_model]."""
        encoder = MyTransformerEncoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
            mlp_ratio=model_config["mlp_ratio"],
            dropout=model_config["dropout"],
        ).to(device).to(dtype)
        
        # Simulate 3 sequences with different lengths
        seq_lens = [8, 12, 6]
        total_tokens = sum(seq_lens)
        
        x = torch.randn(total_tokens, model_config["d_model"], 
                       device=device, dtype=dtype)
        cu_seqlens, max_seqlen = create_cu_seqlens(seq_lens, device)
        
        # Forward pass (training mode)
        output = encoder(x, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
        
        assert output.shape == x.shape, f"Expected shape {x.shape}, got {output.shape}"
        assert output.dtype == dtype
        assert not torch.isnan(output).any(), "Output contains NaN values"
    
    def test_encoder_gradient_flow(self, device, dtype, model_config):
        """Test that gradients flow properly through encoder."""
        encoder = MyTransformerEncoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
        ).to(device).to(dtype)
        
        x = torch.randn(2, 8, model_config["d_model"], 
                       device=device, dtype=dtype, requires_grad=True)
        
        output = encoder(x)
        loss = output.sum()
        loss.backward()
        
        assert x.grad is not None, "Gradients not computed for input"
        assert not torch.isnan(x.grad).any(), "Gradient contains NaN values"


# =============================================================================
# DECODER TESTS
# =============================================================================

class TestDecoder:
    """Tests for MyTransformerDecoder (without cross-attention)."""
    
    def test_decoder_standard_inference(self, device, dtype, model_config):
        """Test decoder with standard 3D input [batch, seq_len, d_model]."""
        decoder = MyTransformerDecoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
            cross_num_q_heads=None,
            cross_num_kv_heads=None,
            cross_attn_layers=[],  # No cross attention
            mlp_ratio=model_config["mlp_ratio"],
            dropout=model_config["dropout"],
        ).to(device).to(dtype)
        
        batch_size = 2
        seq_len = 16
        x = torch.randn(batch_size, seq_len, model_config["d_model"], 
                       device=device, dtype=dtype)
        
        with torch.no_grad():
            output = decoder(x)
        
        assert output.shape == x.shape, f"Expected shape {x.shape}, got {output.shape}"
        assert output.dtype == dtype
        assert not torch.isnan(output).any(), "Output contains NaN values"
    
    def test_decoder_varlen_training(self, device, dtype, model_config):
        """Test decoder with varlen packed 2D input [total_tokens, d_model]."""
        decoder = MyTransformerDecoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
            cross_num_q_heads=None,
            cross_num_kv_heads=None,
            cross_attn_layers=[],  # No cross attention
            mlp_ratio=model_config["mlp_ratio"],
            dropout=model_config["dropout"],
        ).to(device).to(dtype)
        
        # Simulate 3 sequences with different lengths
        seq_lens = [8, 12, 6]
        total_tokens = sum(seq_lens)
        
        x = torch.randn(total_tokens, model_config["d_model"], 
                       device=device, dtype=dtype)
        cu_seqlens, max_seqlen = create_cu_seqlens(seq_lens, device)
        
        # Forward pass (training mode)
        output = decoder(x, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
        
        assert output.shape == x.shape, f"Expected shape {x.shape}, got {output.shape}"
        assert output.dtype == dtype
        assert not torch.isnan(output).any(), "Output contains NaN values"
    
    def test_decoder_kv_cache_inference(self, device, dtype, model_config):
        """Test decoder with KV-cache for autoregressive inference."""
        num_layers = model_config["num_layers"]
        d_model = model_config["d_model"]
        self_num_q_heads = model_config["self_num_q_heads"]
        self_num_kv_heads = model_config["self_num_kv_heads"]
        
        decoder = MyTransformerDecoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            cross_attn_layers=[],
            mlp_ratio=model_config["mlp_ratio"],
            dropout=model_config["dropout"],
        ).to(device).to(dtype)
        
        batch_size = 2
        max_seq_len = 32
        
        # Create InferenceParams for KV-cache
        inference_params = InferenceParams(
            max_seqlen=max_seq_len,
            max_batch_size=batch_size,
        )
        
        with torch.no_grad():
            # Prefill phase: process initial context
            prefill_len = 8
            x_prefill = torch.randn(batch_size, prefill_len, d_model, 
                                   device=device, dtype=dtype)
            output_prefill = decoder(x_prefill, inference_params=inference_params)
            
            assert output_prefill.shape == x_prefill.shape
            # Manually update seqlen_offset after prefill (flash_attn convention)
            inference_params.seqlen_offset += prefill_len
            
            # Decode phase: process one token at a time
            for step in range(4):
                x_step = torch.randn(batch_size, 1, d_model, 
                                    device=device, dtype=dtype)
                output_step = decoder(x_step, inference_params=inference_params)
                
                assert output_step.shape == (batch_size, 1, d_model)
                # Manually update seqlen_offset after each decode step
                inference_params.seqlen_offset += 1
            
            assert inference_params.seqlen_offset == prefill_len + 4
        
        assert not torch.isnan(output_step).any(), "Output contains NaN values"
    
    def test_decoder_gradient_flow(self, device, dtype, model_config):
        """Test that gradients flow properly through decoder."""
        decoder = MyTransformerDecoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
            cross_num_q_heads=None,
            cross_num_kv_heads=None,
            cross_attn_layers=[],
        ).to(device).to(dtype)
        
        x = torch.randn(2, 8, model_config["d_model"], 
                       device=device, dtype=dtype, requires_grad=True)
        
        output = decoder(x)
        loss = output.sum()
        loss.backward()
        
        assert x.grad is not None, "Gradients not computed for input"
        assert not torch.isnan(x.grad).any(), "Gradient contains NaN values"


# =============================================================================
# ENCODER + DECODER TESTS
# =============================================================================

class TestEncoderDecoder:
    """Tests for combined Encoder + Decoder with cross-attention."""
    
    def test_enc_dec_standard_inference(self, device, dtype, model_config):
        """Test encoder-decoder with standard 3D inputs."""
        encoder = MyTransformerEncoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
        ).to(device).to(dtype)
        
        # Decoder with cross-attention on all layers
        decoder = MyTransformerDecoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
            cross_num_q_heads=model_config["cross_num_q_heads"],
            cross_num_kv_heads=model_config["cross_num_kv_heads"],
            cross_attn_layers=list(range(model_config["num_layers"])),
        ).to(device).to(dtype)
        
        batch_size = 2
        src_len = 12
        tgt_len = 8
        
        # Source (encoder input)
        src = torch.randn(batch_size, src_len, model_config["d_model"], 
                         device=device, dtype=dtype)
        # Target (decoder input)
        tgt = torch.randn(batch_size, tgt_len, model_config["d_model"], 
                         device=device, dtype=dtype)
        
        with torch.no_grad():
            # Encode source
            memory = encoder(src)
            
            # Decode with cross-attention to encoder output
            output = decoder(tgt, memory=memory)
        
        assert memory.shape == src.shape
        assert output.shape == tgt.shape
        assert not torch.isnan(output).any(), "Output contains NaN values"
    
    def test_enc_dec_varlen_training(self, device, dtype, model_config):
        """Test encoder-decoder with varlen packed inputs (training mode)."""
        encoder = MyTransformerEncoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
        ).to(device).to(dtype)
        
        decoder = MyTransformerDecoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
            cross_num_q_heads=model_config["cross_num_q_heads"],
            cross_num_kv_heads=model_config["cross_num_kv_heads"],
            cross_attn_layers=list(range(model_config["num_layers"])),
        ).to(device).to(dtype)
        
        # Packed source sequences
        src_seq_lens = [10, 14, 8]
        src_total = sum(src_seq_lens)
        src = torch.randn(src_total, model_config["d_model"], device=device, dtype=dtype)
        src_cu_seqlens, src_max_seqlen = create_cu_seqlens(src_seq_lens, device)
        
        # Packed target sequences
        tgt_seq_lens = [6, 8, 4]
        tgt_total = sum(tgt_seq_lens)
        tgt = torch.randn(tgt_total, model_config["d_model"], device=device, dtype=dtype)
        tgt_cu_seqlens, tgt_max_seqlen = create_cu_seqlens(tgt_seq_lens, device)
        
        # Encode
        memory = encoder(src, x_cu_seqlens=src_cu_seqlens, x_max_seqlen=src_max_seqlen)
        
        # Decode with cross-attention
        output = decoder(
            tgt,
            memory=memory,
            x_cu_seqlens=tgt_cu_seqlens,
            x_max_seqlen=tgt_max_seqlen,
            memory_cu_seqlens=src_cu_seqlens,
            memory_max_seqlen=src_max_seqlen,
        )
        
        assert memory.shape == src.shape
        assert output.shape == tgt.shape
        assert not torch.isnan(output).any(), "Output contains NaN values"
    
    def test_enc_dec_kv_cache_inference(self, device, dtype, model_config):
        """Test encoder-decoder with KV-cache for autoregressive decoding."""
        num_layers = model_config["num_layers"]
        d_model = model_config["d_model"]
        self_num_q_heads = model_config["self_num_q_heads"]
        self_num_kv_heads = model_config["self_num_kv_heads"]
        cross_num_q_heads = model_config["cross_num_q_heads"]
        cross_num_kv_heads = model_config["cross_num_kv_heads"]
        
        encoder = MyTransformerEncoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
        ).to(device).to(dtype)
        
        decoder = MyTransformerDecoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            cross_num_q_heads=cross_num_q_heads,
            cross_num_kv_heads=cross_num_kv_heads,
            cross_attn_layers=list(range(num_layers)),
        ).to(device).to(dtype)
        
        batch_size = 2
        src_len = 12
        max_tgt_len = 32
        
        # Encode source (done once)
        src = torch.randn(batch_size, src_len, d_model, device=device, dtype=dtype)
        
        with torch.no_grad():
            memory = encoder(src)
        
        # Setup KV-cache for decoder
        inference_params = InferenceParams(
            max_seqlen=max_tgt_len,
            max_batch_size=batch_size,
        )
        
        with torch.no_grad():
            # Prefill decoder with initial target tokens
            prefill_len = 4
            tgt_prefill = torch.randn(batch_size, prefill_len, d_model, 
                                     device=device, dtype=dtype)
            output_prefill = decoder(tgt_prefill, memory=memory, 
                                    inference_params=inference_params)
            
            assert output_prefill.shape == tgt_prefill.shape
            # Manually update seqlen_offset after prefill
            inference_params.seqlen_offset += prefill_len
            
            # Autoregressive decoding
            for step in range(4):
                tgt_step = torch.randn(batch_size, 1, d_model, 
                                      device=device, dtype=dtype)
                output_step = decoder(tgt_step, memory=memory, 
                                     inference_params=inference_params)
                
                assert output_step.shape == (batch_size, 1, d_model)
                # Manually update seqlen_offset after each step
                inference_params.seqlen_offset += 1
        
        assert not torch.isnan(output_step).any(), "Output contains NaN values"
    
    def test_enc_dec_gradient_flow(self, device, dtype, model_config):
        """Test end-to-end gradient flow through encoder-decoder."""
        encoder = MyTransformerEncoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
        ).to(device).to(dtype)
        
        decoder = MyTransformerDecoder(
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
            cross_num_q_heads=model_config["cross_num_q_heads"],
            cross_num_kv_heads=model_config["cross_num_kv_heads"],
            cross_attn_layers=list(range(model_config["num_layers"])),
        ).to(device).to(dtype)
        
        src = torch.randn(2, 8, model_config["d_model"], 
                         device=device, dtype=dtype, requires_grad=True)
        tgt = torch.randn(2, 6, model_config["d_model"], 
                         device=device, dtype=dtype, requires_grad=True)
        
        memory = encoder(src)
        output = decoder(tgt, memory=memory)
        loss = output.sum()
        loss.backward()
        
        assert src.grad is not None, "Gradients not computed for source"
        assert tgt.grad is not None, "Gradients not computed for target"
        assert not torch.isnan(src.grad).any(), "Source gradient contains NaN"
        assert not torch.isnan(tgt.grad).any(), "Target gradient contains NaN"


# =============================================================================
# TRANSFORMER BLOCK TESTS
# =============================================================================

class TestTransformerBlock:
    """Tests for individual MyTransformerBlock."""
    
    def test_block_encoder_mode(self, device, dtype, model_config):
        """Test block in encoder mode (no causal, no cross-attn)."""
        block = MyTransformerBlock(
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
            cross_num_q_heads=None,
            cross_num_kv_heads=None,
            layer_idx=None,
            causal=False,
            use_cross_attn=False,
        ).to(device).to(dtype)
        
        x = torch.randn(2, 8, model_config["d_model"], device=device, dtype=dtype)
        
        with torch.no_grad():
            output = block(x)
        
        assert output.shape == x.shape
    
    def test_block_decoder_mode(self, device, dtype, model_config):
        """Test block in decoder mode (causal, no cross-attn)."""
        block = MyTransformerBlock(
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
            cross_num_q_heads=None,
            cross_num_kv_heads=None,
            layer_idx=0,
            causal=True,
            use_cross_attn=False,
        ).to(device).to(dtype)
        
        x = torch.randn(2, 8, model_config["d_model"], device=device, dtype=dtype)
        
        with torch.no_grad():
            output = block(x)
        
        assert output.shape == x.shape
    
    def test_block_with_cross_attn(self, device, dtype, model_config):
        """Test block with cross-attention enabled."""
        block = MyTransformerBlock(
            d_model=model_config["d_model"],
            self_num_q_heads=model_config["self_num_q_heads"],
            self_num_kv_heads=model_config["self_num_kv_heads"],
            cross_num_q_heads=model_config["cross_num_q_heads"],
            cross_num_kv_heads=model_config["cross_num_kv_heads"],
            layer_idx=0,
            causal=True,
            use_cross_attn=True,
        ).to(device).to(dtype)
        
        x = torch.randn(2, 8, model_config["d_model"], device=device, dtype=dtype)
        memory = torch.randn(2, 12, model_config["d_model"], device=device, dtype=dtype)
        
        with torch.no_grad():
            output = block(x, memory=memory)
        
        assert output.shape == x.shape
