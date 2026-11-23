import torch
import torch.nn as nn
import time
import math
from torch.nn.utils.rnn import pad_sequence

# --- Import your custom model ---

from model import MyTransformerDecoder

# --- Configuration ---
BATCH_SIZE = 64
AVG_SEQ_LEN = 1024
MAX_SEQ_LEN = 2048   
D_MODEL = 1024
N_HEAD = 16
N_KV_HEAD = N_HEAD
N_LAYER = 6
D_FFN = 4 * D_MODEL  
DTYPE = torch.bfloat16
DEVICE = "cuda"

# Enable Tensor Cores
torch.set_float32_matmul_precision('high')

def generate_ragged_data():
    """
    Generates realistic training data where sequences have different lengths.
    """
    # 1. Generate random lengths
    lengths = torch.randint(low=128, high=MAX_SEQ_LEN, size=(BATCH_SIZE,))
    
    # 2. Generate raw tokens
    seqs = [torch.randn(L, D_MODEL, dtype=DTYPE, device=DEVICE) for L in lengths]
    
    # --- Format 1: Padded for Standard PyTorch ---
    # Shape: [Batch, Max_Len, Dim]
    padded_input = pad_sequence(seqs, batch_first=True, padding_value=0.0)
    
    # Create Padding Mask (True where padding exists)
    src_key_padding_mask = torch.zeros(BATCH_SIZE, padded_input.size(1), dtype=torch.bool, device=DEVICE)
    for i, length in enumerate(lengths):
        src_key_padding_mask[i, length:] = True
        
    # --- Format 2: Packed for Flash Attention ---
    # Shape: [Total_Tokens, Dim]
    packed_input = torch.cat(seqs, dim=0)
    
    # Create cu_seqlens
    cu_seqlens = torch.zeros(BATCH_SIZE + 1, dtype=torch.int32, device=DEVICE)
    cumsum = torch.cumsum(lengths, dim=0).to(torch.int32)
    cu_seqlens[1:] = cumsum
    
    max_seqlen_actual = int(lengths.max().item())
    
    return padded_input, src_key_padding_mask, packed_input, cu_seqlens, max_seqlen_actual

def benchmark_model(name, model_func, input_args, steps=50):
    """
    Generic benchmarking function using CUDA Events.
    """
    # Force garbage collection
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    # Warmup
    print(f"WARMUP: {name}...")
    for _ in range(10):
        # UPDATED: Modern autocast syntax
        with torch.amp.autocast('cuda', dtype=DTYPE):
            _ = model_func(*input_args)
    torch.cuda.synchronize()
    
    # Benchmark
    print(f"BENCHMARKING: {name}...")
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    for _ in range(steps):
        with torch.amp.autocast('cuda', dtype=DTYPE):
            _ = model_func(*input_args)
    end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = start_event.elapsed_time(end_event)
    avg_time_ms = elapsed_time_ms / steps
    max_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
    
    return avg_time_ms, max_mem_gb

def run_comparison():
    print(f"--- Environment Config ---")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Torch Version: {torch.__version__}")
    print(f"DType: {DTYPE}")
    print(f"--------------------------\n")

    # 1. Prepare Data
    x_padded, pad_mask, x_packed, cu_seqlens, max_seqlen = generate_ragged_data()
    print(f"Data Stats:")
    print(f"  Padded Shape: {x_padded.shape}")
    print(f"  Packed Shape: {x_packed.shape}")
    print(f"  Efficiency Gain: {100 * (1 - x_packed.shape[0] / x_padded.numel()):.2f}% wasted space in padded.\n")

    # ---------------------------------------------------------
    # CONTENDER 1: PyTorch Built-in (Compiled)
    # ---------------------------------------------------------
    baseline_layer = nn.TransformerEncoderLayer(
        d_model=D_MODEL, 
        nhead=N_HEAD, 
        dim_feedforward=D_FFN, 
        dropout=0.0, 
        batch_first=True,
        activation="gelu",
        norm_first=True 
    )
    baseline_model = nn.TransformerEncoder(baseline_layer, num_layers=N_LAYER).to(DEVICE).to(DTYPE)
    
    print("Compiling Baseline Model...")
    # NOTE: If max-autotune fails on your specific setup, use mode="reduce-overhead"
    baseline_compiled = torch.compile(baseline_model, mode="max-autotune")

    # ---------------------------------------------------------
    # CONTENDER 2: Your Custom Model
    # ---------------------------------------------------------
    custom_model = MyTransformerDecoder(
        num_layers=N_LAYER,
        d_model=D_MODEL,
        self_num_q_heads=N_HEAD,
        self_num_kv_heads=N_KV_HEAD,
        cross_num_q_heads=None,
        cross_num_kv_heads=None,
        cross_attn_layers=[], 
        mlp_ratio=4.0, 
    ).to(DEVICE).to(DTYPE)
    
    print("Compiling Custom Model...")
    custom_compiled = torch.compile(custom_model, mode="max-autotune")

    # ---------------------------------------------------------
    # RUN BENCHMARKS
    # ---------------------------------------------------------
    
    # Run Baseline
    # FIXED: Passed arguments as [src, mask, src_key_padding_mask]
    # We pass None for mask (attention mask), and pad_mask for src_key_padding_mask
    base_time, base_mem = benchmark_model(
        "PyTorch Built-in (Compiled)", 
        baseline_compiled, 
        [x_padded, None, pad_mask],
        steps=200
    )

    # Run Custom
    # Inputs: x, encoder_states, cu_seqlens, max_seqlen
    custom_time, custom_mem = benchmark_model(
        "Custom Flash Model (Compiled)", 
        custom_compiled, 
        [x_packed, None, cu_seqlens, max_seqlen],
        steps=200
    )

    # ---------------------------------------------------------
    # RESULTS
    # ---------------------------------------------------------
    print(f"\n{'='*40}")
    print(f"FINAL RESULTS (Lower Time is Better)")
    print(f"{'='*40}")
    print(f"{'Model':<30} | {'Latency (ms)':<15} | {'VRAM (GB)':<10}")
    print(f"-"*60)
    print(f"{'PyTorch Built-in':<30} | {base_time:.4f}          | {base_mem:.2f}")
    print(f"{'Custom Modern Arch':<30} | {custom_time:.4f}          | {custom_mem:.2f}")
    print(f"-"*60)
    
    speedup = base_time / custom_time
    print(f"\nSpeedup Factor: {speedup:.2f}x faster")

if __name__ == "__main__":
    run_comparison()
