"""
Modern Transformer implementation with FlashAttention and varlen support.
"""

from .model import MyTransformerBlock, MyTransformerEncoder, MyTransformerDecoder

__version__ = "0.1.0"

__all__ = [
    "MyTransformerBlock",
    "MyTransformerEncoder", 
    "MyTransformerDecoder",
]
