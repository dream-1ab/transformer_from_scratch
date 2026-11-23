"""
Training/Learnability Tests for Transformer Components.

This module tests the model's ability to learn by overfitting on small datasets:
1. Encoder overfit test (sequence reconstruction)
2. Decoder overfit test (next character prediction)  
3. Encoder-Decoder overfit test (English to Uyghur translation)

Training uses varlen sequences [total_tokens, d_model] with cu_seqlens.
Inference uses standard [N, T, d_model] format.
"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler # type: ignore
from typing import List, Dict, Tuple, Optional
import random

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])
from transformer_from_scratch.model import MyTransformerEncoder, MyTransformerDecoder


# Skip all tests if CUDA is not available
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available, FlashAttention requires CUDA"
)


# =============================================================================
# DUMMY DATA: 100 English Sentences with Uyghur Translations
# =============================================================================

ENGLISH_SENTENCES = [
    "hello world",
    "good morning",
    "how are you",
    "i am fine",
    "thank you",
    "good bye",
    "see you later",
    "nice to meet you",
    "what is your name",
    "my name is john",
    "where are you from",
    "i am from china",
    "what time is it",
    "it is ten oclock",
    "i love you",
    "happy birthday",
    "good night",
    "have a nice day",
    "i am hungry",
    "i am thirsty",
    "the cat is cute",
    "the dog is big",
    "the sky is blue",
    "the sun is bright",
    "the moon is round",
    "i like music",
    "i like movies",
    "i like reading",
    "i like cooking",
    "i like traveling",
    "the book is good",
    "the food is hot",
    "the water is cold",
    "the weather is nice",
    "the house is large",
    "i can swim",
    "i can run",
    "i can sing",
    "i can dance",
    "i can write",
    "she is beautiful",
    "he is handsome",
    "they are happy",
    "we are friends",
    "you are welcome",
    "please help me",
    "excuse me",
    "i am sorry",
    "no problem",
    "of course",
    "the apple is red",
    "the banana is yellow",
    "the grass is green",
    "the snow is white",
    "the night is dark",
    "i go to school",
    "i go to work",
    "i go to home",
    "i go to market",
    "i go to park",
    "today is monday",
    "today is sunny",
    "today is cold",
    "today is hot",
    "today is windy",
    "i have a car",
    "i have a bike",
    "i have a phone",
    "i have a computer",
    "i have a dream",
    "the tree is tall",
    "the flower is pretty",
    "the bird can fly",
    "the fish can swim",
    "the baby is sleeping",
    "time flies fast",
    "life is short",
    "love is blind",
    "money is power",
    "knowledge is gold",
    "i want to eat",
    "i want to sleep",
    "i want to play",
    "i want to learn",
    "i want to rest",
    "summer is hot",
    "winter is cold",
    "spring is warm",
    "autumn is cool",
    "rain is falling",
    "one two three",
    "four five six",
    "seven eight nine",
    "ten hundred thousand",
    "first second third",
    "yes and no",
    "black and white",
    "up and down",
    "left and right",
    "big and small",
]

UYGHUR_SENTENCES = [
    "salam dunya",
    "xeyirlik etigen",
    "qalay siz",
    "men yaxshi",
    "rehmet sizge",
    "xeyr xosh",
    "kechiken korushemiz",
    "tonushqanliqqa xush",
    "ismingiz nime",
    "ismim john",
    "nedin keldingiz",
    "junggowdin keldim",
    "saat nechche",
    "saat on boldi",
    "sizni soyyimen",
    "tughulghan kuningghe mubarek",
    "xeyirlik kech",
    "kuningiz yaxshi otsun",
    "men ach",
    "men ussap ketti",
    "mushuk chirayliq",
    "it chong",
    "asman kok",
    "quyash yoruq",
    "ay togriliq",
    "muzika yaqturimen",
    "kino yaqturimen",
    "oqush yaqturimen",
    "tamaq pishurishni yaqturimen",
    "sayahetni yaqturimen",
    "kitab yaxshi",
    "tamaq issiq",
    "su soghuq",
    "hawa yaxshi",
    "oy chong",
    "suzuleimen",
    "yughuruleimen",
    "naxsha eytaleimen",
    "ussul oynaleimen",
    "yazaleimen",
    "u chirayliq",
    "u kelishken",
    "ular xush",
    "biz dost",
    "qayturmisingiz",
    "manga yardem bering",
    "kechuring",
    "kechurung",
    "mesile yoq",
    "elwette",
    "alma qizil",
    "banan seriq",
    "ot yeshil",
    "qar aq",
    "kech qaranghul",
    "mektepke barimen",
    "ishqa barimen",
    "oyge qaytimen",
    "bazargha barimen",
    "bagqa barimen",
    "bugun dushenbe",
    "bugun quyashliiq",
    "bugun soghuq",
    "bugun issiq",
    "bugun shamal",
    "mashiinem bar",
    "welosipidim bar",
    "tilifonum bar",
    "kompyutirim bar",
    "arzuyum bar",
    "derex egiz",
    "gul chirayliq",
    "qush uchidu",
    "beliq suzidu",
    "bowa uxlawatidu",
    "waqit tez otidu",
    "hayat qisqa",
    "muhebbet kor",
    "pul kuch",
    "bilim altun",
    "yemekchimen",
    "uxlimaqchimen",
    "oynimaqchimen",
    "oginmekchimen",
    "dem almaqchimen",
    "yaz issiq",
    "qish soghuq",
    "bahar illiq",
    "kuz salqin",
    "yamghur yaghwatidu",
    "bir ikki uch",
    "tot besh alte",
    "yette sekkiz toqquz",
    "on yuz ming",
    "birinchi ikkinchi uchinchi",
    "hee we yaq",
    "qara we aq",
    "ustige we astigha",
    "sol we ong",
    "chong we kichik",
]

assert len(ENGLISH_SENTENCES) == 100
assert len(UYGHUR_SENTENCES) == 100


# =============================================================================
# CHARACTER TOKENIZER
# =============================================================================

class CharTokenizer:
    """Simple character-level tokenizer."""
    
    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    UNK_TOKEN = "<UNK>"
    
    def __init__(self, texts: List[str]):
        """Build vocabulary from texts."""
        # Collect all unique characters
        chars = set()
        for text in texts:
            chars.update(text)
        
        # Build vocab: special tokens + sorted chars
        self.special_tokens = [self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN, self.UNK_TOKEN]
        self.vocab = self.special_tokens + sorted(list(chars))
        
        self.char_to_idx: Dict[str, int] = {c: i for i, c in enumerate(self.vocab)}
        self.idx_to_char: Dict[int, str] = {i: c for i, c in enumerate(self.vocab)}
        
        self.pad_id = self.char_to_idx[self.PAD_TOKEN]
        self.bos_id = self.char_to_idx[self.BOS_TOKEN]
        self.eos_id = self.char_to_idx[self.EOS_TOKEN]
        self.unk_id = self.char_to_idx[self.UNK_TOKEN]
        
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
    
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Convert text to token ids."""
        ids = [self.char_to_idx.get(c, self.unk_id) for c in text]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids
    
    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """Convert token ids to text."""
        chars = []
        for idx in ids:
            char = self.idx_to_char.get(idx, self.UNK_TOKEN)
            if skip_special and char in self.special_tokens:
                continue
            chars.append(char)
        return "".join(chars)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_cu_seqlens(seq_lens: List[int], device: torch.device) -> Tuple[torch.Tensor, int]:
    """Create cumulative sequence lengths for varlen attention."""
    cu_seqlens = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seq_lens), dim=0)),
        dtype=torch.int32, device=device
    )
    max_seqlen = max(seq_lens)
    return cu_seqlens, max_seqlen


def pack_sequences(
    sequences: List[torch.Tensor], 
    device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Pack list of sequences into varlen format.
    
    Returns:
        packed: [total_tokens] packed tensor
        cu_seqlens: cumulative sequence lengths
        max_seqlen: maximum sequence length
    """
    seq_lens = [len(seq) for seq in sequences]
    packed = torch.cat(sequences).to(device)
    cu_seqlens, max_seqlen = create_cu_seqlens(seq_lens, device)
    return packed, cu_seqlens, max_seqlen


# =============================================================================
# MODEL WRAPPERS FOR TRAINING
# =============================================================================

class EncoderForReconstruction(nn.Module):
    """Encoder model for sequence reconstruction task.
    
    Task: Given input sequence, reconstruct it (autoencoder-like).
    FlashAttention requires bf16/fp16, so we cast appropriately.
    """
    
    def __init__(self, vocab_size: int, d_model: int, self_num_q_heads: int, self_num_kv_heads: Optional[int], num_layers: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.dtype = dtype
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.encoder = MyTransformerEncoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
        ).to(dtype)  # Cast encoder to bf16/fp16
        self.output_proj = nn.Linear(d_model, vocab_size)
        
    def forward(
        self, 
        x: torch.Tensor,
        cu_seqlens: torch.Tensor = None,
        max_seqlen: int = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [total_tokens] for varlen or [batch, seq_len] for standard
            cu_seqlens: cumulative sequence lengths (varlen mode)
            max_seqlen: max sequence length (varlen mode)
        Returns:
            logits: [total_tokens, vocab_size] or [batch, seq_len, vocab_size]
        """
        h = self.embedding(x)
        h = h.to(self.dtype)  # Cast to bf16/fp16 for FlashAttention
        
        # Varlen mode: [total_tokens, d_model]
        if cu_seqlens is not None:
            h = self.encoder(h, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
        # Standard mode: [batch, seq_len, d_model]
        else:
            h = self.encoder(h)
        
        h = h.float()  # Cast back to fp32 for output projection
        logits = self.output_proj(h)
        return logits


class DecoderForLM(nn.Module):
    """Decoder-only model for language modeling (next token prediction).
    
    Task: Causal language modeling - predict next character.
    FlashAttention requires bf16/fp16, so we cast appropriately.
    """
    
    def __init__(self, vocab_size: int, d_model: int, self_num_q_heads: int, self_num_kv_heads: Optional[int], num_layers: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.dtype = dtype
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.decoder = MyTransformerDecoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            cross_num_q_heads=None,
            cross_num_kv_heads=None,
            cross_attn_layers=[],  # No cross attention for LM
        ).to(dtype)  # Cast decoder to bf16/fp16
        self.output_proj = nn.Linear(d_model, vocab_size)
        
    def forward(
        self, 
        x: torch.Tensor,
        cu_seqlens: torch.Tensor = None,
        max_seqlen: int = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [total_tokens] for varlen or [batch, seq_len] for standard
        Returns:
            logits: [total_tokens, vocab_size] or [batch, seq_len, vocab_size]
        """
        h = self.embedding(x)
        h = h.to(self.dtype)  # Cast to bf16/fp16 for FlashAttention
        
        if cu_seqlens is not None:
            h = self.decoder(h, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
        else:
            h = self.decoder(h)
        
        h = h.float()  # Cast back to fp32 for output projection
        logits = self.output_proj(h)
        return logits


class EncoderDecoderForTranslation(nn.Module):
    """Encoder-Decoder model for translation task.
    
    Task: Translate English to Uyghur.
    FlashAttention requires bf16/fp16, so we cast appropriately.
    """
    
    def __init__(
        self, 
        src_vocab_size: int, 
        tgt_vocab_size: int,
        d_model: int, 
        self_num_q_heads: int, 
        self_num_kv_heads: Optional[int],
        cross_num_q_heads: Optional[int],
        cross_num_kv_heads: Optional[int],
        num_layers: int,
        dtype: torch.dtype = torch.bfloat16
    ):
        super().__init__()
        self.dtype = dtype
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        self.encoder = MyTransformerEncoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
        ).to(dtype)  # Cast encoder to bf16/fp16
        
        self.decoder = MyTransformerDecoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            cross_num_q_heads=cross_num_q_heads,
            cross_num_kv_heads=cross_num_kv_heads,
            cross_attn_layers=list(range(num_layers)),  # Cross attention on all layers
        ).to(dtype)  # Cast decoder to bf16/fp16
        
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)
        
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_cu_seqlens: torch.Tensor = None,
        src_max_seqlen: int = None,
        tgt_cu_seqlens: torch.Tensor = None,
        tgt_max_seqlen: int = None,
    ) -> torch.Tensor:
        """
        Args:
            src: source tokens [total_src_tokens] or [batch, src_len]
            tgt: target tokens [total_tgt_tokens] or [batch, tgt_len]
        Returns:
            logits: [total_tgt_tokens, tgt_vocab_size] or [batch, tgt_len, tgt_vocab_size]
        """
        # Encode source
        src_h = self.src_embedding(src)
        src_h = src_h.to(self.dtype)  # Cast to bf16/fp16
        
        if src_cu_seqlens is not None:
            memory = self.encoder(src_h, x_cu_seqlens=src_cu_seqlens, x_max_seqlen=src_max_seqlen)
        else:
            memory = self.encoder(src_h)
        
        # Decode target with cross attention to encoder
        tgt_h = self.tgt_embedding(tgt)
        tgt_h = tgt_h.to(self.dtype)  # Cast to bf16/fp16
        
        if tgt_cu_seqlens is not None:
            h = self.decoder(
                tgt_h,
                memory=memory,
                x_cu_seqlens=tgt_cu_seqlens,
                x_max_seqlen=tgt_max_seqlen,
                memory_cu_seqlens=src_cu_seqlens,
                memory_max_seqlen=src_max_seqlen,
            )
        else:
            h = self.decoder(tgt_h, memory=memory)
        
        h = h.float()  # Cast back to fp32 for output projection
        logits = self.output_proj(h)
        return logits


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def device():
    return torch.device("cuda")

@pytest.fixture
def dtype():
    return torch.bfloat16  # bfloat16 is more stable for training

@pytest.fixture
def en_tokenizer():
    """English character tokenizer."""
    return CharTokenizer(ENGLISH_SENTENCES)

@pytest.fixture
def ug_tokenizer():
    """Uyghur character tokenizer."""
    return CharTokenizer(UYGHUR_SENTENCES)

@pytest.fixture
def combined_tokenizer():
    """Combined tokenizer for both languages (shared vocab)."""
    return CharTokenizer(ENGLISH_SENTENCES + UYGHUR_SENTENCES)


# =============================================================================
# OVERFIT TESTS
# =============================================================================

class TestEncoderOverfit:
    """Test encoder's ability to overfit on reconstruction task."""
    
    def test_encoder_overfit_reconstruction(self, device, dtype, en_tokenizer):
        """Encoder should overfit on reconstructing input sequences."""
        # Use subset for faster test
        sentences = ENGLISH_SENTENCES[:20]
        
        # Model config
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        num_layers = 2
        
        model = EncoderForReconstruction(
            vocab_size=en_tokenizer.vocab_size,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            num_layers=num_layers,
            dtype=dtype,
        ).to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        # Prepare data: pack all sequences
        encoded_seqs = [torch.tensor(en_tokenizer.encode(s)) for s in sentences]
        
        # Training loop (varlen mode)
        num_epochs = 100
        model.train()
        
        initial_loss = None
        final_loss = None
        
        for epoch in range(num_epochs):
            # Shuffle and pack sequences
            random.shuffle(encoded_seqs)
            packed, cu_seqlens, max_seqlen = pack_sequences(encoded_seqs, device)
            
            # Forward
            logits = model(packed, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
            
            # Loss: reconstruct input
            loss = F.cross_entropy(logits, packed)
            
            if epoch == 0:
                initial_loss = loss.item()
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if epoch == num_epochs - 1:
                final_loss = loss.item()
        
        # Verify overfitting: loss should decrease significantly
        assert final_loss < initial_loss * 0.1, \
            f"Encoder did not overfit. Initial loss: {initial_loss:.4f}, Final loss: {final_loss:.4f}"
        
        # Verify inference mode works (standard 3D input)
        model.eval()
        with torch.no_grad():
            test_seq = torch.tensor(en_tokenizer.encode(sentences[0])).unsqueeze(0).to(device)
            logits = model(test_seq)
            pred = logits.argmax(dim=-1)
            
            # Should reconstruct the input
            decoded = en_tokenizer.decode(pred[0].tolist())
            assert decoded == sentences[0], \
                f"Reconstruction failed: expected '{sentences[0]}', got '{decoded}'"


class TestDecoderOverfit:
    """Test decoder's ability to overfit on language modeling task."""
    
    def test_decoder_overfit_lm(self, device, dtype, en_tokenizer):
        """Decoder should overfit on next character prediction."""
        # Use subset for faster test
        sentences = ENGLISH_SENTENCES[:20]
        
        # Model config
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        num_layers = 2
        
        model = DecoderForLM(
            vocab_size=en_tokenizer.vocab_size,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            num_layers=num_layers,
            dtype=dtype,
        ).to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        # Prepare data: add BOS and EOS tokens
        encoded_seqs = [
            torch.tensor(en_tokenizer.encode(s, add_bos=True, add_eos=True)) 
            for s in sentences
        ]
        
        # Training loop (varlen mode)
        num_epochs = 100
        model.train()
        
        initial_loss = None
        final_loss = None
        
        for epoch in range(num_epochs):
            random.shuffle(encoded_seqs)
            
            # For LM: input is seq[:-1], target is seq[1:]
            inputs = [seq[:-1] for seq in encoded_seqs]
            targets = [seq[1:] for seq in encoded_seqs]
            
            packed_input, cu_seqlens, max_seqlen = pack_sequences(inputs, device)
            packed_target, _, _ = pack_sequences(targets, device)
            
            # Forward
            logits = model(packed_input, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
            
            # Loss: predict next token
            loss = F.cross_entropy(logits, packed_target)
            
            if epoch == 0:
                initial_loss = loss.item()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if epoch == num_epochs - 1:
                final_loss = loss.item()
        
        # Verify overfitting
        assert final_loss < initial_loss * 0.1, \
            f"Decoder did not overfit. Initial loss: {initial_loss:.4f}, Final loss: {final_loss:.4f}"
        
        # Verify inference mode: greedy decoding
        model.eval()
        with torch.no_grad():
            # Start with BOS
            test_input = torch.tensor([[en_tokenizer.bos_id]]).to(device)
            generated = [en_tokenizer.bos_id]
            
            max_len = 20
            for _ in range(max_len):
                logits = model(test_input)
                next_token = logits[0, -1].argmax().item()
                generated.append(next_token)
                
                if next_token == en_tokenizer.eos_id:
                    break
                    
                test_input = torch.tensor([generated]).to(device)
            
            decoded = en_tokenizer.decode(generated)
            # Should generate something similar to training data
            assert len(decoded) > 0, "Decoder generated empty sequence"


class TestEncoderDecoderOverfit:
    """Test encoder-decoder's ability to overfit on translation task."""
    
    def test_enc_dec_overfit_translation(self, device, dtype, combined_tokenizer):
        """Encoder-Decoder should overfit on English to Uyghur translation."""
        # Use subset for faster test
        num_samples = 20
        en_sentences = ENGLISH_SENTENCES[:num_samples]
        ug_sentences = UYGHUR_SENTENCES[:num_samples]
        
        tokenizer = combined_tokenizer
        
        # Model config
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        cross_num_q_heads = 4
        cross_num_kv_heads = 4
        num_layers = 2
        
        model = EncoderDecoderForTranslation(
            src_vocab_size=tokenizer.vocab_size,
            tgt_vocab_size=tokenizer.vocab_size,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            cross_num_q_heads=cross_num_q_heads,
            cross_num_kv_heads=cross_num_kv_heads,
            num_layers=num_layers,
            dtype=dtype,
        ).to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        # Prepare data
        src_seqs = [torch.tensor(tokenizer.encode(s)) for s in en_sentences]
        # Target: add BOS for input, add EOS for target
        tgt_input_seqs = [torch.tensor(tokenizer.encode(s, add_bos=True)) for s in ug_sentences]
        tgt_target_seqs = [torch.tensor(tokenizer.encode(s, add_eos=True)) for s in ug_sentences]
        
        # Training loop (varlen mode)
        num_epochs = 200
        model.train()
        
        initial_loss = None
        final_loss = None
        
        for epoch in range(num_epochs):
            # Shuffle pairs together
            indices = list(range(num_samples))
            random.shuffle(indices)
            
            shuffled_src = [src_seqs[i] for i in indices]
            shuffled_tgt_in = [tgt_input_seqs[i] for i in indices]
            shuffled_tgt_out = [tgt_target_seqs[i] for i in indices]
            
            # Pack sequences
            packed_src, src_cu_seqlens, src_max_seqlen = pack_sequences(shuffled_src, device)
            packed_tgt_in, tgt_cu_seqlens, tgt_max_seqlen = pack_sequences(shuffled_tgt_in, device)
            packed_tgt_out, _, _ = pack_sequences(shuffled_tgt_out, device)
            
            # Forward
            logits = model(
                packed_src, packed_tgt_in,
                src_cu_seqlens=src_cu_seqlens,
                src_max_seqlen=src_max_seqlen,
                tgt_cu_seqlens=tgt_cu_seqlens,
                tgt_max_seqlen=tgt_max_seqlen,
            )
            
            # Loss
            loss = F.cross_entropy(logits, packed_tgt_out)
            
            if epoch == 0:
                initial_loss = loss.item()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if epoch == num_epochs - 1:
                final_loss = loss.item()
        
        # Verify overfitting
        assert final_loss < initial_loss * 0.1, \
            f"Encoder-Decoder did not overfit. Initial loss: {initial_loss:.4f}, Final loss: {final_loss:.4f}"
        
        # Verify inference mode: translate first sentence
        model.eval()
        with torch.no_grad():
            # Encode source
            src = torch.tensor(tokenizer.encode(en_sentences[0])).unsqueeze(0).to(device)
            
            # Greedy decode
            tgt = torch.tensor([[tokenizer.bos_id]]).to(device)
            generated = [tokenizer.bos_id]
            
            max_len = 50
            for _ in range(max_len):
                logits = model(src, tgt)
                next_token = logits[0, -1].argmax().item()
                generated.append(next_token)
                
                if next_token == tokenizer.eos_id:
                    break
                
                tgt = torch.tensor([generated]).to(device)
            
            decoded = tokenizer.decode(generated)
            expected = ug_sentences[0]
            
            # Should translate correctly (or at least produce non-empty output)
            assert len(decoded) > 0, "Translation produced empty output"
            # For overfit test, we expect exact match
            assert decoded == expected, \
                f"Translation mismatch: expected '{expected}', got '{decoded}'"


class TestTokenizer:
    """Tests for the CharTokenizer."""
    
    def test_tokenizer_encode_decode(self, en_tokenizer):
        """Test basic encode/decode roundtrip."""
        text = "hello world"
        encoded = en_tokenizer.encode(text)
        decoded = en_tokenizer.decode(encoded)
        assert decoded == text
    
    def test_tokenizer_special_tokens(self, en_tokenizer):
        """Test BOS/EOS tokens."""
        text = "test"
        encoded = en_tokenizer.encode(text, add_bos=True, add_eos=True)
        
        assert encoded[0] == en_tokenizer.bos_id
        assert encoded[-1] == en_tokenizer.eos_id
        
        decoded = en_tokenizer.decode(encoded, skip_special=True)
        assert decoded == text
    
    def test_tokenizer_vocab_size(self, en_tokenizer, ug_tokenizer, combined_tokenizer):
        """Test vocabulary sizes."""
        # Special tokens + unique chars
        assert en_tokenizer.vocab_size > 4
        assert ug_tokenizer.vocab_size > 4
        # Combined should have more unique chars
        assert combined_tokenizer.vocab_size >= en_tokenizer.vocab_size


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestVarlenToStandardConsistency:
    """Test that varlen and standard mode produce similar results."""
    
    def test_encoder_consistency(self, device, dtype, en_tokenizer):
        """Encoder should produce consistent results in both modes."""
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        num_layers = 2
        
        model = EncoderForReconstruction(
            vocab_size=en_tokenizer.vocab_size,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            num_layers=num_layers,
            dtype=dtype,
        ).to(device)
        
        # Single sequence
        text = "hello"
        tokens = torch.tensor(en_tokenizer.encode(text)).to(device)
        
        model.eval()
        with torch.no_grad():
            # Varlen mode
            cu_seqlens = torch.tensor([0, len(tokens)], dtype=torch.int32, device=device)
            logits_varlen = model(tokens, cu_seqlens=cu_seqlens, max_seqlen=len(tokens))
            
            # Standard mode
            logits_std = model(tokens.unsqueeze(0))
            
            # Should be very close
            diff = (logits_varlen - logits_std.squeeze(0)).abs().max()
            assert diff < 1e-2, f"Varlen and standard mode differ by {diff}"


# =============================================================================
# ATTENTION BOUNDARY VALIDATION TESTS
# =============================================================================

class TestAttentionBoundaryEncoder:
    """
    Test that encoder properly isolates sequences in varlen mode.
    
    If cu_seqlens boundaries are respected, processing [seq1, seq2] packed
    should produce the same output as processing seq1 and seq2 separately.
    """
    
    def test_encoder_sequence_isolation(self, device, dtype):
        """Packed sequences should produce same output as individually processed."""
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        num_layers = 2
        
        encoder = MyTransformerEncoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
        ).to(device).to(dtype)
        
        encoder.eval()
        
        # Create two different sequences with different lengths
        seq1 = torch.randn(7, d_model, device=device, dtype=dtype)
        seq2 = torch.randn(11, d_model, device=device, dtype=dtype)
        
        with torch.no_grad():
            # Process separately (standard 3D mode)
            out1_separate = encoder(seq1.unsqueeze(0)).squeeze(0)  # [7, d_model]
            out2_separate = encoder(seq2.unsqueeze(0)).squeeze(0)  # [11, d_model]
            
            # Process packed together (varlen mode)
            packed = torch.cat([seq1, seq2], dim=0)  # [18, d_model]
            cu_seqlens = torch.tensor([0, 7, 18], dtype=torch.int32, device=device)
            max_seqlen = 11
            
            out_packed = encoder(packed, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
            out1_packed = out_packed[:7]   # [7, d_model]
            out2_packed = out_packed[7:]   # [11, d_model]
        
        # Outputs should match (use relaxed threshold for bfloat16 precision)
        diff1 = (out1_separate - out1_packed).abs().max()
        diff2 = (out2_separate - out2_packed).abs().max()
        
        assert diff1 < 0.05, f"Encoder seq1 differs: packed vs separate by {diff1}"
        assert diff2 < 0.05, f"Encoder seq2 differs: packed vs separate by {diff2}"
    
    def test_encoder_no_cross_contamination(self, device, dtype):
        """Changing one sequence should not affect another's output."""
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        num_layers = 2
        
        encoder = MyTransformerEncoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
        ).to(device).to(dtype)
        
        encoder.eval()
        
        # Fixed sequence
        seq1 = torch.randn(8, d_model, device=device, dtype=dtype)
        # Two different versions of second sequence
        seq2_v1 = torch.randn(10, d_model, device=device, dtype=dtype)
        seq2_v2 = torch.randn(10, d_model, device=device, dtype=dtype)
        
        cu_seqlens = torch.tensor([0, 8, 18], dtype=torch.int32, device=device)
        max_seqlen = 10
        
        with torch.no_grad():
            # Pack with v1
            packed_v1 = torch.cat([seq1, seq2_v1], dim=0)
            out_v1 = encoder(packed_v1, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
            out1_with_v1 = out_v1[:8]
            
            # Pack with v2
            packed_v2 = torch.cat([seq1, seq2_v2], dim=0)
            out_v2 = encoder(packed_v2, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
            out1_with_v2 = out_v2[:8]
        
        # seq1's output should be identical regardless of seq2
        diff = (out1_with_v1 - out1_with_v2).abs().max()
        assert diff < 1e-5, f"Encoder cross-contamination detected: seq1 output differs by {diff} when seq2 changes"


class TestAttentionBoundaryDecoder:
    """
    Test that decoder properly isolates sequences in varlen mode.
    
    Causal decoder should:
    1. Only attend to past tokens within the same sequence
    2. Not attend to any tokens from other sequences
    """
    
    def test_decoder_sequence_isolation(self, device, dtype):
        """Packed sequences should produce same output as individually processed."""
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        num_layers = 2
        
        decoder = MyTransformerDecoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            cross_num_q_heads=None,
            cross_num_kv_heads=None,
            cross_attn_layers=[],  # No cross attention
        ).to(device).to(dtype)
        
        decoder.eval()
        
        # Two sequences with different lengths
        seq1 = torch.randn(6, d_model, device=device, dtype=dtype)
        seq2 = torch.randn(9, d_model, device=device, dtype=dtype)
        
        with torch.no_grad():
            # Process separately
            out1_separate = decoder(seq1.unsqueeze(0)).squeeze(0)
            out2_separate = decoder(seq2.unsqueeze(0)).squeeze(0)
            
            # Process packed
            packed = torch.cat([seq1, seq2], dim=0)
            cu_seqlens = torch.tensor([0, 6, 15], dtype=torch.int32, device=device)
            max_seqlen = 9
            
            out_packed = decoder(packed, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
            out1_packed = out_packed[:6]
            out2_packed = out_packed[6:]
        
        diff1 = (out1_separate - out1_packed).abs().max()
        diff2 = (out2_separate - out2_packed).abs().max()
        
        # Relaxed threshold for bfloat16 numerical precision
        assert diff1 < 0.05, f"Decoder seq1 differs: packed vs separate by {diff1}"
        assert diff2 < 0.05, f"Decoder seq2 differs: packed vs separate by {diff2}"
    
    def test_decoder_no_cross_contamination(self, device, dtype):
        """Changing one sequence should not affect another's output."""
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        num_layers = 2
        
        decoder = MyTransformerDecoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            cross_num_q_heads=None,
            cross_num_kv_heads=None,
            cross_attn_layers=[],
        ).to(device).to(dtype)
        
        decoder.eval()
        
        seq1 = torch.randn(7, d_model, device=device, dtype=dtype)
        seq2_v1 = torch.randn(8, d_model, device=device, dtype=dtype)
        seq2_v2 = torch.randn(8, d_model, device=device, dtype=dtype)
        
        cu_seqlens = torch.tensor([0, 7, 15], dtype=torch.int32, device=device)
        max_seqlen = 8
        
        with torch.no_grad():
            packed_v1 = torch.cat([seq1, seq2_v1], dim=0)
            out_v1 = decoder(packed_v1, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
            out1_with_v1 = out_v1[:7]
            
            packed_v2 = torch.cat([seq1, seq2_v2], dim=0)
            out_v2 = decoder(packed_v2, x_cu_seqlens=cu_seqlens, x_max_seqlen=max_seqlen)
            out1_with_v2 = out_v2[:7]
        
        diff = (out1_with_v1 - out1_with_v2).abs().max()
        assert diff < 1e-5, f"Decoder cross-contamination detected: seq1 output differs by {diff} when seq2 changes"


class TestAttentionBoundaryCrossAttention:
    """
    Test that cross-attention properly pairs source and target sequences.
    
    Target sequence N should only attend to source sequence N,
    not to any other source sequences in the packed batch.
    """
    
    def test_cross_attention_pairing(self, device, dtype):
        """Packed cross-attention should match separate processing."""
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        cross_num_q_heads = 4
        cross_num_kv_heads = 4
        num_layers = 2
        
        # Encoder for memory
        encoder = MyTransformerEncoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
        ).to(device).to(dtype)
        
        # Decoder with cross-attention on all layers
        decoder = MyTransformerDecoder(
            num_layers=num_layers,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            cross_num_q_heads=cross_num_q_heads,
            cross_num_kv_heads=cross_num_kv_heads,
            cross_attn_layers=list(range(num_layers)),
        ).to(device).to(dtype)
        
        encoder.eval()
        decoder.eval()
        
        # Two source-target pairs with different lengths
        src1 = torch.randn(8, d_model, device=device, dtype=dtype)
        src2 = torch.randn(12, d_model, device=device, dtype=dtype)
        tgt1 = torch.randn(5, d_model, device=device, dtype=dtype)
        tgt2 = torch.randn(7, d_model, device=device, dtype=dtype)
        
        with torch.no_grad():
            # Process pairs separately (standard 3D mode)
            mem1 = encoder(src1.unsqueeze(0)).squeeze(0)
            mem2 = encoder(src2.unsqueeze(0)).squeeze(0)
            out1_separate = decoder(tgt1.unsqueeze(0), memory=mem1.unsqueeze(0)).squeeze(0)
            out2_separate = decoder(tgt2.unsqueeze(0), memory=mem2.unsqueeze(0)).squeeze(0)
            
            # Process packed (varlen mode)
            packed_src = torch.cat([src1, src2], dim=0)
            src_cu_seqlens = torch.tensor([0, 8, 20], dtype=torch.int32, device=device)
            src_max_seqlen = 12
            
            packed_tgt = torch.cat([tgt1, tgt2], dim=0)
            tgt_cu_seqlens = torch.tensor([0, 5, 12], dtype=torch.int32, device=device)
            tgt_max_seqlen = 7
            
            # Get packed memory
            packed_mem = encoder(packed_src, x_cu_seqlens=src_cu_seqlens, x_max_seqlen=src_max_seqlen)
            
            # Decode with cross-attention
            out_packed = decoder(
                packed_tgt,
                memory=packed_mem,
                x_cu_seqlens=tgt_cu_seqlens,
                x_max_seqlen=tgt_max_seqlen,
                memory_cu_seqlens=src_cu_seqlens,
                memory_max_seqlen=src_max_seqlen,
            )
            out1_packed = out_packed[:5]
            out2_packed = out_packed[5:]
        
        diff1 = (out1_separate - out1_packed).abs().max()
        diff2 = (out2_separate - out2_packed).abs().max()
        
        # Relaxed threshold for bfloat16 numerical precision
        assert diff1 < 0.05, f"Cross-attn pair1 differs: packed vs separate by {diff1}"
        assert diff2 < 0.05, f"Cross-attn pair2 differs: packed vs separate by {diff2}"
    
    def test_cross_attention_no_cross_contamination(self, device, dtype):
        """Changing one source should not affect another target's output."""
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        cross_num_q_heads = 4
        cross_num_kv_heads = 4
        num_layers = 2
        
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
        
        encoder.eval()
        decoder.eval()
        
        # Fixed: src1, tgt1, tgt2
        src1 = torch.randn(8, d_model, device=device, dtype=dtype)
        tgt1 = torch.randn(5, d_model, device=device, dtype=dtype)
        tgt2 = torch.randn(6, d_model, device=device, dtype=dtype)
        
        # Variable: two versions of src2
        src2_v1 = torch.randn(10, d_model, device=device, dtype=dtype)
        src2_v2 = torch.randn(10, d_model, device=device, dtype=dtype)
        
        src_cu_seqlens = torch.tensor([0, 8, 18], dtype=torch.int32, device=device)
        src_max_seqlen = 10
        tgt_cu_seqlens = torch.tensor([0, 5, 11], dtype=torch.int32, device=device)
        tgt_max_seqlen = 6
        
        packed_tgt = torch.cat([tgt1, tgt2], dim=0)
        
        with torch.no_grad():
            # With src2_v1
            packed_src_v1 = torch.cat([src1, src2_v1], dim=0)
            mem_v1 = encoder(packed_src_v1, x_cu_seqlens=src_cu_seqlens, x_max_seqlen=src_max_seqlen)
            out_v1 = decoder(
                packed_tgt, memory=mem_v1,
                x_cu_seqlens=tgt_cu_seqlens, x_max_seqlen=tgt_max_seqlen,
                memory_cu_seqlens=src_cu_seqlens, memory_max_seqlen=src_max_seqlen,
            )
            out1_with_v1 = out_v1[:5]
            
            # With src2_v2
            packed_src_v2 = torch.cat([src1, src2_v2], dim=0)
            mem_v2 = encoder(packed_src_v2, x_cu_seqlens=src_cu_seqlens, x_max_seqlen=src_max_seqlen)
            out_v2 = decoder(
                packed_tgt, memory=mem_v2,
                x_cu_seqlens=tgt_cu_seqlens, x_max_seqlen=tgt_max_seqlen,
                memory_cu_seqlens=src_cu_seqlens, memory_max_seqlen=src_max_seqlen,
            )
            out1_with_v2 = out_v2[:5]
        
        # tgt1's output should be identical (it only attends to src1)
        diff = (out1_with_v1 - out1_with_v2).abs().max()
        assert diff < 1e-5, f"Cross-attn contamination: tgt1 output differs by {diff} when src2 changes"


# =============================================================================
# TORCH.COMPILE TESTS (max-autotune mode)
# =============================================================================

class TestTorchCompileEncoder:
    """Test encoder training with torch.compile max-autotune mode."""
    
    def test_encoder_compile_training(self, device, dtype, en_tokenizer):
        """Encoder should train without crashing when compiled."""
        sentences = ENGLISH_SENTENCES[:10]
        
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        num_layers = 2
        
        model = EncoderForReconstruction(
            vocab_size=en_tokenizer.vocab_size,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            num_layers=num_layers,
            dtype=dtype,
        ).to(device)
        
        # Compile with max-autotune
        model = torch.compile(model, mode="max-autotune")
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        encoded_seqs = [torch.tensor(en_tokenizer.encode(s)) for s in sentences]
        
        # Training loop - run a few epochs to trigger compilation
        num_epochs = 5
        model.train()
        
        initial_loss = None
        final_loss = None
        
        for epoch in range(num_epochs):
            random.shuffle(encoded_seqs)
            packed, cu_seqlens, max_seqlen = pack_sequences(encoded_seqs, device)
            
            logits = model(packed, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
            loss = F.cross_entropy(logits, packed)
            
            if epoch == 0:
                initial_loss = loss.item()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            final_loss = loss.item()
        
        # Verify training happened (loss should decrease or at least not crash)
        assert final_loss <= initial_loss * 1.5, \
            f"Compiled encoder training unstable: initial={initial_loss:.4f}, final={final_loss:.4f}"
        assert not torch.isnan(torch.tensor(final_loss)), "Loss became NaN during compiled training"


class TestTorchCompileDecoder:
    """Test decoder training with torch.compile max-autotune mode."""
    
    def test_decoder_compile_training(self, device, dtype, en_tokenizer):
        """Decoder should train without crashing when compiled."""
        sentences = ENGLISH_SENTENCES[:10]
        
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        num_layers = 2
        
        model = DecoderForLM(
            vocab_size=en_tokenizer.vocab_size,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            num_layers=num_layers,
            dtype=dtype,
        ).to(device)
        
        # Compile with max-autotune
        model = torch.compile(model, mode="max-autotune")
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        encoded_seqs = [
            torch.tensor(en_tokenizer.encode(s, add_bos=True, add_eos=True))
            for s in sentences
        ]
        
        num_epochs = 5
        model.train()
        
        initial_loss = None
        final_loss = None
        
        for epoch in range(num_epochs):
            random.shuffle(encoded_seqs)
            
            inputs = [seq[:-1] for seq in encoded_seqs]
            targets = [seq[1:] for seq in encoded_seqs]
            
            packed_input, cu_seqlens, max_seqlen = pack_sequences(inputs, device)
            packed_target, _, _ = pack_sequences(targets, device)
            
            logits = model(packed_input, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
            loss = F.cross_entropy(logits, packed_target)
            
            if epoch == 0:
                initial_loss = loss.item()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            final_loss = loss.item()
        
        assert final_loss <= initial_loss * 1.5, \
            f"Compiled decoder training unstable: initial={initial_loss:.4f}, final={final_loss:.4f}"
        assert not torch.isnan(torch.tensor(final_loss)), "Loss became NaN during compiled training"


class TestTorchCompileEncoderDecoder:
    """Test encoder-decoder training with torch.compile max-autotune mode."""
    
    def test_enc_dec_compile_training(self, device, dtype, combined_tokenizer):
        """Encoder-Decoder should train without crashing when compiled."""
        num_samples = 10
        en_sentences = ENGLISH_SENTENCES[:num_samples]
        ug_sentences = UYGHUR_SENTENCES[:num_samples]
        
        tokenizer = combined_tokenizer
        
        d_model = 64
        self_num_q_heads = 4
        self_num_kv_heads = 4
        cross_num_q_heads = 4
        cross_num_kv_heads = 4
        num_layers = 2
        
        model = EncoderDecoderForTranslation(
            src_vocab_size=tokenizer.vocab_size,
            tgt_vocab_size=tokenizer.vocab_size,
            d_model=d_model,
            self_num_q_heads=self_num_q_heads,
            self_num_kv_heads=self_num_kv_heads,
            cross_num_q_heads=cross_num_q_heads,
            cross_num_kv_heads=cross_num_kv_heads,
            num_layers=num_layers,
            dtype=dtype,
        ).to(device)
        
        # Compile with max-autotune
        model = torch.compile(model, mode="max-autotune")
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        src_seqs = [torch.tensor(tokenizer.encode(s)) for s in en_sentences]
        tgt_input_seqs = [torch.tensor(tokenizer.encode(s, add_bos=True)) for s in ug_sentences]
        tgt_target_seqs = [torch.tensor(tokenizer.encode(s, add_eos=True)) for s in ug_sentences]
        
        num_epochs = 5
        model.train()
        
        initial_loss = None
        final_loss = None
        
        for epoch in range(num_epochs):
            indices = list(range(num_samples))
            random.shuffle(indices)
            
            shuffled_src = [src_seqs[i] for i in indices]
            shuffled_tgt_in = [tgt_input_seqs[i] for i in indices]
            shuffled_tgt_out = [tgt_target_seqs[i] for i in indices]
            
            packed_src, src_cu_seqlens, src_max_seqlen = pack_sequences(shuffled_src, device)
            packed_tgt_in, tgt_cu_seqlens, tgt_max_seqlen = pack_sequences(shuffled_tgt_in, device)
            packed_tgt_out, _, _ = pack_sequences(shuffled_tgt_out, device)
            
            logits = model(
                packed_src, packed_tgt_in,
                src_cu_seqlens=src_cu_seqlens,
                src_max_seqlen=src_max_seqlen,
                tgt_cu_seqlens=tgt_cu_seqlens,
                tgt_max_seqlen=tgt_max_seqlen,
            )
            
            loss = F.cross_entropy(logits, packed_tgt_out)
            
            if epoch == 0:
                initial_loss = loss.item()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            final_loss = loss.item()
        
        assert final_loss <= initial_loss * 1.5, \
            f"Compiled enc-dec training unstable: initial={initial_loss:.4f}, final={final_loss:.4f}"
        assert not torch.isnan(torch.tensor(final_loss)), "Loss became NaN during compiled training"
