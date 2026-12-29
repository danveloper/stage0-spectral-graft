"""Clean pure-PyTorch MSA2 Language Model target architecture for Stage-0 Spectral Grafting.

Implements the exact state-dict layout of MiniMax Sparse Attention 2 (MSA2, arXiv:2612.07395)
so compiled Step-0 `.safetensors` checkpoints load directly into downstream PyTorch/Blackwell
trainers and MLX inference stacks with `strict=True`, while running out of the box on CPU,
Apple Silicon MPS, and CUDA.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9


@dataclass(frozen=True)
class MSA2Config:
    vocab_size: int = 50257
    d_model: int = 1024
    n_layers: int = 12

    # Main Branch: shared-KV MQA/GQA with partial RoPE
    n_heads: int = 4
    d_head: int = 256
    d_rotary: int = 64
    n_kv_heads: int = 1

    # Index Branch: multi-head block scorer for sparse long-context attention
    n_index_heads: int = 4
    d_index: int = 128
    d_index_rotary: int = 64
    block_size: int = 16
    top_k_blocks: int = 128
    pool_window: int = 4
    lookahead: int = 2

    # Dense SwiGLU MLP
    d_mlp: int = 3200

    # Numerics
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    init_std: float = 0.02

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, MSA2Config] = {
    "mini": MSA2Config(
        vocab_size=4096,
        d_model=512,
        n_layers=4,
        n_heads=8,
        d_head=64,
        d_rotary=16,
        n_kv_heads=2,
        n_index_heads=4,
        d_index=64,
        d_index_rotary=16,
        d_mlp=1408,
        rope_base=1_000_000.0,
    ),
    "150m": MSA2Config(
        d_model=1024,
        n_layers=12,
        n_heads=4,
        d_head=256,
        d_rotary=64,
        n_kv_heads=1,
        n_index_heads=4,
        d_index=128,
        d_index_rotary=64,
        d_mlp=3200,
    ),
    "1b_lfm3": MSA2Config(
        vocab_size=128000,
        d_model=2048,
        n_layers=16,
        n_heads=16,
        d_head=128,
        d_rotary=32,
        n_kv_heads=4,
        n_index_heads=8,
        d_index=128,
        d_index_rotary=32,
        block_size=16,
        top_k_blocks=128,
        pool_window=4,
        lookahead=2,
        d_mlp=5632,
        rope_base=1_000_000.0,
        norm_eps=1e-5,
        init_std=0.02,
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight, self.eps)
        x_f = x.float()
        y = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rope_tables(seq_len: int, d_rotary: int, base: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute FP32 `(cos, sin)` tables of shape `[seq_len, d_rotary // 2]`."""
    half = d_rotary // 2
    inv_freq = base ** (-torch.arange(half, dtype=torch.float32, device=device) / half)
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    angles = pos[:, None] * inv_freq[None, :]
    return torch.cos(angles), torch.sin(angles)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate leading `d_rotary` dims in interleaved pairs; leave trailing non-rotary dims untouched."""
    half = cos.shape[-1]
    d_rotary = half * 2
    xr = x[..., :d_rotary].view(*x.shape[:-1], half, 2)
    xn = x[..., d_rotary:]
    a, b = xr.float().unbind(-1)
    cos_e = cos.float().unsqueeze(0) if a.ndim == 3 else cos.float()[None, :, None, :]
    sin_e = sin.float().unsqueeze(0) if a.ndim == 3 else sin.float()[None, :, None, :]
    ra = a * cos_e - b * sin_e
    rb = a * sin_e + b * cos_e
    rot = torch.stack((ra, rb), dim=-1).flatten(-2).to(x.dtype)
    if xn.numel() == 0:
        return rot
    return torch.cat((rot, xn), dim=-1)


class MSA2Attention(nn.Module):
    def __init__(self, cfg: MSA2Config):
        super().__init__()
        assert cfg.n_heads * cfg.d_head == cfg.d_model
        assert cfg.n_heads % cfg.n_index_heads == 0
        assert cfg.d_head > cfg.d_rotary
        assert cfg.d_index_rotary == cfg.d_rotary
        assert cfg.block_size % cfg.pool_window == 0
        self.cfg = cfg

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_head, bias=False)
        self.q_norm = RMSNorm(cfg.d_head, eps=cfg.norm_eps)
        self.wkv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.d_head, bias=False)
        self.kv_norm = RMSNorm(cfg.d_head, eps=cfg.norm_eps)
        self.wo = nn.Linear(cfg.n_heads * (cfg.d_head - cfg.d_rotary), cfg.d_model, bias=False)

        # Index branch parameters (preserved for exact state-dict compatibility)
        self.wiq = nn.Linear(cfg.d_model, cfg.n_index_heads * cfg.d_index, bias=False)
        self.iq_norm = RMSNorm(cfg.d_index, eps=cfg.norm_eps)
        self.wik = nn.Linear(cfg.d_model, cfg.d_index, bias=False)
        self.ik_norm = RMSNorm(cfg.d_index, eps=cfg.norm_eps)
        self.probe = nn.Parameter(torch.randn(cfg.d_index) * cfg.init_std)

    def forward(
        self,
        x_main: torch.Tensor,
        x_index: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.cfg
        B, T, _ = x_main.shape
        H_q, H_kv, d_h, d_R = cfg.n_heads, cfg.n_kv_heads, cfg.d_head, cfg.d_rotary
        d_v = d_h - d_R

        q = apply_partial_rope(self.q_norm(self.wq(x_main).view(B, T, H_q, d_h)), cos, sin)
        if H_kv == 1:
            c = self.kv_norm(self.wkv(x_main))
            k = apply_partial_rope(c, cos, sin)
            k_t = k[:, None, :, :]
            v_t = c[:, None, :, :]
        else:
            c = self.kv_norm(self.wkv(x_main).view(B, T, H_kv, d_h))
            k = apply_partial_rope(c, cos, sin)
            k_t = k.transpose(1, 2)
            v_t = c.transpose(1, 2)

        q_t = q.transpose(1, 2)
        rep = H_q // H_kv
        ctx_pad = F.scaled_dot_product_attention(
            q_t,
            k_t.repeat_interleave(rep, dim=1),
            v_t.repeat_interleave(rep, dim=1),
            is_causal=True,
        )
        ctx = ctx_pad[..., d_R:].transpose(1, 2).reshape(B, T, H_q * d_v)
        return self.wo(ctx)


class SwiGLU(nn.Module):
    def __init__(self, cfg: MSA2Config):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_mlp, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_mlp, bias=False)
        self.down = nn.Linear(cfg.d_mlp, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MSA2Block(nn.Module):
    def __init__(self, cfg: MSA2Config):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attention = MSA2Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        pre_mlp_residual: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        h = self.attn_norm(x)
        x_index = h if pre_mlp_residual is None else self.attn_norm(pre_mlp_residual)
        out = self.attention(h, x_index.detach(), cos, sin)
        x_prime = x + out
        x = x_prime + self.mlp(self.mlp_norm(x_prime))
        return x, x_prime, None


class MSA2LM(nn.Module):
    def __init__(self, cfg: MSA2Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([MSA2Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_final = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._rope_cache: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        init_weights(self, cfg, seed=0)

    def _get_rope(self, T: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (T, device)
        if key not in self._rope_cache:
            self._rope_cache[key] = rope_tables(T, self.cfg.d_rotary, self.cfg.rope_base, device)
        return self._rope_cache[key]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        T = ids.shape[1]
        x = self.tok_emb(ids)
        cos, sin = self._get_rope(T, ids.device)
        pre_mlp_hist: list[torch.Tensor] = []
        for n, blk in enumerate(self.blocks):
            src = pre_mlp_hist[n - self.cfg.lookahead] if n >= self.cfg.lookahead else None
            x, x_prime, _ = blk(x, src, cos, sin)
            pre_mlp_hist.append(x_prime)
        return self.lm_head(self.norm_final(x))

    def param_counts(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel() + self.lm_head.weight.numel()
        return total, total - emb


def init_weights(model: MSA2LM, cfg: MSA2Config, seed: int = 0) -> MSA2LM:
    """Deterministic Gaussian initialization for unfitted free-complement weights."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name.lower():
                p.fill_(1.0)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * cfg.init_std)
    return model
