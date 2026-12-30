"""
From-scratch PyTorch implementations of modern LLM sequence-mixing layers:
  1. Multi-Head Attention (MHA)
  2. Grouped-Query Attention (GQA) with optional QK-Norm
  3. Multi-Head Latent Attention (MLA) with decoupled RoPE and matrix absorption
  4. Gated DeltaNet (fixed-state linear recurrence for 3:1 hybrid stacks)

Designed for clarity and exact verification of tensor shapes, KV-cache footprints,
and the MLA inference-time weight absorption identity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Rotary Position Embeddings (RoPE)
# ---------------------------------------------------------------------------

def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 500_000.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin) tables of shape (max_seq_len, head_dim // 2)."""
    assert head_dim % 2 == 0, "RoPE dimension must be even"
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int = 0,
) -> torch.Tensor:
    """
    Apply RoPE to x of shape (B, H, T, D).
    cos, sin have shape (max_seq_len, D // 2).
    """
    T = x.shape[2]
    c = cos[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    s = sin[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


# ---------------------------------------------------------------------------
# 1 & 2. Multi-Head Attention (MHA) and Grouped-Query Attention (GQA)
# ---------------------------------------------------------------------------

class GroupedQueryAttention(nn.Module):
    """
    Unified MHA / GQA implementation:
      - Set n_kv_heads == n_heads for classic MHA.
      - Set n_kv_heads < n_heads (e.g. 8 for 64 query heads) for GQA.
      - Set qk_norm=True to match Qwen3 / Gemma 3 per-head RMSNorm on Q and K.

    KV cache per token per layer: 2 * n_kv_heads * head_dim elements.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: Optional[int] = None,
        qk_norm: bool = False,
    ):
        super().__init__()
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = head_dim or (d_model // n_heads)

        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None

    def kv_elements_per_token(self) -> int:
        return 2 * self.n_kv_heads * self.head_dim

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape

        q = self.w_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin, start_pos=start_pos)
        k = apply_rope(k, cos, sin, start_pos=start_pos)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        # Expand KV heads to match query heads (PyTorch SDPA also supports enable_gqa=True)
        is_causal = T > 1 and kv_cache is None
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, enable_gqa=(self.n_rep > 1)
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.w_o(out), new_cache


class MultiHeadAttention(GroupedQueryAttention):
    """Standard MHA is the n_kv_heads == n_heads special case of GQA."""

    def __init__(self, d_model: int, n_heads: int, head_dim: Optional[int] = None):
        super().__init__(d_model=d_model, n_heads=n_heads, n_kv_heads=n_heads, head_dim=head_dim)


# ---------------------------------------------------------------------------
# 3. Multi-Head Latent Attention (MLA — DeepSeek-V2 / V3 / R1)
# ---------------------------------------------------------------------------

class MultiHeadLatentAttention(nn.Module):
    """
    DeepSeek-style Multi-Head Latent Attention (MLA) with decoupled RoPE.

    Instead of caching full per-head K and V tensors, MLA projects the input
    hidden state into a shared low-rank latent vector:
        c_KV = RMSNorm(W_DKV(x))          shape: (B, T, d_c)
    plus one head-shared rotary key:
        k_R  = RoPE(W_KR(x))              shape: (B, 1, T, d_R)

    KV cache per token per layer: (d_c + d_R) elements.
    At DeepSeek-V3 dimensions (d_c=512, d_R=64), that is 576 elements/token
    versus 16,384 elements/token for 64-head MHA (d_head=128) — a 96.5% reduction.

    During decode, W_UK can be absorbed into Q_C and W_UV into W_O so that
    attention runs directly against cached c_KV without expanding K or V in HBM.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_c: int = 512,
        d_cq: int = 1536,
        d_nope: int = 128,
        d_rope: int = 64,
        d_v: int = 128,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_c = d_c
        self.d_cq = d_cq
        self.d_nope = d_nope
        self.d_rope = d_rope
        self.d_v = d_v
        self.scale = 1.0 / math.sqrt(d_nope + d_rope)

        # Query low-rank compression (reduces activation memory during training)
        self.w_dq = nn.Linear(d_model, d_cq, bias=False)
        self.q_norm = RMSNorm(d_cq)
        self.w_uq = nn.Linear(d_cq, n_heads * d_nope, bias=False)
        self.w_qr = nn.Linear(d_cq, n_heads * d_rope, bias=False)

        # Joint KV low-rank compression + decoupled rotary key
        self.w_dkv = nn.Linear(d_model, d_c, bias=False)
        self.kv_norm = RMSNorm(d_c)
        self.w_uk = nn.Linear(d_c, n_heads * d_nope, bias=False)
        self.w_uv = nn.Linear(d_c, n_heads * d_v, bias=False)
        self.w_kr = nn.Linear(d_model, d_rope, bias=False)

        self.w_o = nn.Linear(n_heads * d_v, d_model, bias=False)

    def kv_elements_per_token(self) -> int:
        return self.d_c + self.d_rope

    def _compress_kv(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]],
        start_pos: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        c_kv = self.kv_norm(self.w_dkv(x))  # (B, T, d_c)
        k_r = self.w_kr(x).view(B, T, 1, self.d_rope).transpose(1, 2)  # (B, 1, T, d_R)
        k_r = apply_rope(k_r, cos, sin, start_pos=start_pos)
        if kv_cache is not None:
            c_prev, kr_prev = kv_cache
            c_kv = torch.cat([c_prev, c_kv], dim=1)
            k_r = torch.cat([kr_prev, k_r], dim=2)
        return c_kv, k_r

    def forward_standard(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Explicitly decompress K_C and V from c_KV (used during training / prefill)."""
        B, T, _ = x.shape
        c_q = self.q_norm(self.w_dq(x))
        q_c = self.w_uq(c_q).view(B, T, self.n_heads, self.d_nope).transpose(1, 2)
        q_r = self.w_qr(c_q).view(B, T, self.n_heads, self.d_rope).transpose(1, 2)
        q_r = apply_rope(q_r, cos, sin, start_pos=start_pos)
        q = torch.cat([q_c, q_r], dim=-1)  # (B, H, T, d_nope + d_rope)

        c_kv, k_r = self._compress_kv(x, cos, sin, kv_cache, start_pos)
        S = c_kv.shape[1]

        k_c = self.w_uk(c_kv).view(B, S, self.n_heads, self.d_nope).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, S, self.n_heads, self.d_v).transpose(1, 2)
        k = torch.cat([k_c, k_r.expand(B, self.n_heads, S, self.d_rope)], dim=-1)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if T > 1:
            mask = torch.triu(
                torch.full((T, S), float("-inf"), device=x.device, dtype=scores.dtype),
                diagonal=S - T + 1,
            )
            scores = scores + mask
        attn = F.softmax(scores.float(), dim=-1).to(x.dtype)
        out = torch.matmul(attn, v)  # (B, H, T, d_v)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        return self.w_o(out), (c_kv, k_r)

    def forward_absorbed(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Inference-time weight-absorbed MLA:
          scores_content = (q_c @ W_UK) @ c_KV^T     (never materializes K_C)
          out_latent     = attn @ c_KV               (never materializes V)
          out            = out_latent @ W_UV^T @ W_O^T

        Mathematically identical to forward_standard, reading only c_KV + k_R from HBM.
        """
        B, T, _ = x.shape
        c_q = self.q_norm(self.w_dq(x))
        q_c = self.w_uq(c_q).view(B, T, self.n_heads, self.d_nope).transpose(1, 2)  # (B, H, T, d_nope)
        q_r = self.w_qr(c_q).view(B, T, self.n_heads, self.d_rope).transpose(1, 2)
        q_r = apply_rope(q_r, cos, sin, start_pos=start_pos)

        c_kv, k_r = self._compress_kv(x, cos, sin, kv_cache, start_pos)
        S = c_kv.shape[1]

        # W_UK weight is (H * d_nope, d_c) -> reshape to (H, d_nope, d_c)
        w_uk = self.w_uk.weight.view(self.n_heads, self.d_nope, self.d_c)
        # Absorb W_UK into q_c: (B, H, T, d_nope) x (H, d_nope, d_c) -> (B, H, T, d_c)
        q_absorbed = torch.einsum("bhtn,hnc->bhtc", q_c, w_uk)

        # Score directly against compressed latent c_kv (B, S, d_c) + decoupled k_r (B, 1, S, d_R)
        scores_c = torch.einsum("bhtc,bsc->bhts", q_absorbed, c_kv)
        scores_r = torch.matmul(q_r, k_r.transpose(-2, -1))
        scores = (scores_c + scores_r) * self.scale

        if T > 1:
            mask = torch.triu(
                torch.full((T, S), float("-inf"), device=x.device, dtype=scores.dtype),
                diagonal=S - T + 1,
            )
            scores = scores + mask

        attn = F.softmax(scores.float(), dim=-1).to(x.dtype)  # (B, H, T, S)

        # Weighted sum in latent space: (B, H, T, S) x (B, S, d_c) -> (B, H, T, d_c)
        o_latent = torch.einsum("bhts,bsc->bhtc", attn, c_kv)

        # Project latent output through W_UV: (H, d_v, d_c) -> (B, H, T, d_v)
        w_uv = self.w_uv.weight.view(self.n_heads, self.d_v, self.d_c)
        out = torch.einsum("bhtc,hvc->bhtv", o_latent, w_uv)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        return self.w_o(out), (c_kv, k_r)


# ---------------------------------------------------------------------------
# 4. Gated DeltaNet (Fixed-Size Recurrent State for Hybrid Transformers)
# ---------------------------------------------------------------------------

class GatedDeltaNetLayer(nn.Module):
    """
    Minimal from-scratch Gated DeltaNet recurrence (Yang et al., 2024 / 2025-2026
    hybrid LLM stacks such as Qwen3-Next and Kimi-Linear).

    Maintains a fixed-size per-head associative memory matrix S in R^{H x d_k x d_v}:
        S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} k_t) k_t^T
        o_t = S_t^T q_t

    State size is O(H * d_k * d_v) — completely independent of sequence length T.
    """

    def __init__(self, d_model: int, n_heads: int, head_dim: int = 128):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim

        inner = n_heads * head_dim
        self.w_q = nn.Linear(d_model, inner, bias=False)
        self.w_k = nn.Linear(d_model, inner, bias=False)
        self.w_v = nn.Linear(d_model, inner, bias=False)
        self.w_alpha = nn.Linear(d_model, n_heads, bias=True)   # forget/decay gate in (0, 1)
        self.w_beta = nn.Linear(d_model, n_heads, bias=True)    # delta-rule write rate in (0, 1)
        self.w_g = nn.Linear(d_model, inner, bias=False)        # output gate
        self.o_norm = RMSNorm(head_dim)
        self.w_o = nn.Linear(inner, d_model, bias=False)

    def state_elements(self) -> int:
        """Constant per-layer state elements regardless of context length."""
        return self.n_heads * self.head_dim * self.head_dim

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim

        q = F.normalize(self.w_q(x).view(B, T, H, D), p=2, dim=-1)
        k = F.normalize(self.w_k(x).view(B, T, H, D), p=2, dim=-1)
        v = self.w_v(x).view(B, T, H, D)
        alpha = torch.sigmoid(self.w_alpha(x)).view(B, T, H, 1, 1)  # decay
        beta = torch.sigmoid(self.w_beta(x)).view(B, T, H, 1)       # update rate
        gate = F.silu(self.w_g(x)).view(B, T, H, D)

        if state is None:
            S = torch.zeros(B, H, D, D, device=x.device, dtype=torch.float32)
        else:
            S = state.float()

        outputs = []
        for t in range(T):
            qt = q[:, t].float()        # (B, H, D)
            kt = k[:, t].float()        # (B, H, D)
            vt = v[:, t].float()        # (B, H, D)
            at = alpha[:, t].float()    # (B, H, 1, 1)
            bt = beta[:, t].float()     # (B, H, 1)

            # Decay previous memory
            S = S * at
            # Predict existing value at key kt: S^T k_t
            v_pred = torch.einsum("bhdk,bhd->bhk", S, kt)
            # Delta-rule error correction: beta_t * (v_t - v_pred)
            delta = bt * (vt - v_pred)
            # Rank-1 outer-product update: S <- S + k_t (x) delta
            S = S + torch.einsum("bhd,bhk->bhdk", kt, delta)
            # Query memory: o_t = S^T q_t
            ot = torch.einsum("bhdk,bhd->bhk", S, qt)
            outputs.append(ot.to(x.dtype))

        out = torch.stack(outputs, dim=1)  # (B, T, H, D)
        out = self.o_norm(out) * gate
        out = out.reshape(B, T, H * D)
        return self.w_o(out), S.to(x.dtype)


# ---------------------------------------------------------------------------
# Exact KV-Cache Sizing Helper
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelKVSpec:
    name: str
    n_layers: int
    full_attn_layers: int
    kv_elems_per_tok_per_attn_layer: int
    linear_layers: int = 0
    linear_state_elems_per_layer: int = 0
    bytes_per_elem: int = 2  # bf16 / fp16

    def kv_bytes(self, seq_len: int, batch_size: int = 1) -> int:
        attn_bytes = (
            batch_size
            * self.full_attn_layers
            * seq_len
            * self.kv_elems_per_tok_per_attn_layer
            * self.bytes_per_elem
        )
        lin_bytes = (
            batch_size
            * self.linear_layers
            * self.linear_state_elems_per_layer
            * self.bytes_per_elem
        )
        return attn_bytes + lin_bytes

    def kv_mib(self, seq_len: int, batch_size: int = 1) -> float:
        return self.kv_bytes(seq_len, batch_size) / (1024.0 * 1024.0)
