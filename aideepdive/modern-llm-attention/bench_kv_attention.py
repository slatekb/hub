"""
Verification suite + GPU decode microbenchmark for modern LLM attention variants.

Runs:
  1. Correctness tests:
     - Prefill + incremental decode equivalence for MHA, GQA, MLA, and Gated DeltaNet
     - Exact numerical equivalence between MLA forward_standard and forward_absorbed
  2. Analytical KV-cache footprint comparison for a 70B-class (80-layer, H=64, D=128) model
  3. Live CUDA single-token decode latency & KV-cache VRAM benchmark (bf16)
"""

from __future__ import annotations

import json
import sys
import time
from typing import Dict, List

import torch

from attention_variants import (
    GatedDeltaNetLayer,
    GroupedQueryAttention,
    ModelKVSpec,
    MultiHeadAttention,
    MultiHeadLatentAttention,
    apply_rope,
    precompute_rope_freqs,
)


def run_correctness_tests(device: torch.device) -> None:
    torch.manual_seed(42)
    B, T_pre, T_dec = 2, 16, 4
    T_all = T_pre + T_dec
    d_model = 256
    n_heads = 8
    head_dim = 32
    cos, sin = precompute_rope_freqs(head_dim, T_all + 8, device=device, dtype=torch.float32)
    x = torch.randn(B, T_all, d_model, device=device, dtype=torch.float32)

    # 1. MHA & GQA prefill+decode vs full forward
    for name, mod in [
        ("MHA", MultiHeadAttention(d_model, n_heads, head_dim)),
        ("GQA-2 (QK-Norm)", GroupedQueryAttention(d_model, n_heads, n_kv_heads=2, head_dim=head_dim, qk_norm=True)),
    ]:
        mod = mod.to(device).eval()
        with torch.no_grad():
            full_out, _ = mod(x, cos, sin)
            pre_out, cache = mod(x[:, :T_pre], cos, sin, kv_cache=None, start_pos=0)
            dec_outs = [pre_out]
            for i in range(T_dec):
                step_out, cache = mod(x[:, T_pre + i : T_pre + i + 1], cos, sin, kv_cache=cache, start_pos=T_pre + i)
                dec_outs.append(step_out)
            inc_out = torch.cat(dec_outs, dim=1)
            diff = (full_out - inc_out).abs().max().item()
            assert diff < 1e-4, f"{name} incremental mismatch: {diff}"
            print(f"[PASS] {name:18s} prefill+decode exactness  max_abs_diff = {diff:.2e}")

    # 2. MLA standard vs absorbed identity + incremental decode
    d_rope = 16
    cos_r, sin_r = precompute_rope_freqs(d_rope, T_all + 8, device=device, dtype=torch.float32)
    mla = MultiHeadLatentAttention(
        d_model=d_model, n_heads=n_heads, d_c=64, d_cq=128, d_nope=32, d_rope=d_rope, d_v=32
    ).to(device).eval()
    with torch.no_grad():
        std_full, _ = mla.forward_standard(x, cos_r, sin_r)
        abs_full, _ = mla.forward_absorbed(x, cos_r, sin_r)
        diff_id = (std_full - abs_full).abs().max().item()
        assert diff_id < 1e-4, f"MLA absorption identity failed: {diff_id}"
        print(f"[PASS] {'MLA absorb vs std':18s} matrix absorption identity max_abs_diff = {diff_id:.2e}")

        pre_out, cache = mla.forward_standard(x[:, :T_pre], cos_r, sin_r, kv_cache=None, start_pos=0)
        dec_outs = [pre_out]
        for i in range(T_dec):
            step_out, cache = mla.forward_absorbed(
                x[:, T_pre + i : T_pre + i + 1], cos_r, sin_r, kv_cache=cache, start_pos=T_pre + i
            )
            dec_outs.append(step_out)
        inc_out = torch.cat(dec_outs, dim=1)
        diff_dec = (std_full - inc_out).abs().max().item()
        assert diff_dec < 1e-4, f"MLA incremental absorbed decode failed: {diff_dec}"
        print(f"[PASS] {'MLA prefill+dec':18s} std prefill -> abs decode  max_abs_diff = {diff_dec:.2e}")

    # 3. Gated DeltaNet recurrent state exactness
    gdn = GatedDeltaNetLayer(d_model=d_model, n_heads=n_heads, head_dim=head_dim).to(device).eval()
    with torch.no_grad():
        full_out, full_state = gdn(x, state=None)
        pre_out, st = gdn(x[:, :T_pre], state=None)
        dec_outs = [pre_out]
        for i in range(T_dec):
            step_out, st = gdn(x[:, T_pre + i : T_pre + i + 1], state=st)
            dec_outs.append(step_out)
        inc_out = torch.cat(dec_outs, dim=1)
        diff_gdn = (full_out - inc_out).abs().max().item()
        diff_st = (full_state - st).abs().max().item()
        assert diff_gdn < 1e-5 and diff_st < 1e-5, f"GDN mismatch: {diff_gdn}, {diff_st}"
        print(f"[PASS] {'Gated DeltaNet':18s} O(1) state recurrence      max_abs_diff = {diff_gdn:.2e}")


def print_70b_kv_table() -> List[Dict]:
    # Reference 70B-class scale: 80 layers, d_model=8192, n_heads=64, head_dim=128, bf16 (2 bytes)
    specs = [
        ModelKVSpec("MHA (64 KV heads)", n_layers=80, full_attn_layers=80, kv_elems_per_tok_per_attn_layer=2 * 64 * 128),
        ModelKVSpec("GQA-8 (8 KV heads)", n_layers=80, full_attn_layers=80, kv_elems_per_tok_per_attn_layer=2 * 8 * 128),
        ModelKVSpec("GQA-4 (4 KV heads)", n_layers=80, full_attn_layers=80, kv_elems_per_tok_per_attn_layer=2 * 4 * 128),
        ModelKVSpec("MLA (d_c=512, d_R=64)", n_layers=80, full_attn_layers=80, kv_elems_per_tok_per_attn_layer=512 + 64),
        ModelKVSpec(
            "3:1 Hybrid (60 GDN + 20 GQA-8)",
            n_layers=80,
            full_attn_layers=20,
            kv_elems_per_tok_per_attn_layer=2 * 8 * 128,
            linear_layers=60,
            linear_state_elems_per_layer=32 * 128 * 128,
        ),
        ModelKVSpec(
            "3:1 Hybrid (60 GDN + 20 MLA)",
            n_layers=80,
            full_attn_layers=20,
            kv_elems_per_tok_per_attn_layer=512 + 64,
            linear_layers=60,
            linear_state_elems_per_layer=32 * 128 * 128,
        ),
    ]
    print("\n=== 70B-Class (80 layers, H=64, D=128, bf16) KV Cache Footprint per Sequence ===")
    header = f"{'Architecture':32s} | {'4k ctx':>9s} | {'32k ctx':>9s} | {'128k ctx':>10s} | {'vs MHA @128k':>12s}"
    print(header)
    print("-" * len(header))
    mha_128k = specs[0].kv_mib(131072)
    rows = []
    for sp in specs:
        m4 = sp.kv_mib(4096)
        m32 = sp.kv_mib(32768)
        m128 = sp.kv_mib(131072)
        ratio = mha_128k / m128
        print(f"{sp.name:32s} | {m4:7.1f} M | {m32:7.1f} M | {m128:8.1f} M | {ratio:10.1f}x")
        rows.append({
            "arch": sp.name,
            "mib_4k": round(m4, 2),
            "mib_32k": round(m32, 2),
            "mib_128k": round(m128, 2),
            "reduction_vs_mha_128k": round(ratio, 2),
        })
    return rows


def bench_cuda_decode() -> List[Dict]:
    if not torch.cuda.is_available():
        print("\n[SKIP] CUDA not available; skipping GPU decode benchmark.")
        return []

    device = torch.device("cuda")
    dtype = torch.bfloat16
    B = 16
    d_model = 4096
    n_heads = 32
    head_dim = 128
    seq_lens = [1024, 4096, 16384, 32768]

    mha = MultiHeadAttention(d_model, n_heads, head_dim).to(device, dtype).eval()
    gqa8 = GroupedQueryAttention(d_model, n_heads, n_kv_heads=8, head_dim=head_dim, qk_norm=True).to(device, dtype).eval()
    mla = MultiHeadLatentAttention(d_model, n_heads, d_c=512, d_cq=1536, d_nope=128, d_rope=64, d_v=128).to(device, dtype).eval()
    gdn = GatedDeltaNetLayer(d_model, n_heads=32, head_dim=128).to(device, dtype).eval()

    cos128, sin128 = precompute_rope_freqs(128, max(seq_lens) + 16, device=device, dtype=dtype)
    cos64, sin64 = precompute_rope_freqs(64, max(seq_lens) + 16, device=device, dtype=dtype)
    x_step = torch.randn(B, 1, d_model, device=device, dtype=dtype)

    def time_fn(fn, iters: int = 50, warmup: int = 10) -> float:
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1e6 / iters  # microseconds per step

    # Pre-allocated KV-cache decode helpers (no per-step torch.cat copy overhead)
    def step_gqa(mod: GroupedQueryAttention, x: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, pos: int):
        q = mod.w_q(x).view(B, 1, mod.n_heads, mod.head_dim).transpose(1, 2)
        k_new = mod.w_k(x).view(B, 1, mod.n_kv_heads, mod.head_dim).transpose(1, 2)
        v_new = mod.w_v(x).view(B, 1, mod.n_kv_heads, mod.head_dim).transpose(1, 2)
        if mod.q_norm is not None:
            q = mod.q_norm(q)
            k_new = mod.k_norm(k_new)
        q = apply_rope(q, cos128, sin128, start_pos=pos)
        k_new = apply_rope(k_new, cos128, sin128, start_pos=pos)
        k_buf[:, :, pos : pos + 1] = k_new
        v_buf[:, :, pos : pos + 1] = v_new
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k_buf[:, :, : pos + 1], v_buf[:, :, : pos + 1], is_causal=False, enable_gqa=(mod.n_rep > 1)
        )
        return mod.w_o(out.transpose(1, 2).contiguous().view(B, 1, mod.n_heads * mod.head_dim))

    def step_mla_absorbed(mod: MultiHeadLatentAttention, x: torch.Tensor, c_buf: torch.Tensor, kr_buf: torch.Tensor, pos: int):
        c_q = mod.q_norm(mod.w_dq(x))
        q_c = mod.w_uq(c_q).view(B, 1, mod.n_heads, mod.d_nope).transpose(1, 2)
        q_r = apply_rope(mod.w_qr(c_q).view(B, 1, mod.n_heads, mod.d_rope).transpose(1, 2), cos64, sin64, start_pos=pos)
        c_buf[:, pos : pos + 1] = mod.kv_norm(mod.w_dkv(x))
        kr_new = apply_rope(mod.w_kr(x).view(B, 1, 1, mod.d_rope).transpose(1, 2), cos64, sin64, start_pos=pos)
        kr_buf[:, :, pos : pos + 1] = kr_new
        c_view = c_buf[:, : pos + 1]
        kr_view = kr_buf[:, :, : pos + 1]
        w_uk = mod.w_uk.weight.view(mod.n_heads, mod.d_nope, mod.d_c)
        # Key MLA decode trick: fold H query heads into the M-dim of a 3D batched GEMM!
        # (B, H, d_c) @ (B, d_c, S) -> (B, H, S) reads c_KV ONCE across all H heads (no broadcast copy).
        q_abs = torch.einsum("bhn,hnc->bhc", q_c.squeeze(2), w_uk)
        scores_c = torch.bmm(q_abs, c_view.transpose(1, 2))                  # (B, H, S)
        scores_r = torch.bmm(q_r.squeeze(2), kr_view.squeeze(1).transpose(1, 2))  # (B, H, S)
        attn = torch.nn.functional.softmax(((scores_c + scores_r) * mod.scale).float(), dim=-1).to(x.dtype)
        o_lat = torch.bmm(attn, c_view)                                      # (B, H, d_c)
        w_uv = mod.w_uv.weight.view(mod.n_heads, mod.d_v, mod.d_c)
        out = torch.einsum("bhc,hvc->bhv", o_lat, w_uv)
        return mod.w_o(out.contiguous().view(B, 1, mod.n_heads * mod.d_v))

    gpu_name = torch.cuda.get_device_name(0)
    print(f"\n=== Single-Layer Pre-Allocated Decode Latency (batch={B}, d_model={d_model}, H={n_heads}, bf16 on {gpu_name}) ===")
    header = f"{'Seq Len':>8s} | {'MHA (us)':>10s} | {'GQA-8 (us)':>10s} | {'MLA-abs (us)':>12s} | {'GDN (us)':>10s} | {'MHA KV MB':>10s} | {'GQA8 KV MB':>10s} | {'MLA KV MB':>10s}"
    print(header)
    print("-" * len(header))

    results = []
    for S in seq_lens:
        k_mha = torch.randn(B, n_heads, S + 1, head_dim, device=device, dtype=dtype)
        v_mha = torch.randn(B, n_heads, S + 1, head_dim, device=device, dtype=dtype)
        t_mha = time_fn(lambda: step_gqa(mha, x_step, k_mha, v_mha, S))
        mha_mb = (B * n_heads * S * head_dim * 2) * 2 / (1024**2)
        del k_mha, v_mha

        k_gqa = torch.randn(B, 8, S + 1, head_dim, device=device, dtype=dtype)
        v_gqa = torch.randn(B, 8, S + 1, head_dim, device=device, dtype=dtype)
        t_gqa = time_fn(lambda: step_gqa(gqa8, x_step, k_gqa, v_gqa, S))
        gqa_mb = (B * 8 * S * head_dim * 2) * 2 / (1024**2)
        del k_gqa, v_gqa

        c_kv = torch.randn(B, S + 1, 512, device=device, dtype=dtype)
        k_r = torch.randn(B, 1, S + 1, 64, device=device, dtype=dtype)
        t_mla = time_fn(lambda: step_mla_absorbed(mla, x_step, c_kv, k_r, S))
        mla_mb = (B * S * (512 + 64)) * 2 / (1024**2)
        del c_kv, k_r

        st_gdn = torch.randn(B, 32, 128, 128, device=device, dtype=dtype)
        t_gdn = time_fn(lambda: gdn(x_step, state=st_gdn))
        gdn_mb = st_gdn.numel() * 2 / (1024**2)
        del st_gdn
        torch.cuda.empty_cache()

        print(f"{S:8d} | {t_mha:10.1f} | {t_gqa:10.1f} | {t_mla:12.1f} | {t_gdn:10.1f} | {mha_mb:10.1f} | {gqa_mb:10.1f} | {mla_mb:10.1f}")
        results.append({
            "seq_len": S,
            "mha_us": round(t_mha, 1),
            "gqa8_us": round(t_gqa, 1),
            "mla_abs_us": round(t_mla, 1),
            "gdn_us": round(t_gdn, 1),
            "mha_kv_mb": round(mha_mb, 1),
            "gqa8_kv_mb": round(gqa_mb, 1),
            "mla_kv_mb": round(mla_mb, 1),
            "gdn_state_mb": round(gdn_mb, 1),
        })
    return results


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_correctness_tests(dev)
    kv_rows = print_70b_kv_table()
    gpu_rows = bench_cuda_decode()
    if "--json" in sys.argv:
        print("\nJSON_SUMMARY:", json.dumps({"kv_70b": kv_rows, "cuda_decode": gpu_rows}))


if __name__ == "__main__":
    main()
