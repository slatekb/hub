# Modern LLM Attention from Scratch (MHA, GQA, MLA, Gated DeltaNet)

Companion PyTorch code for [Modern LLM Attention from Scratch: MHA, GQA, MLA, and Hybrid Gated DeltaNets](https://hub.slatekb.com/aideepdive/deep-dives/modern-llm-attention-from-scratch).

## Files

- `attention_variants.py` — Clean, single-file PyTorch implementations of:
  - `MultiHeadAttention` (MHA)
  - `GroupedQueryAttention` (GQA with optional QK-Norm)
  - `MultiHeadLatentAttention` (DeepSeek-style MLA with decoupled RoPE, implementing both explicit `forward_standard` and inference-time weight-absorbed `forward_absorbed`)
  - `GatedDeltaNetLayer` (fixed-state delta-rule linear recurrence for 3:1 hybrid transformers)
  - `ModelKVSpec` (exact KV-cache memory calculator)
- `bench_kv_attention.py` — Correctness verification (prefill + incremental decode equivalence and MLA weight-absorption exactness), 70B-class KV-cache scaling table, and single-layer `bfloat16` CUDA decode latency benchmark.

## Run

```bash
python3 bench_kv_attention.py
```

Requires PyTorch 2.5+ (CUDA optional; correctness tests and analytical tables run on CPU as well).
