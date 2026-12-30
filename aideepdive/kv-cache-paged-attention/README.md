# KV-Cache Quantization and PagedAttention from Scratch

Companion PyTorch code for [KV-Cache Quantization and PagedAttention from Scratch](https://hub.slatekb.com/aideepdive/deep-dives/kv-cache-quantization-paged-attention-from-scratch).

## What is in `kv_paged.py`

- Exact KV-cache bytes for MHA, GQA, and MLA in FP16, FP8 E4M3, INT8, and INT4, with scales and zero points included
- Per-channel and per-token quantization of keys and values, with the attention drift each one causes
- `BlockAllocator`, `BlockTable`, and `PagedKVCache`: a paged attention kernel checked against contiguous attention
- Fragmentation by block size, and copy-on-write prefix sharing across beams

## Run

```bash
python3 kv_paged.py
```

Needs PyTorch 2.1 or newer. Runs on a CPU in a few seconds, with fixed seeds.
