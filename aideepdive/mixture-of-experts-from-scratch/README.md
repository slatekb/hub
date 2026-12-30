# Mixture-of-Experts from Scratch

Companion PyTorch code for [Mixture-of-Experts from Scratch](https://hub.slatekb.com/aideepdive/deep-dives/mixture-of-experts-from-scratch).

## Files

- `moe_from_scratch.py` — Clean PyTorch implementations of:
  - `ClassicTopKMoE` (Switch/Mixtral softmax routing + auxiliary load-balancing loss)
  - `AuxLossFreeMoE` (fine-grained routed experts + always-on shared expert + sigmoid scoring + `noaux_tc` bias-updated load balancing)
  - `LatentMoE` (down-projected latent expert dispatch matching the Kimi-K3.1-Pro pattern)
- `bench_moe.py` — Skewed-router collapse stress test, Latent MoE weight compression check, and `bfloat16` CUDA latency comparison across decode (`1`–`16` tokens) and prefill (`128`–`1024` tokens).

## Run

```bash
python3 bench_moe.py
```
