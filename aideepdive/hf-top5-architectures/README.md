# Top 5 Open-Weight LLM Architectures on Hugging Face (Late 2026)

Companion config analyzer for [Inside the Top 5 Open-Weight LLM Architectures on Hugging Face (Late 2026)](https://hub.slatekb.com/aideepdive/deep-dives/top-5-huggingface-llm-architectures-2026).

## Models Inspected Live from `config.json`

1. `zai-org/GLM-5.4`
2. `deepseek-ai/DeepSeek-V4.1-Flash-1214`
3. `Qwen/Qwen4-35B-A3B`
4. `moonshotai/Kimi-K3.1-Pro`
5. `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`

## Run

```bash
python3 inspect_hf_configs.py
```

Uses only the Python standard library; fetches official `config.json` and `safetensors` metadata directly from Hugging Face and prints exact layer ratios, MoE active sparsity, growing `bf16` KV-cache footprints, and residual/memory extensions.
