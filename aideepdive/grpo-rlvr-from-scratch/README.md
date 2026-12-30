# GRPO and RLVR from Scratch

Companion PyTorch code for [GRPO and RLVR from Scratch](https://hub.slatekb.com/aideepdive/deep-dives/grpo-rlvr-from-scratch).

## What is in `grpo.py`

- Verifiable rewards (RLVR): an exact arithmetic verifier and a format verifier
- Group-relative advantages, with zero-variance groups handled
- The clipped policy-ratio loss with three length normalizations: per sequence (GRPO), per batch token, and constant (Dr. GRPO)
- The non-negative KL estimator `exp(d) - d - 1`, checked against an exact KL
- A KL guard, tested with a verifier that has a loophole
- PPO and GRPO training-state memory for 7B and 32B models

## Run

```bash
python3 grpo.py          # tests, memory table, and five training runs (about a minute)
python3 grpo.py --test   # tests and memory table only (seconds)
```

Needs only PyTorch. Everything runs on the CPU, in parallel processes with fixed seeds.
