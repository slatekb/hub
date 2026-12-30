"""
GRPO + RLVR from scratch in PyTorch (single file, CPU only, about a minute).

  1. RLVR rewards: an exact arithmetic verifier plus a format verifier
  2. Group-relative advantages (no critic network)
  3. Clipped policy-ratio surrogate, with three length normalizations:
       "seq"    mean over each completion, then over completions (GRPO)
       "batch"  mean over all tokens in the batch (DAPO-style token mean)
       "const"  sum over tokens divided by a constant (Dr. GRPO)
  4. Unbiased, non-negative KL estimator against a frozen reference policy
  5. A KL guard that bounds drift when the verifier has a loophole

Run everything:         python3 grpo.py
Tests and memory only:  python3 grpo.py --test
"""

from __future__ import annotations

import argparse
import copy
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Tokenizer, task, and verifiers
# ---------------------------------------------------------------------------

VOCAB = list("0123456789+*=<>.") + ["<eos>", "<pad>"]
STOI = {s: i for i, s in enumerate(VOCAB)}
EOS, PAD = STOI["<eos>"], STOI["<pad>"]
PROMPT_LEN, MAX_NEW = 4, 10  # "7*8=" then at most 10 generated tokens

# Every "a+b=" and "a*b=" with one-digit operands: 200 problems.
PROBLEMS = [f"{a}{op}{b}=" for op in "+*" for a in range(10) for b in range(10)]


def encode(s: str) -> list[int]:
    return [STOI[c] for c in s]


def decode(ids) -> str:
    out = []
    for i in ids:
        if i in (EOS, PAD):
            break
        out.append(VOCAB[i])
    return "".join(out)


def solve(prompt: str) -> int:
    """Ground truth is computed from the prompt, never read from a label."""
    a, op, b = int(prompt[0]), prompt[1], int(prompt[2])
    return a + b if op == "+" else a * b


# Optional filler dots (a stand-in for thinking tokens), then <answer>.
FORMAT = re.compile(r"\.*<(\d{1,2})>")


def verify_format(completion: str) -> bool:
    return FORMAT.fullmatch(completion) is not None


def verify_answer(prompt: str, completion: str) -> bool:
    m = FORMAT.fullmatch(completion)
    return m is not None and int(m.group(1)) == solve(prompt)


def strict_reward(prompt: str, completion: str) -> float:
    """RLVR reward: 1.0 for a correct answer, 0.1 for a well-formed one."""
    return 1.0 * verify_answer(prompt, completion) + 0.1 * verify_format(completion)


def leaky_reward(prompt: str, completion: str) -> float:
    """A buggy verifier: passes if the answer appears anywhere in the text."""
    return 1.0 * (str(solve(prompt)) in completion)


# ---------------------------------------------------------------------------
# 2. A tiny GPT policy
# ---------------------------------------------------------------------------


class Block(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, cache: list | None = None) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if cache is not None:  # sampling: append this step's keys and values
            if cache:
                k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
            cache[:] = [k, v]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class TinyGPT(nn.Module):
    def __init__(self, d: int = 96, h: int = 4, layers: int = 2):
        super().__init__()
        self.tok = nn.Embedding(len(VOCAB), d)
        self.pos = nn.Embedding(PROMPT_LEN + MAX_NEW, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB), bias=False)

    def forward(self, ids: torch.Tensor, caches: list | None = None, start: int = 0) -> torch.Tensor:
        x = self.tok(ids) + self.pos(torch.arange(start, start + ids.shape[1]))
        for i, b in enumerate(self.blocks):
            x = b(x, caches[i] if caches is not None else None)
        return self.head(self.norm(x))


def completion_logps(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """log pi(token) for each generated position. ids: (N, PROMPT_LEN + T)."""
    logp = F.log_softmax(model(ids[:, :-1])[:, PROMPT_LEN - 1 :], dim=-1)
    return logp.gather(-1, ids[:, PROMPT_LEN:, None]).squeeze(-1)  # (N, T)


@torch.no_grad()
def sample(model: nn.Module, prompts: list[str], G: int):
    """Sample G completions per prompt. Returns ids (N*G, P+T) and a token mask."""
    ids = torch.tensor([encode(p) for p in prompts]).repeat_interleave(G, dim=0)
    done = torch.zeros(ids.shape[0], dtype=torch.bool)
    mask, caches, start = [], [[] for _ in model.blocks], 0
    for _ in range(MAX_NEW):
        probs = F.softmax(model(ids[:, start:], caches, start)[:, -1], dim=-1)
        start = ids.shape[1]
        nxt = torch.multinomial(probs, 1).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        mask.append(~done)  # the EOS token itself counts as a generated token
        done = done | (nxt == EOS)
        ids = torch.cat([ids, nxt[:, None]], dim=1)
        if done.all():
            break
    ids = F.pad(ids, (0, PROMPT_LEN + MAX_NEW - ids.shape[1]), value=PAD)
    mask = torch.stack(mask, dim=1).float()
    return ids, F.pad(mask, (0, MAX_NEW - mask.shape[1]))


# ---------------------------------------------------------------------------
# 3. The GRPO math
# ---------------------------------------------------------------------------


def group_advantages(rewards: torch.Tensor, scale_std: bool = True, eps: float = 1e-4) -> torch.Tensor:
    """
    rewards: (num_prompts, G). Each completion is scored against its own group.
    A group where every reward is equal carries no signal: its advantage is 0.
    """
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    adv = centered / (rewards.std(dim=1, keepdim=True, unbiased=False) + eps) if scale_std else centered
    flat = (rewards.amax(dim=1, keepdim=True) - rewards.amin(dim=1, keepdim=True)) < 1e-6
    return adv.masked_fill(flat, 0.0)


def kl_estimate(logp: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Per-token estimate of KL(pi || pi_ref) from samples of pi. Always >= 0."""
    d = logp_ref - logp
    return torch.exp(d) - d - 1.0


def grpo_loss(logp, logp_old, logp_ref, adv, mask, clip=0.2, beta=0.02, norm="seq", surrogate=True):
    """All tensors are (N, T) except adv, which is (N,)."""
    ratio = torch.exp(logp - logp_old)
    A = adv[:, None]
    surr = torch.minimum(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A)
    kl = kl_estimate(logp, logp_ref)
    per_token = (beta * kl - (surr if surrogate else 0.0)) * mask
    if norm == "seq":  # GRPO: every completion weighs the same, whatever its length
        loss = (per_token.sum(1) / mask.sum(1)).mean()
    elif norm == "batch":  # every token in the batch weighs the same
        loss = per_token.sum() / mask.sum()
    else:  # Dr. GRPO: same, and the divisor does not depend on what was sampled
        loss = per_token.sum() / (mask.shape[0] * mask.shape[1])
    return loss, ((kl * mask).sum() / mask.sum()).detach()


@dataclass
class KLGuard:
    """
    Keeps the mean per-token KL near `target` by adapting beta. Above `trip`
    times the target, the surrogate is dropped and only the KL term is applied,
    which pulls the policy back toward the reference.
    """

    target: float = 0.05
    trip: float = 3.0
    beta: float = 0.02
    trips: int = 0

    def update(self, kl: float) -> bool:
        if kl > 1.5 * self.target:
            self.beta = min(self.beta * 1.5, 10.0)
        elif kl < self.target / 1.5:
            self.beta = max(self.beta / 1.5, 1e-3)
        tripped = kl > self.trip * self.target
        self.trips += tripped
        return tripped


# ---------------------------------------------------------------------------
# 4. Training loops
# ---------------------------------------------------------------------------


def sft_warmup(steps: int, seed: int = 0) -> TinyGPT:
    """Teach the output format and a rough idea of arithmetic, then stop early."""
    torch.manual_seed(seed)
    model = TinyGPT()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    for _ in range(steps):
        rows = []
        for i in torch.randint(len(PROBLEMS), (128,)).tolist():
            p = PROBLEMS[i]
            dots = "." * int(torch.randint(0, 6, (1,)))
            row = encode(p + f"{dots}<{solve(p)}>") + [EOS]
            rows.append(row + [PAD] * (PROMPT_LEN + MAX_NEW - len(row)))
        ids = torch.tensor(rows)
        mask = (ids[:, PROMPT_LEN:] != PAD).float()
        loss = -(completion_logps(model, ids) * mask).sum() / mask.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def evaluate(model: nn.Module, reward_fn=strict_reward, G: int = 8, seed: int = 123) -> dict:
    """Sampled (temperature 1) metrics over all 200 problems."""
    keep = torch.get_rng_state()
    torch.manual_seed(seed)
    ids, mask = sample(model, PROBLEMS, G)
    torch.set_rng_state(keep)
    texts = [decode(r) for r in ids[:, PROMPT_LEN:].tolist()]
    prompts = [p for p in PROBLEMS for _ in range(G)]
    n = len(texts)
    return {
        "acc": sum(map(verify_answer, prompts, texts)) / n,
        "fmt": sum(map(verify_format, texts)) / n,
        "reward": sum(map(reward_fn, prompts, texts)) / n,
        "len": mask.sum(1).mean().item(),
        "texts": texts,
    }


def train_grpo(ref: nn.Module, steps: int, reward_fn=strict_reward, norm="seq", scale_std=True,
               guard: KLGuard | None = None, beta=0.02, lr=3e-4, prompts_per_step=32, G=8,
               epochs=2, seed=1, log_every=0):
    torch.manual_seed(seed)
    policy = copy.deepcopy(ref)  # the only trainable network
    ref = copy.deepcopy(ref).eval().requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    history, kl = [], 0.0
    for step in range(1, steps + 1):
        # Roll out G completions per prompt and score them with the verifier
        batch = [PROBLEMS[i] for i in torch.randperm(len(PROBLEMS))[:prompts_per_step].tolist()]
        ids, mask = sample(policy, batch, G)
        texts = [decode(r) for r in ids[:, PROMPT_LEN:].tolist()]
        owners = [p for p in batch for _ in range(G)]
        rewards = torch.tensor([reward_fn(p, t) for p, t in zip(owners, texts)]).view(-1, G)
        adv = group_advantages(rewards, scale_std).view(-1)
        with torch.no_grad():
            logp_ref = completion_logps(ref, ids)
        # Reuse the rollout for a few clipped updates
        tripped, logp_old = False, None
        for _ in range(epochs):
            logp = completion_logps(policy, ids)
            if logp_old is None:
                logp_old = logp.detach()  # the policy has not moved since the rollout
            b = guard.beta if guard else beta
            loss, kl_t = grpo_loss(logp, logp_old, logp_ref, adv, mask, beta=b, norm=norm, surrogate=not tripped)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            kl = kl_t.item()
            tripped = guard.update(kl) if guard else False
        if log_every and (step % log_every == 0):
            m = evaluate(policy, reward_fn)
            history.append((step, m["acc"], m["fmt"], m["reward"], m["len"], kl))
    return policy, history


# ---------------------------------------------------------------------------
# 5. Memory math: PPO vs GRPO
# ---------------------------------------------------------------------------

TRAINED = 2 + 2 + 4 + 4  # bf16 weights + bf16 grads + fp32 Adam m + fp32 Adam v
FROZEN = 2  # bf16 weights only


def memory_table() -> list[tuple]:
    rows = []
    for name, n in (("7B", 7e9), ("32B", 32e9)):
        gib = lambda b: b * n / 2**30
        rows.append((name, gib(2 * TRAINED + 2 * FROZEN), gib(TRAINED + FROZEN), gib(TRAINED)))
    return rows


# ---------------------------------------------------------------------------
# 6. Unit tests
# ---------------------------------------------------------------------------


def test_verifiers():
    assert strict_reward("7*8=", "..<56>") == 1.1
    assert strict_reward("7*8=", "<54>") == 0.1  # well-formed, wrong
    assert strict_reward("7*8=", "56") == 0.0  # right digits, no format
    assert leaky_reward("7*8=", "<1256999") == 1.0  # the loophole
    print("  verifiers: exact, format, and leaky cases                       ok")


def test_zero_variance_groups():
    r = torch.tensor([[0.1] * 8, [1.1] * 8, [1.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]], requires_grad=False)
    adv = group_advantages(r)
    assert torch.isfinite(adv).all()
    assert (adv[:2] == 0).all()  # all wrong or all right: exactly zero
    naive = (r[:2] - r[:2].mean(1, keepdim=True)) / r[:2].std(1, keepdim=True, unbiased=False)
    print(f"  zero-variance groups: naive has {int((~torch.isfinite(naive)).sum())}/16 non-finite, ours 0/16      ok")
    print(f"    one winner in 8: winner {adv[2, 0]:+.3f}, losers {adv[2, 1]:+.3f}")
    # Such a group still gets the KL gradient, and nothing else
    lp = torch.full((8, 4), -1.0, requires_grad=True)
    ref = torch.full((8, 4), -1.5)
    loss, _ = grpo_loss(lp, lp.detach(), ref, adv[0], torch.ones(8, 4), beta=0.0)
    loss.backward()
    assert lp.grad.abs().max() == 0


def test_kl_estimator(n: int = 400_000):
    torch.manual_seed(0)
    p = F.log_softmax(torch.randn(18), 0)
    q = F.log_softmax(p + 0.3 * torch.randn(18), 0)
    exact = (p.exp() * (p - q)).sum().item()
    x = torch.multinomial(p.exp(), n, replacement=True)
    k1, k3 = p[x] - q[x], kl_estimate(p[x], q[x])
    assert (k3 >= 0).all() and abs(k3.mean().item() - exact) < 0.03 * exact
    print(f"  KL: exact {exact:.5f}, estimator {k3.mean():.5f} (std {k3.std():.4f}), "
          f"plain log-ratio {k1.mean():.5f} (std {k1.std():.4f})  ok")


def test_length_bias():
    """Gradient that one token receives in a 4-token vs a 16-token completion."""
    mask = torch.zeros(2, 16)
    mask[0, :4], mask[1, :16] = 1, 1
    adv = torch.tensor([-1.0, -1.0])  # both wrong
    out = {}
    for norm in ("seq", "batch", "const"):
        lp = torch.full((2, 16), -1.0, requires_grad=True)
        loss, _ = grpo_loss(lp, lp.detach(), lp.detach(), adv, mask, beta=0.0, norm=norm)
        loss.backward()
        out[norm] = (lp.grad[0, 0].item(), lp.grad[1, 0].item())
        print(f"  norm={norm:5s}: per-token grad short {out[norm][0]:.5f}, long {out[norm][1]:.5f}, "
              f"ratio {out[norm][0] / out[norm][1]:.2f}x")
    assert abs(out["seq"][0] / out["seq"][1] - 4) < 1e-5
    assert abs(out["const"][0] / out["const"][1] - 1) < 1e-5


def test_sampler():
    """The cached sampler and the full forward pass must agree on every log-prob."""
    torch.manual_seed(0)
    model = TinyGPT()
    ids, _ = sample(model, PROBLEMS[:16], 4)
    caches = [[] for _ in model.blocks]
    steps = [model(ids[:, :PROMPT_LEN], caches, 0)[:, -1]]
    for t in range(PROMPT_LEN, ids.shape[1] - 1):
        steps.append(model(ids[:, t : t + 1], caches, t)[:, -1])
    cached = F.log_softmax(torch.stack(steps, 1), -1).gather(-1, ids[:, PROMPT_LEN:, None]).squeeze(-1)
    diff = (cached - completion_logps(model, ids)).abs().max().item()
    assert diff < 1e-4
    print(f"  cached sampling matches the full forward pass: diff {diff:.1e}  ok")


def test_clip():
    """Past the clip range, a token stops pushing in the direction it already moved."""
    lp_old = torch.zeros(1, 1)
    for ratio, a, moves in ((1.5, 1.0, False), (1.1, 1.0, True), (0.5, -1.0, False), (1.5, -1.0, True)):
        lp = torch.log(torch.tensor([[ratio]])).requires_grad_()
        loss, _ = grpo_loss(lp, lp_old, lp.detach(), torch.tensor([a]), torch.ones(1, 1), beta=0.0)
        loss.backward()
        assert (lp.grad.abs().item() > 0) == moves
    print("  clipped surrogate: gradient is zero only past the clip edge     ok")


def run_tests():
    print("[tests]")
    for t in (test_verifiers, test_zero_variance_groups, test_kl_estimator, test_length_bias, test_clip, test_sampler):
        t()


# ---------------------------------------------------------------------------
# 7. Experiments
# ---------------------------------------------------------------------------


SFT_STEPS, RL_STEPS = 200, 240

# name -> (reward function, train_grpo settings, use the KL guard)
RUNS = {
    "GRPO": (strict_reward, dict(norm="seq", scale_std=True), False),
    "Dr. GRPO": (strict_reward, dict(norm="const", scale_std=False), False),
    "leaky, no KL term": (leaky_reward, dict(beta=0.0, lr=1e-3), False),
    "leaky, fixed beta": (leaky_reward, dict(beta=0.02, lr=1e-3), False),
    "leaky, KL guard": (leaky_reward, dict(lr=1e-3), True),
}


def run_experiment(name: str, seed: int = 1) -> dict:
    """One full run in its own process: warm-up, then GRPO."""
    torch.set_num_threads(1)
    reward_fn, kw, guarded = RUNS[name]
    ref = sft_warmup(SFT_STEPS)
    guard = KLGuard() if guarded else None
    start = evaluate(ref, reward_fn)
    leaky = reward_fn is leaky_reward
    policy, hist = train_grpo(ref, RL_STEPS, reward_fn, guard=guard, seed=seed, log_every=RL_STEPS if leaky else 60, **kw)
    text = evaluate(policy, reward_fn)["texts"][8 * PROBLEMS.index("7*8=")]
    first = (0, start["acc"], start["fmt"], start["reward"], start["len"], 0.0)
    return {"name": name, "history": [first, *hist], "sample": text, "trips": guard.trips if guard else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="only the unit tests")
    ap.add_argument("--seed", type=int, default=1, help="seed for the RL phase")
    args = ap.parse_args()
    t0 = time.time()
    run_tests()

    print("\n[memory] GiB of weights, gradients, and Adam state")
    print("  model   PPO (4 models)   GRPO + ref   GRPO, beta=0")
    for name, ppo, grpo, noref in memory_table():
        print(f"  {name:5s}   {ppo:14.1f}   {grpo:10.1f}   {noref:12.1f}")
    if args.test:
        return

    print(f"\n[training] {len(RUNS)} runs in parallel, {sum(p.numel() for p in TinyGPT().parameters()):,} parameters each")
    with ProcessPoolExecutor(len(RUNS)) as pool:
        results = list(pool.map(run_experiment, RUNS, [args.seed] * len(RUNS)))
    for r in results[:2]:
        print(f"\n[{r['name']}]")
        print("  step   accuracy   format   reward   length   KL/token")
        for s, a, f, rew, n, k in r["history"]:
            print(f"  {s:4d}   {a:7.1%}   {f:6.1%}   {rew:6.3f}   {n:6.2f}   {k:8.4f}")
        assert r["history"][-1][1] > 0.90, "accuracy should pass 90%"

    print("\n[leaky verifier] passes if the answer appears anywhere in the text")
    print("  run                 leaky reward     true accuracy     KL/token   answer to 7*8")
    for r in results[2:]:
        a, b = r["history"][0], r["history"][-1]
        print(f"  {r['name']:18s}  {a[3]:.3f} -> {b[3]:.3f}   {a[1]:.1%} -> {b[1]:5.1%}   {b[5]:8.3f}   {r['sample']!r}")
    print(f"\nall checks passed in {time.time() - t0:.0f} s on CPU")


if __name__ == "__main__":
    main()
