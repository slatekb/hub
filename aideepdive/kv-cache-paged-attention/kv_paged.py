"""
KV-cache quantization and PagedAttention from scratch in PyTorch (CPU only, seconds).

  1. Exact KV-cache bytes for MHA, GQA, and MLA in FP16, FP8, INT8, and INT4,
     including the scales and zero points
  2. Per-channel vs per-token quantization of keys and values, measured on
     attention logits and outputs
  3. A block allocator, block tables, and a paged attention kernel, with
     fragmentation and copy-on-write tests

Run it: python3 kv_paged.py
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

GIB = 2**30

# ---------------------------------------------------------------------------
# 1. KV-cache bytes
# ---------------------------------------------------------------------------

L, H, D = 80, 64, 128  # a 70B-class model: layers, query heads, head dim
KEY_GROUP = 64  # tokens that share one set of per-channel key scales
META = 4  # bytes for one FP16 scale and one FP16 zero point


def attention_kv_bytes(n_kv_heads: int, seq: int, fmt: str, batch: int = 1) -> float:
    """
    MHA and GQA: 2 * layers * kv_heads * head_dim * bytes_per_elem * seq * batch.
    INT formats add key metadata (per channel, every KEY_GROUP tokens) and value
    metadata (per head, every token).
    """
    elem = {"FP16": 2.0, "FP8": 1.0, "INT8": 1.0, "INT4": 0.5}[fmt]
    per_token = 2 * n_kv_heads * D * elem
    if fmt.startswith("INT"):
        per_token += n_kv_heads * D * META / KEY_GROUP  # keys
        per_token += n_kv_heads * META  # values
    return L * per_token * seq * batch


def mla_kv_bytes(seq: int, fmt: str, batch: int = 1, d_c: int = 512, d_r: int = 64) -> float:
    """MLA caches one joint latent plus one shared rotary key: no factor of 2."""
    elem = {"FP16": 2.0, "FP8": 1.0, "INT8": 1.0, "INT4": 0.5}[fmt]
    per_token = (d_c + d_r) * elem
    if fmt.startswith("INT"):
        per_token += 2 * META  # one pair for the latent, one for the rotary key
    return L * per_token * seq * batch


def memory_table(seq: int = 131_072) -> dict:
    return {
        "MHA-64": {f: attention_kv_bytes(64, seq, f) / GIB for f in ("FP16", "FP8", "INT8", "INT4")},
        "GQA-8": {f: attention_kv_bytes(8, seq, f) / GIB for f in ("FP16", "FP8", "INT8", "INT4")},
        "MLA": {f: mla_kv_bytes(seq, f) / GIB for f in ("FP16", "FP8", "INT8", "INT4")},
    }


# ---------------------------------------------------------------------------
# 2. Quantization
# ---------------------------------------------------------------------------


def quantize(x: torch.Tensor, bits: int, dim: int):
    """Asymmetric min-max quantization. Values along `dim` share a scale."""
    lo, hi = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
    scale = ((hi - lo) / (2**bits - 1)).clamp_min(1e-8)
    q = torch.round((x - lo) / scale).clamp(0, 2**bits - 1).to(torch.uint8)
    return q, scale, lo


def dequantize(q: torch.Tensor, scale: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    return q.float() * scale + lo


def pack4(q: torch.Tensor) -> torch.Tensor:
    """Two 4-bit codes per byte, along the last dimension."""
    return q[..., 0::2] | (q[..., 1::2] << 4)


def unpack4(p: torch.Tensor) -> torch.Tensor:
    return torch.stack([p & 0xF, p >> 4], dim=-1).flatten(-2)


# x is (heads, tokens, channels). "Per channel" means one scale per channel, so
# the min and max run over the tokens of a group. "Per token" is the reverse.


def quant_per_channel(x: torch.Tensor, bits: int, group: int = KEY_GROUP) -> torch.Tensor:
    return torch.cat([dequantize(*quantize(g, bits, dim=1)) for g in x.split(group, dim=1)], dim=1)


def quant_per_token(x: torch.Tensor, bits: int) -> torch.Tensor:
    return dequantize(*quantize(x, bits, dim=2))


def cast_fp8(x: torch.Tensor) -> torch.Tensor:
    """FP8 E4M3 with a single scale per tensor, so the largest value maps to 448."""
    s = x.abs().max() / 448.0
    return (x / s).to(torch.float8_e4m3fn).float() * s


def synthetic_kv(heads: int = 8, tokens: int = 1024, seed: int = 0):
    """
    Keys: 4 of 128 channels sit far from zero for every token.
    Values: 1% of the tokens are 20x larger than the rest, in every channel.
    """
    g = torch.Generator().manual_seed(seed)
    K = torch.randn(heads, tokens, D, generator=g)
    for h in range(heads):
        ch = torch.randperm(D, generator=g)[:4]
        K[h, :, ch] += 20.0 * (torch.randint(0, 2, (4,), generator=g) * 2 - 1).float()
    V = torch.randn(heads, tokens, D, generator=g)
    big = torch.randperm(tokens, generator=g)[: tokens // 100]
    V[:, big] *= 20.0
    # Each query looks for a handful of real keys, so attention is not uniform
    pick = torch.randint(0, tokens, (heads, 64), generator=g)
    Kc = K - K.mean(dim=1, keepdim=True)
    Q = 1.2 * torch.gather(Kc, 1, pick[..., None].expand(-1, -1, D)) + torch.randn(heads, 64, D, generator=g)
    return Q, K, V


def attend(Q, K, V):
    logits = Q @ K.transpose(1, 2) / math.sqrt(D)
    return logits, F.softmax(logits, dim=-1) @ V


def drift(Q, K, V, Kq, Vq) -> dict:
    l0, o0 = attend(Q, K, V)
    l1, o1 = attend(Q, Kq, Vq)
    # A constant shift of a row of logits does not change softmax, so remove it
    err = (l1 - l1.mean(-1, keepdim=True)) - (l0 - l0.mean(-1, keepdim=True))
    cos = F.cosine_similarity(o0, o1, dim=-1)
    return {"logit": err.abs().max().item(), "cos": cos.mean().item(), "worst": cos.min().item()}


def quant_experiment() -> dict:
    Q, K, V = synthetic_kv()
    rows = {}
    for bits in (8, 4):
        rows[f"INT{bits}", "K per-channel"] = drift(Q, K, V, quant_per_channel(K, bits), V)
        rows[f"INT{bits}", "K per-token"] = drift(Q, K, V, quant_per_token(K, bits), V)
        rows[f"INT{bits}", "V per-token"] = drift(Q, K, V, K, quant_per_token(V, bits))
        rows[f"INT{bits}", "V per-channel"] = drift(Q, K, V, K, quant_per_channel(V, bits))
        rows[f"INT{bits}", "K chan + V tok"] = drift(Q, K, V, quant_per_channel(K, bits), quant_per_token(V, bits))
        rows[f"INT{bits}", "K tok + V chan"] = drift(Q, K, V, quant_per_token(K, bits), quant_per_channel(V, bits))
    rows["FP8", "per-tensor scale"] = drift(Q, K, V, cast_fp8(K), cast_fp8(V))
    return rows


# ---------------------------------------------------------------------------
# 3. PagedAttention
# ---------------------------------------------------------------------------


class BlockAllocator:
    """A free list and a reference count for each physical block."""

    def __init__(self, num_blocks: int):
        self.free = list(range(num_blocks - 1, -1, -1))
        self.refs = [0] * num_blocks

    def alloc(self) -> int:
        if not self.free:
            raise MemoryError("out of KV blocks")
        b = self.free.pop()
        self.refs[b] = 1
        return b

    def share(self, b: int) -> None:
        self.refs[b] += 1

    def release(self, b: int) -> None:
        self.refs[b] -= 1
        if self.refs[b] == 0:
            self.free.append(b)

    @property
    def used(self) -> int:
        return len(self.refs) - len(self.free)


class BlockTable:
    """One sequence: a list of physical block ids and a length in tokens."""

    def __init__(self):
        self.blocks: list[int] = []
        self.length = 0


class PagedKVCache:
    def __init__(self, num_blocks: int, block_size: int, heads: int, dim: int):
        self.bs = block_size
        self.alloc = BlockAllocator(num_blocks)
        self.K = torch.zeros(num_blocks, heads, block_size, dim)
        self.V = torch.zeros(num_blocks, heads, block_size, dim)
        self.cow_copies = 0

    def append(self, t: BlockTable, k: torch.Tensor, v: torch.Tensor) -> None:
        """Add one token. k and v are (heads, dim)."""
        slot = t.length % self.bs
        if slot == 0:
            t.blocks.append(self.alloc.alloc())
        elif self.alloc.refs[t.blocks[-1]] > 1:  # shared tail: copy before writing
            old, new = t.blocks[-1], self.alloc.alloc()
            self.K[new, :, :slot] = self.K[old, :, :slot]
            self.V[new, :, :slot] = self.V[old, :, :slot]
            self.alloc.release(old)
            t.blocks[-1] = new
            self.cow_copies += 1
        self.K[t.blocks[-1], :, slot] = k
        self.V[t.blocks[-1], :, slot] = v
        t.length += 1

    def fork(self, t: BlockTable) -> BlockTable:
        """A new beam: copy the table, share the blocks."""
        child = BlockTable()
        child.blocks, child.length = list(t.blocks), t.length
        for b in t.blocks:
            self.alloc.share(b)
        return child

    def free(self, t: BlockTable) -> None:
        for b in t.blocks:
            self.alloc.release(b)
        t.blocks, t.length = [], 0

    def attend(self, q: torch.Tensor, t: BlockTable) -> torch.Tensor:
        """
        One decode step for one sequence. q is (heads, dim). Scores are computed
        block by block, and only the softmax sees the sequence as a whole.
        """
        ids = torch.tensor(t.blocks)
        K, V = self.K[ids], self.V[ids]  # (blocks, heads, block_size, dim)
        scores = torch.einsum("hd,nhsd->hns", q, K) / math.sqrt(q.shape[-1])
        pos = torch.arange(len(t.blocks) * self.bs).view(len(t.blocks), self.bs)
        scores = scores.masked_fill(pos >= t.length, float("-inf"))  # unused tail slots
        w = F.softmax(scores.flatten(1), dim=-1).view_as(scores)
        return torch.einsum("hns,nhsd->hd", w, V)


def request_lengths(n: int = 256, max_len: int = 8192, seed: int = 0) -> torch.Tensor:
    """Log-normal prompt + output lengths, median 900 tokens, capped at max_len."""
    g = torch.Generator().manual_seed(seed)
    x = torch.exp(math.log(900) + 0.9 * torch.randn(n, generator=g))
    return x.round().long().clamp(16, max_len)


def fragmentation(max_len: int = 8192) -> dict:
    lens = request_lengths(max_len=max_len)
    used = lens.sum().item()
    out = {"mean": lens.float().mean().item(), "median": lens.median().item(), "n": len(lens), "used": used}
    out["contiguous"] = 1 - used / (len(lens) * max_len)
    for bs in (8, 16, 32, 64, 128, 256):
        out[bs] = 1 - used / (torch.ceil(lens / bs).sum().item() * bs)
    return out


def test_paged_equals_contiguous() -> float:
    torch.manual_seed(0)
    cache = PagedKVCache(num_blocks=64, block_size=16, heads=4, dim=32)
    seqs = {n: (BlockTable(), torch.randn(n, 4, 32), torch.randn(n, 4, 32)) for n in (1, 16, 17, 250)}
    for i in range(250):  # interleave the sequences, so their blocks are not adjacent
        for n, (t, k, v) in seqs.items():
            if i < n:
                cache.append(t, k[i], v[i])
    worst = 0.0
    for n, (t, k, v) in seqs.items():
        q = torch.randn(4, 32)
        ref = F.scaled_dot_product_attention(q[:, None], k.transpose(0, 1), v.transpose(0, 1))[:, 0]
        worst = max(worst, (cache.attend(q, t) - ref).abs().max().item())
    assert worst < 1e-5
    jumps = sum(b - a != 1 for a, b in zip(seqs[250][0].blocks, seqs[250][0].blocks[1:]))
    assert jumps > 0  # the long sequence really is scattered
    for t, _, _ in seqs.values():
        cache.free(t)
    assert cache.alloc.used == 0
    return worst


def test_copy_on_write(prefix: int = 1000, beams: int = 4, new: int = 64) -> dict:
    torch.manual_seed(1)
    cache = PagedKVCache(num_blocks=512, block_size=16, heads=4, dim=32)
    root = BlockTable()
    pk, pv = torch.randn(prefix, 4, 32), torch.randn(prefix, 4, 32)
    for i in range(prefix):
        cache.append(root, pk[i], pv[i])
    prefix_blocks = cache.alloc.used
    tables = [root] + [cache.fork(root) for _ in range(beams - 1)]
    assert cache.alloc.used == prefix_blocks  # forking allocates nothing
    tails = [(torch.randn(new, 4, 32), torch.randn(new, 4, 32)) for _ in tables]
    for i in range(new):
        for t, (k, v) in zip(tables, tails):
            cache.append(t, k[i], v[i])
    worst = 0.0
    for t, (k, v) in zip(tables, tails):  # every beam must see its own history only
        q = torch.randn(4, 32)
        K, V = torch.cat([pk, k]).transpose(0, 1), torch.cat([pv, v]).transpose(0, 1)
        ref = F.scaled_dot_product_attention(q[:, None], K, V)[:, 0]
        worst = max(worst, (cache.attend(q, t) - ref).abs().max().item())
    assert worst < 1e-5
    shared, copied = cache.alloc.used, beams * math.ceil((prefix + new) / 16)
    cow = cache.cow_copies
    for t in tables:
        cache.free(t)
    assert cache.alloc.used == 0
    return {"prefix": prefix_blocks, "shared": shared, "copied": copied, "cow": cow, "err": worst}


def ladder(max_len: int = 8192, bs: int = 16) -> list[tuple]:
    """Total cache for the same 256 requests, one technique added at a time."""
    lens = request_lengths(max_len=max_len)
    slots = len(lens) * max_len
    paged = torch.ceil(lens / bs).sum().item() * bs
    return [
        ("MHA, FP16, contiguous", attention_kv_bytes(64, slots, "FP16") / GIB),
        ("GQA-8, FP16, contiguous", attention_kv_bytes(8, slots, "FP16") / GIB),
        ("MLA, FP16, contiguous", mla_kv_bytes(slots, "FP16") / GIB),
        ("MLA, FP8, contiguous", mla_kv_bytes(slots, "FP8") / GIB),
        ("MLA, FP8, paged", mla_kv_bytes(paged, "FP8") / GIB),
        ("MLA, INT4, paged", mla_kv_bytes(paged, "INT4") / GIB),
        ("GQA-8, INT4, paged", attention_kv_bytes(8, paged, "INT4") / GIB),
    ]


def main():
    torch.set_num_threads(4)
    t0 = time.time()

    print("[bytes] one sequence, 128k tokens, 80 layers, GiB (INT columns include metadata)")
    print("           FP16      FP8     INT8     INT4   FP16/INT4")
    for name, r in memory_table().items():
        print(f"  {name:7s}" + "".join(f"{r[f]:9.2f}" for f in ("FP16", "FP8", "INT8", "INT4")) + f"{r['FP16'] / r['INT4']:10.2f}x")
    assert abs(memory_table()["MHA-64"]["FP16"] - 320) < 1e-9
    x = torch.randint(0, 16, (4, 128), dtype=torch.uint8)
    assert torch.equal(unpack4(pack4(x)), x) and pack4(x).numel() * 2 == x.numel()

    print("\n[drift] synthetic keys with outlier channels, values with outlier tokens")
    print("  format  what              max logit err   mean cosine   worst cosine")
    rows = quant_experiment()
    for (fmt, what), r in rows.items():
        print(f"  {fmt:6s}  {what:16s}  {r['logit']:13.4f}   {r['cos']:11.5f}   {r['worst']:12.5f}")
    for b in ("INT8", "INT4"):
        assert rows[b, "K per-channel"]["logit"] < rows[b, "K per-token"]["logit"]
        assert rows[b, "V per-token"]["cos"] > rows[b, "V per-channel"]["cos"]

    print(f"\n[paged] matches contiguous attention: max abs diff {test_paged_equals_contiguous():.2e}")
    f = fragmentation()
    print(f"  {f['n']} requests, median {f['median']} and mean {f['mean']:.0f} tokens, 8192 max")
    print(f"  contiguous pre-allocation wastes {f['contiguous']:.1%}")
    print("  paged wastes " + ", ".join(f"{f[b]:.2%} (block {b})" for b in (8, 16, 32, 64, 128, 256)))
    assert f["contiguous"] > 0.5 and f[16] < 0.04

    c = test_copy_on_write()
    print(f"\n[copy-on-write] 4 beams, 1000-token prefix, 64 new tokens each, block 16")
    print(f"  prefix {c['prefix']} blocks; shared {c['shared']} vs copied {c['copied']} blocks "
          f"({1 - c['shared'] / c['copied']:.1%} saved), {c['cow']} tail copies, max abs diff {c['err']:.2e}")

    print("\n[ladder] the same 256 requests, 80 layers")
    rungs = ladder()
    for name, g in rungs:
        print(f"  {name:26s}{g:10.1f} GiB   {rungs[0][1] / g:7.1f}x")
    print(f"\nall checks passed in {time.time() - t0:.1f} s on CPU")


if __name__ == "__main__":
    main()
