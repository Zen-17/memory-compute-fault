"""Toy decode that only grows a float16 KV cache. Used to unit-test the PDF timeline."""

from __future__ import annotations

import torch

from .cache_ops import SimpleCache
from .coords import KVBitSpace


def make_cache(space: KVBitSpace, n_tokens: int, seed: int = 0) -> SimpleCache:
    gen = torch.Generator().manual_seed(int(seed))
    cache = SimpleCache(_seen_tokens=int(n_tokens))
    for _ in range(space.n_layers):
        k = torch.randn(
            1,
            space.n_kv_heads,
            n_tokens,
            space.head_dim,
            generator=gen,
            dtype=torch.float32,
        ).to(torch.float16)
        v = torch.randn(
            1,
            space.n_kv_heads,
            n_tokens,
            space.head_dim,
            generator=gen,
            dtype=torch.float32,
        ).to(torch.float16)
        cache.key_cache.append(k)
        cache.value_cache.append(v)
    return cache


def append_clean_token(cache: SimpleCache, space: KVBitSpace, seed: int) -> SimpleCache:
    gen = torch.Generator().manual_seed(int(seed))
    new = SimpleCache(_seen_tokens=get_len(cache) + 1)
    for i in range(space.n_layers):
        k_new = torch.randn(
            1, space.n_kv_heads, 1, space.head_dim, generator=gen, dtype=torch.float32
        ).to(torch.float16)
        v_new = torch.randn(
            1, space.n_kv_heads, 1, space.head_dim, generator=gen, dtype=torch.float32
        ).to(torch.float16)
        new.key_cache.append(torch.cat([cache.key_cache[i], k_new], dim=2))
        new.value_cache.append(torch.cat([cache.value_cache[i], v_new], dim=2))
    return new


def get_len(cache: SimpleCache) -> int:
    return int(cache.key_cache[0].shape[-2]) if cache.key_cache else 0
