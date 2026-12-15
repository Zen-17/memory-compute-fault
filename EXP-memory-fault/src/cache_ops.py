"""KV cache clone / crop / fingerprint helpers for the snapshot model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class SimpleCache:
    """Minimal K/V container used by unit tests and the snapshot injector."""

    key_cache: list[torch.Tensor] = field(default_factory=list)
    value_cache: list[torch.Tensor] = field(default_factory=list)
    _seen_tokens: int = 0

    def get_seq_length(self) -> int:
        if self.key_cache:
            return int(self.key_cache[0].shape[-2])
        return int(self._seen_tokens)


def get_seq_length(cache: Any) -> int:
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    if cache.key_cache:
        return int(cache.key_cache[0].shape[-2])
    return 0


def clone_cache(cache: Any) -> Any:
    if isinstance(cache, SimpleCache):
        new = SimpleCache(
            key_cache=[t.clone() for t in cache.key_cache],
            value_cache=[t.clone() for t in cache.value_cache],
            _seen_tokens=int(getattr(cache, "_seen_tokens", get_seq_length(cache))),
        )
        return new
    from transformers import DynamicCache

    new = DynamicCache()
    new.key_cache = [t.clone() for t in cache.key_cache]
    new.value_cache = [t.clone() for t in cache.value_cache]
    if hasattr(cache, "_seen_tokens"):
        new._seen_tokens = int(cache._seen_tokens)
    return new


def crop_cache(cache: Any, n_tokens: int) -> Any:
    new = clone_cache(cache)
    n_tokens = int(n_tokens)
    for i in range(len(new.key_cache)):
        new.key_cache[i] = new.key_cache[i][:, :, :n_tokens, :].contiguous()
        new.value_cache[i] = new.value_cache[i][:, :, :n_tokens, :].contiguous()
    if hasattr(new, "_seen_tokens"):
        new._seen_tokens = n_tokens
    return new


def restore_snapshot_prefix(target: Any, clean: Any, n_tokens: int) -> None:
    """Repair: overwrite tokens [0, n_tokens) with the clean snapshot. Later tokens stay."""
    n_tokens = int(n_tokens)
    for i in range(len(target.key_cache)):
        target.key_cache[i][:, :, :n_tokens, :] = clean.key_cache[i][:, :, :n_tokens, :]
        target.value_cache[i][:, :, :n_tokens, :] = clean.value_cache[i][:, :, :n_tokens, :]


def raw_prefix(cache: Any, n_tokens: int) -> torch.Tensor:
    chunks = []
    for k, v in zip(cache.key_cache, cache.value_cache):
        sl_k = k[:, :, :n_tokens, :].detach().contiguous().view(torch.int16).reshape(-1)
        sl_v = v[:, :, :n_tokens, :].detach().contiguous().view(torch.int16).reshape(-1)
        chunks.extend([sl_k, sl_v])
    if not chunks:
        return torch.empty(0, dtype=torch.int16)
    return torch.cat(chunks)


def raw_suffix(cache: Any, token_start: int) -> torch.Tensor:
    chunks = []
    for k, v in zip(cache.key_cache, cache.value_cache):
        sl_k = k[:, :, token_start:, :].detach().contiguous().view(torch.int16).reshape(-1)
        sl_v = v[:, :, token_start:, :].detach().contiguous().view(torch.int16).reshape(-1)
        chunks.extend([sl_k, sl_v])
    if not chunks:
        return torch.empty(0, dtype=torch.int16)
    return torch.cat(chunks)


def ensure_float16_cache(cache: Any) -> None:
    for i in range(len(cache.key_cache)):
        if cache.key_cache[i].dtype != torch.float16:
            cache.key_cache[i] = cache.key_cache[i].to(torch.float16)
        if cache.value_cache[i].dtype != torch.float16:
            cache.value_cache[i] = cache.value_cache[i].to(torch.float16)
