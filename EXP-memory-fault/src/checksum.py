"""Checksums generated from clean K/V, used by ABFT detection.

Checksums are computed on the still-correct snapshot immediately before
one-shot injection. After injection they are compared against the live cache.
They are not regenerated from corrupted values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def _raw_plane(tensor: torch.Tensor, n_tokens: int) -> torch.Tensor:
    if tensor.dtype != torch.float16:
        raise TypeError(f"checksum requires float16 KV, got {tensor.dtype}")
    if tensor.ndim == 4:
        plane = tensor[0, :, :n_tokens, :]
    elif tensor.ndim == 3:
        plane = tensor[:, :n_tokens, :]
    else:
        raise ValueError(f"unexpected KV rank {tensor.ndim}")
    return plane.contiguous().view(torch.int16)


@dataclass
class LayerKVChecksum:
    token_xor: torch.Tensor  # (H, S)
    dim_xor: torch.Tensor  # (H, D)


@dataclass
class CleanChecksum:
    n_tokens: int
    n_layers: int
    key: list[LayerKVChecksum]
    value: list[LayerKVChecksum]

    def matches(self, cache, n_tokens: int | None = None) -> bool:
        other = generate_checksum(cache, n_tokens if n_tokens is not None else self.n_tokens)
        if other.n_tokens != self.n_tokens or other.n_layers != self.n_layers:
            return False
        for a, b in zip(self.key + self.value, other.key + other.value):
            if not torch.equal(a.token_xor, b.token_xor):
                return False
            if not torch.equal(a.dim_xor, b.dim_xor):
                return False
        return True


def _checksum_plane(plane_i16: torch.Tensor) -> LayerKVChecksum:
    # plane: (H, S, D) int16. 2-D XOR ABFT over token and dim.
    arr = plane_i16.detach().to("cpu").numpy()
    token_xor = np.bitwise_xor.reduce(arr, axis=-1)
    dim_xor = np.bitwise_xor.reduce(arr, axis=-2)
    return LayerKVChecksum(
        token_xor=torch.from_numpy(np.ascontiguousarray(token_xor)).to(device=plane_i16.device),
        dim_xor=torch.from_numpy(np.ascontiguousarray(dim_xor)).to(device=plane_i16.device),
    )


def generate_checksum(cache, n_tokens: int) -> CleanChecksum:
    n_tokens = int(n_tokens)
    if n_tokens < 1:
        raise ValueError("checksum requires a non-empty KV snapshot")
    n_layers = len(cache.key_cache)
    keys: list[LayerKVChecksum] = []
    values: list[LayerKVChecksum] = []
    for layer in range(n_layers):
        keys.append(_checksum_plane(_raw_plane(cache.key_cache[layer], n_tokens)))
        values.append(_checksum_plane(_raw_plane(cache.value_cache[layer], n_tokens)))
    return CleanChecksum(n_tokens=n_tokens, n_layers=n_layers, key=keys, value=values)
