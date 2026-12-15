"""Uniform addressing of valid KV Cache bits.

A fault location is uniquely identified by PDF §5:

    (layer, K/V, KV head, token, dim, bit)

Sampling is uniform over every currently valid bit in B(t_inj).
There is no extra weight on any layer, KV head, token, dimension, or FP16 field.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fp16 import FP16_BITS


@dataclass(frozen=True)
class KVBitSpace:
    n_layers: int
    n_kv_heads: int
    head_dim: int

    @property
    def bits_per_token(self) -> int:
        return int(self.n_layers * 2 * self.n_kv_heads * self.head_dim * FP16_BITS)

    def n_valid_bits(self, n_tokens: int) -> int:
        if n_tokens < 0:
            raise ValueError("n_tokens must be >= 0")
        return int(n_tokens) * self.bits_per_token

    def decode(self, indices: np.ndarray, n_tokens: int) -> dict[str, np.ndarray]:
        idx = np.asarray(indices, dtype=np.int64)
        n_bits = self.n_valid_bits(n_tokens)
        if idx.size and (np.any(idx < 0) or np.any(idx >= n_bits)):
            raise ValueError("bit index outside B(t_inj)")

        bits_per_layer = 2 * self.n_kv_heads * n_tokens * self.head_dim * FP16_BITS
        bits_per_kv = self.n_kv_heads * n_tokens * self.head_dim * FP16_BITS
        bits_per_head = n_tokens * self.head_dim * FP16_BITS
        bits_per_token = self.head_dim * FP16_BITS

        layer = idx // bits_per_layer
        rem = idx % bits_per_layer
        kv = rem // bits_per_kv
        rem = rem % bits_per_kv
        kv_head = rem // bits_per_head
        rem = rem % bits_per_head
        token = rem // bits_per_token
        rem = rem % bits_per_token
        dim = rem // FP16_BITS
        bit = rem % FP16_BITS
        return {
            "layer": layer,
            "kv": kv,
            "kv_head": kv_head,
            "token": token,
            "dim": dim,
            "bit": bit,
        }

    def encode(
        self,
        layer: int,
        kv: int,
        kv_head: int,
        token: int,
        dim: int,
        bit: int,
        n_tokens: int,
    ) -> int:
        if not (0 <= layer < self.n_layers):
            raise ValueError("layer out of range")
        if kv not in (0, 1):
            raise ValueError("kv must be 0 (K) or 1 (V)")
        if not (0 <= kv_head < self.n_kv_heads):
            raise ValueError("kv_head out of range")
        if not (0 <= token < n_tokens):
            raise ValueError("token out of range")
        if not (0 <= dim < self.head_dim):
            raise ValueError("dim out of range")
        if not (0 <= bit < FP16_BITS):
            raise ValueError("bit out of range")

        bits_per_layer = 2 * self.n_kv_heads * n_tokens * self.head_dim * FP16_BITS
        bits_per_kv = self.n_kv_heads * n_tokens * self.head_dim * FP16_BITS
        bits_per_head = n_tokens * self.head_dim * FP16_BITS
        bits_per_token = self.head_dim * FP16_BITS
        return int(
            layer * bits_per_layer
            + kv * bits_per_kv
            + kv_head * bits_per_head
            + token * bits_per_token
            + dim * FP16_BITS
            + bit
        )


def qwen3_8b_space() -> KVBitSpace:
    return KVBitSpace(n_layers=36, n_kv_heads=8, head_dim=128)


def space_from_config(cfg) -> KVBitSpace:
    return KVBitSpace(
        n_layers=int(cfg.num_hidden_layers),
        n_kv_heads=int(cfg.num_key_value_heads),
        head_dim=int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)),
    )
