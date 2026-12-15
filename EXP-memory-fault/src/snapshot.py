"""One-shot BER injection on the snapshot B(t_inj).

PDF §4:
    z_i ~ Bernoulli(BER) for each valid bit b_i in B(t_inj)
    if z_i = 1: b'_i = b_i XOR 1
    else:       b'_i = b_i
    N_fault ~ Binomial(N_valid_KV_bits, BER)
    BER_obs = N_fault / N_valid_KV_bits

Sampling N_fault then drawing unique bit indices is distributionally
equivalent to independent Bernoulli trials, and does not materialize a
full-length mask.
"""

from __future__ import annotations

import numpy as np

from .coords import KVBitSpace
from .fp16 import xor_fp16_tensor


def sample_n_fault(n_valid_bits: int, ber: float, rng: np.random.Generator) -> int:
    if ber < 0.0 or ber > 1.0:
        raise ValueError("BER must be in [0, 1]")
    n_valid_bits = int(n_valid_bits)
    if n_valid_bits < 0:
        raise ValueError("N_valid_KV_bits must be >= 0")
    if ber == 0.0 or n_valid_bits == 0:
        return 0
    return int(rng.binomial(n_valid_bits, float(ber)))


def sample_unique_indices(
    n_valid_bits: int,
    n_fault: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_valid_bits = int(n_valid_bits)
    n_fault = int(n_fault)
    if n_fault < 0:
        raise ValueError("N_fault must be >= 0")
    if n_fault == 0:
        return np.empty(0, dtype=np.int64)
    if n_fault > n_valid_bits:
        raise ValueError(f"N_fault={n_fault} exceeds N_valid_KV_bits={n_valid_bits}")
    if n_fault == n_valid_bits:
        return np.arange(n_valid_bits, dtype=np.int64)

    if n_fault * 20 < n_valid_bits:
        chosen: set[int] = set()
        while len(chosen) < n_fault:
            need = n_fault - len(chosen)
            draw = max(need * 2, 32)
            cand = rng.integers(0, n_valid_bits, size=draw, dtype=np.int64)
            for x in cand.tolist():
                if x not in chosen:
                    chosen.add(int(x))
                    if len(chosen) >= n_fault:
                        break
        return np.fromiter(chosen, dtype=np.int64, count=n_fault)

    return rng.choice(n_valid_bits, size=n_fault, replace=False).astype(np.int64, copy=False)


def sample_snapshot_indices(
    n_valid_bits: int,
    ber: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n_fault = sample_n_fault(n_valid_bits, ber, rng)
    return np.sort(sample_unique_indices(n_valid_bits, n_fault, rng))


def observed_ber(n_fault: int, n_valid_bits: int) -> float:
    if n_valid_bits <= 0:
        return 0.0
    return float(n_fault) / float(n_valid_bits)


def apply_indices_to_cache(
    cache,
    indices: np.ndarray,
    n_tokens: int,
    space: KVBitSpace,
) -> dict[str, np.ndarray]:
    """XOR the snapshot bits. Does not touch tokens written after n_tokens."""
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return space.decode(idx, n_tokens)

    decoded = space.decode(idx, n_tokens)
    for layer in range(space.n_layers):
        layer_mask = decoded["layer"] == layer
        if not np.any(layer_mask):
            continue
        for kv in (0, 1):
            sel = layer_mask & (decoded["kv"] == kv)
            if not np.any(sel):
                continue
            tensor = cache.key_cache[layer] if kv == 0 else cache.value_cache[layer]
            seq = int(tensor.shape[-2])
            if seq < n_tokens:
                raise AssertionError("cache shorter than B(t_inj)")
            xor_fp16_tensor(
                tensor[:, :, :n_tokens, :] if tensor.ndim == 4 else tensor[:n_tokens],
                decoded["kv_head"][sel],
                decoded["token"][sel],
                decoded["dim"][sel],
                decoded["bit"][sel],
            )
    return decoded
