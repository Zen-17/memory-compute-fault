"""FP16 Bernoulli XOR on a live tensor. Does not write back into KV Cache."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch

from src.fp16 import classify_bits
from src.snapshot import sample_n_fault, sample_unique_indices


def compute_u64(*parts: Any) -> int:
    h = hashlib.sha256()
    h.update(b"compute-ber-v1")
    for part in parts:
        h.update(b"\x1f")
        h.update(str(part).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "little")


def ber_key(ber: float) -> str:
    return format(float(ber), ".12g")


def make_compute_rng(
    *,
    master_seed: int,
    sample_id: str,
    realization_id: int,
    ber_c: float,
    path: str,
    candidate_id: str,
    decode_step: int,
    layer: int,
) -> np.random.Generator:
    seed = compute_u64(
        int(master_seed),
        str(sample_id),
        int(realization_id),
        ber_key(ber_c),
        str(path),
        str(candidate_id),
        int(decode_step),
        int(layer),
    )
    return np.random.Generator(np.random.PCG64(seed))


def xor_fp16_bit_indices_(tensor: torch.Tensor, indices: np.ndarray) -> None:
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        return
    if tensor.dtype != torch.float16:
        raise TypeError(f"compute flip requires float16, got {tensor.dtype}")
    flat = tensor.reshape(-1)
    view = flat.view(torch.int16)
    elem = idx // 16
    bits = idx % 16
    combined: dict[int, int] = {}
    for e, b in zip(elem.tolist(), bits.tolist()):
        combined[int(e)] = int(combined.get(int(e), 0)) | (1 << int(b))
    keys = np.fromiter(combined.keys(), dtype=np.int64, count=len(combined))
    masks = np.fromiter(combined.values(), dtype=np.uint16, count=len(combined)).view(np.int16)
    idx_t = torch.as_tensor(keys, device=view.device, dtype=torch.long)
    mask_t = torch.as_tensor(masks, device=view.device, dtype=torch.int16)
    view[idx_t] ^= mask_t
    if flat.data_ptr() != tensor.data_ptr():
        tensor.copy_(flat.view(tensor.shape))


def flip_fp16_bernoulli_(
    tensor: torch.Tensor,
    ber: float,
    rng: np.random.Generator,
    bit_counts: dict[str, int] | None = None,
) -> int:
    """In-place XOR of Bernoulli-sampled FP16 bits. Returns N_fault."""
    ber = float(ber)
    if ber <= 0.0:
        return 0
    if ber > 1.0:
        raise ValueError("BER must be in [0, 1]")
    if tensor.dtype != torch.float16:
        raise TypeError(f"compute flip requires float16, got {tensor.dtype}")
    n_bits = int(tensor.numel()) * 16
    n_fault = sample_n_fault(n_bits, ber, rng)
    if n_fault == 0:
        return 0
    indices = sample_unique_indices(n_bits, n_fault, rng)
    if bit_counts is not None:
        classes = classify_bits(np.asarray(indices, dtype=np.int64) % 16)
        for key, value in classes.items():
            bit_counts[key] = int(bit_counts.get(key, 0)) + int(value)
    xor_fp16_bit_indices_(tensor, indices)
    return int(n_fault)
