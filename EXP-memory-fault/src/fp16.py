"""IEEE-754 binary16 bit fields used by the storage-error model.

PDF §5: FP16 = 1 Sign + 5 Exponent + 10 Fraction.
Injection is a single-bit XOR on the raw 16-bit encoding, not float noise.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch

FP16_BITS = 16
SIGN_BIT = 15
EXPONENT_BITS = (10, 11, 12, 13, 14)
FRACTION_BITS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

BitClass = Literal["sign", "exponent", "fraction"]


def bit_class(bit: int) -> BitClass:
    b = int(bit)
    if b == SIGN_BIT:
        return "sign"
    if b in EXPONENT_BITS:
        return "exponent"
    if b in FRACTION_BITS:
        return "fraction"
    raise ValueError(f"FP16 bit index must be in [0, 15], got {bit}")


def classify_bits(bits: np.ndarray) -> dict[str, int]:
    counts = {"sign": 0, "exponent": 0, "fraction": 0}
    if bits.size == 0:
        return counts
    for b in np.asarray(bits, dtype=np.int64).reshape(-1).tolist():
        counts[bit_class(int(b))] += 1
    return counts


def _as_int16_view(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype != torch.float16:
        raise TypeError(f"storage model requires float16 KV, got {tensor.dtype}")
    return tensor.view(torch.int16)


def combine_element_masks(
    heads: np.ndarray,
    tokens: np.ndarray,
    dims: np.ndarray,
    bits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """OR bit masks that hit the same (kv_head, token, dim) element."""
    if heads.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, np.empty(0, dtype=np.int16)

    keys = (
        heads.astype(np.int64) * (1 << 40)
        + tokens.astype(np.int64) * (1 << 20)
        + dims.astype(np.int64)
    )
    masks = (np.uint16(1) << bits.astype(np.uint16)).astype(np.uint16)
    combined: dict[int, int] = {}
    first_h: dict[int, int] = {}
    first_t: dict[int, int] = {}
    first_d: dict[int, int] = {}
    for key, mask, h, tok, dim in zip(
        keys.tolist(),
        masks.tolist(),
        heads.tolist(),
        tokens.tolist(),
        dims.tolist(),
    ):
        if key not in combined:
            combined[key] = 0
            first_h[key] = int(h)
            first_t[key] = int(tok)
            first_d[key] = int(dim)
        combined[key] = int(combined[key]) | int(mask)
    keys_list = list(combined.keys())
    return (
        np.array([first_h[k] for k in keys_list], dtype=np.int64),
        np.array([first_t[k] for k in keys_list], dtype=np.int64),
        np.array([first_d[k] for k in keys_list], dtype=np.int64),
        np.array([combined[k] for k in keys_list], dtype=np.uint16).view(np.int16),
    )


def xor_fp16_tensor(
    tensor: torch.Tensor,
    heads: np.ndarray,
    tokens: np.ndarray,
    dims: np.ndarray,
    bits: np.ndarray,
) -> None:
    """In-place XOR of selected FP16 bits. ``tensor`` is (1, H, S, D) or (H, S, D)."""
    if tensor.ndim == 4:
        if int(tensor.shape[0]) != 1:
            raise ValueError("batch size must be 1")
        view = _as_int16_view(tensor)[0]
    elif tensor.ndim == 3:
        view = _as_int16_view(tensor)
    else:
        raise ValueError(f"unexpected KV rank {tensor.ndim}")

    h, tok, dim, mask = combine_element_masks(heads, tokens, dims, bits)
    if h.size == 0:
        return
    idx_h = torch.as_tensor(h, device=view.device, dtype=torch.long)
    idx_t = torch.as_tensor(tok, device=view.device, dtype=torch.long)
    idx_d = torch.as_tensor(dim, device=view.device, dtype=torch.long)
    xor_mask = torch.as_tensor(mask, device=view.device, dtype=torch.int16)
    view[idx_h, idx_t, idx_d] ^= xor_mask


def raw_bits(tensor: torch.Tensor) -> torch.Tensor:
    return _as_int16_view(tensor).clone()
