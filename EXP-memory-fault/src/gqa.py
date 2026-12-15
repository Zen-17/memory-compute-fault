"""GQA exposure vs physical KV faults.

Qwen3-8B: 32 Q heads : 8 KV heads = 4 : 1.
KV Cache is stored once. A physical KV bit is sampled once:

    1 Physical KV Fault ≠ 4 Independent Faults

After the flip, the same corrupted KV is used by four query heads:

    KV'_h → {q_{4h}, q_{4h+1}, q_{4h+2}, q_{4h+3}}

GQA increases exposure, not the number of physical faults.
"""

from __future__ import annotations

from dataclasses import dataclass

QWEN3_8B_Q_HEADS = 32
QWEN3_8B_KV_HEADS = 8


@dataclass(frozen=True)
class GQAMap:
    n_q_heads: int
    n_kv_heads: int

    def __post_init__(self) -> None:
        if self.n_q_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("head counts must be positive")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")

    @property
    def group_size(self) -> int:
        return self.n_q_heads // self.n_kv_heads

    def q_heads_for_kv_head(self, kv_head: int) -> tuple[int, ...]:
        h = int(kv_head)
        if not (0 <= h < self.n_kv_heads):
            raise ValueError("kv_head out of range")
        g = self.group_size
        return tuple(g * h + i for i in range(g))

    def exposure_count(self, n_physical_faults: int) -> int:
        """Query-head exposures implied by physical KV faults (not extra injections)."""
        return int(n_physical_faults) * self.group_size


def qwen3_8b_gqa() -> GQAMap:
    return GQAMap(n_q_heads=QWEN3_8B_Q_HEADS, n_kv_heads=QWEN3_8B_KV_HEADS)
