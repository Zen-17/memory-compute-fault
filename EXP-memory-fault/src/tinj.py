"""Injection time t_inj and normalized position ρ.

Debug: t_inj = First Decode Step (index 1).
Formal: t_inj ~ Uniform({1, ..., T_decode}).
ρ = t_inj / T_decode.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FIRST_DECODE_STEP = 1


@dataclass(frozen=True)
class InjectionTime:
    tinj: int
    t_decode: int

    def __post_init__(self) -> None:
        if self.t_decode < 1:
            raise ValueError("T_decode must be >= 1")
        if not (1 <= self.tinj <= self.t_decode):
            raise ValueError(f"t_inj={self.tinj} outside 1..{self.t_decode}")

    @property
    def rho(self) -> float:
        return float(self.tinj) / float(self.t_decode)


def first_decode_step(t_decode: int) -> InjectionTime:
    if t_decode < 1:
        raise ValueError("T_decode must be >= 1")
    return InjectionTime(tinj=FIRST_DECODE_STEP, t_decode=int(t_decode))


def sample_uniform_decode(t_decode: int, rng: np.random.Generator) -> InjectionTime:
    t_decode = int(t_decode)
    if t_decode < 1:
        raise ValueError("T_decode must be >= 1")
    tinj = int(rng.integers(1, t_decode + 1))
    return InjectionTime(tinj=tinj, t_decode=t_decode)


def select_tinj(
    t_decode: int,
    mode: str,
    rng: np.random.Generator | None = None,
    tinj: int | None = None,
) -> InjectionTime:
    mode = str(mode)
    if tinj is not None:
        return InjectionTime(tinj=int(tinj), t_decode=int(t_decode))
    if mode in {"first_decode", "debug", "first"}:
        return first_decode_step(t_decode)
    if mode in {"uniform", "uniform_decode", "formal"}:
        if rng is None:
            raise ValueError("uniform t_inj sampling requires an RNG")
        return sample_uniform_decode(t_decode, rng)
    raise ValueError(f"unknown t_inj mode: {mode}")
