"""Fault Record used for fair scheme comparison.

PDF §7: unprotected and ABFT in the same trial must share

    Request + t_inj + Fault Locations + Bit Positions
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .fp16 import classify_bits
from .gqa import GQAMap
from .rng import digest_int64
from .tinj import InjectionTime


@dataclass(frozen=True)
class FaultLocation:
    layer: int
    kv: int
    kv_head: int
    token: int
    dim: int
    bit: int

    def as_tuple(self) -> tuple[int, int, int, int, int, int]:
        return (
            int(self.layer),
            int(self.kv),
            int(self.kv_head),
            int(self.token),
            int(self.dim),
            int(self.bit),
        )


@dataclass
class FaultRecord:
    request_id: str
    realization_id: int
    ber: float
    tinj: int
    t_decode: int
    rho: float
    n_valid_kv_bits: int
    n_fault: int
    ber_obs: float
    n_tokens_at_tinj: int
    indices: np.ndarray
    locations: list[FaultLocation] = field(default_factory=list)
    flips_by_bit_class: dict[str, int] = field(default_factory=dict)
    n_physical_faults: int = 0
    n_q_head_exposures: int = 0
    index_digest: str = ""

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["indices"] = [int(x) for x in np.asarray(self.indices).tolist()]
        payload["locations"] = [loc.as_tuple() for loc in self.locations]
        return payload


def build_fault_record(
    *,
    request_id: str,
    realization_id: int,
    ber: float,
    injection_time: InjectionTime,
    n_valid_kv_bits: int,
    n_tokens_at_tinj: int,
    indices: np.ndarray,
    decoded: dict[str, np.ndarray],
    gqa: GQAMap,
    keep_locations: bool = True,
) -> FaultRecord:
    idx = np.asarray(indices, dtype=np.int64)
    n_fault = int(idx.size)
    locations: list[FaultLocation] = []
    if keep_locations and n_fault:
        for layer, kv, head, token, dim, bit in zip(
            decoded["layer"].tolist(),
            decoded["kv"].tolist(),
            decoded["kv_head"].tolist(),
            decoded["token"].tolist(),
            decoded["dim"].tolist(),
            decoded["bit"].tolist(),
        ):
            locations.append(
                FaultLocation(
                    layer=int(layer),
                    kv=int(kv),
                    kv_head=int(head),
                    token=int(token),
                    dim=int(dim),
                    bit=int(bit),
                )
            )
    bit_class = classify_bits(decoded["bit"] if n_fault else np.empty(0, dtype=np.int64))
    n_q_exp = gqa.exposure_count(n_fault)
    return FaultRecord(
        request_id=str(request_id),
        realization_id=int(realization_id),
        ber=float(ber),
        tinj=int(injection_time.tinj),
        t_decode=int(injection_time.t_decode),
        rho=float(injection_time.rho),
        n_valid_kv_bits=int(n_valid_kv_bits),
        n_fault=n_fault,
        ber_obs=(float(n_fault) / float(n_valid_kv_bits)) if n_valid_kv_bits else 0.0,
        n_tokens_at_tinj=int(n_tokens_at_tinj),
        indices=idx,
        locations=locations,
        flips_by_bit_class=bit_class,
        n_physical_faults=n_fault,
        n_q_head_exposures=int(n_q_exp),
        index_digest=digest_int64(idx),
    )
