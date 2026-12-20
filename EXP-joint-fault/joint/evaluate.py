"""Joint storage + compute scoring: thin wrapper over the shared scorer.

The candidate loop, BER scoring and row construction live in
``EXP-memory-fault/src/evaluate.py`` so memory-only, compute-only and joint
experiments share one implementation.  This module only binds the joint
compute-fault hook state (``joint.compute_hook.STATE``).
"""

from __future__ import annotations

from src.coords import KVBitSpace
from src.evaluate import EvalResult, score_sample as _shared_score_sample
from src.gqa import GQAMap
from src.prompts import PreparedSample

from .compute_hook import STATE


def score_sample(
    model,
    tokenizer,
    sample: PreparedSample,
    *,
    ber_s: float,
    ber_c: float,
    tinj_mode: str,
    realization_id: int,
    master_seed: int,
    path: str = "both",
    space: KVBitSpace | None = None,
    gqa: GQAMap | None = None,
    keep_locations: bool = False,
) -> EvalResult:
    return _shared_score_sample(
        model,
        tokenizer,
        sample,
        ber=float(ber_s),
        tinj_mode=tinj_mode,
        scheme="unprotected",
        realization_id=int(realization_id),
        master_seed=int(master_seed),
        space=space,
        gqa=gqa,
        fault_record=None,
        keep_locations=bool(keep_locations),
        compute_state=STATE,
        compute_path=str(path),
        ber_c=float(ber_c),
    )
