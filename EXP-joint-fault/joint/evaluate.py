"""Multiple-choice scoring under joint storage + decode compute BER.

No ABFT. Prefill stays clean. Storage is one-shot persistent at t_inj.
Compute BER is transient on decode qK / pV and is never written to KV.
"""

from __future__ import annotations

from typing import Any

import torch

from src.cache_ops import clone_cache, get_seq_length
from src.coords import KVBitSpace, space_from_config
from src.evaluate import (
    CandidateScore,
    EvalResult,
    continuation_token_ids,
    pick_prediction,
    token_nll,
)
from src.gqa import GQAMap, qwen3_8b_gqa
from src.pipeline import decode_step, logits_by_reading_cache, prefill
from src.prompts import PreparedSample
from src.session import SnapshotSession, open_session
from src.stats import record_row

from .compute_hook import STATE


def _child_session(parent: SnapshotSession, cache) -> SnapshotSession:
    child = open_session(
        space=parent.space,
        request_id=parent.request_id,
        realization_id=parent.realization_id,
        ber=parent.ber,
        t_decode=parent.injection_time.t_decode,
        tinj_mode="first_decode",
        scheme="unprotected",
        master_seed=parent.master_seed,
        gqa=parent.gqa,
        fault_record=parent.fault_record,
        tinj=parent.injection_time.tinj,
        keep_locations=parent.keep_locations,
    )
    if parent.injector.injected and parent.fault_record is not None:
        child.inherit_injected(cache, parent.fault_record)
        child.event = parent.event
    return child


@torch.inference_mode()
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
    if space is None:
        space = space_from_config(model.config)
    if gqa is None:
        gqa = qwen3_8b_gqa()

    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(sample.prompt, add_special_tokens=False)
    if not prompt_ids:
        raise RuntimeError("empty prompt")
    ids = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    conts = [
        continuation_token_ids(tokenizer, sample.prompt, text) for text in sample.candidates
    ]
    min_cont = min((len(c) for c in conts if c), default=1)
    t_decode = max(1, int(min_cont))
    use_norm = sample.benchmark == "hellaswag"

    STATE.bind_trial(
        sample_id=sample.sample_id,
        realization_id=int(realization_id),
        ber_c=float(ber_c),
        master_seed=int(master_seed),
        path=str(path),
    )

    session = open_session(
        space=space,
        request_id=sample.sample_id,
        realization_id=int(realization_id),
        ber=float(ber_s),
        t_decode=t_decode,
        tinj_mode=tinj_mode,
        scheme="unprotected",
        master_seed=int(master_seed),
        gqa=gqa,
        keep_locations=keep_locations,
    )

    numerical_failure = False
    failure_type = ""
    scores: list[CandidateScore] = []
    pred: int | None = None

    try:
        STATE.active = False
        cache, logits = prefill(model, ids)
        session.on_prefill(cache)
        last_token = int(prompt_ids[-1])
        if session.injection_time.tinj == 1:
            if session.maybe_inject(1, cache):
                STATE.active = True
                STATE.candidate_id = "shared"
                STATE.decode_step = 1
                logits = logits_by_reading_cache(model, last_token, cache)

        STATE.active = True
        shared_cache = clone_cache(cache)
        shared_logits = logits

        for cid, (text, cont) in enumerate(zip(sample.candidates, conts)):
            if not cont:
                numerical_failure = True
                scores.append(CandidateScore(cid, 0, float("nan"), float("-inf"), False))
                continue
            cache_c = clone_cache(shared_cache)
            logits_c = shared_logits
            last = last_token
            child = _child_session(session, cache_c)
            STATE.candidate_id = str(cid)
            ll = 0.0
            finite = True
            attn_len = get_seq_length(cache_c)
            for t, tok in enumerate(cont, start=1):
                STATE.decode_step = int(t)
                if (not child.injector.injected) and child.maybe_inject(t, cache_c):
                    STATE.candidate_id = "shared"
                    logits_c = logits_by_reading_cache(model, last, cache_c)
                    STATE.candidate_id = str(cid)
                    if session.fault_record is None:
                        session.fault_record = child.fault_record
                        session.event = child.event
                nll, ok = token_nll(logits_c, int(tok))
                finite = finite and ok
                ll += nll
                attn_len += 1
                cache_c, logits_c = decode_step(model, int(tok), cache_c, attn_len=attn_len)
                child.after_write(cache_c)
                last = int(tok)
            if not finite:
                numerical_failure = True
            denom = max(1, len(text.encode("utf-8"))) if use_norm else max(1, len(cont))
            scores.append(
                CandidateScore(
                    candidate_id=cid,
                    n_tokens=len(cont),
                    loglikelihood=ll if finite else float("nan"),
                    norm_score=(ll / denom) if finite else float("-inf"),
                    finite=finite,
                )
            )

        pred, ok = pick_prediction(scores, use_normalized=use_norm)
        if not ok:
            numerical_failure = True
            failure_type = failure_type or "invalid_prediction"
            pred = None
    except Exception as exc:
        numerical_failure = True
        failure_type = f"{type(exc).__name__}: {exc}"
        pred = None
    finally:
        STATE.active = False

    record = session.fault_record
    correct = (
        (not numerical_failure)
        and pred is not None
        and int(pred) == int(sample.label_index)
    )
    event = session.event
    row: dict[str, Any] = {
        "benchmark": sample.benchmark,
        "sample_id": sample.sample_id,
        "subject": sample.subject,
        "scheme": "unprotected",
        "path": "clean" if float(ber_s) == 0.0 and float(ber_c) == 0.0 else str(STATE.path),
        "dtype": "float16",
        "ber_s": float(ber_s),
        "ber_c": float(ber_c),
        "ber": float(ber_s),
        "realization_id": int(realization_id),
        "prompt_tokens": len(prompt_ids),
        "n_candidates": len(sample.candidates),
        "candidate_new_tokens": [len(c) for c in conts],
        "label": int(sample.label_index),
        "prediction": "" if pred is None else str(pred),
        "correct": bool(correct),
        "numerical_failure": bool(numerical_failure),
        "failure_type": failure_type,
        "random_guess": float(sample.random_guess),
        "tinj": int(session.injection_time.tinj),
        "t_decode": int(session.injection_time.t_decode),
        "rho": float(session.injection_time.rho),
        "detected": bool(event.detected) if event else False,
        "repaired": False,
        "qk_fault_bits": int(STATE.qk_fault_bits),
        "pv_fault_bits": int(STATE.pv_fault_bits),
        "compute_flips_sign": int(STATE.compute_flips_sign),
        "compute_flips_exponent": int(STATE.compute_flips_exponent),
        "compute_flips_fraction": int(STATE.compute_flips_fraction),
        "prefill_calls": int(STATE.prefill_calls),
        "decode_calls": int(STATE.decode_calls),
        "checksum_ok_before_inject": event.checksum_ok_before if event else None,
        "checksum_ok_after_inject": event.checksum_ok_after if event else None,
        "candidate_scores": [
            {
                "candidate_id": s.candidate_id,
                "n_tokens": s.n_tokens,
                "loglikelihood": s.loglikelihood,
                "norm_score": s.norm_score,
                "finite": s.finite,
            }
            for s in scores
        ],
    }
    if record is not None:
        row.update(record_row(record))
        row["ber"] = float(ber_s)
        row["n_storage_fault"] = int(record.n_fault)
    else:
        row["n_storage_fault"] = 0
    return EvalResult(
        row=row,
        record=record,
        prediction=pred,
        correct=bool(correct),
        numerical_failure=bool(numerical_failure),
        scores=scores,
    )
