"""Score CommonsenseQA / HellaSwag / MMLU under the snapshot BER model.

All candidates of one request share Request + t_inj + Fault Locations + Bit Positions.
Prefill is clean. Injection is one-shot. Tokens written after t_inj stay clean.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from .cache_ops import clone_cache, get_seq_length
from .coords import KVBitSpace, space_from_config
from .fault_record import FaultRecord
from .gqa import GQAMap, qwen3_8b_gqa
from .pipeline import decode_step, logits_by_reading_cache, prefill
from .prompts import PreparedSample
from .session import SnapshotSession, open_session
from .stats import record_row


@dataclass
class CandidateScore:
    candidate_id: int
    n_tokens: int
    loglikelihood: float
    norm_score: float
    finite: bool


@dataclass
class EvalResult:
    row: dict[str, Any]
    record: FaultRecord | None
    prediction: int | None
    correct: bool
    numerical_failure: bool
    scores: list[CandidateScore] = field(default_factory=list)


def continuation_token_ids(tokenizer, prompt: str, continuation: str) -> list[int]:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + continuation, add_special_tokens=False)
    if len(full_ids) >= len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        cont = full_ids[len(prompt_ids) :]
        if cont:
            return cont
    return tokenizer.encode(continuation, add_special_tokens=False)


def token_nll(logits: torch.Tensor, token_id: int) -> tuple[float, bool]:
    if logits.ndim == 3:
        logits = logits[:, -1, :]
    if not torch.isfinite(logits).all():
        return float("nan"), False
    logp = F.log_softmax(logits.float(), dim=-1)
    val = logp[0, int(token_id)]
    if not torch.isfinite(val):
        return float("nan"), False
    return float(val.item()), True


def pick_prediction(scores: list[CandidateScore], use_normalized: bool) -> tuple[int | None, bool]:
    if not scores or any(not s.finite for s in scores):
        return None, False
    key = (lambda s: s.norm_score) if use_normalized else (lambda s: s.loglikelihood)
    return max(range(len(scores)), key=lambda i: key(scores[i])), True


def _child_session(parent: SnapshotSession, cache) -> SnapshotSession:
    child = open_session(
        space=parent.space,
        request_id=parent.request_id,
        realization_id=parent.realization_id,
        ber=parent.ber,
        t_decode=parent.injection_time.t_decode,
        tinj_mode="first_decode",
        scheme=parent.scheme,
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
    ber: float,
    tinj_mode: str,
    scheme: str,
    realization_id: int,
    master_seed: int,
    space: KVBitSpace | None = None,
    gqa: GQAMap | None = None,
    fault_record: FaultRecord | None = None,
    keep_locations: bool = False,
    # Optional compute-fault state hook (joint / compute-only experiments).
    # Memory-only callers leave it as None and get bit-identical behaviour.
    compute_state: Any | None = None,
    compute_path: str = "both",
    ber_c: float = 0.0,
) -> EvalResult:
    if space is None:
        space = space_from_config(model.config)
    if gqa is None:
        gqa = qwen3_8b_gqa()

    if compute_state is not None:
        compute_state.bind_trial(
            sample_id=sample.sample_id,
            realization_id=int(realization_id),
            ber_c=float(ber_c),
            master_seed=int(master_seed),
            path=str(compute_path),
        )

    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(sample.prompt, add_special_tokens=False)
    if not prompt_ids:
        raise RuntimeError("empty prompt")
    ids = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    conts = [continuation_token_ids(tokenizer, sample.prompt, text) for text in sample.candidates]
    min_cont = min((len(c) for c in conts if c), default=1)
    t_decode = max(1, int(min_cont))
    use_norm = sample.benchmark == "hellaswag"

    session = open_session(
        space=space,
        request_id=sample.sample_id,
        realization_id=int(realization_id),
        ber=float(ber),
        t_decode=t_decode,
        tinj_mode=tinj_mode,
        scheme=scheme,
        master_seed=int(master_seed),
        gqa=gqa,
        fault_record=fault_record,
        keep_locations=keep_locations,
    )

    numerical_failure = False
    failure_type = ""
    scores: list[CandidateScore] = []
    pred: int | None = None

    try:
        if compute_state is not None:
            compute_state.active = False
        cache, logits = prefill(model, ids)
        session.on_prefill(cache)
        last_token = int(prompt_ids[-1])
        if session.injection_time.tinj == 1:
            if session.maybe_inject(1, cache):
                if compute_state is not None:
                    compute_state.active = True
                    compute_state.candidate_id = "shared"
                    compute_state.decode_step = 1
                logits = logits_by_reading_cache(model, last_token, cache)
        if compute_state is not None:
            compute_state.active = True

        shared_cache = clone_cache(cache)
        shared_logits = logits

        for cid, (text, cont) in enumerate(zip(sample.candidates, conts)):
            if not cont:
                numerical_failure = True
                scores.append(
                    CandidateScore(cid, 0, float("nan"), float("-inf"), False)
                )
                continue
            cache_c = clone_cache(shared_cache)
            logits_c = shared_logits
            last = last_token
            child = _child_session(session, cache_c)
            if compute_state is not None:
                compute_state.candidate_id = str(cid)
            ll = 0.0
            finite = True
            attn_len = get_seq_length(cache_c)
            n_tok = len(cont)
            for t, tok in enumerate(cont, start=1):
                if compute_state is not None:
                    compute_state.decode_step = int(t)
                if (not child.injector.injected) and child.maybe_inject(t, cache_c):
                    if compute_state is not None:
                        compute_state.candidate_id = "shared"
                    logits_c = logits_by_reading_cache(model, last, cache_c)
                    if compute_state is not None:
                        compute_state.candidate_id = str(cid)
                    if session.fault_record is None:
                        session.fault_record = child.fault_record
                        session.event = child.event
                nll, ok = token_nll(logits_c, int(tok))
                finite = finite and ok
                ll += nll
                if t < n_tok:
                    # The forward after the last scored token produces logits
                    # that are never used; skip it so compute faults are not
                    # counted (nor injected) on a discarded step.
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
        if compute_state is not None:
            compute_state.active = False

    record = session.fault_record
    correct = (not numerical_failure) and pred is not None and int(pred) == int(sample.label_index)
    event = session.event
    row: dict[str, Any] = {
        "benchmark": sample.benchmark,
        "sample_id": sample.sample_id,
        "subject": sample.subject,
        "scheme": scheme,
        "ber": float(ber),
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
        "repaired": bool(event.repaired) if event else False,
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
    if compute_state is not None:
        path_label = (
            "clean"
            if (float(ber) == 0.0 and float(ber_c) == 0.0)
            else str(getattr(compute_state, "path", compute_path))
        )
        row.update(
            {
                "dtype": "float16",
                "ber_s": float(ber),
                "ber_c": float(ber_c),
                "path": path_label,
                "qk_fault_bits": int(compute_state.qk_fault_bits),
                "pv_fault_bits": int(compute_state.pv_fault_bits),
                "compute_flips_sign": int(compute_state.compute_flips_sign),
                "compute_flips_exponent": int(compute_state.compute_flips_exponent),
                "compute_flips_fraction": int(compute_state.compute_flips_fraction),
                "prefill_calls": int(compute_state.prefill_calls),
                "decode_calls": int(compute_state.decode_calls),
            }
        )
    if record is not None:
        row.update(record_row(record))
        if compute_state is not None:
            row["ber"] = float(ber)
            row["n_storage_fault"] = int(record.n_fault)
    elif compute_state is not None:
        row["n_storage_fault"] = 0
    return EvalResult(
        row=row,
        record=record,
        prediction=pred,
        correct=bool(correct),
        numerical_failure=bool(numerical_failure),
        scores=scores,
    )


def score_paired_schemes(
    model,
    tokenizer,
    sample: PreparedSample,
    *,
    schemes: list[str],
    **kwargs,
) -> dict[str, EvalResult]:
    """Unprotected first, then ABFT with the identical Fault Record."""
    out: dict[str, EvalResult] = {}
    record = kwargs.pop("fault_record", None)
    ordered = [s for s in schemes if s == "unprotected"] + [s for s in schemes if s != "unprotected"]
    for scheme in ordered:
        result = score_sample(
            model,
            tokenizer,
            sample,
            scheme=scheme,
            fault_record=record,
            **kwargs,
        )
        out[scheme] = result
        if record is None:
            record = result.record
    return out
