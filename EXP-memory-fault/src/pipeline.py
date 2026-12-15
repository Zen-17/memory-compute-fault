"""Transformers generation wired to the snapshot session.

After one-shot injection, next-token logits are recomputed by *reading*
the stored KV. That is a storage read: no second BER sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .cache_ops import crop_cache, ensure_float16_cache, get_seq_length
from .coords import KVBitSpace, space_from_config
from .fault_record import FaultRecord
from .gqa import GQAMap
from .session import SnapshotSession, open_session


@dataclass
class RequestResult:
    request_id: str
    scheme: str
    prompt_tokens: int
    generated_ids: list[int]
    numerical_failure: bool
    detected: bool
    repaired: bool
    tinj: int
    rho: float
    record: FaultRecord | None
    checksum_ok_before_inject: bool | None
    checksum_ok_after_inject: bool | None
    failure_type: str = ""
    steps_injected: list[int] = field(default_factory=list)


def greedy_token(logits: torch.Tensor) -> tuple[int, bool]:
    if logits.ndim == 3:
        logits = logits[:, -1, :]
    if not torch.isfinite(logits).all():
        return 0, False
    return int(torch.argmax(logits.float(), dim=-1).reshape(-1)[0].item()), True


@torch.inference_mode()
def prefill(model, input_ids: torch.Tensor):
    attention_mask = torch.ones_like(input_ids)
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
        return_dict=True,
    )
    cache = out.past_key_values
    ensure_float16_cache(cache)
    return cache, out.logits[:, -1, :]


@torch.inference_mode()
def decode_step(model, token_id: int, cache, attn_len: int):
    device = cache.key_cache[0].device
    ids = torch.tensor([[int(token_id)]], device=device, dtype=torch.long)
    past_len = get_seq_length(cache)
    cache_position = torch.arange(past_len, past_len + 1, device=device)
    attention_mask = torch.ones(1, int(attn_len), device=device, dtype=torch.long)
    out = model(
        input_ids=ids,
        attention_mask=attention_mask,
        past_key_values=cache,
        use_cache=True,
        cache_position=cache_position,
        return_dict=True,
    )
    ensure_float16_cache(out.past_key_values)
    return out.past_key_values, out.logits[:, -1, :]


@torch.inference_mode()
def logits_by_reading_cache(model, last_token_id: int, stored_cache) -> torch.Tensor:
    """Recompute next-token logits from already-stored KV. Do not resample faults."""
    n = get_seq_length(stored_cache)
    if n < 1:
        raise RuntimeError("empty KV cache")
    cropped = crop_cache(stored_cache, n - 1)
    orig_update = cropped.update

    def update(key_states, value_states, layer_idx, cache_kwargs=None):
        sk = stored_cache.key_cache[layer_idx][:, :, -1:, :]
        sv = stored_cache.value_cache[layer_idx][:, :, -1:, :]
        return orig_update(sk, sv, layer_idx, cache_kwargs)

    cropped.update = update  # type: ignore[method-assign]
    try:
        _, logits = decode_step(model, int(last_token_id), cropped, attn_len=n)
    finally:
        cropped.update = orig_update  # type: ignore[method-assign]
    return logits


def _session_result_fields(session: SnapshotSession) -> dict:
    event = session.event
    record = session.fault_record
    return {
        "detected": bool(event.detected) if event else False,
        "repaired": bool(event.repaired) if event else False,
        "tinj": int(session.injection_time.tinj),
        "rho": float(session.injection_time.rho),
        "record": record,
        "checksum_ok_before_inject": event.checksum_ok_before if event else None,
        "checksum_ok_after_inject": event.checksum_ok_after if event else None,
        "steps_injected": [event.decode_step] if event else [],
    }


@torch.inference_mode()
def run_request(
    model,
    prompt_ids: torch.Tensor,
    *,
    request_id: str,
    ber: float,
    t_decode: int,
    tinj_mode: str,
    scheme: str,
    realization_id: int,
    master_seed: int,
    space: KVBitSpace | None = None,
    gqa: GQAMap | None = None,
    fault_record: FaultRecord | None = None,
    tinj: int | None = None,
    keep_locations: bool = True,
) -> RequestResult:
    if space is None:
        space = space_from_config(model.config)
    if gqa is None:
        n_q = int(getattr(model.config, "num_attention_heads", 32))
        n_kv = int(getattr(model.config, "num_key_value_heads", 8))
        gqa = GQAMap(n_q_heads=n_q, n_kv_heads=n_kv)

    session = open_session(
        space=space,
        request_id=request_id,
        realization_id=realization_id,
        ber=ber,
        t_decode=t_decode,
        tinj_mode=tinj_mode,
        scheme=scheme,
        master_seed=master_seed,
        gqa=gqa,
        fault_record=fault_record,
        tinj=tinj,
        keep_locations=keep_locations,
    )

    generated: list[int] = []
    numerical_failure = False
    failure_type = ""

    try:
        cache, logits = prefill(model, prompt_ids)
        session.on_prefill(cache)
        last_token_id = int(prompt_ids[0, -1].item())
        nxt, ok = greedy_token(logits)
        if not ok:
            raise RuntimeError("non-finite prefill logits")
        attn_len = get_seq_length(cache)

        for t in range(1, int(t_decode) + 1):
            if session.maybe_inject(t, cache):
                logits = logits_by_reading_cache(model, last_token_id, cache)
                nxt, ok = greedy_token(logits)
                if not ok:
                    raise RuntimeError("non-finite logits after snapshot injection")

            generated.append(int(nxt))
            attn_len += 1
            cache, logits = decode_step(model, int(nxt), cache, attn_len=attn_len)
            session.after_write(cache)
            last_token_id = int(nxt)
            nxt, ok = greedy_token(logits)
            if not ok:
                numerical_failure = True
                failure_type = "nonfinite_decode_logits"
                break
    except Exception as exc:
        numerical_failure = True
        failure_type = f"{type(exc).__name__}: {exc}"

    fields = _session_result_fields(session)
    return RequestResult(
        request_id=str(request_id),
        scheme=str(scheme),
        prompt_tokens=int(prompt_ids.shape[-1]),
        generated_ids=generated,
        numerical_failure=bool(numerical_failure),
        failure_type=failure_type,
        **fields,
    )


def paired_schemes(
    model,
    prompt_ids: torch.Tensor,
    **kwargs,
) -> dict[str, RequestResult]:
    """Unprotected and ABFT share one Fault Record (PDF §7)."""
    kwargs.pop("scheme", None)
    kwargs.pop("fault_record", None)
    unprotected = run_request(model, prompt_ids, scheme="unprotected", **kwargs)
    abft = run_request(
        model,
        prompt_ids,
        scheme="abft",
        fault_record=unprotected.record,
        **kwargs,
    )
    return {"unprotected": unprotected, "abft": abft}
