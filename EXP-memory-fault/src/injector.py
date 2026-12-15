"""One-shot persistent snapshot injector.

Lifecycle:
    clean snapshot at t_inj → inject once onto B(t_inj) → bits stay flipped
    tokens written after t_inj are never sampled and never XOR'd
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .cache_ops import get_seq_length, raw_prefix, raw_suffix
from .coords import KVBitSpace
from .fault_record import FaultRecord, build_fault_record
from .fp16 import xor_fp16_tensor
from .gqa import GQAMap, qwen3_8b_gqa
from .snapshot import apply_indices_to_cache, observed_ber, sample_snapshot_indices
from .tinj import InjectionTime


@dataclass
class SnapshotInjector:
    space: KVBitSpace
    gqa: GQAMap = field(default_factory=qwen3_8b_gqa)
    injected: bool = False
    n_tokens_at_tinj: int = 0
    record: FaultRecord | None = None
    _prefix_after: torch.Tensor | None = None

    def inject_once(
        self,
        cache,
        *,
        ber: float,
        rng: np.random.Generator,
        request_id: str,
        realization_id: int,
        injection_time: InjectionTime,
        keep_locations: bool = True,
    ) -> FaultRecord:
        self._assert_not_injected()
        n_tokens = get_seq_length(cache)
        n_valid = self.space.n_valid_bits(n_tokens)
        indices = sample_snapshot_indices(n_valid, float(ber), rng)
        decoded = apply_indices_to_cache(cache, indices, n_tokens, self.space)
        record = build_fault_record(
            request_id=request_id,
            realization_id=realization_id,
            ber=float(ber),
            injection_time=injection_time,
            n_valid_kv_bits=n_valid,
            n_tokens_at_tinj=n_tokens,
            indices=indices,
            decoded=decoded,
            gqa=self.gqa,
            keep_locations=keep_locations,
        )
        self._mark_injected(cache, n_tokens, record)
        return record

    def apply_record(self, cache, record: FaultRecord) -> FaultRecord:
        """Replay an existing Fault Record. Used so ABFT sees the same bits."""
        self._assert_not_injected()
        n_tokens = get_seq_length(cache)
        if n_tokens != int(record.n_tokens_at_tinj):
            raise AssertionError(
                f"cache seq={n_tokens} does not match Fault Record "
                f"n_tokens_at_tinj={record.n_tokens_at_tinj}"
            )
        apply_indices_to_cache(cache, record.indices, n_tokens, self.space)
        self._mark_injected(cache, n_tokens, record)
        return record

    def assert_prefix_persistent(self, cache) -> None:
        if not self.injected or self._prefix_after is None:
            return
        now = raw_prefix(cache, self.n_tokens_at_tinj).to(self._prefix_after.device)
        if now.numel() != self._prefix_after.numel() or not torch.equal(now, self._prefix_after):
            raise AssertionError("snapshot bits changed after the one-shot injection")

    def assert_suffix_untouched(self, cache, suffix_before: torch.Tensor) -> None:
        if get_seq_length(cache) <= self.n_tokens_at_tinj:
            return
        now = raw_suffix(cache, self.n_tokens_at_tinj).to(suffix_before.device)
        if now.numel() != suffix_before.numel() or not torch.equal(now, suffix_before):
            raise AssertionError("KV written after t_inj was modified by the injector")

    def _assert_not_injected(self) -> None:
        if self.injected:
            raise AssertionError("refusing a second BER injection; model is one-shot")

    def inherit(self, cache, record: FaultRecord) -> None:
        if self.injected:
            raise AssertionError("refusing to inherit after a local injection")
        self.injected = True
        self.n_tokens_at_tinj = int(record.n_tokens_at_tinj)
        self.record = record
        self.refresh_prefix_fingerprint(cache)

    def refresh_prefix_fingerprint(self, cache) -> None:
        """Call after repair: remaining errors no longer include the restored snapshot."""
        if not self.injected:
            raise AssertionError("cannot refresh prefix before injection")
        self._prefix_after = raw_prefix(cache, self.n_tokens_at_tinj).clone()

    def _mark_injected(self, cache, n_tokens: int, record: FaultRecord) -> None:
        self.injected = True
        self.n_tokens_at_tinj = int(n_tokens)
        self.record = record
        self._prefix_after = raw_prefix(cache, n_tokens).clone()


def apply_locations_to_cache(cache, record: FaultRecord) -> None:
    """Apply stored (layer, K/V, KV head, token, dim, bit) tuples without re-sampling."""
    if not record.locations:
        if record.n_fault:
            raise ValueError("Fault Record has indices but no locations")
        return
    heads: dict[tuple[int, int], list[int]] = {}
    tokens: dict[tuple[int, int], list[int]] = {}
    dims: dict[tuple[int, int], list[int]] = {}
    bits: dict[tuple[int, int], list[int]] = {}
    for loc in record.locations:
        key = (int(loc.layer), int(loc.kv))
        heads.setdefault(key, []).append(int(loc.kv_head))
        tokens.setdefault(key, []).append(int(loc.token))
        dims.setdefault(key, []).append(int(loc.dim))
        bits.setdefault(key, []).append(int(loc.bit))
    for (layer, kv), _ in heads.items():
        tensor = cache.key_cache[layer] if kv == 0 else cache.value_cache[layer]
        xor_fp16_tensor(
            tensor,
            np.asarray(heads[(layer, kv)], dtype=np.int64),
            np.asarray(tokens[(layer, kv)], dtype=np.int64),
            np.asarray(dims[(layer, kv)], dtype=np.int64),
            np.asarray(bits[(layer, kv)], dtype=np.int64),
        )


def ber_obs_of(record: FaultRecord) -> float:
    return observed_ber(record.n_fault, record.n_valid_kv_bits)
