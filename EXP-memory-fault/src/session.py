"""PDF §3 state machine, independent of any specific model runtime.

    Clean Prefill
    → (decode steps 1 .. t_inj-1, still clean)
    → Clean Checksum Generation
    → One-shot BER Injection
    → optional ABFT detect / repair
    → Continue Decode (new K/V remain clean; snapshot bits persist)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .cache_ops import clone_cache, get_seq_length
from .checksum import CleanChecksum, generate_checksum
from .coords import KVBitSpace
from .fault_record import FaultRecord
from .gqa import GQAMap, qwen3_8b_gqa
from .injector import SnapshotInjector
from .rng import make_generator
from .tinj import InjectionTime, select_tinj


@dataclass
class InjectEvent:
    decode_step: int
    detected: bool
    repaired: bool
    checksum_ok_before: bool
    checksum_ok_after: bool
    record: FaultRecord


@dataclass
class SnapshotSession:
    space: KVBitSpace
    request_id: str
    realization_id: int
    ber: float
    injection_time: InjectionTime
    scheme: str
    master_seed: int
    gqa: GQAMap = field(default_factory=qwen3_8b_gqa)
    keep_locations: bool = True
    fault_record: FaultRecord | None = None
    injector: SnapshotInjector = field(init=False)
    checksum: CleanChecksum | None = None
    clean_snapshot: object | None = None
    event: InjectEvent | None = None

    def __post_init__(self) -> None:
        self.injector = SnapshotInjector(space=self.space, gqa=self.gqa)
        if self.scheme not in {"unprotected", "abft"}:
            raise ValueError("scheme must be 'unprotected' or 'abft'")

    def on_prefill(self, cache) -> None:
        if self.injector.injected:
            raise AssertionError("prefill must stay clean: injection already happened")

    def inherit_injected(self, cache, record: FaultRecord) -> None:
        """This clone already carries the one-shot snapshot; do not XOR again."""
        if record is None:
            raise ValueError("cannot inherit a missing Fault Record")
        self.fault_record = record
        self.injector.inherit(cache, record)

    def maybe_inject(self, decode_step: int, cache) -> bool:
        if int(decode_step) != int(self.injection_time.tinj):
            return False
        if self.injector.injected:
            raise AssertionError("one-shot injection already done")

        n_snap = get_seq_length(cache)
        self.clean_snapshot = clone_cache(cache)
        self.checksum = generate_checksum(self.clean_snapshot, n_snap)
        checksum_ok_before = self.checksum.matches(cache, n_snap)
        if not checksum_ok_before:
            raise AssertionError("checksum was not generated from clean K/V")

        if self.fault_record is None:
            rng = make_generator(
                self.master_seed,
                self.request_id,
                self.realization_id,
                self.ber,
                self.injection_time.tinj,
                "fault",
            )
            record = self.injector.inject_once(
                cache,
                ber=float(self.ber),
                rng=rng,
                request_id=self.request_id,
                realization_id=self.realization_id,
                injection_time=self.injection_time,
                keep_locations=self.keep_locations,
            )
        else:
            record = self.injector.apply_record(cache, self.fault_record)

        checksum_ok_after = self.checksum.matches(cache, n_snap)
        detected = not checksum_ok_after
        repaired = False
        if self.scheme == "abft" and detected:
            from .cache_ops import restore_snapshot_prefix

            restore_snapshot_prefix(cache, self.clean_snapshot, n_snap)
            repaired = True
            self.injector.refresh_prefix_fingerprint(cache)
            if not self.checksum.matches(cache, n_snap):
                raise AssertionError("ABFT repair did not restore the clean snapshot")

        self.event = InjectEvent(
            decode_step=int(decode_step),
            detected=bool(detected),
            repaired=bool(repaired),
            checksum_ok_before=bool(checksum_ok_before),
            checksum_ok_after=bool(checksum_ok_after),
            record=record,
        )
        self.fault_record = record
        return True

    def after_write(self, cache) -> None:
        if not self.injector.injected:
            return
        self.injector.assert_prefix_persistent(cache)
        # Newly written tokens are outside B(t_inj); the injector must not touch them.
        # Persistence of the snapshot is checked above. Suffix content is owned by decode.


def open_session(
    *,
    space: KVBitSpace,
    request_id: str,
    realization_id: int,
    ber: float,
    t_decode: int,
    tinj_mode: str,
    scheme: str,
    master_seed: int,
    gqa: GQAMap | None = None,
    fault_record: FaultRecord | None = None,
    tinj: int | None = None,
    keep_locations: bool = True,
) -> SnapshotSession:
    rng_tinj = make_generator(master_seed, request_id, "tinj")
    injection_time = select_tinj(t_decode, tinj_mode, rng=rng_tinj, tinj=tinj)
    if fault_record is not None:
        injection_time = InjectionTime(tinj=fault_record.tinj, t_decode=fault_record.t_decode)
    return SnapshotSession(
        space=space,
        request_id=str(request_id),
        realization_id=int(realization_id),
        ber=float(ber),
        injection_time=injection_time,
        scheme=str(scheme),
        master_seed=int(master_seed),
        gqa=gqa or qwen3_8b_gqa(),
        keep_locations=keep_locations,
        fault_record=fault_record,
    )
