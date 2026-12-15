from __future__ import annotations

import unittest

import numpy as np
import torch

from src.cache_ops import get_seq_length, raw_prefix
from src.checksum import generate_checksum
from src.coords import KVBitSpace, qwen3_8b_space
from src.fp16 import bit_class, classify_bits, raw_bits, xor_fp16_tensor
from src.gqa import qwen3_8b_gqa
from src.injector import SnapshotInjector
from src.rng import make_generator, stable_u64
from src.session import open_session
from src.snapshot import observed_ber, sample_n_fault, sample_snapshot_indices
from src.synthetic import append_clean_token, make_cache
from src.tinj import FIRST_DECODE_STEP, first_decode_step, sample_uniform_decode, select_tinj


class TestFP16(unittest.TestCase):
    def test_fields(self):
        self.assertEqual(bit_class(15), "sign")
        for b in range(10, 15):
            self.assertEqual(bit_class(b), "exponent")
        for b in range(0, 10):
            self.assertEqual(bit_class(b), "fraction")

    def test_xor_roundtrip(self):
        t = torch.zeros(1, 2, 3, 4, dtype=torch.float16)
        t[0, 1, 2, 3] = torch.tensor(1.5, dtype=torch.float16)
        before = raw_bits(t).clone()
        xor_fp16_tensor(t, np.array([1]), np.array([2]), np.array([3]), np.array([0]))
        after = raw_bits(t)
        delta = before.to(torch.int32) ^ after.to(torch.int32)
        self.assertEqual(int((delta != 0).sum().item()), 1)
        self.assertEqual(int(delta[0, 1, 2, 3].item()), 1)
        xor_fp16_tensor(t, np.array([1]), np.array([2]), np.array([3]), np.array([0]))
        self.assertTrue(torch.equal(before, raw_bits(t)))


class TestCoords(unittest.TestCase):
    def test_qwen3_physical_kv_heads(self):
        space = qwen3_8b_space()
        self.assertEqual(space.n_layers, 36)
        self.assertEqual(space.n_kv_heads, 8)
        self.assertEqual(space.head_dim, 128)
        self.assertEqual(space.bits_per_token, 36 * 2 * 8 * 128 * 16)

    def test_encode_decode(self):
        space = KVBitSpace(n_layers=4, n_kv_heads=2, head_dim=8)
        n_tokens = 5
        idx = space.encode(layer=2, kv=1, kv_head=1, token=3, dim=4, bit=9, n_tokens=n_tokens)
        dec = space.decode(np.array([idx]), n_tokens)
        self.assertEqual(int(dec["layer"][0]), 2)
        self.assertEqual(int(dec["kv"][0]), 1)
        self.assertEqual(int(dec["kv_head"][0]), 1)
        self.assertEqual(int(dec["token"][0]), 3)
        self.assertEqual(int(dec["dim"][0]), 4)
        self.assertEqual(int(dec["bit"][0]), 9)

    def test_uniform_cardinality(self):
        space = KVBitSpace(2, 2, 4)
        self.assertEqual(space.n_valid_bits(3), 2 * 2 * 2 * 3 * 4 * 16)


class TestGQA(unittest.TestCase):
    def test_qwen3_mapping(self):
        gqa = qwen3_8b_gqa()
        self.assertEqual(gqa.group_size, 4)
        self.assertEqual(gqa.q_heads_for_kv_head(0), (0, 1, 2, 3))
        self.assertEqual(gqa.q_heads_for_kv_head(1), (4, 5, 6, 7))
        self.assertEqual(gqa.q_heads_for_kv_head(7), (28, 29, 30, 31))
        self.assertEqual(gqa.exposure_count(3), 12)
        self.assertNotEqual(gqa.exposure_count(1), 1)


class TestTinj(unittest.TestCase):
    def test_first_decode(self):
        t = first_decode_step(8)
        self.assertEqual(t.tinj, FIRST_DECODE_STEP)
        self.assertEqual(t.rho, 1 / 8)

    def test_uniform_range(self):
        rng = make_generator("tinj-u")
        seen = set()
        for _ in range(200):
            t = sample_uniform_decode(5, rng)
            seen.add(t.tinj)
            self.assertTrue(1 <= t.tinj <= 5)
        self.assertEqual(seen, {1, 2, 3, 4, 5})

    def test_select_fixed(self):
        t = select_tinj(10, "uniform", tinj=4)
        self.assertEqual(t.tinj, 4)
        self.assertAlmostEqual(t.rho, 0.4)


class TestSnapshotSampling(unittest.TestCase):
    def test_ber0(self):
        rng = make_generator("z")
        self.assertEqual(sample_n_fault(1000, 0.0, rng), 0)
        self.assertEqual(sample_snapshot_indices(1000, 0.0, rng).size, 0)

    def test_ber1(self):
        rng = make_generator("one")
        self.assertEqual(sample_n_fault(40, 1.0, rng), 40)

    def test_obs_ber(self):
        self.assertEqual(observed_ber(3, 100), 0.03)

    def test_unique(self):
        rng = make_generator("uniq")
        idx = sample_snapshot_indices(500, 0.2, rng)
        self.assertEqual(len(idx), len(set(idx.tolist())))


class TestRng(unittest.TestCase):
    def test_stable(self):
        self.assertEqual(stable_u64("a", 1), stable_u64("a", 1))
        self.assertNotEqual(stable_u64("a", 1), stable_u64("a", 2))


class TestInjectorConstraints(unittest.TestCase):
    def _space(self) -> KVBitSpace:
        return KVBitSpace(n_layers=2, n_kv_heads=2, head_dim=4)

    def test_prefill_clean_and_oneshot(self):
        space = self._space()
        cache = make_cache(space, 6, seed=1)
        before = raw_prefix(cache, 6).clone()
        inj = SnapshotInjector(space=space, gqa=qwen3_8b_gqa())
        from src.tinj import InjectionTime

        rec = inj.inject_once(
            cache,
            ber=0.05,
            rng=make_generator("inj"),
            request_id="r0",
            realization_id=0,
            injection_time=InjectionTime(1, 4),
        )
        self.assertTrue(inj.injected)
        self.assertGreater(rec.n_fault, 0)
        self.assertFalse(torch.equal(before, raw_prefix(cache, 6)))
        with self.assertRaises(AssertionError):
            inj.inject_once(
                cache,
                ber=0.05,
                rng=make_generator("inj2"),
                request_id="r0",
                realization_id=1,
                injection_time=InjectionTime(1, 4),
            )

    def test_new_kv_after_tinj_stays_clean(self):
        space = self._space()
        cache = make_cache(space, 5, seed=2)
        inj = SnapshotInjector(space=space, gqa=qwen3_8b_gqa())
        from src.tinj import InjectionTime

        inj.inject_once(
            cache,
            ber=0.1,
            rng=make_generator("suf"),
            request_id="r1",
            realization_id=0,
            injection_time=InjectionTime(1, 3),
        )
        prefix_after = raw_prefix(cache, 5).clone()
        grown = append_clean_token(cache, space, seed=99)
        suffix_ref = []
        for k, v in zip(grown.key_cache, grown.value_cache):
            suffix_ref.append(k[:, :, 5:, :].contiguous().view(torch.int16).reshape(-1).clone())
            suffix_ref.append(v[:, :, 5:, :].contiguous().view(torch.int16).reshape(-1).clone())
        inj.assert_prefix_persistent(grown)
        self.assertTrue(torch.equal(prefix_after, raw_prefix(grown, 5)))
        # Rebuilding the same append without injection must match the suffix.
        replay = append_clean_token(cache, space, seed=99)
        for a, b in zip(grown.key_cache, replay.key_cache):
            self.assertTrue(torch.equal(a[:, :, 5:, :].view(torch.int16), b[:, :, 5:, :].view(torch.int16)))

    def test_checksum_from_clean_detects(self):
        space = self._space()
        cache = make_cache(space, 4, seed=3)
        cs = generate_checksum(cache, 4)
        self.assertTrue(cs.matches(cache, 4))
        inj = SnapshotInjector(space=space, gqa=qwen3_8b_gqa())
        from src.tinj import InjectionTime

        rec = inj.inject_once(
            cache,
            ber=0.2,
            rng=make_generator("cs"),
            request_id="r2",
            realization_id=0,
            injection_time=InjectionTime(1, 2),
        )
        if rec.n_fault:
            self.assertFalse(cs.matches(cache, 4))

    def test_bit_class_stats(self):
        counts = classify_bits(np.array([15, 14, 0, 9, 10]))
        self.assertEqual(counts["sign"], 1)
        self.assertEqual(counts["exponent"], 2)
        self.assertEqual(counts["fraction"], 2)


class TestSessionTimeline(unittest.TestCase):
    def test_paired_fault_record(self):
        space = KVBitSpace(2, 2, 4)
        gqa = qwen3_8b_gqa()
        t_decode = 4
        u = open_session(
            space=space,
            request_id="req",
            realization_id=1,
            ber=0.05,
            t_decode=t_decode,
            tinj_mode="first_decode",
            scheme="unprotected",
            master_seed=17,
            gqa=gqa,
        )
        cache = make_cache(space, 6, seed=0)
        u.on_prefill(cache)
        for t in range(1, t_decode + 1):
            u.maybe_inject(t, cache)
            cache = append_clean_token(cache, space, seed=t)
            u.after_write(cache)
        self.assertIsNotNone(u.event)
        self.assertEqual(u.injection_time.tinj, 1)
        self.assertFalse(u.event.repaired)
        self.assertFalse(torch.equal(raw_prefix(cache, 6), raw_prefix(make_cache(space, 6, seed=0), 6)))

        a = open_session(
            space=space,
            request_id="req",
            realization_id=1,
            ber=0.05,
            t_decode=t_decode,
            tinj_mode="first_decode",
            scheme="abft",
            master_seed=17,
            gqa=gqa,
            fault_record=u.fault_record,
        )
        cache_a = make_cache(space, 6, seed=0)
        a.on_prefill(cache_a)
        for t in range(1, t_decode + 1):
            a.maybe_inject(t, cache_a)
            cache_a = append_clean_token(cache_a, space, seed=t)
            a.after_write(cache_a)
        self.assertEqual(u.fault_record.index_digest, a.fault_record.index_digest)
        self.assertEqual(u.fault_record.tinj, a.fault_record.tinj)
        if u.event.detected:
            self.assertTrue(a.event.detected)
            self.assertTrue(a.event.repaired)
            # After repair, snapshot prefix matches the clean cache.
            clean = make_cache(space, 6, seed=0)
            self.assertTrue(torch.equal(raw_prefix(cache_a, 6), raw_prefix(clean, 6)))

    def test_uniform_tinj_and_one_injection(self):
        space = KVBitSpace(2, 2, 4)
        session = open_session(
            space=space,
            request_id="u",
            realization_id=0,
            ber=0.0,
            t_decode=5,
            tinj_mode="uniform",
            scheme="unprotected",
            master_seed=3,
            gqa=qwen3_8b_gqa(),
        )
        self.assertTrue(1 <= session.injection_time.tinj <= 5)
        cache = make_cache(space, 3, seed=1)
        hits = 0
        for t in range(1, 6):
            if session.maybe_inject(t, cache):
                hits += 1
            cache = append_clean_token(cache, space, seed=10 + t)
            session.after_write(cache)
        self.assertEqual(hits, 1)
        self.assertEqual(get_seq_length(cache), 8)

    def test_inherit_does_not_xor_again(self):
        space = KVBitSpace(2, 2, 4)
        gqa = qwen3_8b_gqa()
        u = open_session(
            space=space,
            request_id="inh",
            realization_id=0,
            ber=0.2,
            t_decode=1,
            tinj_mode="first_decode",
            scheme="unprotected",
            master_seed=17,
            gqa=gqa,
        )
        cache = make_cache(space, 4, seed=4)
        u.on_prefill(cache)
        u.maybe_inject(1, cache)
        prefix = raw_prefix(cache, 4).clone()
        clone = make_cache(space, 4, seed=4)
        u2 = open_session(
            space=space,
            request_id="inh",
            realization_id=0,
            ber=0.2,
            t_decode=1,
            tinj_mode="first_decode",
            scheme="unprotected",
            master_seed=17,
            gqa=gqa,
            fault_record=u.fault_record,
            tinj=1,
        )
        u2.inherit_injected(cache, u.fault_record)
        self.assertTrue(torch.equal(prefix, raw_prefix(cache, 4)))
        with self.assertRaises(AssertionError):
            u2.maybe_inject(1, cache)
        del clone


if __name__ == "__main__":
    unittest.main()
