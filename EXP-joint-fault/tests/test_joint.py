"""Stage 0: joint storage + compute injectors, no GPU required."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from joint.ber_flip import flip_fp16_bernoulli_, make_compute_rng
from joint.compute_hook import STATE, faulty_eager_attention_forward
from src.cache_ops import raw_prefix
from src.coords import KVBitSpace
from src.injector import SnapshotInjector
from src.rng import make_generator
from src.synthetic import make_cache
from src.tinj import first_decode_step


class FakeAttn:
    num_key_value_groups = 1
    layer_idx = 3
    training = False


class TestBernoulliFlip(unittest.TestCase):
    def test_ber_zero_is_noop(self):
        t = torch.randn(8, 8, dtype=torch.float16)
        before = t.clone()
        rng = np.random.Generator(np.random.PCG64(0))
        n = flip_fp16_bernoulli_(t, 0.0, rng)
        self.assertEqual(n, 0)
        self.assertTrue(torch.equal(t.view(torch.int16), before.view(torch.int16)))

    def test_high_ber_flips_and_is_matched(self):
        t = torch.randn(32, 16, dtype=torch.float16)
        a, b = t.clone(), t.clone()
        kw = dict(
            master_seed=17,
            sample_id="q1",
            realization_id=1,
            ber_c=0.2,
            path="qK",
            candidate_id="shared",
            decode_step=1,
            layer=3,
        )
        n1 = flip_fp16_bernoulli_(a, 0.2, make_compute_rng(**kw))
        n2 = flip_fp16_bernoulli_(b, 0.2, make_compute_rng(**kw))
        self.assertEqual(n1, n2)
        self.assertGreater(n1, 0)
        self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))

    def test_qk_and_pv_streams_differ(self):
        t = torch.randn(32, 16, dtype=torch.float16)
        a, b = t.clone(), t.clone()
        base = dict(
            master_seed=17,
            sample_id="q1",
            realization_id=1,
            ber_c=0.2,
            candidate_id="shared",
            decode_step=1,
            layer=3,
        )
        flip_fp16_bernoulli_(a, 0.2, make_compute_rng(path="qK", **base))
        flip_fp16_bernoulli_(b, 0.2, make_compute_rng(path="pV", **base))
        self.assertFalse(torch.equal(a.view(torch.int16), b.view(torch.int16)))


class TestStorageMatchedWithoutCompute(unittest.TestCase):
    def test_storage_digest_ignores_compute_ber(self):
        space = KVBitSpace(2, 2, 4)
        tinj = first_decode_step(4)
        recs = []
        for _ber_c in (0.0, 1e-3):
            cache = make_cache(space, 6, seed=0)
            inj = SnapshotInjector(space=space)
            rng = make_generator(17, "q1", 1, 1.0e-3, tinj.tinj, "fault")
            recs.append(
                inj.inject_once(
                    cache,
                    ber=1.0e-3,
                    rng=rng,
                    request_id="q1",
                    realization_id=1,
                    injection_time=tinj,
                    keep_locations=False,
                )
            )
        self.assertEqual(recs[0].index_digest, recs[1].index_digest)
        self.assertGreater(recs[0].n_fault, 0)

    def test_snapshot_prefix_stays_after_compute_on_other_tensor(self):
        space = KVBitSpace(2, 2, 4)
        cache = make_cache(space, 6, seed=1)
        inj = SnapshotInjector(space=space)
        tinj = first_decode_step(4)
        rng = make_generator(17, "q2", 1, 1.0e-3, tinj.tinj, "fault")
        inj.inject_once(
            cache,
            ber=1.0e-3,
            rng=rng,
            request_id="q2",
            realization_id=1,
            injection_time=tinj,
            keep_locations=False,
        )
        before = raw_prefix(cache, 6).clone()
        scores = torch.randn(4, 8, dtype=torch.float16)
        flip_fp16_bernoulli_(scores, 0.5, np.random.Generator(np.random.PCG64(3)))
        self.assertTrue(torch.equal(before, raw_prefix(cache, 6)))


class TestEagerComputeHook(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        STATE.bind_trial(sample_id="q1", realization_id=1, ber_c=0.35, master_seed=17)
        STATE.active = True
        STATE.decode_step = 1
        STATE.candidate_id = "shared"

    def tearDown(self):
        STATE.active = False
        STATE.reset_counts()

    def _tensors(self, q_len: int):
        q = torch.randn(1, 1, q_len, 8, dtype=torch.float16)
        k = torch.randn(1, 1, 4, 8, dtype=torch.float16)
        v = torch.randn(1, 1, 4, 8, dtype=torch.float16)
        return q, k, v

    def test_prefill_not_flipped(self):
        q, k, v = self._tensors(q_len=4)
        STATE.active = False
        off, _ = faulty_eager_attention_forward(FakeAttn(), q, k, v, None, 0.5)
        STATE.reset_counts()
        STATE.active = True
        on, _ = faulty_eager_attention_forward(FakeAttn(), q.clone(), k.clone(), v.clone(), None, 0.5)
        self.assertTrue(torch.equal(off.view(torch.int16), on.view(torch.int16)))
        self.assertEqual(STATE.qk_fault_bits, 0)
        self.assertEqual(STATE.pv_fault_bits, 0)
        self.assertGreater(STATE.prefill_calls, 0)

    def test_decode_flips_and_does_not_touch_kv(self):
        q, k, v = self._tensors(q_len=1)
        k0, v0 = k.clone(), v.clone()
        STATE.active = False
        STATE.reset_counts()
        off, _ = faulty_eager_attention_forward(FakeAttn(), q, k, v, None, 0.5)
        STATE.active = True
        STATE.reset_counts()
        on, _ = faulty_eager_attention_forward(
            FakeAttn(), q.clone(), k.clone(), v.clone(), None, 0.5
        )
        self.assertFalse(torch.equal(off.view(torch.int16), on.view(torch.int16)))
        self.assertGreater(STATE.qk_fault_bits + STATE.pv_fault_bits, 0)
        self.assertTrue(torch.equal(k.view(torch.int16), k0.view(torch.int16)))
        self.assertTrue(torch.equal(v.view(torch.int16), v0.view(torch.int16)))
        self.assertGreater(STATE.decode_calls, 0)

    def test_qk_only_skips_pv(self):
        STATE.path = "qK"
        q, k, v = self._tensors(q_len=1)
        faulty_eager_attention_forward(FakeAttn(), q, k, v, None, 0.5)
        self.assertGreater(STATE.qk_fault_bits, 0)
        self.assertEqual(STATE.pv_fault_bits, 0)

    def test_pv_only_skips_qk(self):
        STATE.path = "pV"
        q, k, v = self._tensors(q_len=1)
        faulty_eager_attention_forward(FakeAttn(), q, k, v, None, 0.5)
        self.assertEqual(STATE.qk_fault_bits, 0)
        self.assertGreater(STATE.pv_fault_bits, 0)

    def test_both_qk_count_matches_qk_only(self):
        q, k, v = self._tensors(q_len=1)
        STATE.path = "qK"
        STATE.reset_counts()
        faulty_eager_attention_forward(
            FakeAttn(), q.clone(), k.clone(), v.clone(), None, 0.5
        )
        n_qk = STATE.qk_fault_bits
        STATE.path = "both"
        STATE.reset_counts()
        faulty_eager_attention_forward(
            FakeAttn(), q.clone(), k.clone(), v.clone(), None, 0.5
        )
        self.assertEqual(STATE.qk_fault_bits, n_qk)
        self.assertGreater(STATE.pv_fault_bits, 0)

    def test_fp16_bit_classes_are_recorded(self):
        STATE.path = "both"
        q, k, v = self._tensors(q_len=1)
        faulty_eager_attention_forward(FakeAttn(), q, k, v, None, 0.5)
        total = (
            STATE.compute_flips_sign
            + STATE.compute_flips_exponent
            + STATE.compute_flips_fraction
        )
        self.assertEqual(total, STATE.qk_fault_bits + STATE.pv_fault_bits)
        self.assertGreater(total, 0)

    def test_compute_zero_matches_inactive(self):
        STATE.ber_c = 0.0
        q, k, v = self._tensors(q_len=1)
        STATE.active = False
        off, _ = faulty_eager_attention_forward(FakeAttn(), q, k, v, None, 0.5)
        STATE.active = True
        STATE.reset_counts()
        on, _ = faulty_eager_attention_forward(
            FakeAttn(), q.clone(), k.clone(), v.clone(), None, 0.5
        )
        self.assertTrue(torch.equal(off.view(torch.int16), on.view(torch.int16)))
        self.assertEqual(STATE.qk_fault_bits, 0)
        self.assertEqual(STATE.pv_fault_bits, 0)


class TestInteractionSummary(unittest.TestCase):
    def test_additive_zero(self):
        from joint.stats import summarize_grid

        rows = []
        for sid in ("a", "b", "c", "d"):
            rows.append(
                {
                    "benchmark": "mmlu",
                    "sample_id": sid,
                    "ber_s": 0.0,
                    "ber_c": 0.0,
                    "realization_id": 0,
                    "correct": True,
                    "numerical_failure": False,
                    "prediction": "1",
                }
            )
        for sid, ok in (("a", True), ("b", True), ("c", False), ("d", False)):
            rows.append(
                {
                    "benchmark": "mmlu",
                    "sample_id": sid,
                    "ber_s": 1e-7,
                    "ber_c": 0.0,
                    "realization_id": 1,
                    "correct": ok,
                    "numerical_failure": False,
                    "prediction": "1" if ok else "0",
                }
            )
        for sid, ok in (("a", True), ("b", False), ("c", True), ("d", False)):
            rows.append(
                {
                    "benchmark": "mmlu",
                    "sample_id": sid,
                    "ber_s": 0.0,
                    "ber_c": 1e-7,
                    "realization_id": 1,
                    "correct": ok,
                    "numerical_failure": False,
                    "prediction": "1" if ok else "0",
                }
            )
        for sid, ok in (("a", True), ("b", False), ("c", False), ("d", False)):
            rows.append(
                {
                    "benchmark": "mmlu",
                    "sample_id": sid,
                    "ber_s": 1e-7,
                    "ber_c": 1e-7,
                    "realization_id": 1,
                    "correct": ok,
                    "numerical_failure": False,
                    "prediction": "1" if ok else "0",
                }
            )
        table = [r for r in summarize_grid(rows) if r["benchmark"] == "mmlu"]
        joint = [r for r in table if r["ber_s"] == 1e-7 and r["ber_c"] == 1e-7][0]
        self.assertAlmostEqual(float(joint["acc_drop"]), 0.75)
        self.assertAlmostEqual(float(joint["drop_storage"]), 0.50)
        self.assertAlmostEqual(float(joint["drop_compute"]), 0.50)
        self.assertAlmostEqual(float(joint["interaction_I"]), -0.25)


def run_stage0() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(run_stage0())
