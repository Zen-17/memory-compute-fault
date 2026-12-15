# SPDX-License-Identifier: Apache-2.0
"""Stage 0: EXP6 both-path RNG matches EXP4 qK-only / pV-only (no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

EXP6_DIR = Path(__file__).resolve().parent
EXP4_DIR = EXP6_DIR.parent / "EXP4"
for p in (EXP6_DIR, EXP4_DIR):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)


def run_stage0() -> int:
    import torch

    from ber_flip import flip_bf16_bernoulli_
    from compute_injector import ComputeBerConfig, ComputeInjector

    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal failed
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {name}{(' — ' + detail) if detail else ''}")
        if not cond:
            failed += 1

    print("=== EXP6 Stage 0: both-path compute BER ===")
    inj = ComputeInjector()
    kw = dict(ber=1e-6, fault_seed=0, master_seed=42, prompt_id="q1")

    inj.set_config(ComputeBerConfig(path="qK", **kw))
    g_qk = inj._make_generator("qK", torch.device("cpu"))
    inj.set_config(ComputeBerConfig(path="pV", **kw))
    g_pv = inj._make_generator("pV", torch.device("cpu"))
    inj.set_config(ComputeBerConfig(path="both", **kw))
    g_both_qk = inj._make_generator("qK", torch.device("cpu"))
    g_both_pv = inj._make_generator("pV", torch.device("cpu"))
    check("both qK seed = qK-only seed",
          g_qk.initial_seed() == g_both_qk.initial_seed())
    check("both pV seed = pV-only seed",
          g_pv.initial_seed() == g_both_pv.initial_seed())
    check("qK seed ≠ pV seed",
          g_qk.initial_seed() != g_pv.initial_seed())

    t = torch.randn(64, 8, dtype=torch.bfloat16)
    a, b = t.clone(), t.clone()
    flip_bf16_bernoulli_(a, 0.15, g_qk)
    flip_bf16_bernoulli_(b, 0.15, g_both_qk)
    # bf16 flips can produce NaN; compare bits, not torch.equal
    check("both qK stream = qK-only stream",
          torch.equal(a.view(torch.int16), b.view(torch.int16)))

    a, b = t.clone(), t.clone()
    flip_bf16_bernoulli_(a, 0.15, g_pv)
    flip_bf16_bernoulli_(b, 0.15, g_both_pv)
    check("both pV stream = pV-only stream",
          torch.equal(a.view(torch.int16), b.view(torch.int16)))

    a, b = t.clone(), t.clone()
    g1 = inj._make_generator("qK", torch.device("cpu"))
    g2 = inj._make_generator("pV", torch.device("cpu"))
    flip_bf16_bernoulli_(a, 0.15, g1)
    flip_bf16_bernoulli_(b, 0.15, g2)
    check("qK and pV streams differ",
          not torch.equal(a.view(torch.int16), b.view(torch.int16)))

    inj.begin_run()
    inj.set_config(ComputeBerConfig(path="both", **kw))
    gq = inj._generator_for("qK", torch.device("cpu"))
    gp = inj._generator_for("pV", torch.device("cpu"))
    check("both keeps two live generators", gq is not gp)

    z = t.clone()
    gen0 = inj._make_generator("qK", torch.device("cpu"))
    st0 = flip_bf16_bernoulli_(z, 0.0, gen0)
    check("BER=0 reports zero flips", st0.n_flips == 0)
    check("BER=0 leaves tensor", torch.equal(z, t))

    print(f"=== {failed} failed ===")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(run_stage0())
