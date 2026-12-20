#!/usr/bin/env python3
"""Real-model FP16 parity check for the compute hook (run on the GPU server).

Checks with the real Qwen3-8B checkpoint and the configured transformers build:
  1. hook installed, BER_C == 0: prefill and first decode logits are BITWISE
     identical to the unmodified HF eager attention (using the project's own
     prefill/decode_step helpers);
  2. hook installed, BER_C > 0 on a decode step: flips are actually applied.

The unified run driver calls this before any eval; ABI/signature mismatches in
a different transformers version fail here instead of silently corrupting data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MEM_ROOT = ROOT / "EXP-memory-fault"
JOINT_ROOT = ROOT / "EXP-joint-fault"
for _p in (MEM_ROOT, JOINT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.runmeta import load_config_file  # noqa: E402


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> tuple[bool, int, float]:
    if a.shape != b.shape:
        return False, -1, float("nan")
    av = a.detach().contiguous().reshape(-1).view(torch.int16)
    bv = b.detach().contiguous().reshape(-1).view(torch.int16)
    bad = int((av != bv).sum().item())
    max_abs = float((a.float() - b.float()).abs().max().item()) if bad else 0.0
    return bad == 0, bad, max_abs


@torch.inference_mode()
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=JOINT_ROOT / "configs" / "run_fp16.yaml")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("PARITY REQUIRES CUDA (run this on the GPU server)", file=sys.stderr)
        return 2

    cfg = load_config_file(args.config)
    model_cfg = cfg["model"]
    name = str(model_cfg["name_or_path"])
    local_only = bool(model_cfg.get("local_files_only", True))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from joint.compute_hook import STATE, install_compute_hook, restore_compute_hook
    from src.pipeline import decode_step, prefill

    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=torch.float16,
        attn_implementation="eager",
        local_files_only=local_only,
    ).to(device)
    model.eval()

    enc = tokenizer("The capital of France is", return_tensors="pt")
    ids = enc["input_ids"].to(device)
    prompt_len = int(ids.shape[-1])

    with torch.inference_mode():
        ref_cache, ref_prefill_logits = prefill(model, ids)
        nxt = int(ref_prefill_logits.float().argmax(dim=-1).reshape(-1)[0].item())
        ref_dec_cache, ref_decode_logits = decode_step(
            model, nxt, ref_cache, attn_len=prompt_len + 1
        )

    install_compute_hook(model)
    try:
        # --- 1) BER_C = 0 parity on prefill + first decode
        STATE.bind_trial(
            sample_id="parity-zero",
            realization_id=0,
            ber_c=0.0,
            master_seed=17,
            path="both",
        )
        STATE.active = False  # prefill is always clean
        with torch.inference_mode():
            h_cache, h_prefill_logits = prefill(model, ids)
            STATE.active = True
            h_nxt = int(h_prefill_logits.float().argmax(dim=-1).reshape(-1)[0].item())
            h_dec_cache, h_decode_logits = decode_step(
                model, nxt, h_cache, attn_len=prompt_len + 1
            )
        ok_p, bad_p, diff_p = _bitwise_equal(ref_prefill_logits, h_prefill_logits)
        ok_d, bad_d, diff_d = _bitwise_equal(ref_decode_logits, h_decode_logits)
        print(f"prefill bitwise equal={ok_p} bad_elements={bad_p} max_abs_diff={diff_p}")
        print(f"decode  bitwise equal={ok_d} bad_elements={bad_d} max_abs_diff={diff_d}")
        print(f"argmax next token ref={nxt} hooked={h_nxt}")
        if not (ok_p and ok_d and nxt == h_nxt):
            print("PARITY FAILED: hook changes numerics at BER_C=0", file=sys.stderr)
            return 1

        # --- 2) BER_C > 0 must actually flip decode compute bits
        STATE.bind_trial(
            sample_id="parity-flip",
            realization_id=0,
            ber_c=0.01,
            master_seed=17,
            path="both",
        )
        STATE.active = False
        with torch.inference_mode():
            f_cache, f_prefill_logits = prefill(model, ids)
            f_nxt = int(f_prefill_logits.float().argmax(dim=-1).reshape(-1)[0].item())
            STATE.active = True
            _ = decode_step(model, f_nxt, f_cache, attn_len=prompt_len + 1)
        flips = int(STATE.qk_fault_bits + STATE.pv_fault_bits)
        print(f"BER_C=0.01 decode flips: qK={STATE.qk_fault_bits} pV={STATE.pv_fault_bits} total={flips}")
        if flips <= 0:
            print("PARITY FAILED: compute hook did not apply any flip at BER_C=0.01", file=sys.stderr)
            return 1
        print("PARITY PASS")
        return 0
    finally:
        STATE.active = False
        restore_compute_hook()


if __name__ == "__main__":
    raise SystemExit(main())
