"""Hook Qwen3 eager attention: transient FP16 BER on S=QK^T and O=PV.

Prefill (query length > 1) is never flipped. KV tensors are not modified.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import torch
from torch import nn

from .ber_flip import flip_fp16_bernoulli_, make_compute_rng


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _normalize_path(path: str) -> str:
    raw = str(path or "both")
    if raw in {"clean", "none"}:
        return "clean"
    if raw in {"qK", "qk", "qk-only"}:
        return "qK"
    if raw in {"pV", "pv", "pv-only"}:
        return "pV"
    if raw in {"both", "qk+pv", "qK+pV"}:
        return "both"
    raise ValueError(f"unknown compute path: {path}")


def _path_enabled(target: str) -> bool:
    mode = _normalize_path(STATE.path)
    if mode == "clean":
        return False
    if mode == "both":
        return True
    return mode == target


@dataclass
class ComputeFaultState:
    active: bool = False
    ber_c: float = 0.0
    path: str = "both"
    master_seed: int = 17
    sample_id: str = ""
    realization_id: int = 0
    candidate_id: str = "shared"
    decode_step: int = 0
    qk_fault_bits: int = 0
    pv_fault_bits: int = 0
    compute_flips_sign: int = 0
    compute_flips_exponent: int = 0
    compute_flips_fraction: int = 0
    prefill_calls: int = 0
    decode_calls: int = 0
    _orig_eager: object | None = field(default=None, repr=False)
    _module: object | None = field(default=None, repr=False)

    def reset_counts(self) -> None:
        self.qk_fault_bits = 0
        self.pv_fault_bits = 0
        self.compute_flips_sign = 0
        self.compute_flips_exponent = 0
        self.compute_flips_fraction = 0
        self.prefill_calls = 0
        self.decode_calls = 0

    def bind_trial(
        self,
        *,
        sample_id: str,
        realization_id: int,
        ber_c: float,
        master_seed: int,
        path: str = "both",
    ) -> None:
        self.sample_id = str(sample_id)
        self.realization_id = int(realization_id)
        self.ber_c = float(ber_c)
        self.master_seed = int(master_seed)
        self.path = _normalize_path(path)
        self.candidate_id = "shared"
        self.decode_step = 0
        self.active = False
        self.reset_counts()


STATE = ComputeFaultState()


def _as_fp16(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float16:
        return t
    return t.to(torch.float16)


def _flip_path(tensor: torch.Tensor, path: str, layer_idx: int) -> int:
    if STATE.ber_c <= 0.0 or not _path_enabled(path):
        return 0
    rng = make_compute_rng(
        master_seed=STATE.master_seed,
        sample_id=STATE.sample_id,
        realization_id=STATE.realization_id,
        ber_c=STATE.ber_c,
        path=path,
        candidate_id=STATE.candidate_id,
        decode_step=STATE.decode_step,
        layer=int(layer_idx),
    )
    target = tensor if tensor.dtype == torch.float16 else _as_fp16(tensor)
    counts: dict[str, int] = {}
    n_fault = flip_fp16_bernoulli_(target, STATE.ber_c, rng, bit_counts=counts)
    STATE.compute_flips_sign += int(counts.get("sign", 0))
    STATE.compute_flips_exponent += int(counts.get("exponent", 0))
    STATE.compute_flips_fraction += int(counts.get("fraction", 0))
    if target.data_ptr() != tensor.data_ptr():
        tensor.copy_(target.to(tensor.dtype))
    return int(n_fault)


def faulty_eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    is_decode = int(query.shape[-2]) == 1
    if is_decode:
        STATE.decode_calls += 1
    else:
        STATE.prefill_calls += 1
    if STATE.active and is_decode:
        STATE.qk_fault_bits += _flip_path(
            attn_weights, "qK", int(getattr(module, "layer_idx", -1))
        )
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query.dtype
    )
    attn_weights = nn.functional.dropout(
        attn_weights, p=dropout, training=module.training
    )
    attn_output = torch.matmul(attn_weights, value_states)
    if STATE.active and is_decode:
        STATE.pv_fault_bits += _flip_path(
            attn_output, "pV", int(getattr(module, "layer_idx", -1))
        )
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def install_compute_hook(model) -> ComputeFaultState:
    """Replace Qwen3 eager attention with the joint compute injector."""
    attn = model.model.layers[0].self_attn
    mod = inspect.getmodule(type(attn))
    if mod is None:
        raise RuntimeError("cannot locate Qwen3Attention module")
    if not hasattr(mod, "_joint_orig_eager"):
        mod._joint_orig_eager = getattr(mod, "eager_attention_forward")
    mod.eager_attention_forward = faulty_eager_attention_forward
    STATE._module = mod
    STATE._orig_eager = getattr(mod, "_joint_orig_eager")
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["eager"] = faulty_eager_attention_forward
    except Exception:
        pass
    return STATE


def restore_compute_hook() -> None:
    mod = STATE._module
    orig = STATE._orig_eager
    if mod is None or orig is None:
        return
    mod.eager_attention_forward = orig
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["eager"] = orig
    except Exception:
        pass
