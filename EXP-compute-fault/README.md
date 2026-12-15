# EXP6 — Decode qK + pV 同时计算 BER

任务框架：[Compute_Both_Paths_Benchmark_Framework.md](Compute_Both_Paths_Benchmark_Framework.md)。

## FP16 重跑（qK / pV / both）

旧结果是 vLLM **BF16**（1-8-7）。与存储实验对齐后，三条通路用 HuggingFace eager **IEEE FP16**（1-5-10）重跑：KV 不打，只在 decode 的 \(S=QK^{\top}\) / \(O=PV\) 上瞬时 XOR。评分与存储实验相同（选项 log-likelihood）。

```bash
bash scripts/run_fp16.sh            # 4 GPU
bash scripts/run_fp16.sh aggregate  # 三栏图 artifacts/fp16/figures/
```

产物：`artifacts/fp16/figures/fig_bench_qk_pv_both_fp16.png`

---

Prefill / KV 干净。Decode 参考 attention 上 **同时** 对 \(S=QK^{\top}\) 和 \(O=PV\) 按同一

Prefill / KV 干净。Decode 参考 attention 上 **同时** 对 \(S=QK^{\top}\) 和 \(O=PV\) 按同一

\[
BER_C \in \{10^{-8}, 10^{-7}, 10^{-6}, 10^{-5}\}
\]

做 BF16 bit flip。qK / pV 使用独立 RNG，与 EXP4 分路在相同 `(prompt, BER, seed)` 下 matched。不修改 vLLM。

```text
150 items × (Clean + 4 BER) = 750 generate()
```

```bash
python experiments/EXP6/run_exp6.py --stage0

CUDA_VISIBLE_DEVICES=1 GPU_MEM=0.90 tmux new-session -d -s exp6 \
  'bash experiments/EXP6/run_exp6.sh'
```

| 文件 | 作用 |
|---|---|
| `run_exp6.py` | 默认 `--paths both`，写 `summary_6`（含 \(I\)） |
| `plot_exp6.py` | both 单栏 + 对照 EXP4 三栏 |
| `run_exp6.sh` | tmux 启动 |
| `test_exp6.py` | Stage 0（无 GPU） |
| `../EXP4/compute_injector.py` | `path="both"` 实际注入 |
