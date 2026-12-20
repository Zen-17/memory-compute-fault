# EXP-compute-fault — 统一 FP16 计算错误实验（qK + pV）

旧 BF16 / vLLM / EXP4 结果（`results_bench/`、`config_fp16.yaml`、`run_exp6.*`、`plot_exp6.py`）已废弃并仅保留作历史参考；旧脚本现在只输出弃用提示。

## 当前统一管线（FP16，HF eager）

- 唯一入口（服务器端）：仓库根目录 `bash scripts/run_unified_fp16.sh`
- 本实验配置：`EXP-compute-fault/configs/run_fp16_both.yaml`
  - 每 benchmark 100 题（canonical manifest，与存储/协同实验共用同一批题）
  - 仅 `path=both`（qK+pV），`BER_C ∈ {0, 1e-7, 1e-6, 1e-5}`，5 个 realization（ids 1..5）
  - 仅 unprotected（无 ABFT / 无保护）
  - Prefill / KV 存储保持干净；只在 decode 的 `S=QK^T` 与 `O=PV` 上瞬时 XOR
  - 评分与存储实验共用 `EXP-memory-fault/src/evaluate.py`（选项 log-likelihood）
- 评测执行器：`EXP-joint-fault/joint/experiment.py`（`python -m joint.experiment eval`）
- 汇总与单栏图：`EXP-compute-fault/plot_fp16.py`
  - 产物：`artifacts/<run_tag>/EXP-compute-fault/figures/fig_bench_both.png`（+ `.pdf`）
  - `artifacts/<run_tag>/EXP-compute-fault/aggregated/summary_fp16.csv` / `.md`

## 单独重跑本实验

```bash
# 以 RUN_TAG=20261217_result、4 GPU 为例（需先有 canonical manifest；driver 会自动建）
cd EXP-joint-fault
PYTHONPATH=. python -m joint.experiment eval \
  --config ../EXP-compute-fault/configs/run_fp16_both.yaml \
  --gpu 0 --device 0 --n-gpus 4
# 各 shard --gpu 0..N-1 跑完后：
python ../EXP-compute-fault/plot_fp16.py \
  --config ../EXP-compute-fault/configs/run_fp16_both.yaml
```

输出目录由 `artifacts/${RUN_TAG}/EXP-compute-fault/` 决定；同一 run tag 下若 config/manifest 签名不一致会拒绝续跑（请换新 `RUN_TAG`）。
