# EXP6 任务框架 — Decode 阶段 qK + pV 同时计算错误

> **一句话**：Prefill / KV 存储保持正确；Decode 参考 attention 上 **同一 \(BER_C=10^{n}\)** 同时打 \(S=QK^{\top}\)（qK）和 \(O=PV\)（pV）。这是 EXP4 分路计算错误与 EXP5 存储+计算之间的中间实验。

---

## 0. 任务地图

```text
EXP4  qK-only 或 pV-only     已完成（results_bench_cot）
  ↓  同一套题目 / CoT / decade BER / matched RNG
EXP6  qK 与 pV 同时（本实验）  代码完成，待 GPU 750 trials
  ↓  仍不打存储
EXP5  同路径 存储 + 单通路计算  已完成（3×3）；decade 重跑另计
```

| 实验 | Prefill | KV 存储 | Decode 计算 |
|---|---|---|---|
| EXP4 | 干净 | 干净 | qK **或** pV |
| **EXP6** | 干净 | 干净 | **qK 与 pV 同时、同一 \(BER_C\)** |
| EXP5 | 干净 | K 或 V | 同路径 qK 或 pV |

本实验 **先做计算侧双通路叠加**，看两条 GEMV 同时出错是否比分路更差、以及相对独立掉分是加性还是交互。不打存储，不做 \(BER_{qK}\neq BER_{pV}\) 的二维网格。

---

## 1. 故障语义

```text
Clean Prefill
→ Correct KV (never flipped)
→ Decode unfused attention  （覆盖 fused kernel 的 decode 输出）
     S = (Q K^T) * scale     ← BER_C  XOR  (qK)
     P = softmax(S)
     O = P V                 ← 同一 BER_C XOR  (pV)
→ logits / sample
```

- 翻转对象：BF16 张量，Bernoulli bit flip（与 EXP4 同一 `ber_flip.py`）。
- Compute fault **瞬时**，不写回 KV Cache。
- Prefill 走原始 FlashAttention，统计上 `prefill_fault_bits` 必须为 0。
- 不修改 vLLM 源码；只 hook `FlashAttentionImpl.forward`。

同一 decode step、同一层，顺序固定：先 qK 后 pV。两条通路 **独立 RNG**。

### Matched 种子（可与 EXP4 逐题对照）

```text
md5(prompt_id | path | BER | fault_seed | master_seed)
path ∈ {qK, pV}     ← 即使实验条件是 both，payload 仍用分路名
```

因此在相同 `(题目, BER, fault_seed=0, master_seed=42)` 下：

- EXP6 both 的 qK 翻转序列 ≡ EXP4 qK-only
- EXP6 both 的 pV 翻转序列 ≡ EXP4 pV-only
- 两条流彼此不同（payload 里 path 不同）

Clean 也走同一条参考 Decode，但 \(BER_C=0\)（配置写成 `path=qK, ber=0`，jsonl 里记 `path=clean`）。

---

## 2. 协议（与 EXP4 CoT / EXP5 对齐）

| 项 | 取值 |
|---|---|
| 模型 | `/opt/data/data/models/Qwen3-8B`，bf16，vLLM 0.8.5 |
| 样本 | `experiments/EXP4/data/bench_items.json` |
| 规模 | CommonsenseQA / HellaSwag / MMLU 各 50 题，共 150 |
| 模板 | `scheme=cot`，`max_tokens=128`，greedy (`temperature=0`) |
| 条件 | Clean + `path=both` |
| BER | \(\{0, 10^{-8}, 10^{-7}, 10^{-6}, 10^{-5}\}\) |
| 种子 | `master_seed=42`，`fault_seed=0` |
| GPU | 优先 GPU 1，`gpu_memory_utilization=0.90`，`enforce_eager`，`max_num_seqs=1` |

\(10^{-8}\) 在 EXP4 上 ≈ Clean；\(10^{-5}\) 已触底。不跑 \(10^{-4}\)。不做二维交叉。

```text
150 × (1 Clean + 4 both) = 750 generate()
```

续跑键：`(question_id, path, BER, fault_seed)`。`--resume` 跳过已有行。

---

## 3. 指标

| 指标 | 定义 |
|---|---|
| Accuracy | \(N_{\mathrm{correct}}/N_{\mathrm{total}}\)，Wilson 95% CI |
| Drop \(D\) | \(Acc_{\mathrm{clean}}-Acc_{\mathrm{fault}}\)（分数，0–1） |
| Retention | Clean 答对的题中 both 仍答对的比例 |
| \(I\) | \(D_{\mathrm{both}}-D_{\mathrm{qK}}-D_{\mathrm{pV}}\)，分路 \(D\) 取自 EXP4 CoT |
| 分路翻转 | trial 上 `qk_fault_bits` / `pv_fault_bits`（确认两条通路都在打） |

\(I\) 的读法：\(I\approx 0\) 近似独立加性；\(I>0\) 叠加更差（超加性）；\(I<0\) 损伤重叠（次加性）。饱和后（\(10^{-5}\) 触底）\(I\) 会自然变负，解读时以 \(10^{-7}\)–\(10^{-6}\) 为主。

图：

1. `fig_bench_both.png` — 仅 EXP6 both（Clean + 四个 \(10^{n}\)），实心=剩余准确率，斜线=相对 Clean 掉分。
2. `fig_bench_qk_pv_both.png` — (a) EXP4 qK-only (b) EXP4 pV-only (c) EXP6 both，横轴相同。

---

## 4. 代码结构

不新写 injector。EXP6 是 EXP4 bench runner 的 **默认参数包装**。

```text
experiments/EXP4/
  ber_flip.py                 BF16 Bernoulli XOR
  compute_injector.py         path ∈ {qK, pV, both}
  run_exp4_bench.py           generate + jsonl；--paths both
  data/bench_items.json       150 题
  results_bench_cot/          EXP4 CoT 对照（只读）

experiments/EXP6/
  Compute_Both_Paths_Benchmark_Framework.md   本文件
  run_exp6.py                 默认 both + decade BER + summary_6
  plot_exp6.py                both 单栏 + 三栏对照 EXP4
  run_exp6.sh                 tmux / conda vllm0.8.5
  test_exp6.py                Stage 0（无 GPU）
  results_bench/              本实验产物（勿覆盖 EXP5）
```

数据流：

```text
bench_items.json
    → run_exp6.py  --paths both --bers 1e-8 1e-7 1e-6 1e-5
    → compute_injector (hook FlashAttention decode)
    → results_bench/shards/single/trials.jsonl   (fsync 每行)
    → summary_bench.csv     EXP4 格式
    → summary_6.csv/.md     drop / retention / I
    → figures/fig_bench_both.png
    → figures/fig_bench_qk_pv_both.png
```

`path="both"` 时 injector 为 qK、pV 各持一个 generator；payload 分路名仍是 `qK` / `pV`，所以与 EXP4 分路 **matched**。

---

## 5. 产物

输出目录：`experiments/EXP6/results_bench/`

```text
results_bench/
  shards/single/trials.jsonl
  summary_bench.csv / .md
  summary_6.csv / .md
  figures/fig_bench_both.{png,pdf}
  figures/fig_bench_qk_pv_both.{png,pdf}
  logs/both_gpu1.log
  DONE
```

jsonl 关键字段：`path`（clean|both）、`target_ber`、`correct`、`pred`、`qk_fault_bits`、`pv_fault_bits`、`prefill_fault_bits`、`nan_count`。

---

## 6. 运行步骤

必须 tmux（LeoFS 会掐 Cursor 后台长任务）。两张 GPU 若已被占用，不要强行挤占。

```bash
cd /opt/data/data/kv-cache-fault-injection
conda activate vllm0.8.5

# Stage 0：无 GPU，验证 both 与分路 RNG 对齐、BER=0 不翻转
python experiments/EXP6/run_exp6.py --stage0

# 全量 750 trials（约数小时）。优先 GPU 1。
CUDA_VISIBLE_DEVICES=1 GPU_MEM=0.90 tmux new-session -d -s exp6 \
  'bash experiments/EXP6/run_exp6.sh'

# 中断后续跑
python experiments/EXP6/run_exp6.py --resume --out-dir experiments/EXP6/results_bench

# 只汇总 + 出图
python experiments/EXP6/run_exp6.py --aggregate-only --out-dir experiments/EXP6/results_bench
python experiments/EXP6/plot_exp6.py
```

冒烟（可选，`--limit 2`）：确认 both 行上 `qk_fault_bits` 与 `pv_fault_bits` 在 \(10^{-6}\) 附近都非零。

---

## 7. 明确不做

- 不打 KV 存储（那是 EXP5）。
- 不跑 qK、pV 不同 BER 的 2D 网格。
- 不跑 \(10^{-4}\)（EXP4 已触底）。
- 不改 vLLM 源码。
- 不覆盖 `experiments/EXP5/results_*` 或 `experiments/EXP4/results_bench_cot/`。
