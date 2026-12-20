# memory-compute-fault · 统一 FP16 实验运行 README

本仓库最终只产出 **三张图**，全部在 **FP16** 口径下、同一批测试题上、用同一套评分实现完成：

| # | 实验 | 图（PNG + PDF） |
|---|---|---|
| 1 | 存储错误（KV 快照持久位翻转，unprotected） | `artifacts/<RUN_TAG>/EXP-memory-fault/figures/unprotected_accuracy_drop.png` |
| 2 | 计算错误（decode `qK+pV` 瞬时位翻转，unprotected） | `artifacts/<RUN_TAG>/EXP-compute-fault/figures/fig_bench_both.png` |
| 3 | 协同错误（存储 × 计算 3×3 网格，unprotected） | `artifacts/<RUN_TAG>/EXP-joint-fault/figures/joint_accuracy_heatmap.png` |

三者共用一份 canonical manifest、5 个 realization、同一评分函数；旧 BF16 / vLLM / EXP4 结果与旧 `artifacts/full`、`results_bench/` 仅作历史保留，**不再用于论文**。

> 所有真实运行均在 GPU 服务器完成。不要在本地笔记本跑评测或安装依赖。

---

## 1. 固定实验口径（已冻结）

| 项 | 取值 |
|---|---|
| 模型 / 精度 | Qwen3-8B，HuggingFace `eager` attention，`torch.float16` |
| 样本 | 每个 benchmark **100 题**，共 300 题；三类实验、所有 realization 共用**完全相同**的 100 题 |
| 题池（修 `sample_id` 后） | CommonsenseQA 1221；HellaSwag **1000**（原 `ind` 冲突已用行号修复，不丢题）；MMLU 1140（57 学科 × 20） |
| 抽样 | 固定 `manifest_seed=17`，从题池无放回随机抽 100/benchmark，冻结为 canonical manifest |
| Realization | ids `1..5`；clean 固定 `rid=0`；`master_seed=17` |
| 保护方案 | 只跑 **unprotected**；不跑 ABFT / 任何保护（Clean 基线照常跑 1 次） |
| 存储 BER 网格 | `{0, 1e-7, 1e-6, 1e-5}`（0 即 Clean） |
| 计算 BER 网格 | `{0, 1e-7, 1e-6, 1e-5}`，仅 `path = both`（`qK+pV`） |
| 协同网格 | 3×3：`BER_S ∈ {0, 1e-7, 1e-6}` × `BER_C ∈ {0, 1e-7, 1e-6}` |
| 注入时刻 `t_inj` | 全部 `first_decode`（首 decode 步之前打 KV 快照）；不支持 `uniform`/中途注入 |
| 评分 | 与存储实验共用 `EXP-memory-fault/src/evaluate.py`：选项 log-likelihood；HellaSwag 按字节长度归一化 |
| 指标口径 | 任何非有限 logits 记 `numerical_failure` 并计为错；图中曲线为 5 个 realization 的 mean ± s.d. |

预期 eval 行数（每行 = 一个 sample × cell × realization）：

| 实验 | 每样本格数 | 行数 |
|---|---:|---:|
| 存储 | 1 clean + 3 BER × 5 seeds = 16 | **4,800** |
| 计算（both） | 1 clean + 3 BER × 5 seeds = 16 | **4,800** |
| 协同（3×3） | 1 clean + 8 cells × 5 seeds = 41 | **12,300** |
| 合计 | | **21,900** |

---

## 2. 服务器环境要求

1. 一台 Linux GPU 服务器，仓库完整放在同一目录（`EXP-memory-fault`、`EXP-compute-fault`、`EXP-joint-fault`、`viz`、`scripts` 同级；代码通过相对 `sys.path` 互相引用，**不要改目录名**）。
2. 一个已配置好的 conda/venv Python（建议 `export PY=/path/to/env/bin/python`），需有：
   `torch`（CUDA）、`transformers`、`accelerate`、`datasets`、`numpy`、`PyYAML`、`matplotlib`（绘图用 Agg 后端即可）。
   - 本仓库**不硬编码依赖版本号**：请使用你们已验证过的服务器环境；driver 会把该环境的 `pip freeze` 写入 `artifacts/<RUN_TAG>/environment.lock.txt`，并在各 `run_manifest.json` 记录版本与 GPU 名。
   - `transformers` 的 Qwen3 eager attention 接口必须与 `EXP-joint-fault/joint/compute_hook.py` 的 hook 兼容；driver 会在任何 eval 之前用真实 Qwen3-8B 跑 parity 检查，不通过会中止。
3. 模型权重与数据缓存位于服务器本地（可离线）：
   - 模型：默认 `/opt/data/data/CXY/PIM-ABFT-paper/data/models/Qwen3-8B`，可用 `MODEL_DIR` 覆盖（`local_files_only: true`）。
   - HF 数据缓存：默认 `/opt/data/data/CXY/PIM-ABFT-paper/data/hf-home`，可用 `PIM_HF_HOME` 覆盖；`canonical` 需要能加载 `tau/commonsense_qa`、`Rowan/hellaswag`、`cais/mmlu` 的本地缓存（或服务器可联网拉取）。
4. GPU：默认 4 卡同型号同镜像（`GPUS=0,1,2,3`）。**不同 GPU 型号/不同 CUDA、transformers 镜像混跑会破坏 FP16 逐位可复现性**，请让所有 shard 在同一环境运行。

---

## 3. 一键运行（推荐）

在服务器上进入仓库根目录：

```bash
cd /path/to/memory-compute-fault

export PY=/path/to/conda/envs/abft-fault/bin/python   # 必填：含 torch/transformers/datasets 等
export GPUS=0,1,2,3                                   # 物理 GPU 列表，默认 0,1,2,3
export RUN_TAG=20261217_result                        # 输出目录标签，默认 20261217_result
export MODEL_DIR=/path/to/Qwen3-8B                    # 可选：覆盖模型本地路径
export PIM_HF_HOME=/path/to/hf-home                   # 可选：覆盖 HF 数据缓存

bash scripts/run_unified_fp16.sh
```

建议放在 `tmux`/`nohup` 中运行并保留终端日志，例如：

```bash
tmux new-session -d -s unified_fp16 \
  "cd /path/to/memory-compute-fault && \
   PY=/path/to/env/bin/python GPUS=0,1,2,3 RUN_TAG=20261217_result \
   bash scripts/run_unified_fp16.sh > artifacts/20261217_result.driver.log 2>&1"
```

`RUN_TAG`、`MODEL_DIR`、`PIM_HF_HOME` 也可直接写进四个配置文件（把 `${VAR:-default}` 换成实际值）。**同一 `RUN_TAG` 不要修改配置再重跑**（见 §5 隔离规则）。

### driver 按顺序执行什么

1. `pip freeze` 写入 `artifacts/<RUN_TAG>/environment.lock.txt`。
2. 单测：`EXP-memory-fault/tests/run_all.py`、`EXP-joint-fault/tests/run_all.py`（CPU，需 torch）。
3. **真实模型 FP16 parity 检查**：`scripts/check_fp16_parity.py`——hook 安装且 `BER_C=0` 时，prefill 与首 decode logits 必须与原 HF eager 逐位一致；再验证 `BER_C=0.01` 确实产生翻转。**不通过立即退出**。
4. canonical manifest：`EXP-memory-fault/configs/manifest_fp16.yaml` → `artifacts/<RUN_TAG>/manifests/`（若已存在只校验哈希/唯一性/计数，不覆盖）。
5. 三个评测阶段，每个阶段按 `GPUS` 列表为每张卡启动一个 worker（`--gpu i --device 0 --n-gpus N`，通过 `CUDA_VISIBLE_DEVICES` 绑定物理卡）：
   - 存储：`EXP-memory-fault/configs/run_fp16.yaml`（`python -m src.experiment eval`）
   - 计算：`EXP-compute-fault/configs/run_fp16_both.yaml`（`python -m joint.experiment eval`，cwd=`EXP-joint-fault`）
   - 协同：`EXP-joint-fault/configs/run_fp16.yaml`（`python -m joint.experiment eval`）
6. 汇总 + 三张图：
   - 存储：`python -m src.experiment aggregate` + `plot`
   - 计算：`EXP-compute-fault/plot_fp16.py`
   - 协同：`python -m joint.experiment aggregate` + `plot`
7. 校验脚本：`scripts/verify_unified_fp16.py --tag <RUN_TAG>`（完整性 + 跨实验逐样本一致性）；通过后写顶层 `artifacts/<RUN_TAG>/run_manifest.json`，最后创建 `artifacts/<RUN_TAG>/DONE`。

---

## 4. 产物目录与如何判读

运行成功后目录如下：

```text
artifacts/<RUN_TAG>/
├── DONE                                   # 仅完整校验通过后才生成
├── environment.lock.txt                   # pip freeze 快照
├── run_manifest.json                      # 顶层验收记录（manifest、三实验根目录、行数、parity 检查数）
├── manifests/
│   ├── manifest_meta.json                 # counts=100/100/100, seed=17, 每题文件 sha256
│   ├── commonsense_qa_samples.jsonl / .csv
│   ├── hellaswag_samples.jsonl / .csv
│   └── mmlu_samples.jsonl / .csv
├── EXP-memory-fault/
│   ├── run_manifest.json                  # 本实验 config+manifest 签名、环境、git
│   ├── raw/eval-gpu*.jsonl                # 原始逐行结果（.gitignore 忽略 **/raw/）
│   ├── aggregated/                        # accuracy_by_seed.csv/json, fault_summary.json
│   ├── figures/
│   │   ├── unprotected_accuracy_drop.png / .pdf
│   │   └── unprotected_plot_summary.csv
│   └── logs/
├── EXP-compute-fault/
│   ├── run_manifest.json
│   ├── raw/eval-gpu*.jsonl
│   ├── aggregated/summary_fp16.csv / .md
│   ├── figures/fig_bench_both.png / .pdf
│   └── logs/
└── EXP-joint-fault/
    ├── run_manifest.json
    ├── raw/eval-gpu*.jsonl
    ├── aggregated/summary_joint.csv / .json / .md
    ├── figures/joint_accuracy_heatmap.png / .pdf
    └── logs/
```

- **每张图仅对应上表三张**；旧的三联图、qK/pV 三栏图、3D 图、interaction heatmap 不再生成。
- 产物文件里 `EXP-*/raw/` 被 `.gitignore` 的 `**/raw/` 规则忽略；若需入库/备份，请在服务器另行归档（例如打包到对象存储），不要把 raw 悄悄混进别处。
- `verify_unified_fp16.py` 校验项：
  1. manifest 哈希 / 唯一 id / 每 benchmark 行数 = 100；
  2. 三个实验的 `run_manifest.json` 签名与冻结 config + manifest 一致；
  3. 每个 `(benchmark, cell, path, realization)` 的样本集合恰好等于 manifest 的 100 题（重复/缺失/多余行直接失败）；
  4. 跨实验逐题一致性（`(prediction, correct, numerical_failure)` 完全相等）：
     - 协同 `(S=x, C=0)` == 存储 `(S=x)`，`x ∈ {1e-7, 1e-6}`；
     - 协同 `(S=0, C=y)` == 计算 `(both, C=y)`，`y ∈ {1e-7, 1e-6}`；
     - Clean 行三实验一致。
     说明：存储/计算的 `1e-5` 不存在于协同 3×3 网格，因此只做完整性校验、不做跨实验对比，这是口径设计而非漏检。

单独重跑校验（不重新评测）：

```bash
$PY scripts/verify_unified_fp16.py --tag 20261217_result
```

---

## 5. 隔离、续跑与重跑规则

1. **每次完整新实验用新的 `RUN_TAG`**（输出目录 `artifacts/<RUN_TAG>/` 完全独立）。已有 `DONE` 的 tag，driver 会直接拒绝重跑；需要重出时换新 tag。
2. **中途中断可原命令续跑**：同一 tag 下，各实验会用本目录 `raw/eval-*.jsonl` 的**全局 done 集合**跳过已完成 `(benchmark, sample_id, cell, realization)`；即使续跑时 GPU 数/分片变化也会正确跳过，不会写重复行（但正文结果以固定 `GPUS` 一次跑完最清晰）。
3. **配置不可变**：每个实验的 `run_manifest.json` 记录 config + manifest 哈希签名；同目录签名不同（改了 config、manifest、injector 版本）会直接 `RuntimeError` 拒绝混跑，必须先换新 `RUN_TAG`。
4. **manifest 冻结**：`manifests/` 存在且校验通过时，driver / eval / plot 只读不写；不要手工编辑 `manifest_meta.json` 或样本 jsonl。若 manifest 损坏，换新 `RUN_TAG` 重新生成（同 seed 会产生同一批 100 题）；只有明确要重建时才用 `python -m src.canonical --force`。
5. **不要复用旧目录**：`artifacts/full/`、`EXP-compute-fault/artifacts/fp16/`、`EXP-compute-fault/results_bench/` 都是历史/base 产物，不参与统一实验；新评测只读 `artifacts/<RUN_TAG>/`。

---

## 6. 单独调试/分步命令（可选）

仅在 driver 某一步失败、需要单独排查时使用；正常请直接跑 `scripts/run_unified_fp16.sh`。以下都假设已 `export RUN_TAG=...`（默认 `20261217_result`）。

```bash
# 1) 构建/校验 canonical manifest（幂等）
cd EXP-memory-fault
$PY -m src.canonical --config configs/manifest_fp16.yaml

# 2) 真实模型 parity（必须通过；失败不要继续）
cd ..
$PY scripts/check_fp16_parity.py --config EXP-joint-fault/configs/run_fp16.yaml

# 3) 单个 shard 调试（示例：4 卡中第 0 片；正常由 driver 为每个 GPU 启动）
cd EXP-memory-fault
$PY -m src.experiment eval --config configs/run_fp16.yaml --gpu 0 --device 0 --n-gpus 4

cd ../EXP-joint-fault
$PY -m joint.experiment eval --config ../EXP-compute-fault/configs/run_fp16_both.yaml --gpu 0 --device 0 --n-gpus 4
$PY -m joint.experiment eval --config configs/run_fp16.yaml --gpu 0 --device 0 --n-gpus 4

# 4) 汇总 + 出图（全部 eval 完成后）
cd ../EXP-memory-fault
$PY -m src.experiment aggregate --config configs/run_fp16.yaml
$PY -m src.experiment plot --config configs/run_fp16.yaml

cd ../EXP-joint-fault
$PY ../EXP-compute-fault/plot_fp16.py --config ../EXP-compute-fault/configs/run_fp16_both.yaml
$PY -m joint.experiment aggregate --config configs/run_fp16.yaml
$PY -m joint.experiment plot --config configs/run_fp16.yaml

# 5) 校验
cd ..
$PY scripts/verify_unified_fp16.py --tag "$RUN_TAG"
```

环境变量：`PY`、`GPUS`、`RUN_TAG`、`MODEL_DIR`、`PIM_HF_HOME`；driver 另支持 `SKIP_PARITY=1` 仅用于排障，**正式结果不要跳过 parity**。

---

## 7. 不要运行的历史遗留

以下属于旧 BF16 / EXP4 / 旧输出结构，**与本次统一 FP16 结果不兼容**，运行会报错或产出不可比结果：

- `EXP-compute-fault/run_exp6.py`、`plot_exp6.py`、`test_exp6.py`（已改成弃用提示）、`run_exp6.sh`、`config_fp16.yaml`、`scripts/run_fp16.sh`；
- `EXP-compute-fault/results_bench/`（BF16 vLLM 旧数据，图 `fig_bench_both.png` 为旧图）；
- `EXP-memory-fault/scripts/run_full.sh`、`run_eval.sh`；`EXP-joint-fault/scripts/run_full.sh`、`run_eval.sh`、`launch_tmux.sh`（均写旧 `artifacts/full` 或无签名覆盖）；
- `EXP-memory-fault/configs/formal.yaml`、`configs/debug.yaml` 等旧配置（`formal.yaml` 的 `uniform` 在单 token 候选评分下退化，未启用）。

统一入口只有：**`bash scripts/run_unified_fp16.sh`**。

---

## 8. 常见问题排查

| 现象 | 处理 |
|---|---|
| `PARITY FAILED` 或 `PARITY REQUIRES CUDA` | 不在 GPU 上，或 transformers 版本 eager attention 与 hook 不兼容。先修复/固定服务器镜像环境，再跑；不要改 `BER_C` 绕过。 |
| 启动即 `run directory ... already exists with a different signature` | 该 `RUN_TAG` 下配置/manifest 已变。保持配置不变继续续跑，或换新 `RUN_TAG` 重跑。 |
| `.../DONE exists: this run tag is already complete` | 该 tag 已完整跑完。看结果即可；要重跑换新 `RUN_TAG`。 |
| `canonical manifest directory missing/not verified` | 先跑 `python -m src.canonical --config configs/manifest_fp16.yaml`（在 `EXP-memory-fault` 下），或直接让 driver 执行。 |
| `manifest hash mismatch` / `duplicate sample_id` | manifest 被改坏或出现 ID 冲突；换新 `RUN_TAG` 重建，不要手工改 `manifest_meta.json`。 |
| `memory eval rows incomplete/inconsistent` / `grid eval rows incomplete` | 评测没有跑完或某 shard 失败。用原命令同 tag 续跑（会补缺失格），不要直接画图；画图脚本有意在缺格时报错。 |
| `CROSS-EXPERIMENT PARITY FAILED` | 同题同 realization 的存储/计算/协同结果不一致。常见原因：换了模型/精度/transformers 环境、混入旧 raw、或改了评分代码。检查日志与 `run_manifest.json`，不要发布这些图。 |
| `hf_home` / 数据集加载失败 | 设置 `PIM_HF_HOME` 指向服务器已有 HF 缓存（含 `tau/commonsense_qa`、`Rowan/hellaswag`、`cais/mmlu`），或确保服务器可联网下载。 |
| OOM / 显存不足 | 每个 shard 独立进程只占本卡显存；确认没有其他任务占用 `GPUS` 中的卡；不要用 `CUDA_VISIBLE_DEVICES` 手动再叠一层绑定。 |
| 结果图/CSV 想重新生成 | 只要 raw 完整且签名一致，重跑 §6 第 4–5 步即可，不需要重新评测。 |

---

## 9. 结果解读注意

- 每 benchmark 100 题、5 个 realization（同题配对）；图中误差棒是 realization 间 s.d.，不是对 100 题的 95% CI，**1–2 题（1–2pp）的差异不要过度解读**。
- 存储/计算网格到 `1e-5`，协同网格到 `1e-6`（3×3）——协同图更高 BER 已在/接近数值失败地板，跨三图比较时注意轴范围不同。
- `accuracy` 把 `numerical_failure` 计为错误；需要拆开看时用 `accuracy_by_seed.csv`、`summary_fp16.csv`、`summary_joint.csv` 中的 `numerical_failure_*`。
- 所有结果仅针对 `t_inj = first_decode`（首 decode 步快照注入），不是生成中途任意步注入。
