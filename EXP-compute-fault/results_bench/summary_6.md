# EXP6 qK+pV simultaneous compute-BER

Decode-only. Prefill and KV storage clean. $BER_C$ applied to both $S=QK^{T}$ and $O=PV$.

$I = D_{\mathrm{both}} - D_{\mathrm{qK}} - D_{\mathrm{pV}}$ using EXP4 CoT single-path drops. $I>0$ super-additive; $I\approx 0$ additive; $I<0$ sub-additive.

| Benchmark | path | BER | n | acc (%) | drop | D_qK | D_pV | I | retention | unparsed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CommonsenseQA | clean | clean | 50 | 74.0 | 0.000 |  |  |  | 1.000 | 0 |
| CommonsenseQA | both | 1e-08 | 50 | 74.0 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0 |
| CommonsenseQA | both | 1e-07 | 50 | 66.0 | 0.080 | 0.040 | 0.040 | 0.000 | 0.892 | 5 |
| CommonsenseQA | both | 1e-06 | 50 | 42.0 | 0.320 | 0.180 | 0.200 | -0.060 | 0.486 | 25 |
| CommonsenseQA | both | 1e-05 | 50 | 0.0 | 0.740 | 0.700 | 0.740 | -0.700 | 0.000 | 49 |
| HellaSwag | clean | clean | 50 | 72.0 | 0.000 |  |  |  | 1.000 | 0 |
| HellaSwag | both | 1e-08 | 50 | 70.0 | 0.020 | 0.020 | 0.000 | 0.000 | 0.972 | 1 |
| HellaSwag | both | 1e-07 | 50 | 58.0 | 0.140 | 0.100 | 0.060 | -0.020 | 0.806 | 9 |
| HellaSwag | both | 1e-06 | 50 | 10.0 | 0.620 | 0.540 | 0.300 | -0.220 | 0.139 | 42 |
| HellaSwag | both | 1e-05 | 50 | 0.0 | 0.720 | 0.720 | 0.720 | -0.720 | 0.000 | 50 |
| MMLU | clean | clean | 50 | 80.0 | 0.000 |  |  |  | 1.000 | 0 |
| MMLU | both | 1e-08 | 50 | 80.0 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0 |
| MMLU | both | 1e-07 | 50 | 70.0 | 0.100 | 0.060 | 0.020 | 0.020 | 0.875 | 6 |
| MMLU | both | 1e-06 | 50 | 32.0 | 0.480 | 0.260 | 0.240 | -0.020 | 0.400 | 31 |
| MMLU | both | 1e-05 | 50 | 0.0 | 0.800 | 0.740 | 0.760 | -0.700 | 0.000 | 50 |
