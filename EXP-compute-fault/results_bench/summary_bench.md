# EXP4 compute-BER benchmark accuracy

Wilson 95% CI. Decode-only qK / pV faults; prefill and KV storage clean.

| Benchmark | path | BER | n | acc (%) | 95% CI | unparsed |
|---|---|---|---:|---:|---|---:|
| CommonsenseQA | both | 1e-08 | 50 | 74.0 | [60.4, 84.1] | 0 |
| CommonsenseQA | both | 1e-07 | 50 | 66.0 | [52.2, 77.6] | 5 |
| CommonsenseQA | both | 1e-06 | 50 | 42.0 | [29.4, 55.8] | 25 |
| CommonsenseQA | both | 1e-05 | 50 | 0.0 | [0.0, 7.1] | 49 |
| CommonsenseQA | clean | clean | 50 | 74.0 | [60.4, 84.1] | 0 |
| HellaSwag | both | 1e-08 | 50 | 70.0 | [56.2, 80.9] | 1 |
| HellaSwag | both | 1e-07 | 50 | 58.0 | [44.2, 70.6] | 9 |
| HellaSwag | both | 1e-06 | 50 | 10.0 | [4.3, 21.4] | 42 |
| HellaSwag | both | 1e-05 | 50 | 0.0 | [0.0, 7.1] | 50 |
| HellaSwag | clean | clean | 50 | 72.0 | [58.3, 82.5] | 0 |
| MMLU | both | 1e-08 | 50 | 80.0 | [67.0, 88.8] | 0 |
| MMLU | both | 1e-07 | 50 | 70.0 | [56.2, 80.9] | 6 |
| MMLU | both | 1e-06 | 50 | 32.0 | [20.8, 45.8] | 31 |
| MMLU | both | 1e-05 | 50 | 0.0 | [0.0, 7.1] | 50 |
| MMLU | clean | clean | 50 | 80.0 | [67.0, 88.8] | 0 |
