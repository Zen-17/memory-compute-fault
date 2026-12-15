# Decode compute BER, IEEE FP16

Prefill and KV storage stay clean. Transient XOR on decode $S=QK^{\top}$ (qK)
and/or $O=PV$ (pV). Encoding is 1 sign + 5 exponent + 10 fraction.

| Benchmark | path | BER | n | acc (%) | drop | fail | qK bits | pV bits |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CommonsenseQA | clean | clean | 50 | 74.0 | 0.000 | 0.0 | 0.0 | 0.0 |
| CommonsenseQA | qK | 1e-07 | 50 | 74.0 | 0.000 | 0.0 | 0.5 | 0.0 |
| CommonsenseQA | qK | 1e-06 | 50 | 74.0 | 0.000 | 0.0 | 5.2 | 0.0 |
| CommonsenseQA | qK | 1e-05 | 50 | 70.0 | 0.040 | 6.0 | 46.2 | 0.0 |
| CommonsenseQA | pV | 1e-07 | 50 | 74.0 | 0.000 | 0.0 | 0.0 | 1.6 |
| CommonsenseQA | pV | 1e-06 | 50 | 70.0 | 0.040 | 2.0 | 0.0 | 14.0 |
| CommonsenseQA | pV | 1e-05 | 50 | 38.0 | 0.360 | 12.0 | 0.0 | 139.0 |
| CommonsenseQA | both | 1e-07 | 50 | 74.0 | 0.000 | 0.0 | 0.5 | 1.6 |
| CommonsenseQA | both | 1e-06 | 50 | 70.0 | 0.040 | 2.0 | 5.2 | 14.0 |
| CommonsenseQA | both | 1e-05 | 50 | 36.0 | 0.380 | 16.0 | 46.2 | 139.0 |
| HellaSwag | clean | clean | 50 | 66.0 | 0.000 | 0.0 | 0.0 | 0.0 |
| HellaSwag | qK | 1e-07 | 50 | 54.0 | 0.120 | 14.0 | 17.7 | 0.0 |
| HellaSwag | qK | 1e-06 | 50 | 22.0 | 0.440 | 56.0 | 183.3 | 0.0 |
| HellaSwag | qK | 1e-05 | 50 | 0.0 | 0.660 | 94.0 | 1840.7 | 0.0 |
| HellaSwag | pV | 1e-07 | 50 | 60.0 | 0.060 | 4.0 | 0.0 | 31.0 |
| HellaSwag | pV | 1e-06 | 50 | 24.0 | 0.420 | 42.0 | 0.0 | 298.7 |
| HellaSwag | pV | 1e-05 | 50 | 0.0 | 0.660 | 98.0 | 0.0 | 2999.0 |
| HellaSwag | both | 1e-07 | 50 | 48.0 | 0.180 | 18.0 | 17.7 | 31.0 |
| HellaSwag | both | 1e-06 | 50 | 6.0 | 0.600 | 74.0 | 183.3 | 298.7 |
| HellaSwag | both | 1e-05 | 50 | 0.0 | 0.660 | 100.0 | 1840.7 | 2999.0 |
| MMLU | clean | clean | 50 | 78.0 | 0.000 | 0.0 | 0.0 | 0.0 |
| MMLU | qK | 1e-07 | 50 | 78.0 | 0.000 | 0.0 | 5.4 | 0.0 |
| MMLU | qK | 1e-06 | 50 | 72.0 | 0.060 | 6.0 | 54.8 | 0.0 |
| MMLU | qK | 1e-05 | 50 | 38.0 | 0.400 | 54.0 | 535.9 | 0.0 |
| MMLU | pV | 1e-07 | 50 | 78.0 | 0.000 | 0.0 | 0.0 | 1.3 |
| MMLU | pV | 1e-06 | 50 | 72.0 | 0.060 | 0.0 | 0.0 | 12.0 |
| MMLU | pV | 1e-05 | 50 | 42.0 | 0.360 | 4.0 | 0.0 | 122.9 |
| MMLU | both | 1e-07 | 50 | 78.0 | 0.000 | 0.0 | 5.4 | 1.3 |
| MMLU | both | 1e-06 | 50 | 64.0 | 0.140 | 10.0 | 54.8 | 12.0 |
| MMLU | both | 1e-05 | 50 | 20.0 | 0.580 | 70.0 | 535.9 | 122.9 |
