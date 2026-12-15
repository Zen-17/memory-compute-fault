# Joint storage + compute BER (unprotected)

Storage: one-shot persistent FP16 XOR on KV at $t_{\mathrm{inj}}$.
Compute: transient FP16 XOR on decode $S=QK^{\top}$ and $O=PV$.
$I = D_{\mathrm{joint}} - D_S - D_C$. $I\approx 0$ additive; $I>0$ super-additive; $I<0$ overlap/floor.

| Benchmark | BER_S | BER_C | n | acc | drop | D_S | D_C | I | fail | SDC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CommonsenseQA | 0 | 0 | 1 | 0.0 | 0.000 | 0.000 | 0.000 |  | 0.0 | 0.0 |
| CommonsenseQA | 0 | 1e-03 | 1 | 0.0 | 0.000 | 0.000 | 0.000 |  | 100.0 | 0.0 |
| CommonsenseQA | 1e-03 | 0 | 1 | 0.0 | 0.000 | 0.000 | 0.000 |  | 100.0 | 0.0 |
| CommonsenseQA | 1e-03 | 1e-03 | 1 | 0.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.0 | 0.0 |
