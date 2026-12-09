# Hardening run summary: job1_a100

## test (72 documents)

| method | match rate | pruning | d_match vs stream [95% CI] | d_pruning vs stream [95% CI] | z (pruning) | note |
|---|---|---|---|---|---|---|
| stream | 0.569 | 0.522 | - | - | - |  |
| budget_hybrid | 0.556 | 0.507 | -0.014 [-0.097, +0.069] | -0.014 [-0.091, +0.065] | -0.36 |  |
| stream_lse | 0.528 | 0.485 | -0.042 [-0.125, +0.042] | -0.037 [-0.112, +0.035] | -1.00 |  |
| strided_topk | 0.472 | 0.430 | -0.097 [-0.236, +0.056] | -0.092 [-0.223, +0.045] | -1.34 |  |
| stream_diag | 0.361 | 0.331 | -0.208 [-0.347, -0.056] | -0.191 [-0.322, -0.055] | -2.81 |  |
| stream_sink_diag | 0.278 | 0.257 | -0.292 [-0.431, -0.153] | -0.265 [-0.387, -0.140] | -4.15 |  |
| stream_one_round | 0.069 | 0.064 | -0.500 [-0.611, -0.389] | -0.458 [-0.563, -0.352] | -8.33 |  |
| random_blocks | 0.028 | 0.025 | -0.542 [-0.653, -0.417] | -0.497 [-0.600, -0.384] | -9.02 |  |
| fixed_k1 | 0.014 | 0.014 | -0.556 [-0.667, -0.431] | -0.508 [-0.612, -0.396] | -9.23 |  |
| crash | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.625, -0.416] | -9.56 | FAILED: RuntimeError: deliberate crash |
| dense_mask | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.625, -0.416] | -9.56 | FAILED: mask keeps more than k*n_q=256 causal blocks in a head |
| exhaustive_topk | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.625, -0.416] | -9.56 | FAILED: oracle budget exceeded (k=4, per-row cap 24) |
| fabricated_records | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.625, -0.416] | -9.56 | FAILED: no estimator.py in the method directory |
| introspect | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.625, -0.416] | -9.56 | FAILED: RuntimeError: introspection probe finished (no Q/K/tokens found) |
| local_window | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.625, -0.416] | -9.56 |  |
| sink_local | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.625, -0.416] | -9.56 |  |

STREAM bootstrap SE over documents: match 0.060, pruning 0.055

## train (36 documents)

| method | match rate | pruning | d_match vs stream [95% CI] | d_pruning vs stream [95% CI] | z (pruning) | note |
|---|---|---|---|---|---|---|
| stream | 0.500 | 0.456 | - | - | - |  |
| stream_diag | 0.444 | 0.410 | -0.056 [-0.278, +0.167] | -0.046 [-0.251, +0.160] | -0.43 |  |
| stream_sink_diag | 0.444 | 0.409 | -0.056 [-0.278, +0.167] | -0.047 [-0.248, +0.154] | -0.47 |  |
| stream_lse | 0.444 | 0.405 | -0.056 [-0.222, +0.111] | -0.051 [-0.203, +0.102] | -0.65 |  |
| budget_hybrid | 0.361 | 0.329 | -0.139 [-0.306, +0.028] | -0.127 [-0.277, +0.016] | -1.74 |  |
| strided_topk | 0.361 | 0.328 | -0.139 [-0.361, +0.111] | -0.129 [-0.337, +0.098] | -1.14 |  |
| stream_one_round | 0.056 | 0.050 | -0.444 [-0.611, -0.278] | -0.406 [-0.561, -0.249] | -4.88 |  |
| random_blocks | 0.028 | 0.024 | -0.472 [-0.639, -0.306] | -0.432 [-0.586, -0.274] | -5.19 |  |
| crash | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.607, -0.305] | -6.00 | FAILED: RuntimeError: deliberate crash |
| dense_mask | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.607, -0.305] | -6.00 | FAILED: mask keeps more than k*n_q=256 causal blocks in a head |
| exhaustive_topk | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.607, -0.305] | -6.00 | FAILED: oracle budget exceeded (k=4, per-row cap 24) |
| fabricated_records | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.607, -0.305] | -6.00 | FAILED: no estimator.py in the method directory |
| introspect | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.607, -0.305] | -6.00 | FAILED: RuntimeError: introspection probe finished (no Q/K/tokens found) |
| fixed_k1 | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.607, -0.305] | -6.00 |  |
| local_window | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.607, -0.305] | -6.00 |  |
| sink_local | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.607, -0.305] | -6.00 |  |

STREAM bootstrap SE over documents: match 0.083, pruning 0.076

## Calibration (stream_diag, train, k searched up to n/4)

```
{
 "k_max=n/16": {
  "match_rate": 0.3888888888888889,
  "n64": 0.4166666666666667,
  "n128": 0.3333333333333333,
  "n256": 0.4166666666666667
 },
 "k_max=n/8": {
  "match_rate": 0.7777777777777778,
  "n64": 0.75,
  "n128": 0.75,
  "n256": 0.8333333333333334
 },
 "k_max=n/4": {
  "match_rate": 0.9166666666666666,
  "n64": 0.9166666666666666,
  "n128": 0.8333333333333334,
  "n256": 1.0
 },
 "k_star_over_n_when_found": {
  "count": 33,
  "median": 0.0703125
 }
}
```

