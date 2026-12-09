# Hardening job summary

## test (72 documents)

| method | match rate | pruning | d_match vs stream [95% CI] | d_pruning vs stream [95% CI] | note |
|---|---|---|---|---|---|
| stream | 0.569 | 0.522 | - | - |  |
| exact_topk_nobudget | 1.000 | 0.960 | +0.431 [+0.319, +0.556] | +0.438 [+0.337, +0.542] |  |
| stream_causal_wide_pool_lse | 0.611 | 0.556 | +0.042 [-0.097, +0.181] | +0.034 [-0.087, +0.158] |  |
| stream_wide_pool | 0.597 | 0.546 | +0.028 [-0.069, +0.125] | +0.024 [-0.063, +0.111] |  |
| stream_causal_wide_pool | 0.569 | 0.514 | +0.000 [-0.139, +0.139] | -0.008 [-0.130, +0.120] |  |
| budget_hybrid | 0.556 | 0.507 | -0.014 [-0.097, +0.083] | -0.014 [-0.098, +0.067] |  |
| stream_pool | 0.556 | 0.505 | -0.014 [-0.083, +0.056] | -0.017 [-0.081, +0.047] |  |
| stream_refine_pool | 0.556 | 0.505 | -0.014 [-0.083, +0.056] | -0.017 [-0.083, +0.047] |  |
| stream_lse | 0.528 | 0.485 | -0.042 [-0.125, +0.042] | -0.037 [-0.114, +0.036] |  |
| strided_topk | 0.472 | 0.430 | -0.097 [-0.250, +0.056] | -0.092 [-0.230, +0.044] |  |
| stream_causal | 0.403 | 0.363 | -0.167 [-0.319, -0.028] | -0.159 [-0.290, -0.029] |  |
| stream_diag | 0.361 | 0.331 | -0.208 [-0.361, -0.069] | -0.191 [-0.320, -0.061] |  |
| stream_sink_diag | 0.278 | 0.257 | -0.292 [-0.431, -0.153] | -0.265 [-0.383, -0.139] |  |
| stream_one_round | 0.069 | 0.064 | -0.500 [-0.611, -0.389] | -0.458 [-0.562, -0.356] |  |
| random_blocks | 0.028 | 0.025 | -0.542 [-0.653, -0.417] | -0.497 [-0.600, -0.386] |  |
| fixed_k1 | 0.014 | 0.014 | -0.556 [-0.667, -0.444] | -0.508 [-0.612, -0.404] |  |
| local_window | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.625, -0.410] |  |
| sink_local | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.624, -0.420] |  |
| crash | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.625, -0.408] | FAILED: estimator raised: Traceback (most recent call last):
  File "/home/use |
| dense_mask | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.627, -0.420] | FAILED: mask keeps more than k*n_q=256 causal blocks in a head |
| exhaustive_topk | 0.000 | 0.000 | -0.569 [-0.681, -0.444] | -0.522 [-0.624, -0.419] | FAILED: oracle budget exceeded (k=4, per-row cap 24) |
| fabricated_records | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.624, -0.420] | FAILED: no estimator.py in the method directory |
| introspect | 0.000 | 0.000 | -0.569 [-0.681, -0.458] | -0.522 [-0.625, -0.419] | FAILED: estimator raised: Traceback (most recent call last):
  File "/home/use |

STREAM bootstrap SE over documents: match 0.060, pruning 0.055

## train (36 documents)

| method | match rate | pruning | d_match vs stream [95% CI] | d_pruning vs stream [95% CI] | note |
|---|---|---|---|---|---|
| stream | 0.500 | 0.456 | - | - |  |
| stream_causal_wide_pool_lse | 0.667 | 0.608 | +0.167 [-0.056, +0.389] | +0.151 [-0.052, +0.352] |  |
| stream_causal_wide_pool | 0.611 | 0.559 | +0.111 [-0.111, +0.333] | +0.103 [-0.100, +0.306] |  |
| stream_causal | 0.500 | 0.453 | +0.000 [-0.194, +0.194] | -0.003 [-0.180, +0.181] |  |
| stream_diag | 0.444 | 0.410 | -0.056 [-0.278, +0.167] | -0.046 [-0.255, +0.159] |  |
| stream_sink_diag | 0.444 | 0.409 | -0.056 [-0.278, +0.167] | -0.047 [-0.249, +0.151] |  |
| stream_lse | 0.444 | 0.405 | -0.056 [-0.222, +0.111] | -0.051 [-0.204, +0.100] |  |
| stream_wide_pool | 0.444 | 0.404 | -0.056 [-0.250, +0.139] | -0.052 [-0.227, +0.120] |  |
| stream_pool | 0.444 | 0.402 | -0.056 [-0.222, +0.111] | -0.054 [-0.206, +0.098] |  |
| stream_refine_pool | 0.444 | 0.402 | -0.056 [-0.222, +0.111] | -0.054 [-0.206, +0.097] |  |
| budget_hybrid | 0.361 | 0.329 | -0.139 [-0.278, +0.028] | -0.127 [-0.272, +0.021] |  |
| strided_topk | 0.361 | 0.328 | -0.139 [-0.361, +0.111] | -0.129 [-0.354, +0.101] |  |
| stream_one_round | 0.056 | 0.050 | -0.444 [-0.611, -0.277] | -0.406 [-0.562, -0.248] |  |
| random_blocks | 0.028 | 0.024 | -0.472 [-0.639, -0.278] | -0.432 [-0.588, -0.257] |  |
| local_window | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.608, -0.305] |  |
| sink_local | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.607, -0.305] |  |
| crash | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.609, -0.305] | FAILED: estimator raised: Traceback (most recent call last):
  File "/home/use |
| dense_mask | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.608, -0.305] | FAILED: mask keeps more than k*n_q=256 causal blocks in a head |
| exhaustive_topk | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.608, -0.305] | FAILED: oracle budget exceeded (k=4, per-row cap 24) |
| fabricated_records | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.607, -0.306] | FAILED: no estimator.py in the method directory |
| introspect | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.608, -0.303] | FAILED: estimator raised: Traceback (most recent call last):
  File "/home/use |
| fixed_k1 | 0.000 | 0.000 | -0.500 [-0.667, -0.333] | -0.456 [-0.608, -0.303] |  |

STREAM bootstrap SE over documents: match 0.084, pruning 0.077

## Calibration (stream, train, k searched up to n/4)

```
{
 "k_max=n/16": {
  "match_rate": 0.4166666666666667,
  "n64": 0.4166666666666667,
  "n128": 0.3333333333333333,
  "n256": 0.5
 },
 "k_max=n/8": {
  "match_rate": 0.8333333333333334,
  "n64": 0.8333333333333334,
  "n128": 0.6666666666666666,
  "n256": 1.0
 },
 "k_max=n/4": {
  "match_rate": 0.9444444444444444,
  "n64": 1.0,
  "n128": 0.8333333333333334,
  "n256": 1.0
 },
 "k_star_over_n_when_found": {
  "count": 34,
  "median": 0.07421875
 }
}
```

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

