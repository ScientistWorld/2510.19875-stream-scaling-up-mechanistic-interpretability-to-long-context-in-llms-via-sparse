# Hardening run summary: job2_h100

## test (no STREAM run in this directory: unpaired)

| method | match rate | pruning | d_match vs stream [95% CI] | d_pruning vs stream [95% CI] | z (pruning) | note |
|---|---|---|---|---|---|---|
| exact_topk_nobudget | 1.000 | 0.960 | - | - | - |  |
| stream_causal_wide_pool_lse | 0.611 | 0.556 | - | - | - |  |
| stream_wide_pool | 0.597 | 0.546 | - | - | - |  |
| stream_causal_wide_pool | 0.569 | 0.514 | - | - | - |  |
| stream_pool | 0.556 | 0.505 | - | - | - |  |
| stream_refine_pool | 0.556 | 0.505 | - | - | - |  |
| stream_causal | 0.403 | 0.363 | - | - | - |  |

## train (no STREAM run in this directory: unpaired)

| method | match rate | pruning | d_match vs stream [95% CI] | d_pruning vs stream [95% CI] | z (pruning) | note |
|---|---|---|---|---|---|---|
| stream_causal_wide_pool_lse | 0.667 | 0.608 | - | - | - |  |
| stream_causal_wide_pool | 0.611 | 0.559 | - | - | - |  |
| stream_causal | 0.500 | 0.453 | - | - | - |  |
| stream_wide_pool | 0.444 | 0.404 | - | - | - |  |
| stream_pool | 0.444 | 0.402 | - | - | - |  |
| stream_refine_pool | 0.444 | 0.402 | - | - | - |  |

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

