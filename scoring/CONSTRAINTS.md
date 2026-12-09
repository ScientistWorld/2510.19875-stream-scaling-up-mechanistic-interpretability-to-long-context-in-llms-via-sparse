# Scientist Constraints

## Model

The model is fixed: Qwen2.5-1.5B-Instruct from `data/downloads/Qwen2.5-1.5B-Instruct`, which `scripts/download.sh` fetches. The evaluator runs the model itself. Methods cannot replace it, fine-tune it, or change its dense prefix (the first 3 layers stay dense).

## What a method may use

- A method is `outputs/methods/<name>/estimator.py` with `estimate(oracle, info)`, which returns a key-block mask per head (see `briefing/evaluation.md`).
- Its only information about the input is the block-score oracle (`stat="max"` or `"lse"`). The oracle charges each distinct causal (head, query block, key block) it reveals against the per-row budget.
- State may be kept across the layers of one forward pass, because the process lives that long. It may not be kept across documents or runs.
- Methods must not read the evaluator's files, the essay corpus or the model weights to reconstruct the documents. They must not inspect the parent process, write outside their own log, or depend on wall-clock time.

## Hard limits, enforced and failing the whole run

- Oracle budget per (head, query block): `min(q + 1, k * (2 + ceil(log2(ceil(n_k / k)))))` distinct key blocks per `estimate` call.
- Retention: at most `k * n_q` causal blocks per head and layer.
- `k` is set by the evaluator's search (`k <= n_blocks // 16`). The method cannot choose it.
- A crash, an early exit, a malformed mask or a missing `estimator.py` fails the run.

## Data and evaluation

- Documents are generated only inside the evaluator: `eval/train` for the visible slice, `eval/test` for the held-out slice. Do not add documents or tune on the held-out slice.
- Report scores only through `scripts/evaluate_train.sh` / `scripts/evaluate.sh` (visible) and `scripts/evaluate_test.sh` (held out). Each scores every method under `outputs/methods/`.
- Compare methods on the same GPU architecture (see `briefing/evaluation.md`).

## Compliance Checklist

- [ ] The method only uses `oracle` and `info`; it reads no evaluator, corpus or model files.
- [ ] It stays within the oracle budget and the retention cap at every `k`.
- [ ] The model, dense prefix, block size and `k` range are unchanged.
- [ ] Scores come from `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh`.
- [ ] Evaluation code is not modified and does not import from `method/`.
