# Overview

- **Paper ID:** 2510.19875
- **Title:** Stream: Scaling up Mechanistic Interpretability to Long Context in LLMs via Sparse Attention
- **Domain:** Mechanistic interpretability / long-context language models
- **TL;DR:** STREAM estimates sparse attention masks with hierarchical pruning, so that long-context attention paths can be inspected without storing quadratic attention tensors.

## Short Summary

The paper targets the memory bottleneck of attention-based interpretability for very long contexts. STREAM searches over query and key blocks to keep high-scoring causal attention regions for every head and layer, using a sub-quadratic number of score evaluations. The paper applies it to reasoning traces and to needle-in-a-haystack retrieval. It reports heavy pruning while preserving the relevant output behaviour and exposing interpretable paths.

## Key Results (paper)

- Reasoning traces of thousands of tokens: about 97-99% of links pruned while two output tokens are preserved.
- Needle-in-a-haystack: about 90-96% of interactions pruned while critical retrieval paths are kept.
- Memory scales linearly and runtime roughly as `T log T`.

## This Gym

The gym packages the needle-in-a-haystack behaviour-preservation claim on Qwen2.5-1.5B-Instruct:

- 2k, 4k and 8k-token essay documents with a mid-document question;
- 32-token blocks, with the first 3 layers dense;
- the paper's two-token preservation rule;
- a search over the sparsity constant `k`, capped at `n_blocks / 16`.

A method only sees block scores through an oracle with a logarithmic per-row lookup budget. The evaluator runs the model with the method's masks and recomputes every scored number.

On the held-out test set (72 documents, H200), the reproduced STREAM preserves the needle digits on 55.6% of documents. When it preserves them it does so at about 91% pruning, so `behavior_pruning_fraction` is 0.505. The recency, sink-plus-recency and random baselines score 0 to 0.03. Exact block selection without the lookup budget preserves every document, so there is substantial headroom for better budgeted selection.
