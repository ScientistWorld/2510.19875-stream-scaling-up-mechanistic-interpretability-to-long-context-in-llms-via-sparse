# Overview

- **Paper ID:** 2510.19875
- **Title:** Stream: Scaling up Mechanistic Interpretability to Long Context in LLMs via Sparse Attention
- **Domain:** Mechanistic interpretability / long-context language models
- **TL;DR:** STREAM estimates sparse attention masks with hierarchical pruning so long-context attention paths can be inspected without storing quadratic attention tensors.

## Short Summary

The paper targets the memory bottleneck of attention-based interpretability for very long contexts. STREAM searches over query/key blocks to retain high-scoring causal attention regions for every head and layer. The paper applies this to reasoning traces and needle-in-a-haystack retrieval, reporting heavy pruning while preserving relevant output behavior and exposing interpretable paths.

## Key Results

- Reasoning traces at thousands of tokens prune about 97-99% of links while preserving two output tokens.
- Needle-in-a-haystack experiments prune about 90-96% of interactions and retain critical retrieval paths.
- Complexity measurements support linear memory scaling and approximately `T log T` runtime scaling.
