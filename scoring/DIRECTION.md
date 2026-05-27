# Research Direction

## Research Problem

This benchmark studies long-context mechanistic interpretability for transformer attention. The question is how to expose behaviorally relevant attention paths without paying the quadratic storage cost of dense attention maps.

## Core Contribution

The paper's contribution is dynamic sparse tracing of attention interactions. Improvements should remain within attention-path discovery and sparse mask estimation for interpretability.

## Approach Scope

A scientist may change the sparse search strategy, branch scoring rule, block granularity, validity handling, or sparsity schedule, as long as the output remains a sparse attention artifact evaluated against dense attention structure and pruning constraints.

## Out of Bounds

- Replacing attention tracing with unrelated explanation methods such as gradient attribution, probing classifiers, or activation patching.
- Improving scores by using a different or larger model.
- Changing the benchmark into a pure retrieval accuracy task rather than evaluating sparse attention artifacts.
