# Research Direction

## Research Problem

This benchmark studies long-context mechanistic interpretability for transformer attention. The question is how to expose behaviorally relevant attention paths without paying the quadratic storage cost of full attention maps.

## Core Contribution

The paper's contribution is compact tracing of attention interactions. Improvements should remain within attention-path discovery methods that produce compact, inspectable attention artifacts.

## Approach Scope

A scientist may change how attention interactions are selected, grouped, scored, and constrained, as long as the output remains a compact attention artifact evaluated against full attention structure and pruning constraints.

## Out of Bounds

- Replacing attention tracing with unrelated explanation methods such as gradient attribution, probing classifiers, or activation patching.
- Improving scores by using a different or larger model.
- Changing the benchmark into a pure retrieval accuracy task rather than evaluating compact attention artifacts.
