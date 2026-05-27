# Problem Definition

## Research Question

How can we analyze which parts of a long-context language model attention pattern matter for retrieval or reasoning without materializing the full quadratic attention tensor?

## Why It Matters

Long-context models can process thousands to millions of tokens, but storing every attention interaction across layers and heads quickly becomes infeasible. A useful interpretability tool must expose salient long-range interactions while remaining small enough to run on ordinary research GPUs.

## Success Criteria

A successful system should identify attention connections that agree with a dense attention reference, preserve the model's relevant attention outputs or retrieval behavior, and discard most possible token interactions. The evaluation should measure both usefulness of the retained structure and the pruning/memory constraint.
