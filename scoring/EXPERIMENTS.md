# Experiment Overview

## niah_behavior_preservation

This experiment asks whether a budget-limited choice of attention interactions keeps enough of a long-context model's attention for the model to still retrieve a fact hidden far back in its context.

- **Behaviour checked:** the model must still predict the first two digits of a 7-digit "magic number" planted in a long essay (2k to 8k tokens).
- **Choices:** in every sparsified layer, the method decides which key blocks each query block keeps.
- **Benefit measured:** how often the behaviour survives (`two_token_match_rate`), and how much of the attention can be removed while it survives (`behavior_pruning_fraction`, the primary metric).
- **Constraints enforced:**
  - at most `k` key blocks per query block on average per head;
  - a logarithmic-depth budget of block-score lookups per query block;
  - no access to the model's internals beyond the score oracle.

  Breaking any constraint fails the run, which then gets the worst value for every metric. A method therefore cannot raise preservation by keeping, or looking at, nearly everything.

The held-out test documents, built from disjoint essays and different needles, are generated only inside the evaluator. The three baselines (recency window, sink plus recency, random blocks) preserve the behaviour on almost no documents. Exact block selection without the lookup budget preserves it on all of them. The useful range therefore lies between these two, under the budget.
