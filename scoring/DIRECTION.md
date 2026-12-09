# Research Direction

## Research Problem

Long-context mechanistic interpretability needs to know which attention interactions matter, without paying the quadratic cost of materialising full attention maps. This benchmark frames that as budgeted sparse-attention selection. In every layer and head, choose a few key blocks per query block, after inspecting only a logarithmic number of block scores per query block, such that the model's retrieval behaviour is preserved.

## Core Contribution Being Tested

The paper's claim is that a dynamically selected, sub-quadratically searched subset of attention interactions (about 90% or more of interactions removed) is enough to preserve the model's behaviour on long-context retrieval. The gym measures both sides of that claim: behaviour preservation and pruning (the benefit), under the inspection budget and the retention cap (the constraint).

## Approach Scope

Within the scope are changes to how block interactions are chosen under the same budget, for example:

- how candidate blocks are explored and ranked;
- which oracle statistic is used, and how;
- how inspection budget or retained blocks are allocated across rows, heads and layers;
- how information is reused across heads, neighbouring query blocks or earlier layers of the same forward pass.

There is clear headroom. Exact selection without the budget preserves every test document, while the reference method preserves a little over half of them.

## Out of Bounds

- Exceeding or circumventing the oracle budget or the retention cap, for example by reading scores some other way.
- Recovering the document, the needle or the question position from anything other than the oracle (evaluator files, corpus, weights, process inspection).
- Changing the model, the dense prefix, the block size, the `k` range or the documents.
- Replacing attention selection with unrelated attribution methods (gradients, probing, activation patching), or turning the task into answer prediction.
