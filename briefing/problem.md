# Problem Definition

## Research Question

Can we find, for every attention head and layer of a long-context language model, a small set of attention interactions that is enough to preserve the model's behaviour, without ever looking at (or storing) the full quadratic attention pattern?

## Why It Matters

Attention-based interpretability tools usually materialise full attention maps, whose size grows quadratically with context length and quickly becomes infeasible for thousands of tokens across every head and layer. A practical tool has to pick out the salient long-range interactions while inspecting only a small, sub-quadratic number of candidate interactions, and the retained interactions must be faithful: running the model with only them should reproduce what the full model does.

## Setting in This Benchmark

- Model: Qwen2.5-1.5B-Instruct (28 layers, 12 query heads, 2 key/value heads). The first 3 layers stay dense; every later layer is sparsified.
- Granularity: blocks of 32 tokens. In each sparse layer, a method chooses, for every head and query block, which key blocks that query block may attend to.
- Task: needle-in-a-haystack retrieval in long essay text (about 2k, 4k and 8k tokens). A 7-digit "special magic number" is hidden somewhere in the text, the question comes later in the document, and the answer is followed by more text. The behaviour to preserve is the model's prediction of the first two digits of the answer.
- Information budget: a method cannot see tokens, hidden states, queries or keys. It may only request block-level attention scores from an oracle, and the number of distinct block pairs it may reveal per (head, query block) is capped at a logarithmic-depth budget that scales with the sparsity constant `k`.

## Success Criteria

A good method preserves the retrieval behaviour on as many documents as possible while keeping as few interactions as possible, and it does so within the oracle budget and the retention cap (at most `k` key blocks per query block on average per head). Preserving behaviour by keeping (or inspecting) nearly everything does not count: budget or retention violations fail the run.
