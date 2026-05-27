# Paper's Method

## Key Contribution

The paper introduces Sparse Tracing and its concrete algorithm STREAM, a hierarchical sparse attention tracing procedure for long-context mechanistic interpretability.

## Approach

STREAM adapts HiP attention for analysis. For each layer and attention head, it splits queries and keys into blocks, initializes `k` coarse key ranges per query block, recursively halves each range, scores valid branches by the maximum query-key dot product, and keeps the best branches. The causal attention mask is converted to block validity so invalid future-token branches receive `-inf` scores. The final sparse mask retains only the selected key blocks per query block.

The paper also uses a behavioral preservation rule: search for the smallest sparsity constant that preserves at least two consecutive output tokens compared with the original model. The first decoder layers are left dense because early attention is less sparse.

## Main Claims

The primary claim is that long-context attention interpretability can be made practical by retaining only a small, dynamically selected subset of attention interactions while preserving salient model behavior. Secondary claims are that the sparse masks expose thought anchors in reasoning traces, retain retrieval paths in needle-in-a-haystack tasks, and scale close to linear memory with near `T log T` time.
