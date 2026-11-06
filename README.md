# Stream: Scaling up Mechanistic Interpretability to Long Context in LLMs via Sparse Attention

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.19875"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.19875-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.19875](https://arxiv.org/abs/2510.19875) |
|:---|:---|
| **Domain** | Mechanistic interpretability / long-context language models |
| **TL;DR** | STREAM estimates sparse attention masks with hierarchical pruning so long-context attention paths can be inspected without storing quadratic attention tensors. |

## Summary

The paper targets the memory bottleneck of attention-based interpretability for very long contexts. STREAM searches over query/key blocks to retain high-scoring causal attention regions for every head and layer. The paper applies this to reasoning traces and needle-in-a-haystack retrieval, reporting heavy pruning while preserving relevant output behavior and exposing interpretable paths.

## Problem

How can we analyze which parts of a long-context language model attention pattern matter for retrieval or reasoning without materializing the full quadratic attention tensor?

## The paper's method

The paper introduces Sparse Tracing and its concrete algorithm STREAM, a hierarchical sparse attention tracing procedure for long-context mechanistic interpretability.

## Key results of the paper

- Reasoning traces at thousands of tokens prune about 97-99% of links while preserving two output tokens.
- Needle-in-a-haystack experiments prune about 90-96% of interactions and retain critical retrieval paths.
- Complexity measurements support linear memory scaling and approximately `T log T` runtime scaling.

## Run it

```bash
pip install sciworld
sw research 2510.19875 --mode innovate --agent claude-code
sw evaluate 2510.19875
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

