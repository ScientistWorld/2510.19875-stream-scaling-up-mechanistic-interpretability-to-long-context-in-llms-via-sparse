"""Deterministic needle-in-a-haystack prompts for long-context attention tracing."""

from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass(frozen=True)
class NeedleExample:
    example_id: str
    prompt: str
    needle: str
    answer: str
    target_depth: float


FILLER_SENTENCES = [
    "The archive note describes a routine product review with no special identifiers.",
    "A monthly operations memo explains which dashboards were checked by the analyst.",
    "The project log records a meeting about timelines, dependencies, and handoffs.",
    "A short policy paragraph discusses ordinary travel planning and expense reports.",
    "The engineering diary summarizes harmless maintenance work for an internal tool.",
    "A research notebook paragraph compares several unrelated document summaries.",
]


def make_needle_example(context_repetitions: int, depth: float, seed: int = 0) -> NeedleExample:
    """Create a RULER-style single-needle retrieval prompt.

    The task is intentionally small enough for a smoke-test run but keeps the
    paper's core structure: a unique key-value fact is inserted into a long
    distractor context and the model is queried about the value.
    """

    rng = random.Random(seed)
    key = f"project-{rng.randrange(10_000, 99_999)}"
    answer = str(rng.randrange(100_000, 999_999))
    needle = f"One of the special magic numbers for {key} is: {answer}."
    fillers = [rng.choice(FILLER_SENTENCES) for _ in range(context_repetitions)]
    insert_at = max(0, min(len(fillers), int(round(depth * len(fillers)))))
    context_parts = fillers[:insert_at] + [needle] + fillers[insert_at:]
    context = "\n".join(context_parts)
    prompt = (
        "A special magic number is hidden within the following text. "
        "Memorize it because you will be quizzed afterwards.\n\n"
        f"{context}\n\n"
        f"What is the special magic number for {key}? "
        f"The special magic number for {key} is"
    )
    return NeedleExample(
        example_id=f"niah_rep{context_repetitions}_depth{int(depth * 100)}_seed{seed}",
        prompt=prompt,
        needle=needle,
        answer=answer,
        target_depth=depth,
    )


def default_examples() -> list[NeedleExample]:
    return [
        make_needle_example(context_repetitions=80, depth=0.50, seed=13),
        make_needle_example(context_repetitions=120, depth=0.75, seed=17),
    ]
