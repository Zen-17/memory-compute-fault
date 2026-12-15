"""Prompt templates for CommonsenseQA, HellaSwag, and MMLU."""

from __future__ import annotations

from dataclasses import dataclass, field


LETTERS_5 = ["A", "B", "C", "D", "E"]
LETTERS_4 = ["A", "B", "C", "D"]


@dataclass(frozen=True)
class PreparedSample:
    benchmark: str
    sample_id: str
    subject: str
    prompt: str
    candidates: list[str]
    label_index: int
    random_guess: float
    extra: dict = field(default_factory=dict)


def choice_block(choices: list[str], letters: list[str]) -> str:
    if len(choices) != len(letters):
        raise ValueError(f"expected {len(letters)} choices, got {len(choices)}")
    return "\n".join(f"{let}. {text}" for let, text in zip(letters, choices))


def commonsense_qa_prompt(question: str, choices: list[str]) -> str:
    return f"{question}\n{choice_block(choices, LETTERS_5)}\nAnswer:"


def mmlu_example(question: str, choices: list[str], answer_letter: str) -> str:
    return f"Question: {question}\n{choice_block(choices, LETTERS_4)}\nAnswer: {answer_letter}"


def mmlu_prompt(question: str, choices: list[str], fewshots: list[str]) -> str:
    body = f"Question: {question}\n{choice_block(choices, LETTERS_4)}\nAnswer:"
    if fewshots:
        return "\n\n".join(list(fewshots) + [body])
    return body


def letter_candidates(letters: list[str]) -> list[str]:
    return [f" {let}" for let in letters]


def hellaswag_context(ctx: str, ctx_b: str | None = None) -> str:
    ctx = ctx.rstrip()
    extra = (ctx_b or "").strip()
    if extra:
        if ctx and not ctx.endswith(" "):
            ctx = ctx + " "
        ctx = ctx + extra
    if ctx and not ctx.endswith(" "):
        ctx = ctx + " "
    return ctx
