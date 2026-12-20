"""Load CommonsenseQA, HellaSwag, and MMLU into frozen sample lists."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .prompts import (
    LETTERS_4,
    LETTERS_5,
    PreparedSample,
    commonsense_qa_prompt,
    hellaswag_context,
    letter_candidates,
    mmlu_example,
    mmlu_prompt,
)
from .rng import stable_u64

MMLU_SUBJECTS = [
    "abstract_algebra",
    "anatomy",
    "astronomy",
    "business_ethics",
    "clinical_knowledge",
    "college_biology",
    "college_chemistry",
    "college_computer_science",
    "college_mathematics",
    "college_medicine",
    "college_physics",
    "computer_security",
    "conceptual_physics",
    "econometrics",
    "electrical_engineering",
    "elementary_mathematics",
    "formal_logic",
    "global_facts",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_computer_science",
    "high_school_european_history",
    "high_school_geography",
    "high_school_government_and_politics",
    "high_school_macroeconomics",
    "high_school_mathematics",
    "high_school_microeconomics",
    "high_school_physics",
    "high_school_psychology",
    "high_school_statistics",
    "high_school_us_history",
    "high_school_world_history",
    "human_aging",
    "human_sexuality",
    "international_law",
    "jurisprudence",
    "logical_fallacies",
    "machine_learning",
    "management",
    "marketing",
    "medical_genetics",
    "miscellaneous",
    "moral_disputes",
    "moral_scenarios",
    "nutrition",
    "philosophy",
    "prehistory",
    "professional_accounting",
    "professional_law",
    "professional_medicine",
    "professional_psychology",
    "public_relations",
    "security_studies",
    "sociology",
    "us_foreign_policy",
    "virology",
    "world_religions",
]


def _stable_subject_salt(subject: str) -> int:
    return int(stable_u64("mmlu-subject", subject) % 10007)


def configure_hf_home(cfg: dict[str, Any]) -> None:
    import os

    hf_home = cfg.get("data", {}).get("hf_home")
    if hf_home:
        os.environ["HF_HOME"] = str(hf_home)
        os.environ.setdefault("HF_DATASETS_CACHE", str(Path(hf_home) / "datasets"))


def _load_hf(path: str, name: str | None, split: str, cache_dir: str | None):
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": split}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if name:
        return load_dataset(path, name, **kwargs)
    return load_dataset(path, **kwargs)


def _cache_dir(cfg: dict[str, Any]) -> str | None:
    hf_home = cfg.get("data", {}).get("hf_home")
    if not hf_home:
        return None
    return str(Path(hf_home) / "datasets")


def _subsample(samples: list[PreparedSample], n: int | None, seed: int) -> list[PreparedSample]:
    if n is None or n < 0 or n >= len(samples):
        return samples
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    idx = rng.choice(len(samples), size=int(n), replace=False)
    idx.sort()
    return [samples[int(i)] for i in idx.tolist()]


def _with_index(samples: list[PreparedSample]) -> list[PreparedSample]:
    out = []
    for i, s in enumerate(samples):
        extra = dict(s.extra or {})
        extra["stable_index"] = i
        out.append(
            PreparedSample(
                benchmark=s.benchmark,
                sample_id=s.sample_id,
                subject=s.subject,
                prompt=s.prompt,
                candidates=list(s.candidates),
                label_index=int(s.label_index),
                random_guess=float(s.random_guess),
                extra=extra,
            )
        )
    return out


def build_commonsense_qa(cfg: dict[str, Any], *, smoke: bool) -> list[PreparedSample]:
    spec = cfg.get("benchmarks", {}).get("commonsense_qa", {})
    split = str(spec.get("split", "validation"))
    ds = _load_hf("tau/commonsense_qa", None, split, _cache_dir(cfg))
    samples: list[PreparedSample] = []
    letters = LETTERS_5
    for row in ds:
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        order = [texts[labels.index(let)] for let in letters]
        key = str(row["answerKey"]).strip()
        label_index = letters.index(key)
        sid = str(row.get("id", f"csqa-{len(samples)}"))
        samples.append(
            PreparedSample(
                benchmark="commonsense_qa",
                sample_id=sid,
                subject=str(row.get("question_concept", "")),
                prompt=commonsense_qa_prompt(str(row["question"]), order),
                candidates=letter_candidates(letters),
                label_index=label_index,
                random_guess=0.20,
            )
        )
    n = 8 if smoke else spec.get("samples", "all")
    n_keep = None if n in ("all", None) else int(n)
    if smoke:
        n_keep = int(spec.get("smoke_samples", 8))
    return _with_index(_subsample(samples, n_keep, int(cfg.get("manifest_seed", 17))))


def build_hellaswag(cfg: dict[str, Any], *, smoke: bool) -> list[PreparedSample]:
    spec = cfg.get("benchmarks", {}).get("hellaswag", {})
    split = str(spec.get("split", "validation"))
    ds = _load_hf("Rowan/hellaswag", None, split, _cache_dir(cfg))
    samples: list[PreparedSample] = []
    for row_index, row in enumerate(ds):
        endings = [str(x) for x in row["endings"]]
        label = int(row["label"])
        # HellaSwag's ``ind`` is not unique in the dataset (e.g. 37716 and
        # 43845 each map to two distinct questions).  Append the row index so
        # sample_id is globally unique and no distinct question is dropped by
        # resume/dedup logic keyed on sample_id.
        sid = str(row.get("ind", row_index))
        samples.append(
            PreparedSample(
                benchmark="hellaswag",
                sample_id=f"hellaswag-{sid}-{row_index}",
                subject=str(row.get("activity_label", "")),
                prompt=hellaswag_context(str(row["ctx"]), str(row.get("ctx_b", "") or "")),
                candidates=endings,
                label_index=label,
                random_guess=0.25,
                extra={"ind": sid, "row_index": row_index},
            )
        )
    n = spec.get("samples", 1000)
    n_keep = int(spec.get("smoke_samples", 8)) if smoke else (None if n in ("all", None) else int(n))
    return _with_index(_subsample(samples, n_keep, int(cfg.get("manifest_seed", 17))))


def build_mmlu(cfg: dict[str, Any], *, smoke: bool) -> list[PreparedSample]:
    spec = cfg.get("benchmarks", {}).get("mmlu", {})
    split = str(spec.get("split", "test"))
    shots = int(spec.get("shots", 5))
    per_subject = spec.get("samples_per_subject", 20)
    if smoke:
        per_subject = int(spec.get("smoke_samples_per_subject", 1))
        subjects = MMLU_SUBJECTS[:8]
    else:
        subjects = list(MMLU_SUBJECTS)
        per_subject = None if per_subject in ("all", None) else int(per_subject)

    cache = _cache_dir(cfg)
    samples: list[PreparedSample] = []
    seed = int(cfg.get("manifest_seed", 17))
    for subject in subjects:
        test = _load_hf("cais/mmlu", subject, split, cache)
        fewshots: list[str] = []
        if shots > 0:
            dev = _load_hf("cais/mmlu", subject, "dev", cache)
            for i, row in enumerate(dev):
                if i >= shots:
                    break
                ans = int(row["answer"])
                fewshots.append(
                    mmlu_example(str(row["question"]), list(row["choices"]), LETTERS_4[ans])
                )
        subject_rows: list[PreparedSample] = []
        for j, row in enumerate(test):
            choices = [str(x) for x in row["choices"]]
            subject_rows.append(
                PreparedSample(
                    benchmark="mmlu",
                    sample_id=f"mmlu-{subject}-{j}",
                    subject=subject,
                    prompt=mmlu_prompt(str(row["question"]), choices, fewshots),
                    candidates=letter_candidates(LETTERS_4),
                    label_index=int(row["answer"]),
                    random_guess=0.25,
                    extra={"subject": subject},
                )
            )
        samples.extend(_subsample(subject_rows, per_subject, seed + _stable_subject_salt(subject)))
    return _with_index(samples)


BUILDERS = {
    "commonsense_qa": build_commonsense_qa,
    "hellaswag": build_hellaswag,
    "mmlu": build_mmlu,
}


def build_benchmark(name: str, cfg: dict[str, Any], *, smoke: bool) -> list[PreparedSample]:
    configure_hf_home(cfg)
    if name not in BUILDERS:
        raise KeyError(f"unknown benchmark {name}")
    return BUILDERS[name](cfg, smoke=smoke)


def sample_to_dict(sample: PreparedSample) -> dict[str, Any]:
    return {
        "benchmark": sample.benchmark,
        "sample_id": sample.sample_id,
        "subject": sample.subject,
        "prompt": sample.prompt,
        "candidates": sample.candidates,
        "label_index": sample.label_index,
        "random_guess": sample.random_guess,
        "extra": sample.extra or {},
    }


def sample_from_dict(obj: dict[str, Any]) -> PreparedSample:
    return PreparedSample(
        benchmark=str(obj["benchmark"]),
        sample_id=str(obj["sample_id"]),
        subject=str(obj.get("subject", "")),
        prompt=str(obj["prompt"]),
        candidates=list(obj["candidates"]),
        label_index=int(obj["label_index"]),
        random_guess=float(obj["random_guess"]),
        extra=dict(obj.get("extra") or {}),
    )


def validate_unique_sample_ids(samples: list[PreparedSample], name: str) -> None:
    seen: set[str] = set()
    for s in samples:
        sid = str(s.sample_id)
        if not sid:
            raise ValueError(f"empty sample_id in {name}")
        if sid in seen:
            raise ValueError(f"duplicate sample_id in {name}: {sid}")
        seen.add(sid)


def save_manifests(built: dict[str, list[PreparedSample]], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, samples in built.items():
        validate_unique_sample_ids(samples, name)
        path = folder / f"{name}_samples.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(sample_to_dict(s), ensure_ascii=False) + "\n")
        csv_path = folder / f"{name}_samples.csv"
        with csv_path.open("w", encoding="utf-8") as f:
            f.write("sample_id,subject,label_index,n_candidates,prompt_chars\n")
            for s in samples:
                f.write(
                    f"{s.sample_id},{s.subject.replace(',', ' ')},{s.label_index},"
                    f"{len(s.candidates)},{len(s.prompt)}\n"
                )


def load_prepared(folder: Path, name: str) -> list[PreparedSample] | None:
    path = folder / f"{name}_samples.jsonl"
    if not path.exists():
        return None
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(sample_from_dict(json.loads(line)))
    return out
