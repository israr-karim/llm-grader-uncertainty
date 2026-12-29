"""Prompt building and score-token lookup. No model calls here, so it is testable."""

from __future__ import annotations

from pathlib import Path

from .data import Item

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "prompts" / "grader"
FIELDS = ("{task}", "{answer}", "{lo}", "{hi}")


def load_variants(min_variants: int = 4) -> dict[str, str]:
    """base.txt first, then the paraphrases in name order."""
    files = sorted(PROMPTS.glob("*.txt"), key=lambda p: (p.stem != "base", p.stem))
    variants = {p.stem: p.read_text() for p in files}
    if "base" not in variants:
        raise FileNotFoundError("prompts/grader/base.txt is missing")
    for name, t in variants.items():
        missing = [f for f in FIELDS if f not in t]
        if missing:
            raise ValueError(f"prompt {name} lacks {missing}")
    if len(variants) < min_variants:
        raise ValueError(f"need base + {min_variants - 1} paraphrases in prompts/grader/, found {len(variants)}")
    return variants


def build_prompt(template: str, item: Item) -> str:
    return (template.replace("{task}", item.task).replace("{answer}", item.answer)
            .replace("{lo}", str(item.lo)).replace("{hi}", str(item.hi)))


def score_token_ids(tok, lo: int, hi: int) -> dict[int, list[int]]:
    """Token ids that spell each score right after 'Score:' (with or without a space).
    Every score must have at least one single-token spelling, or the probe is invalid."""
    out = {}
    for k in range(lo, hi + 1):
        ids = set()
        for spelling in (str(k), " " + str(k)):
            enc = tok.encode(spelling, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        if not ids:
            raise ValueError(f"score {k} is not a single token for this tokenizer")
        out[k] = sorted(ids)
    return out
