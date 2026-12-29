"""Turn grader replies into uncertainty signals. Higher always means "less sure"."""

from __future__ import annotations

import math
import re

SCORE_RE = re.compile(r"score\s*[:=]\s*(-?\d+)", re.IGNORECASE)
# A fraction such as "4/5" is not a 0-100 confidence: the lookahead rejects it.
CONF_RE = re.compile(r"confidence\s*[:=]\s*(\d{1,3}(?:\.\d+)?)(?!\s*/)\s*%?", re.IGNORECASE)


def parse_reply(reply: str, lo: int, hi: int) -> tuple[int | None, float | None]:
    """(score, confidence in [0, 1]) from the last 'Score:' / 'Confidence:' lines.
    Out-of-range or missing values come back as None; they are never guessed."""
    s = SCORE_RE.findall(reply)
    c = CONF_RE.findall(reply)
    score = int(s[-1]) if s else None
    if score is not None and not lo <= score <= hi:
        score = None
    conf = float(c[-1]) if c else None
    if conf is not None and not 0 <= conf <= 100:
        conf = None
    # "0.85" is ambiguous (85%, or 0.85%?): record as missing rather than guess.
    if conf is not None and "." in c[-1] and conf <= 1:
        conf = None
    return score, (conf / 100 if conf is not None else None)


def verbal_uncertainty(conf: float | None) -> float | None:
    return None if conf is None else 1.0 - conf


def normalised_entropy(probs: dict[int, float]) -> float:
    """Entropy of the grader's probability over the allowed scores, divided by its
    maximum, so 0 = all mass on one score and 1 = uniform."""
    total = sum(probs.values())
    if total <= 0 or len(probs) < 2:
        raise ValueError("need positive mass on at least two scores")
    h = -sum(p / total * math.log(p / total) for p in probs.values() if p > 0)
    return h / math.log(len(probs))


def spread(scores: list[int | None]) -> float | None:
    """Population SD of the valid scores; None if fewer than two are valid."""
    v = [s for s in scores if s is not None]
    if len(v) < 2:
        return None
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))


# "S4_rubric_sd" is the paper's S4: the SD of the greedy scores across the four prompt
# wordings (base + three paraphrases). The name predates the paper and is kept for the frozen outputs.
SIGNALS = ("S1_verbal", "S2_entropy", "S3_sample_sd", "S4_rubric_sd")
MIN_PROBE_MASS = 0.5


def mean_verbal_uncertainty(confs: list[float | None]) -> float | None:
    """S1: 1 - the mean stated confidence over the sampled replies. One greedy
    confidence is too coarse (dev: one value for 19 of 20 essays), and every sampled
    reply states one anyway. None unless every sampled reply stated a confidence."""
    if not confs or any(c is None for c in confs):
        return None
    return 1.0 - sum(confs) / len(confs)


def item_signals(rows: list[dict]) -> dict:
    """All signals for one item from its grading rows (plan sec. 5). A value is None
    when the replies it needs did not parse; such items are excluded."""
    probe = next(r for r in rows if r["kind"] == "probe")
    greedy = {r["variant"]: r for r in rows if r["kind"] == "greedy"}
    samples = [r for r in rows if r["kind"] == "sample"]
    base = greedy["base"]
    scores = [r["score"] for r in samples]
    return {
        "ai_score": base["score"],
        # Descriptive only (comparable with single-answer studies); not tested.
        "greedy_confidence": base["confidence"],
        "S1_verbal": mean_verbal_uncertainty([r["confidence"] for r in samples]),
        # If under half the next-token mass is on a score, the probe missed the format.
        "S2_entropy": normalised_entropy({int(k): v for k, v in probe["probs"].items()})
        if probe["mass_on_scores"] >= MIN_PROBE_MASS else None,
        "S3_sample_sd": spread(scores) if None not in scores else None,
        "S4_rubric_sd": spread([g["score"] for g in greedy.values()])
        if all(g["score"] is not None for g in greedy.values()) else None,
    }


def is_valid(sig: dict) -> bool:
    return all(sig[k] is not None for k in ("ai_score",) + SIGNALS)


def resolution(values: list[float]) -> dict:
    """How much a signal varies (plan sec. 5): number of distinct values and the share
    of items at the most common value. A signal that is nearly constant cannot rank
    items, so an AUROC near 0.5 from it means 'no information', not 'no effect'."""
    vals = [round(v, 6) for v in values]
    if not vals:
        return {"n_distinct": 0, "share_at_mode": None, "share_zero": None}
    mode_count = max(vals.count(v) for v in set(vals))
    return {"n_distinct": len(set(vals)), "share_at_mode": mode_count / len(vals),
            "share_zero": sum(v == 0 for v in vals) / len(vals)}
