"""Load answers that two human graders scored independently.

Both loaders return `Item`s. Nothing here touches a model.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

# Score range per ASAP-SAS question set (checked against the data 2026-11-16).
ASAP_SAS_SCALE = {1: (0, 3), 2: (0, 3), 3: (0, 2), 4: (0, 2), 5: (0, 3),
                  6: (0, 3), 7: (0, 2), 8: (0, 2), 9: (0, 2), 10: (0, 2)}
# Sets 3 and 10 rely on a picture the grader cannot see. Excluded (plan sec. 2).
ASAP_SAS_IMAGE_SETS = {3, 10}

ELLIPSE_TASK = (
    "The response is an essay written by a secondary-school student who is learning English. "
    "Rate the student's overall English language proficiency using this rubric:\n\n{rubric}"
)


@dataclass(frozen=True)
class Item:
    dataset: str
    item_id: str
    group: str        # question set (ASAP-SAS) or "ellipse"
    task: str         # question, source text and rubric, exactly as shown to the grader
    answer: str
    lo: int
    hi: int
    r1: int           # first human score
    r2: int           # second human score

    @property
    def disagree(self) -> bool:
        return self.r1 != self.r2

    @property
    def n_words(self) -> int:
        return len(self.answer.split())


def is_dev(item_id: str, frac: float = 0.10) -> bool:
    """~10% of items, fixed by hash, for debugging only. Never reported."""
    h = hashlib.sha256(item_id.encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 16**8 < frac


def load_asap_sas(path: Path | None = None) -> list[Item]:
    """ASAP Short Answer Scoring, from the S-GRADES copy of the Kaggle training file
    (columns Id, essay_set, prompt, Score1, Score2, essay_text, image_urls).
    `prompt` already contains the question, any source text, and the rubric."""
    path = path or RAW / "asap_sas" / "train.csv"
    df = pd.read_csv(path)
    items = []
    for r in df.itertuples(index=False):
        s = int(r.essay_set)
        if s in ASAP_SAS_IMAGE_SETS or pd.isna(r.Score1) or pd.isna(r.Score2):
            continue
        lo, hi = ASAP_SAS_SCALE[s]
        r1, r2 = int(r.Score1), int(r.Score2)
        if not (lo <= r1 <= hi and lo <= r2 <= hi):
            raise ValueError(f"ASAP-SAS Id {r.Id}: score outside {lo}-{hi}")
        items.append(Item("asap_sas", f"sas-{int(r.Id)}", f"set{s}", str(r.prompt),
                          str(r.essay_text), lo, hi, r1, r2))
    return items


def load_ellipse(path: Path | None = None, rubric_path: Path | None = None) -> list[Item]:
    """ELLIPSE raw rater file (CC BY 4.0): two raters per essay, Overall score 1-5.
    Drops essays either rater flagged for identifying information, and scores of 0
    (outside the rubric's 1-5 range)."""
    path = path or RAW / "ellipse" / "ellipsis_raw_rater_scores_anon_all_essay.csv"
    rubric_path = rubric_path or ROOT / "prompts" / "rubrics" / "ellipse_overall.txt"
    task = ELLIPSE_TASK.format(rubric=rubric_path.read_text().strip())
    df = pd.read_csv(path, encoding_errors="replace")
    items = []
    for r in df.itertuples(index=False):
        if r.Identifying_Info_1 == 1 or r.Identifying_Info_2 == 1:
            continue
        r1, r2 = int(r.Overall_1), int(r.Overall_2)
        if not (1 <= r1 <= 5 and 1 <= r2 <= 5):
            continue
        items.append(Item("ellipse", f"ell-{r.Filename}", "ellipse", task, str(r.Text), 1, 5, r1, r2))
    return items


LOADERS = {"asap_sas": load_asap_sas, "ellipse": load_ellipse}
