"""Exploratory, not pre-registered: does the ELLIPSE result change if we keep only the
essays the corpus authors kept?

The raw rater file we sampled from (8,890 essays) includes essays the authors left out of
the released corpus as unreliable. The released corpus is ELLIPSE_Final_github_train.csv
plus ELLIPSE_Final_github_test.csv (github.com/scrosseye/ELLIPSE-Corpus, CC BY 4.0; the
test file comes as a zip whose password is in the corpus README); put both CSVs in
data/raw/ellipse_final/. An essay is kept exactly when the raw file gives it a
`text_id_kaggle`: 6,468 of those IDs match the released files exactly, and the other 14
were mangled into scientific notation in the raw file (e.g. 2.99E+11) and match the 14
remaining released IDs. The script checks these counts.

For the open models, on the evaluation sample split into kept and excluded essays: number
of items and disagreements, AUROC of S1-S4 and of B_len (log length, out-of-fold logistic
regression, as in 03_analyse.py), and signal minus B_len. 95% intervals, bootstrap
stratified by outcome, 2,000 resamples, seed 13. No decision rules.

Also reports, over the whole raw file, the disagreement rate of kept and excluded essays
and whether the released Overall score equals the mean of the two raters.

  python scripts/10_ellipse_kept.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gd.data import load_ellipse  # noqa: E402
from gd.signals import SIGNALS, is_valid, item_signals  # noqa: E402
from gd.stats import auroc_ci, auroc_diff_ci, cv_oof_logistic  # noqa: E402

RAW = ROOT / "data" / "raw" / "ellipse" / "ellipsis_raw_rater_scores_anon_all_essay.csv"
FINAL = ROOT / "data" / "raw" / "ellipse_final"
MODELS = {"qwen9b": "Qwen3.5-9B", "gemma_e4b": "Gemma-4-E4B"}
LABELS = {"S1_verbal": "S1", "S2_entropy": "S2", "S3_sample_sd": "S3", "S4_rubric_sd": "S4"}


def kept_flags():
    """Kept flag for each item load_ellipse() returns, in the same order (it walks the raw
    file row by row with the same filters, so positions line up)."""
    final_ids = set()
    for f in ("ELLIPSE_Final_github_train.csv", "ELLIPSE_Final_github_test.csv"):
        final_ids |= set(pd.read_csv(FINAL / f, dtype={"text_id_kaggle": str}, encoding_errors="replace").text_id_kaggle)
    raw = pd.read_csv(RAW, dtype={"text_id_kaggle": str}, encoding_errors="replace")
    has_id = raw.text_id_kaggle.notna()
    exact = raw.text_id_kaggle.isin(final_ids)
    mangled = has_id & ~exact & raw.text_id_kaggle.str.contains("E+", regex=False, na=False)
    assert has_id.sum() == len(final_ids) == exact.sum() + mangled.sum(), "kept rule does not hold"
    raw["kept"] = has_id
    keep = ~((raw.Identifying_Info_1 == 1) | (raw.Identifying_Info_2 == 1))
    keep &= raw.Overall_1.between(1, 5) & raw.Overall_2.between(1, 5)
    flags = raw.kept[keep].tolist()
    items = load_ellipse()
    assert len(items) == len(flags)
    return items, flags, raw, final_ids


def corpus_facts(raw, final_ids):
    raw = raw[raw.Overall_1.between(1, 5) & raw.Overall_2.between(1, 5)].copy()
    raw["gap"] = (raw.Overall_1 - raw.Overall_2).abs()
    out = {}
    for k, g in raw.groupby("kept"):
        out["kept" if k else "excluded"] = {"n": int(len(g)), "disagree": int((g.gap > 0).sum()),
                                            "gap_ge2": int((g.gap >= 2).sum())}
    fin = pd.concat([pd.read_csv(FINAL / f, dtype={"text_id_kaggle": str}, encoding_errors="replace")
                     for f in ("ELLIPSE_Final_github_train.csv", "ELLIPSE_Final_github_test.csv")])
    m = raw[raw.kept].merge(fin[["text_id_kaggle", "Overall"]], on="text_id_kaggle")
    out["released_overall_is_rater_mean"] = float(np.isclose(m.Overall, (m.Overall_1 + m.Overall_2) / 2).mean())
    out["n_matched"] = int(len(m))
    return out


def analyse(tag, items, flags):
    by_item = defaultdict(list)
    for line in (ROOT / "results" / "raw" / f"ellipse__{tag}.jsonl").open():
        r = json.loads(line)
        by_item[r["item_id"]].append(r)
    rows = []
    for it, kept in zip(items, flags):
        if it.item_id in by_item:
            s = item_signals(by_item[it.item_id])
            if is_valid(s):
                rows.append((it, s, kept))
    out = {}
    for name, want in (("kept", True), ("excluded", False)):
        sub = [(it, s) for it, s, k in rows if k == want]
        y = np.array([it.disagree for it, _ in sub])
        X = np.array([[math.log1p(it.n_words)] for it, _ in sub])
        sig = np.array([[s[k] for k in SIGNALS] for _, s in sub], dtype=float)
        b_len = cv_oof_logistic(X, y, np.zeros(len(y)))
        out[name] = {"n": len(sub), "n_disagree": int(y.sum()),
                     "B_len": auroc_ci(y, b_len, strata=y),
                     "auroc": {k: auroc_ci(y, sig[:, j], strata=y) for j, k in enumerate(SIGNALS)},
                     "minus_B_len": {k: auroc_diff_ci(y, sig[:, j], b_len, strata=y) for j, k in enumerate(SIGNALS)}}
    return out


def ci(v, signed=False):
    f = "{:+.2f}" if signed else "{:.2f}"
    ref = 0 if signed else 0.5
    mark = " ↑" if v[1] > ref else " ↓" if v[2] < ref else ""
    return f"{f.format(v[0])} [{f.format(v[1])}, {f.format(v[2])}]{mark}"


def main():
    items, flags, raw, final_ids = kept_flags()
    facts = corpus_facts(raw, final_ids)
    res = {"corpus": facts, **{tag: analyse(tag, items, flags) for tag in MODELS}}
    (ROOT / "results" / "ellipse_kept.json").write_text(json.dumps(res, indent=1) + "\n")
    k, e = facts["kept"], facts["excluded"]
    md = ["# ELLIPSE: kept vs excluded essays (exploratory, not pre-registered)\n",
          "Kept = in the released ELLIPSE corpus; excluded = in the raw rater file only. AUROC [95% CI, "
          "bootstrap stratified by outcome]; ↑/↓ = interval above/below 0.5 (0 for differences). "
          "Generated by `scripts/10_ellipse_kept.py`.\n",
          "## Whole raw file (Overall scores 1–5)\n",
          "| Essays | n | Disagree | Gap ≥ 2 |\n|---|---|---|---|",
          f"| Kept | {k['n']} | {k['disagree']} ({k['disagree'] / k['n']:.0%}) | {k['gap_ge2']} |",
          f"| Excluded | {e['n']} | {e['disagree']} ({e['disagree'] / e['n']:.0%}) | {e['gap_ge2']} |\n",
          f"Released Overall equals the mean of the two raters for {facts['released_overall_is_rater_mean']:.1%} "
          f"of {facts['n_matched']} matched essays.\n",
          "## Evaluation sample\n",
          "| Model | Essays | Items (disagreed) | " + " | ".join(LABELS.values()) + " | B_len |",
          "|---|---|---|" + "---|" * (len(LABELS) + 1)]
    for tag, name in MODELS.items():
        for grp in ("kept", "excluded"):
            r = res[tag][grp]
            md.append(f"| {name} | {grp} | {r['n']} ({r['n_disagree']}) | "
                      + " | ".join(ci(r["auroc"][s]) for s in LABELS) + f" | {ci(r['B_len'])} |")
    md += ["\nSignal minus B_len, kept essays only:\n",
           "| Model | " + " | ".join(LABELS.values()) + " |\n|---|" + "---|" * len(LABELS)]
    for tag, name in MODELS.items():
        r = res[tag]["kept"]
        md.append(f"| {name} | " + " | ".join(ci(r["minus_B_len"][s], True) for s in LABELS) + " |")
    text = "\n".join(md) + "\n"
    (ROOT / "results" / "ellipse_kept.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
