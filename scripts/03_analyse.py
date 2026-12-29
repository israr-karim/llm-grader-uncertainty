"""Compute signals per item and test H1-H3 (plan sec. 6) for one grader run.

Usage:
  python scripts/03_analyse.py --dataset asap_sas --raw results/raw/asap_sas__<model>.jsonl \
      --out results/analysis__asap_sas__<model>.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gd.data import LOADERS  # noqa: E402
from gd.prereg import require_frozen_plan  # noqa: E402
from gd.signals import SIGNALS, is_valid, item_signals, resolution  # noqa: E402
from gd.stats import auroc_ci, auroc_diff_ci, cv_oof_logistic, qwk  # noqa: E402

MAX_INVALID = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(LOADERS), required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev", action="store_true", help="smoke test on dev output; skips the freeze check")
    args = ap.parse_args()
    if not args.dev:
        require_frozen_plan()

    by_item = defaultdict(list)
    for line in args.raw.open():
        r = json.loads(line)
        by_item[r["item_id"]].append(r)
    items = {it.item_id: it for it in LOADERS[args.dataset]() if it.item_id in by_item}

    rows, invalid = [], []
    for iid, it in items.items():
        s = item_signals(by_item[iid])
        if not is_valid(s):
            invalid.append(iid)
            continue
        rows.append((it, s))
    share_invalid = len(invalid) / max(1, len(items))
    if share_invalid > MAX_INVALID and not args.dev:
        sys.exit(f"{share_invalid:.1%} of items have an unparsed reply (limit {MAX_INVALID:.0%}); see plan sec. 6")

    y = np.array([it.disagree for it, _ in rows])
    group = np.array([it.group for it, _ in rows])
    groups = sorted(set(group))
    onehot = np.array([[g == k for k in groups[1:]] for g in group], dtype=float).reshape(len(rows), -1)
    log_len = np.array([[math.log1p(it.n_words)] for it, _ in rows])
    pos = np.array([(s["ai_score"] - it.lo) / (it.hi - it.lo) for it, s in rows])
    sig = np.array([[s[k] for k in SIGNALS] for _, s in rows], dtype=float)

    X_len = np.hstack([log_len, onehot])
    X_cheap = np.hstack([X_len, pos[:, None], pos[:, None] ** 2])
    X_full = np.hstack([X_cheap, sig])
    b_len = cv_oof_logistic(X_len, y, group)
    b_cheap = cv_oof_logistic(X_cheap, y, group)
    full = cv_oof_logistic(X_full, y, group)

    ci = dict(strata=group)
    res = {
        "n_items": len(rows), "n_invalid": len(invalid), "n_disagree": int(y.sum()),
        # How much each signal varies; read a near-0.5 AUROC from a nearly constant
        # signal as "no information" (plan sec. 5).
        "signal_resolution": {k: resolution(list(sig[:, j])) for j, k in enumerate(SIGNALS)},
        "greedy_confidence_resolution": resolution([s["greedy_confidence"] for _, s in rows
                                                    if s["greedy_confidence"] is not None]),
        "B_len": auroc_ci(y, b_len, **ci),
        "B_cheap": auroc_ci(y, b_cheap, **ci),
        "H1_signal_auroc": {k: auroc_ci(y, sig[:, j], **ci) for j, k in enumerate(SIGNALS)},
        # Four comparisons per run: Bonferroni, so these are 98.75% intervals.
        "H2_signal_minus_B_len": {k: auroc_diff_ci(y, sig[:, j], b_len, alpha=0.05 / len(SIGNALS), **ci)
                                  for j, k in enumerate(SIGNALS)},
        "median_probe_mass": float(np.median([next(r for r in by_item[it.item_id] if r["kind"] == "probe")["mass_on_scores"]
                                              for it, _ in rows])),
        "H3_full_minus_B_cheap": auroc_diff_ci(y, full, b_cheap, **ci),
        "accuracy_qwk": {g: accuracy([(it, s) for it, s in rows if it.group == g]) for g in groups},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


def accuracy(rows):
    """QWK of the grader against each human, and of the two humans against each other
    (the ceiling). Computed on the case-control sample, so only for comparison."""
    lo, hi = rows[0][0].lo, rows[0][0].hi
    ai = [s["ai_score"] for _, s in rows]
    r1 = [it.r1 for it, _ in rows]
    r2 = [it.r2 for it, _ in rows]
    return {"ai_vs_r1": qwk(ai, r1, lo, hi), "ai_vs_r2": qwk(ai, r2, lo, hi), "r1_vs_r2": qwk(r1, r2, lo, hi)}


if __name__ == "__main__":
    main()
