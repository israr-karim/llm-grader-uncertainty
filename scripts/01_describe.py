"""Describe the human scores and draw the evaluation sample. No model is involved,
so this may run before the plan is frozen.

Writes:
  results/describe.json   per-group counts, human agreement, length-only AUROC
  results/sample_ids.json evaluation sample (non-dev), see plan sec. 4
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gd.data import LOADERS, is_dev  # noqa: E402
from gd.stats import auroc, qwk  # noqa: E402


def describe(items):
    by = defaultdict(list)
    for it in items:
        by[it.group].append(it)
    out = {}
    for g, its in sorted(by.items()):
        dis = [it.disagree for it in its]
        out[g] = {
            "n": len(its),
            "scale": [its[0].lo, its[0].hi],
            "exact_agreement": round(1 - sum(dis) / len(its), 3),
            "within_one": round(sum(abs(it.r1 - it.r2) <= 1 for it in its) / len(its), 3),
            "qwk_human_human": round(qwk([i.r1 for i in its], [i.r2 for i in its], its[0].lo, its[0].hi), 3),
            "n_disagree": sum(dis),
            "auroc_length": round(auroc(dis, [it.n_words for it in its]), 3),
        }
    return out


def draw_sample(items, per_group: int, seed: int):
    """Per group: up to `per_group` disagreed items and the same number of agreed ones."""
    rng = random.Random(seed)
    by = defaultdict(lambda: ([], []))
    for it in items:
        by[it.group][0 if it.disagree else 1].append(it.item_id)
    sample = {}
    for g, (dis, agr) in sorted(by.items()):
        k = min(per_group, len(dis), len(agr))
        sample[g] = sorted(rng.sample(sorted(dis), k)) + sorted(rng.sample(sorted(agr), k))
    return sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=75, help="ASAP-SAS: disagreed items per question set")
    ap.add_argument("--ellipse-n", type=int, default=600, help="ELLIPSE: disagreed items")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    report, sample = {}, {}
    for name, load in LOADERS.items():
        items = load()
        dev = [it for it in items if is_dev(it.item_id)]
        evals = [it for it in items if not is_dev(it.item_id)]
        report[name] = {"n_items": len(items), "n_dev": len(dev), "groups": describe(items)}
        per = args.ellipse_n if name == "ellipse" else args.per_group
        sample[name] = draw_sample(evals, per, args.seed)
        report[name]["sample_size"] = sum(len(v) for v in sample[name].values())

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "describe.json").write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / "results" / "sample_ids.json").write_text(json.dumps(sample, indent=1) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
