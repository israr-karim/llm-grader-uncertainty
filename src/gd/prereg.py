"""Refuse to run model scripts before the analysis plan is frozen.

In a git checkout the tag itself is checked first. A `git archive` copy (the zip uploaded
to Kaggle) has no history, so `git archive` writes the stamp into the file FROZEN
instead (see .gitattributes): it reads e.g. "prereg-v1" or "prereg-v1-2-gabc1234"
when the tag is in the archived commit's history, and stays empty or unexpanded otherwise.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _stamp() -> str:
    f = ROOT / "FROZEN"
    return f.read_text().strip() if f.exists() else ""


def is_frozen(tag: str = "prereg-v1") -> bool:
    if (ROOT / ".git").exists():
        out = subprocess.run(["git", "-C", str(ROOT), "tag", "--list", tag],
                             capture_output=True, text=True).stdout.strip()
        if out:
            return True
        # A clone of the public release has no tag. It carries the stamp in FROZEN instead.
    stamp = _stamp()
    return stamp == tag or stamp.startswith(tag + "-")


def require_frozen_plan(tag: str = "prereg-v1") -> None:
    if not is_frozen(tag):
        sys.exit(f"analysis plan not frozen: commit docs/analysis_plan.md, `git tag {tag}`, "
                 "and (for Kaggle) rebuild the zip from that commit or later")
