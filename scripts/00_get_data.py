"""Download both datasets into data/raw/ (git-ignored).

ELLIPSE: raw per-rater file from github.com/scrosseye/ELLIPSE-Corpus (CC BY 4.0).
  The zip is password-protected; the password is published in that repo's README.
ASAP-SAS: the S-GRADES copy of the Kaggle training file on Hugging Face
  (nlpatunt/D_ASAP-SAS, train.csv keeps Score1/Score2). The original terms are the
  Kaggle competition's (kaggle.com/c/asap-sas): read them before publishing anything.
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gd.data import RAW  # noqa: E402

ELLIPSE_URL = "https://github.com/scrosseye/ELLIPSE-Corpus/raw/main/ellipsis_raw_rater_scores_anon_all_essay.zip"
ELLIPSE_PASSWORD = b"ellipse_raw_data"
ASAP_SAS_URL = "https://huggingface.co/datasets/nlpatunt/D_ASAP-SAS/resolve/main/train.csv"


def fetch(url: str) -> bytes:
    print("downloading", url)
    with urllib.request.urlopen(url) as r:
        return r.read()


def main():
    ell = RAW / "ellipse"
    ell.mkdir(parents=True, exist_ok=True)
    if not (ell / "ellipsis_raw_rater_scores_anon_all_essay.csv").exists():
        with zipfile.ZipFile(io.BytesIO(fetch(ELLIPSE_URL))) as z:
            z.extract("ellipsis_raw_rater_scores_anon_all_essay.csv", ell, pwd=ELLIPSE_PASSWORD)

    sas = RAW / "asap_sas"
    sas.mkdir(parents=True, exist_ok=True)
    if not (sas / "train.csv").exists():
        (sas / "train.csv").write_bytes(fetch(ASAP_SAS_URL))
    print("data in", RAW)


if __name__ == "__main__":
    main()
