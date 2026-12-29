"""Draw results/figure.svg from the committed analysis outputs (standard library only).

Each dot is an AUROC with its 95% bootstrap interval. 0.5 is chance.
  python scripts/12_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = [("qwen9b", "Qwen3.5-9B", "#2a78d6"), ("gemma_e4b", "Gemma-4-E4B", "#eb6834")]
ROWS = [("B_len", "Length + question"), ("S1_verbal", "Stated confidence"), ("S2_entropy", "Score entropy"),
        ("S3_sample_sd", "Resampled scores"), ("S4_rubric_sd", "Reworded prompts")]
PANELS = [("asap_sas", "SHORT ANSWERS (976)"), ("ellipse", "ESSAYS (1,200)")]
INK, MUTED, GRID, SURFACE = "#252823", "#5f655b", "#dedfd5", "#fffefa"
W, X0, X1, LO, HI, STEP = 480, 168, 462, 0.44, 0.64, 32


def x(v: float) -> float:
    return round(X0 + (v - LO) / (HI - LO) * (X1 - X0), 1)


def main() -> None:
    out, y = [], 14
    for i, (_, name, colour) in enumerate(MODELS):
        cx = 10 + i * 130
        out.append(f'<circle cx="{cx}" cy="{y}" r="5" fill="{colour}"/><text x="{cx + 11}" y="{y + 4.5}" fill="{INK}">{name}</text>')
    y += 34
    for data, title in PANELS:
        res = {m: json.loads((ROOT / f"results/analysis__{data}__{m}.json").read_text()) for m, _, _ in MODELS}
        out.append(f'<text x="4" y="{y}" fill="{MUTED}" font-size="11" letter-spacing=".8">{title}</text>')
        top, bottom = y + 10, y + 14 + STEP * len(ROWS)
        out.append(f'<rect x="0" y="{top}" width="{W}" height="{STEP}" fill="#eceee6"/>')
        for t in (0.45, 0.55, 0.60):
            out.append(f'<path d="M{x(t)} {top}V{bottom}" stroke="{GRID}"/>')
        out.append(f'<path d="M{x(0.5)} {top}V{bottom}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="6 4"/>')
        for r, (key, label) in enumerate(ROWS):
            cy = top + STEP * r + STEP / 2
            weight = ' font-weight="600"' if key == "B_len" else ""
            out.append(f'<text x="6" y="{cy + 4.5}" fill="{INK}"{weight}>{label}</text>')
            for m, (tag, name, colour) in enumerate(MODELS):
                a, lo, hi = res[tag][key] if key == "B_len" else res[tag]["H1_signal_auroc"][key]
                my = cy - 6 + 12 * m
                out.append(f'<g><title>{label}, {name}: AUROC {a:.3f} (95% interval {lo:.3f} to {hi:.3f})</title>'
                           f'<path d="M{x(lo)} {my}H{x(hi)}" stroke="{colour}" stroke-width="2" stroke-linecap="round"/>'
                           f'<circle cx="{x(a)}" cy="{my}" r="4.5" fill="{colour}" stroke="{SURFACE}" stroke-width="2"/></g>')
        for t in (0.45, 0.5, 0.55, 0.6):
            tail = " (chance)" if t == 0.5 and data == "ellipse" else ""
            out.append(f'<text x="{x(t)}" y="{bottom + 15}" fill="{MUTED}" font-size="11" text-anchor="middle">{t:.2f}{tail}</text>')
        y = bottom + 46
    height = y - 20
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" role="img" font-family="-apple-system, \'Segoe UI\', sans-serif" font-size="13" '
           f'aria-label="AUROC for predicting human disagreement, with 95% intervals. On short answers, answer length plus question scores about 0.57 for both models and no uncertainty signal is clearly higher. On essays everything is near 0.50, which is chance.">'
           + "".join(out) + "</svg>\n")
    (ROOT / "results/figure.svg").write_text(svg)
    print("results/figure.svg", len(svg), "bytes")


if __name__ == "__main__":
    main()
