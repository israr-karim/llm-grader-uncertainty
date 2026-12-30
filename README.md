# Does an AI grader's uncertainty find the answers human graders disagree on?

Kazi Israrul Karim · Independent study · December 2026

Automated grading systems often send the answers an AI grader is unsure about to a human. That only works if the grader is unsure about the answers humans find hard. This study tests it against a cheap alternative: how long the answer is and which question it answers.

**Result: no uncertainty signal beat that baseline.** On short answers, two of the four signals were slightly better than chance for both models. On essays, none was.

![AUROC for predicting human disagreement, by signal, model and dataset](results/figure.svg)

## Results

AUROC for predicting whether two human scores differ. 0.50 is chance and 1.00 is perfect. **Bold** means the 95% interval is above 0.50.

| Predictor | Short answers, Qwen | Short answers, Gemma | Essays, Qwen | Essays, Gemma |
|---|---:|---:|---:|---:|
| **Baseline: length + question** | 0.575 | 0.574 | 0.515 | 0.516 |
| Stated confidence | **0.550** | **0.584** | 0.511 | 0.518 |
| Score entropy | **0.547** | **0.548** | 0.522 | 0.503 |
| Spread over resampled scores | **0.569** | 0.515 | 0.494 | 0.509 |
| Spread over reworded prompts | 0.494 | 0.525 | 0.518 | 0.492 |
| Gain from adding all four signals to a baseline of length, question and the grader's own score | +0.021 [−0.004, +0.048] | +0.014 [−0.013, +0.040] | +0.004 [−0.025, +0.034] | −0.001 [−0.023, +0.021] |

No signal was significantly better than the baseline in any of the four columns (98.75% intervals, corrected for four comparisons). The last row bounds what this sample could have missed: the intervals leave room for a gain of up to about 0.05, and no more.

## Method

- **Data:** 976 short answers from ASAP-SAS and 1,200 English-learner essays from ELLIPSE, each scored by two people. Half of each sample had scores that differed.
- **Graders:** Qwen3.5-9B and Gemma-4-E4B, with fixed revisions, run on Kaggle GPUs.
- **Signals:** stated confidence, entropy of the score probabilities, spread over five sampled scores, and spread over four prompt wordings.
- **Decision rule:** a result counts on a dataset only if it holds for both models. All four combinations are reported.
- **Intervals:** stratified bootstrap with 2,000 resamples.

## Limits

- The graders agree with humans less than humans agree with each other. On the essay sample, quadratic weighted kappa is 0.51 between the two people, 0.38 for Gemma and about 0.22 for Qwen. They also did not see the official scoring rubrics for the short answers. Stronger graders may behave differently.
- Most of the short-answer signal comes from two question sets (128 of 976 answers). Length works there too. See [the per-question results](results/exploratory.md).
- Each item has two human scores, so noise between raters can't be separated from truly ambiguous answers.

## When the plan was fixed

The [analysis plan](docs/analysis_plan_prereg-v1.md) was committed and tagged in a private repository on 5 December 2026, before the evaluation sample was graded, and the grading script refuses to run without that stamp. It was not posted publicly at the time, so the date is my own record. The [same plan with its log of changes](docs/analysis_plan.md) is also here.

The plan also describes a small exploratory run with a commercial model. Its code and outputs are not in this repository because the data terms for the short answers need care. It doesn't affect any number above.

## Reproduce the numbers

This needs no GPU. The raw model outputs are included. No student text is: the first script downloads both datasets from their sources.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/00_get_data.py
.venv/bin/python scripts/03_analyse.py --dataset asap_sas --raw results/raw/asap_sas__qwen9b.jsonl --out check.json
```

`check.json` should match `results/analysis__asap_sas__qwen9b.json`. To rerun the grading itself, see [docs/kaggle.md](docs/kaggle.md).

## Closest earlier work

- Iyer et al. (2025), [Towards Transparent AI Grading](https://arxiv.org/abs/2508.04105): found a weak link between GPT-4's uncertainty and human disagreement on short answers, and left the comparison with length for future work.
- Shao (2026), SSRN working paper 7731938: found that disagreement among a panel of AI graders added nothing beyond length and score level on ELLIPSE essays.
- Crossley et al. (2023): the ELLIPSE corpus.

## AI use

I used an AI assistant (Claude) to help plan the study, write and run the code, search for related work and draft the text. Two of the decisions I made were to count a finding only if it held for both models, and to call this a conceptual replication. I take responsibility for the content.
