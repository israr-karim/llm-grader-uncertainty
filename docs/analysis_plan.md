# Analysis plan (frozen as `prereg-v1`, 2026-12-05)

Freeze this file before running `scripts/02_grade.py` on the evaluation sample: commit it and tag `prereg-v1`. After freezing, don't edit sections 1–6. Record every change in section 7 instead. `--dev` runs on the dev split are allowed before freezing; they are for debugging code and prompts and for timing.

## 1. Question

When an LLM grader is unsure, is it unsure about the answers that two human graders disagree on? And does its uncertainty predict those answers **better than trivial features** such as answer length?

An item **disagrees** when the two human scores differ (`r1 != r2`).

## 2. Data

| Dataset | Source and licence | Items used | Scale |
|---|---|---|---|
| ASAP-SAS short answers | Kaggle `asap-sas` training file, S-GRADES copy on Hugging Face (`nlpatunt/D_ASAP-SAS`, `train.csv`). Kaggle competition terms: **check before publishing**. | 9,525 of 11,930. Sets 3 and 10 are dropped because the question needs a picture. | 0–3 or 0–2 by set |
| ELLIPSE essays | `scrosseye/ELLIPSE-Corpus` raw rater file, CC BY 4.0 (Crossley et al., 2023) | 8,672 of 8,890. Essays either rater flagged for identifying information are dropped, as are scores of 0 (outside the rubric). | Overall 1–5 |

The grader sees exactly the question, source text and rubric the data provides (ASAP-SAS `prompt` column; ELLIPSE Overall rubric in `prompts/rubrics/`).

**Observed 2026-11-16, before freezing** (human scores only, no model). The length AUROCs below were computed on all items, including the evaluation split.

| Group | n | Exact agreement | Human–human QWK | Disagreed | AUROC of length alone |
|---|---:|---:|---:|---:|---:|
| ASAP set 1 | 1,174 | 0.887 | 0.937 | 133 | 0.590 |
| ASAP set 2 | 894 | 0.868 | 0.923 | 118 | 0.554 |
| ASAP set 4 | 1,160 | 0.816 | 0.740 | 214 | 0.566 |
| ASAP set 5 | 1,251 | 0.970 | 0.960 | 37 | 0.723 |
| ASAP set 6 | 1,217 | 0.972 | 0.963 | 34 | 0.768 |
| ASAP set 7 | 1,281 | 0.958 | 0.969 | 54 | 0.555 |
| ASAP set 8 | 1,270 | 0.846 | 0.864 | 195 | 0.497 |
| ASAP set 9 | 1,278 | 0.813 | 0.831 | 239 | 0.584 |
| ELLIPSE | 8,672 | 0.529 | 0.512 | 4,088 | 0.516 |

Further ELLIPSE facts: 24 raters in 83 pairs. A rater pair's disagreement rate on its other essays predicts disagreement only weakly (leave-one-out AUROC 0.53 Overall, 0.54 Grammar). So most of ELLIPSE's disagreement is not explained by length or by who rated the essay.

## 3. Split

`gd.data.is_dev(item_id)` sends about 10% of items to **dev**. Dev is used only for debugging code and prompts and for measuring compute. Every reported number comes from the remaining items.

## 4. Sample (case-control)

From non-dev items, with seed 13:
- **ASAP-SAS:** per question set, up to 75 disagreed items plus the same number of agreed items, giving 976 items in total.
- **ELLIPSE:** 600 disagreed plus 600 agreed, giving 1,200 items.

Each group is balanced, so set identity carries no information inside the sample. AUROC doesn't depend on the class ratio, but rates and QWK computed on the sample don't transfer to the full data. Report rankings (AUROC); label any rate as "on the balanced sample". If compute forces a smaller sample, record the final N in section 7.

## 5. Grader, signals, baselines

**Models.** Two current open-weight instruct models from different families, ungated, final choice 2026-11-17:

| Model | Released | Parameters | Revision (pin) |
|---|---|---|---|
| `Qwen/Qwen3.5-9B` | Feb 2026 | 9.7B | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| `google/gemma-4-E4B-it` | May 2026 | 4B effective | `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` |

- Both run in **plain-answer mode** (`enable_thinking=False`). Qwen3.5 thinks by default; Gemma 4's template already has thinking off. Thinking mode is out of scope.
- Both tokenizers spell every score as one digit token, with the space as a separate token. The probe steps over that space (checked 2026-11-16).
- Both run on Kaggle's 2× T4, split across the two GPUs, in **fp16** (`--dtype float16`). T4s have no native bf16.
- Generation stops at the end of the assistant turn as well as at the model's own end token (stop tokens are printed at the start of every run). Qwen3.5's generation config stops only one token after its turn ends.

**How the pair was chosen (all on dev items, before freezing):**
- First choice was Qwen3.5-9B + `google/gemma-4-12B-it`. Gemma-4-12B does not fit on 2× T4: out of memory while sampling, even with 12.8 GiB of weights per GPU. Replaced by Gemma-4-E4B, the largest Gemma 4 model that fits.
- Qwen3.5-9B first looked too slow (about 100 s per item). The cause was a bug in `02_grade.py`, not the model: the "auto" dtype picked bf16, which a T4 only emulates, about 6× slower than fp16. Fixed 2026-11-17; in fp16 it takes about 17 s per item.
- `Qwen/Qwen3-8B` (`b968826d9c46dd6066d109eabc6255188de91218`) was tested as a stand-in while Qwen3.5 looked too slow. It passed every check (precision TV 0.0015, 100% parsed, about 16 s per item) and is the documented backup if Qwen3.5-9B fails during the real runs.

**Dev checks (done 2026-11-17):**

| Check | Qwen3.5-9B | Gemma-4-E4B |
|---|---|---|
| Precision: mean TV, fp16 GPU vs bf16 reference (limit 0.05) | 0.0025 (bf16 on CPU) | 0.0001 (bf16 on GPU) |
| Parsed replies, 20 essays + 20 short answers | 100% | 100% (40 + 40) |
| Probe mass on scores, median | 1.000 | 1.000 |
| Time per item, fp16, including loading | about 17 s | about 9.5 s |
| Projected full run (976 + 1,200 items) | about 11 GPU h | about 6 GPU h |

1. **Precision check.** Run `--dev 5 --probe-only` in fp16 on the GPU and in bf16 (on CPU, or emulated on the GPU when the CPU run runs out of memory). If the mean total-variation distance between the two probe distributions is above 0.05, fp16 is distorting the probabilities. Non-finite logits abort a run automatically.
2. **Timing.** Both models together need about 17 GPU hours, under the 24-hour limit. If a real run turns out much slower, stop and record it in section 7 before changing anything.

**Prompts:** `prompts/grader/base.txt` plus three paraphrases (`v1`–`v3`), written before freezing.

**Per item:**
- one probe pass ending at `Score:`;
- a greedy reply to each of the four prompts;
- five sampled replies to `base` (temperature 1.0, top-p 1, no top-k, no repetition penalty).

**Signals** (higher means less sure):
- **S1:** 1 − the mean stated confidence across the five sampled replies. The greedy `base` reply's single confidence is reported as a descriptive number only (it matches single-answer studies such as Ferrer et al. 2026), and it is not tested. Reason (decided 2026-11-17, before freezing): on dev, the single greedy confidence took one value for 19 of 20 essays (Qwen3.5-9B: 90) and for 37 of 40 (Gemma-4-E4B: 95), so it could not rank essays at all; the mean of the sampled confidences took 6–18 distinct values.
- **S2:** normalised entropy of the probe's probability over the allowed scores. Invalid if less than 0.5 of the probability is on a score.
- **S3:** SD of the five sampled scores.
- **S4:** SD of the four greedy scores across prompt wordings.

**Baselines** (5-fold cross-validated logistic regression, out-of-fold predictions, folds stratified by group and outcome):
- **B_len:** log(1 + word count) plus a one-hot for the question set.
- **B_cheap:** B_len plus the grader's own score position ((score − lo)/(hi − lo)) and its square.

**Signal resolution.** For every signal and run, report the number of distinct values, the share of items at the most common value, and the share at 0. Expected from dev: S3 and S4 are 0 for most items (S4: 65–85%; S3: 15–75%, highest for Gemma), so they mostly split items into "wavered" and "did not". An AUROC near 0.5 from a signal with most items at one value is read as "this signal carries little information here", not as evidence that the model's uncertainty is unrelated to human disagreement.

**Invalid items:** an item with an unparsed score in any reply, an unparsed confidence in any sampled reply, or an invalid S2, is excluded. Report the count. If more than 5% of a run's items are invalid, stop and fix the prompt on dev; record the change in section 7.

## 6. Hypotheses

The unit of analysis is each dataset × model pair (a **cell**): 2 datasets × 2 models = 4 cells. CIs are percentile bootstrap intervals over items, stratified by group, 2,000 resamples, seed 13.

- **H1 (conceptual replication of Iyer et al., 2025):** each signal's AUROC for predicting disagreement is above 0.5. 95% CI; holds in a cell if the lower bound is above 0.5. This asks Iyer et al.'s question (does grader uncertainty track human disagreement?) with different data (ELLIPSE added; a different ASAP-SAS sample), different models (open-weight, not GPT-4) and different signals (no semantic entropy), so it is a conceptual replication, not a direct one.
- **H2 (main question):** AUROC(signal) − AUROC(B_len), two-sided, for each of the four signals. A difference counts only if its Bonferroni-adjusted 98.75% interval excludes 0. It holds in a cell if the whole interval is above 0; an interval entirely below 0 is reported as "the length baseline does better", not as support.
- **H3 (added value):** AUROC(B_cheap + all four signals) − AUROC(B_cheap), both out-of-fold. 95% CI; holds in a cell if the lower bound is above 0.

**Two-model rule.** Every hypothesis (and, for H1 and H2, every signal) is tested and reported separately in all 4 cells. A hypothesis is **supported on a dataset** only if it holds in that dataset's cells for **both** models. The headline result for each hypothesis is the number of the 4 cells that support it (for example "H2 for S3: 1 of 4 cells"), followed by the per-dataset verdict. Results are never pooled across models or datasets.

**Also report:**
- QWK of the grader against each human and of the humans against each other (balanced sample);
- median probe mass;
- the parse-failure rate.

**Exploratory, labelled as such:**
- per-set results;
- a |r1 − r2| ≥ 2 target on ELLIPSE;
- a hand reading of 40 items: 20 disagreed items all signals call "sure", and 20 agreed items they call "unsure".

### Secondary analysis: one frontier API model (exploratory)

This is **secondary and exploratory** relative to H1–H3. It does not enter the two-model rule or the headline counts, and its results are labelled "secondary, exploratory" wherever they appear. It runs after the open-model runs and does not block them. Decided 2026-12-05, before freezing.

- **Model:** OpenAI `gpt-6.1-terra` through the Responses API, `reasoning.effort = "none"` (plain-answer mode, matching the open models). The model string returned with each response is recorded. Why this model: only OpenAI's API still returns token log-probabilities, which S2 needs. Gemini 3.x/4 and Claude don't return them, and OpenAI's GPT-6.2 models refuse the parameter (OpenAI docs, checked 2026-12-05). GPT-6 Luna is cheaper but is OpenAI's smallest current model.
- **Items:** the 400-item subset in `results/frontier_ids.json`, drawn from the evaluation sample by `scripts/04_frontier_subset.py` (seed 13): ASAP-SAS, 13 disagreed + 13 agreed per question set (208); ELLIPSE, 96 disagreed + 96 agreed (192). With about 100 items per class, an AUROC's 95% CI is roughly ±0.08 wide on each side.
- **Per item:** the same four prompts and reply format as the open models. One greedy reply per prompt (temperature 0) and five sampled replies to `base` (temperature 1.0), each with at most 24 output tokens. If the API refuses a temperature setting at effort "none", the model's default is used and this is recorded in section 7.
- **Signals:** S1, S3 and S4 exactly as in section 5. **S2** is computed differently, because an API reply can't be started at `Score:`: it uses the `top_logprobs` (k = 20) at the first score-digit token after `Score:` in the greedy `base` reply, keeps the allowed scores, and normalises. Allowed scores missing from the top 20 count as 0. The 0.5 probability-mass rule applies as before.
- **Feasibility check first:** 10 dev items. If the model returns no log-probabilities at effort "none", S2 is dropped for this model (H3 then uses S1, S3, S4). The model is not switched.
- **Analysis:** H1–H3, signal resolution, invalid-item counts and QWK, exactly as above, in 2 cells (ASAP-SAS × Terra, ELLIPSE × Terra). For context, the two open models' results are also reported on the same 400 items. These are descriptive comparisons, not tests.
- **Budget:** hard cap **USD 8.00**, including the feasibility check. Expected cost is about USD 4.50: about 10k input and 0.2k output tokens per item at USD 1.00 / 5.00 per million (Standard tier, OpenAI price list checked 2026-12-05), with a 25% margin. The run script adds up the cost from the token usage each response reports, and stops before a request that could push the total over the cap. If the cap stops the run, the completed items are analysed and the final N is recorded in section 7. Also set a project budget of USD 8 in the OpenAI dashboard as a second limit.
- **API key:** read only from the `OPENAI_API_KEY` environment variable (or a Kaggle secret). It is never written into the repo, the upload zip, the raw outputs or any log.
- **Code:** `scripts/05_frontier.py` is written after freezing, to this specification. Any departure goes in section 7.

## 7. Deviations log

| Date | Change | Reason |
|---|---|---|
| 2026-12-05 | The frontier add-on (sec. 6) starts while the Qwen3.5-9B runs are still going on Kaggle, not after the open-model runs. | Timing only. The frontier run uses no open-model output and changes none; its items, prompts, settings and budget are as frozen. |
| 2026-12-25 | The exploratory hand reading of 40 items (sec. 6) is not reported. | Only an AI model (Claude) drafted notes on the items; no person checked them against the answers. It was exploratory and has no decision rule. |
