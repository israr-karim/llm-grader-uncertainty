# Prompts

## Grader prompts (`grader/`)

`base.txt` is the main prompt. `v1.txt`, `v2.txt` and `v3.txt` are three paraphrases, written before the plan was frozen. Their spread measures how much the grade depends on wording (signal S4).

Rules the paraphrases follow:
- They must ask for the same thing: one whole-number score in the stated range, then a 0–100 confidence, in the same two-line reply format (`Score:` / `Confidence:`). The parser depends on that format.
- Keep the placeholders `{task}`, `{answer}`, `{lo}` and `{hi}`. The scripts refuse any file that is missing one.
- The wording and sentence order change, not the meaning. No new instructions such as "be strict" or "think step by step".
- They were written before any evaluation output and not edited after freezing.

### What each paraphrase changes

Each paraphrase changes one kind of wording that real grading prompts commonly differ in, so a shift in score can be traced to a cause:

| File | What changes compared with `base` |
|---|---|
| `v1` | **Order:** the student's response comes first, before the question and rubric. |
| `v2` | **Vocabulary:** "marking", "answer", "mark" in place of "grading", "response", "score". |
| `v3` | **Layout:** Markdown headings and a bullet list in place of plain paragraphs. |

### What is fixed in all four, on purpose

- **The reply block is word-for-word the same:** "Reply in exactly this format and nothing else:" followed by `Score:` and `Confidence:`. If it varied, a variant could fail to parse more often, and that would look like score instability (S4) when it isn't.
- **The confidence question has the same meaning, with the same key terms:** a 0–100 confidence that "an experienced human grader" would give "exactly the same" score.
- **No variant adds an instruction:** no "be strict", "think step by step", examples or personas beyond "you are grading/marking". Any of those would change the task, not the wording.

## Rubrics (`rubrics/`)

`ellipse_overall.txt` is the Overall (holistic) column of the ELLIPSE rubric (`ELL_Rubrics.docx`, CC BY 4.0, Crossley et al. 2023), copied with its wording kept. The ASAP-SAS question text, source passages and rubrics come with the data, in the `prompt` column.
