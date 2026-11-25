# DMC Phase 6S v0.3.1 — Blinded annotation codebook

**Scope:** Adds exact cell-entry conventions and local QA only. The **original 400 unique reviews, 80 additional independent assignments, eight frozen strata, and seed 6202601 do not change**. The review excerpts stay in your local `data/private/phase6s_v03/` directory. Do not inspect Fresh/Rotten verdicts, TextBlob, or VADER output while coding.

## Exact eight-column sheet

| Column | Edit? | Enter exactly | Decision rule |
|---|---|---|---|
| `annotation_id` | NO | Keep supplied ID | Never alter identifier values. You may reorder entire rows, but all IDs must remain present exactly once. |
| `excerpt_text` | NO | Keep supplied excerpt | Do not paraphrase or annotate inside this cell. |
| `human_stance` | YES | `positive`, `negative`, `neutral_mixed`; blank if uninterpretable | Evaluate **the critic's stance toward the film**; do not label the unpleasant subject matter of a praised film as negative. |
| `confidence` | YES | `1`, `2`, `3`; blank if uninterpretable | 1 = tentative, 2 = moderately certain, 3 = clear stance. Not the intensity of sentiment. |
| `irony_suspected` | YES | `yes` or `no` | Flag possible sarcasm/irony even when polarity cannot be confidently inferred. |
| `topic_negativity` | YES | `yes` or `no` | Flag negative language about the depicted subject/events/story, **not** criticism of quality. |
| `uninterpretable` | YES | `yes` or `no` | `yes` if the excerpt lacks enough information for a defensible evaluative stance. Do not force neutral. |
| `notes` | YES | Optional free text, but mandatory reason when `uninterpretable=yes` | Summarize why a difficult choice was made. |

**Coding rule:** `uninterpretable=yes` requires **blank** `human_stance` and `confidence` and an explanatory note. `uninterpretable=no` requires a stance and a confidence value. All three yes/no flags require literal lowercase words **`yes`** or **`no`**, not 1/0, TRUE/FALSE, or Y/N. Use exact lowercase underscore-separated stance labels, not `neutral/mixed` or a number. The validator will reject nonconforming values.

**Examples are hypothetical only:**

| Hypothetical excerpt | `human_stance` | `confidence` | `irony_suspected` | `topic_negativity` | `uninterpretable` | `notes` |
|---|---|---|---|---|---|---|
| "A magnificent, unforgettable achievement." | `positive` | `3` | `no` | `no` | `no` | Clear acclaim |
| "Dull, disjointed, and rarely compelling." | `negative` | `3` | `no` | `no` | `no` | Clear disapproval |
| "The cast is superb, but the plot is poor; neither impression dominates." | `neutral_mixed` | `3` | `no` | `no` | `no` | Balanced evaluative judgment |
| "A bleak, horrifying masterpiece, beautifully made." | `positive` | `3` | `no` | `yes` | `no` | Bleak/horrifying refer to content, not quality |
| "Fantastic. Two hours I'll never get back." | `negative` | `3` | `yes` | `no` | `no` | Sarcastic negative verdict |
| "The production cost $12 million and was filmed in Paris." | *(blank)* | *(blank)* | `no` | `no` | `yes` | Factual excerpt; no evaluation |
| "Well, that was something." | *(blank)* | *(blank)* | `yes` | `no` | `yes` | Possible sarcasm; direction indeterminate |
| "Beautiful images, though the conclusion falls flat." | `neutral_mixed` | `2` | `no` | `no` | `no` | Mixed, with no clearly dominant judgment |

## Draft and final modes

- `--mode draft` (default) allows unfilled annotation fields but checks sheet identity, column names, format, and contradictions/invalid values in cells you have filled. `PASS_DRAFT_QA` **does not imply coding is complete**.
- `--mode final` requires completed, consistent annotation fields on every row. `PASS_SINGLE_CODER_ONLY` means the primary sheet passed and the second-coder sheet was absent or explicitly skipped using `--single-coder`: **no inter-annotator reliability** is established. `PASS_TWO_CODER_SHEETS_COMPLETE_NOT_YET_ADJUDICATED` means both coded sheets passed syntactic/identity checks; no claim of inter-coder agreement or sentiment model accuracy follows automatically.
- The validator checks each sheet against the SHA-256-pinned v0.3 sample registry, the frozen 400/80 sample, and the prior v0.1 and v0.3 design/source manifests. It catches missing/repeated/swapped IDs, changed sample membership, changed excerpt text *between coders* for the same review, and invalid responses. It does **not** certify that the human interpretation of a review is correct.
- Numeric-only QA output: `reports/phase6s/v031_annotation_qa/report.json`; it contains aggregate counts plus CSV row numbers/error codes only, **never excerpts, review IDs, or notes**. The private CSVs are never modified by the validator.

**Privacy and spreadsheet safety:** Keep the sheets under `data/private/`, exclude that folder from Git and cloud sharing, and do not upload them to ChatGPT. Review excerpts are untrusted data. When opening CSVs in Excel, import `excerpt_text` explicitly as **Text**, not as an executable formula; disable external-data links/macros. Save as CSV UTF-8 without changing the exact eight headers. Avoid opening the sheets simultaneously in editors that could rewrite them unexpectedly.

**Blinding:** Coders A and B work independently. Do not show model outputs or RT verdicts, cross-share answer sheets, or adjudicate disagreements until both coders have finished. Reliability statistics and weighted model comparisons belong in a later phase.
