<!--
Generated/modified by AI Kilo Code 7.8.17-gratex-023, used model gti-litellm/mimo-2.6-flash.
-->

# mt-dataset

Pipeline code and data for the explanation dataset. See [CLAUDE.md](CLAUDE.md) for the pipeline overview and
[docs/validate_judge_grid_search_guide.md](docs/validate_judge_grid_search_guide.md) for installing and for the
full judge grid-search options.

## Run the deepseek_v7 judge check

`deepseek_v7` is `deepseek_v6` with its "normal lines presented as faults" rule kept for BGL only (Thunderbird
goes back to v5's behaviour). Details and the numbers behind it are in
`src/prompts/judge_criteria/deepseek_v7.py`. Scores from this check are exploratory: the restriction was chosen
after looking at the held-out split.

Run from the repository root, with `LITELLM_API_KEY` and `LITELLM_API_BASE` set (see the guide above).

```bash
# 1. Check the cost first: no network calls. Expect 1 config, 140 judge calls (search) and 70 (held_out).
uv run python -m src.review.validate_judge.search estimate \
  --space src/review/validate_judge/search_space_v7.json --split search --gold_file final_gold.json

# 2. Score v7 on the 140-item search split (temperature 0.25, effort high).
uv run python -m src.review.validate_judge.search grid \
  --space src/review/validate_judge/search_space_v7.json --split search --gold_file final_gold.json

# 3. Score it on the 70-item held-out split.
uv run python -m src.review.validate_judge.search grid \
  --space src/review/validate_judge/search_space_v7.json --split held_out --gold_file final_gold.json
```

- `--gold_file final_gold.json` is the default. Do not point it at `gold_all_human_reviewed.json`: that is the first
  review, before the two label rules, and scores against it differ (v6 at t=0.25 on the search split: 0.7015 on the
  first review, 0.718 on the final gold; see [Gold files](#gold-files)).
- Add `--max_workers 4` if the proxy rate-limits you (default 8 parallel calls).
- Each run writes `dataset_short/judge_runs/deepseek-v4.1-flash__t0.25__deepseek_v7__ehigh.json` and appends
  entries to `docs/llm_judge_validation_log.json`. Runs are resumable: re-running picks up the cached verdicts.
- Both split runs write the same run file; the second adds its items to it.

For reference, the earlier results on the same splits (relabeled gold, temperature 0.25, score = mean Youden's J):

| prompt | search (140) | held-out (70) |
|---|---|---|
| v5 | 0.607 | 0.625 |
| v6 | 0.718 | 0.652 |

## Gold files

The judge was validated against 210 human-reviewed sequences (70 per dataset), kept in `dataset_short/<dataset>/`:

| file | what it is |
|---|---|
| `gold_natural_human_reviewed.json`, `gold_supplemental_human_reviewed.json` | the reviewer's verdicts for the natural core (30 per dataset) and the supplemental part (40 per dataset) |
| `gold_all_human_reviewed.json` | both parts merged (`src/sampling/merge_gold.py`): the **first review**, before the two label rules. Not the final gold file. The first grid search (80 configs) and the v3-v6 search runs logged on 2026-10-21 to 2026-10-24T00:20 were scored against it |
| `final_gold.json` | **the final gold set**: the first review with the two label rules applied (`src/help_functions/relabel_gold.py`): criterion 1 fails if sentence 1 names a [normal]-tagged line as part of the cause (8 labels), criterion 3 fails if sentence 3 offers a [normal]-tagged line as part of what rules out the normal verdict (7 labels). 15 verdicts in 12 records changed, all PASS to FAIL; each carries a `label_revisions` entry. HDFS is unchanged. All later runs, the 140/70 split in `dataset_short/judge_split.json` and the final judge decision use it |

First review: 60, 13, 50, 19, 28 failing ratings on the five criteria (88 sequences with a fail); final gold set:
68, 13, 57, 19, 28 (94 sequences). Judge-run files in `dataset_short/judge_runs/` do not depend on the labels, so
any run can be re-scored against either file without new judge calls (`src.review.validate_judge.rescore`).

## Generate and judge the production set

The judge is final: `deepseek-v4.1-flash`, temperature 0.25, effort high, prompt `deepseek_v7` (logged as the
step-5 `decision` entry in `docs/llm_judge_validation_log.json`). Both scripts below need `LITELLM_API_KEY` and
`LITELLM_API_BASE`, run from the repository root, are resumable (finished results are kept in a `*.jsonl` file next
to the output, so re-running the same command picks up where it stopped) and append an entry to the manifest.

```bash
# 1. Explanations. bgl/thunderbird get the per-log [normal]/[abnormal] tags (src/prompts/bgl/prompt2.py);
#    hdfs gets only the block-level label. --llm_model has no default: it must be a model on the proxy.
uv run python -m src.explanation_creation.production_creation --dataset bgl --llm_model <model>

# 2. Judge them with the final config. Stores the 5 per-criterion verdicts (and the judge's evidence) in
#    metadata.hallucination-check; it does not accept or reject anything.
uv run python -m src.review.llm_as_judge.production_judge --dataset bgl
```

Defaults: input `dataset_short/<dataset>/production_not_explained.json`, then `production_explained.json`, then
`production_judged.json`. Add `--limit 5 --output_path <other file>` for a smoke test on the first 5 records.

Step-by-step setup and run guide (copy-paste commands for Windows, macOS and Ubuntu, 8 workers, datasets run one
after another): [docs/production_judge_guide.md](docs/production_judge_guide.md).

Results of the production run (pass rates per dataset and criterion, HDFS findings, how far to trust the judge):
[docs/production_judge_report.md](docs/production_judge_report.md).
