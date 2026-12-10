# mt-agent: progress report

Period covered: 2026-11-11 to 2026-11-24 (45 commits, 3 branches, 2 tags). Source of truth for every number below is
[plan.md](plan.md); runs are committed in `eval_runs/runs` and `eval_runs/judge`.

## 1. Summary

mt-agent classifies a log window as `normal` / `abnormal` and writes a 3-sentence explanation. It is evaluated on three
datasets (BGL, HDFS, Thunderbird) against the labels of mt-dataset.

- **Done: the classifier agent and its evaluation.** Five prompt/agent iterations (v0 to v1.2), a tool-using agent loop, a
  reference index with a `template_stats` tool, an accuracy eval, an explanation judge, and one final holdout run.
- **Result: accuracy 0.988 / 0.982 / 0.998 on the holdout** (BGL / HDFS / Thunderbird, 500 windows each, final model
  `mimo-2.6-flash`). The first baseline was 0.83 / 0.47 / 0.39.
- **Not done: the summary tree.** Store, tree builder, `open_node` and the summary orchestrator are still stubs. This is
  the main remaining work.

## 2. What was built

| Area | What exists | Where |
|---|---|---|
| Data | `DatasetReplaySource` reads mt-dataset into windows and strips the dataset's own label column so the agent never sees it | `sources/` |
| Splits | Frozen, stratified manifests: 2000 windows per dataset, 1500 `dev` / 500 `holdout`; holdout needs `--final` | `splits/`, `eval/make_splits.py` |
| LLM access | Per-role chat models through the LiteLLM proxy | `llm/factory.py` |
| Agent v0 line | Single call, no tools; versioned frozen prompts v0, v0.1, v0.2 | `agent/graph.py`, `agent/prompts/` |
| Agent v1 line | LangGraph tool-calling loop (`agent -> tools -> agent -> end`), ends with `submit_verdict`; prompts v1.0, v1.1, v1.2 | `agent/graph_v1.py` |
| Reference index | Per-label template counts built from the unused part of the full pool (70% indexed, 30% reserved for growing dev/holdout) | `reference/`, `mt_agent.reference.build` |
| Tool | `template_stats`: how often the lines' templates occur in normal vs abnormal reference data | `tools/template_stats.py` |
| Accuracy eval | Accuracy, abnormal recall/precision, FP/FN, parse failures, contradictions, stubs, tool-use rate, tokens; caching per version and model, `--workers`, `--retry-stubs`, `--final` | `eval/accuracy.py`, `eval/rescore.py` |
| Explanation judge | The mt-dataset 5-criterion judge (root cause, sequence summary, contrast, groundedness, speculation), with `--view raw` and `--evidence none/tools` | `eval/judge.py` |
| Tests | 94 test functions, fake model, no network | `tests/` |
| Docs | design decisions, build order and all results, run commands, model list | `docs/` |

Repo size: about 800 lines of agent/prompt code, 700 lines of eval code, and 91 recorded run files plus 18 judge runs.

## 3. Timeline

| Date | Work |
|---|---|
| 11-11 | Scaffold, design decisions, agent v0, dev/holdout splits, first accuracy eval |
| 11-12 | LiteLLM model routing, model guidance, **v0 baseline** on luna |
| 11-13 | **v0.1** (per-dataset notes), versioned prompts, cross-model comparison (luna, mimo, glm, deepseek) |
| 11-15 | Model decision, first full-dev run (1500 windows per dataset) with mimo |
| 11-17 | Found explanation/label contradictions and stub explanations; **v0.2** (explanation before the label) |
| 11-20 | v0.2 becomes default, reference index + `template_stats`, **agent v1.0 and v1.1**, first luna results |
| 11-21 | Full-dev v1.0 / v1.1 with luna and mimo; explanation judge built; judge findings; **agent v1.2** |
| 11-22 | v1.2 dev results, **holdout run** (once) and holdout judge run |
| 11-24 | Holdout results written up, next steps recorded |

## 4. Iterations and what each one changed

| Version | Change | Why |
|---|---|---|
| v0 | Zero-shot classify + explain, no tools | Baseline |
| v0.1 | Per-dataset notes on what each dataset treats as routine or abnormal | v0 flagged ordinary warnings as faults |
| v0.2 | Explanation generated before the classification; label copied from it; rule against placeholder or cut-off text | 32 of 4500 v0.1 rows had an explanation that contradicted the label |
| v1.0 | Tool loop with `template_stats`; the model decides when to call it | False positives were the main remaining error |
| v1.1 | Prompt asks for the tool whenever a line sounds alarming | Test whether more tool use helps |
| v1.2 | Explanation may only rest on the numbered log lines; no mention of the lookup or notes; claims point to line numbers | The judge failed groundedness because explanations cited the notes and the lookup |

### Accuracy progression

`mimo-2.6-flash`, `reasoning_effort: high`, temperature 0. Dev rows are the whole dev split (1500 windows per dataset),
except v1.2 (300 windows) and the holdout (500 windows).

| Version | BGL | HDFS | Thunderbird |
|---|---:|---:|---:|
| v0.1 (dev) | 0.951 | 0.952 | 0.969 |
| v0.2 (dev) | 0.958 | 0.977 | 0.983 |
| v1.0 (dev) | 0.986 | 0.977 | 0.999 |
| v1.1 (dev) | 0.992 | 0.977 | 0.999 |
| v1.2 (dev, n=300) | 0.997 | 0.980 | 0.997 |
| **v1.2 (holdout)** | **0.988** | **0.982** | **0.998** |

False positives (normal windows flagged abnormal), mimo, full dev: BGL 72 -> 63 -> 21 -> 11 (v0.1 -> v0.2 -> v1.0 -> v1.1);
Thunderbird 22 -> 26 -> 1 -> 1. Missed abnormals went 41 -> 3 on HDFS and 24 -> 0 on Thunderbird at v0.2.

The v0 baseline (luna, 100 windows) was 0.83 / 0.47 / 0.39, with 17, 39 and 61 normal windows flagged abnormal.

## 5. Evaluations and findings

1. **Dataset notes are the largest single jump** (v0 to v0.1: HDFS 0.47 -> 0.98 on luna, n=100).
2. **Small samples were optimistic.** At n=100 recall was 1.00 on every dataset; on full dev it was 0.945 (HDFS) and
   0.888 (Thunderbird). This is why all later decisions use the 1500-window dev split.
3. **Model choice.** On the same prompt and sample, mimo matched or beat luna on all three datasets (Thunderbird 0.99 vs
   0.91). At full size luna flagged 68 normal Thunderbird windows against mimo's 26. Final model: `mimo-2.6-flash`; luna is
   used for fast testing only. deepseek was dropped (slow, price close to luna, BGL assessments not trusted); glm was not
   pursued.
4. **Explanation-first ordering fixed a format bug, not only a style issue.** Contradictions 31 -> 0; accuracy beat the
   "explanation as label" ceiling on HDFS (0.977 vs 0.960).
5. **Tools cut false positives, and only where they are called.** Where the tool was not called, v1.0 answered exactly like
   v0.2. mimo BGL FP fell 63 -> 21 -> 11; recall stayed 1.000.
6. **More tool use is not automatically better.** v1.1 raised tool use from 23% to 92% of windows (luna) for +1 window on
   BGL at n=300; at 1500 it helps on BGL only (+0.6 to 0.9 points), and costs 1.7x input on luna but only 6% to 21% on mimo.
7. **The remaining BGL errors are a notes-versus-reference conflict.** On all remaining FPs the model reads the lookup
   ("zero abnormal-side lines") and then overrides it with the dataset notes.
8. **HDFS is a floor.** The same 35 windows (32 FP, 3 FN) are wrong in all six full-dev runs, for both models, with and
   without the tool. Not yet inspected.
9. **Explanations were failing the judge for the wrong reason.** Groundedness failed on 100 of 100 explanations. v1.0/v1.1 told
   the model to cite reference statistics, and 100% / 100% / 93% of explanations cited the notes or the lookup. v1.2 removed
   that (citation check near zero) with accuracy unchanged.
10. **Holdout (run once, nothing changed afterwards).** Matches dev within 1 point.

### Holdout: `agent-v1.2` + mimo (500 windows per dataset; judge on the first 100)

| | BGL | HDFS | Thunderbird |
|---|---:|---:|---:|
| Accuracy | 0.988 | 0.982 | 0.998 |
| Abnormal recall / precision | 0.996 / 0.984 | 0.988 / 0.976 | 1.000 / 1.000 |
| FP / FN / no verdict | 4 / 1 / 1 | 6 / 3 / 0 | 0 / 0 / 1 |
| Judge: root cause | 96% | 98% | 99% |
| Judge: sequence summary | 95% | 75% | 94% |
| Judge: contrast | 97% | 98% | 96% |
| Judge: groundedness | 87% | 84% | 79% |
| Judge: speculation | 92% | 100% | 97% |
| Judge: all five pass (human reference) | 79 (96) | 65 (56) | 75 (89) |

Against the dataset's human explanations the agent is ahead on HDFS and 14 to 17 points behind on BGL and Thunderbird
(all-five pass). That comparison is not like-for-like: the reference was written with per-line tags in view and judged on parsed
templates, while the agent sees raw lines only and is judged on raw lines.

## 6. Limits to state when presenting

- One run per cell at temperature 0; differences of 3 to 5 windows between versions are indicative only.
- Thunderbird has few abnormal windows (215 of 1500 on dev, 72 of 500 on holdout).
- The judge ran on 100 windows per dataset, and the raw-lines setup was not validated against the gold set.
- The v1.2 judge gain was not measured against a v1.1 baseline under the same judge settings; only the disappearance of the
  cited-source failure theme is shown.
- The holdout was run for v1.2 only. Earlier versions were compared on dev.
- `DEFAULT_VERSION` is still `classify-v0.2`. v1.2 is the frozen candidate and has not been promoted.

## 7. What still needs to be done

### Agent and evaluation

| Item | Priority | Notes |
|---|---|---|
| Promote v1.2 (or a successor) to `DEFAULT_VERSION` | next | Holdout is in; this is a config and docs change |
| Judge the dataset's own reference explanations under the same settings (`--view raw --evidence none`, same 100 windows) | non-priority | Turns the gap to the reference from an estimate into a measurement; about 300 judge calls |
| Look at the 35 HDFS windows that every variant gets wrong | open | Label noise, or windows the reference cannot separate |
| Decide notes vs reference for the remaining BGL false positives | open | The notes currently outrank the lookup |
| Optional v1.3: rules against stating durations, distinct-host counts and event order the lines do not show | optional | Targets HDFS sequence summary (75% on holdout) and groundedness (79% to 87%). Develop on dev only |
| Thunderbird contrast list ("aborted journal, offline device, ECC event") copied from the notes in 82 of 500 holdout explanations | known limit | Holdout is final, so not changed in v1.2 |
| Judge baseline of v1.1 under the v1.2 settings | optional | Would size the v1.2 gain |
| v2.0: explicit Thought -> Action -> Observation graph | later | For comparison against v1.x |

### System (build order steps 7 to 10)

| Step | State |
|---|---|
| 7. Store: SQLite `nodes` + `node_children`, cache leaves by window id | stub (interface only) |
| 8. Tree builder + `open_node` tool: combine `fan_in` (default 5) verdicts into a parent | stub |
| 9. Summary orchestrator: scope parsing, plan, parallel runs, cost confirmation above 200 windows, CLI `evaluate` | stub |
| 10. Later: EW watcher design, eager tree building, remote SQL | not started; `Watcher` and `Detector` have no-op interfaces |

Open design questions (from [design.md](design.md)): how to measure the quality of tree summaries (no ground truth yet),
what the early-warning component detects and triggers, and eager versus lazy tree building.

### Housekeeping

- `README.md` status line stops at v1.1 and still reads as if the judge does not exist; update it with v1.2 and the holdout result.
- Tag the frozen candidate (`agent-v1.2`), as was done for `agent-v0` and `agent-v0.1`.
