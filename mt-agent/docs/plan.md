# Build order

1. **Schemas + config loader**: load `config/default.yaml`, validate. (done)
2. **DatasetReplaySource**: read mt-dataset records into `Window`s; strips the BGL/Thunderbird label column; dev/holdout manifests in `splits/`. (done)
3. **LLM factory**: per-role chat models via `langchain-litellm`. (done)
4. **Agent v0**: single-shot classify + explain, no tools. Output parsed into `Verdict`. (done, run against the real LLM)
5. **Eval v0**: `python -m eval.accuracy`; accuracy, abnormal recall/precision, confusion matrix. (done; baseline recorded, see below)
6. **Reference index + `template_stats`**: per-label template counts from the unused part of the full pool; the first tool. (done: `python -m mt_agent.reference.build`, `tools/template_stats.py`)
6b. **Agent loop**: LangGraph tool-calling loop with `template_stats`. Compare against baseline.
   - v1.0 (built, dev results on luna below): the simple loop `agent -> tools -> agent -> end`, where the model's reasoning and its tool
     call are one LLM call. Same task, dataset notes and user message as `classify-v0.2`, so the comparison shows what the tools add.
   - v1.1 (built, full dev results on luna and mimo below): the same graph with a prompt that asks for the tool whenever a line sounds alarming.
   - v1.2 (built on branch `agent-v1.2`, dev results below): v1.1 whose explanation may only rest on what the explanation judge sees (the log lines); see "Why the judge fails the explanations" below.
   - v2.0 (later): the explicit Thought -> Action -> Observation graph with a separate thought step, to compare against v1.x.
7. **Store**: SQLite `nodes`, `node_children`, `windows`, `trees` behind the `Store` interface (`open_store(url)`, `register_backend`); leaves cached by dataset + window id + agent version and model. (done, offline-tested only)
8. **Tree builder + `open_node`**: `fan_in` children (config `tree.fan_in`, default 5, at least 2; CLI `--fan-in`) combined into a parent by a separate summarizer agent (`tree/summarizer.py`, prompt `summary-v1.0`; candidate `summary-v1.1`, chosen by `tree.summarizer_version`) that may call `open_node`. (done, offline-tested only)
9. **Summary orchestrator**: scope parsing (`last=N`, `first=N`, `sample=N[:seed]`, `ids=`, `all`), plan, parallel runs, confirmation, CLI `python -m mt_agent.cli evaluate | show | trees`. (done, offline-tested only; no real-model run yet, so the summarizer prompt is untried)
10. **Later**: EW design, eager mode, explanation judge, remote SQL.

## Agent versions

| Version | Prompt file | `prompt_version` | Where to find it |
|---|---|---|---|
| v0 (legacy) | `agent/prompts/classify_v0.py` | `classify-v0` | git tag `agent-v0`; baseline runs `eval_runs/runs/20261112-*` |
| v0.1 (legacy) | `agent/prompts/classify_v0_1.py` | `classify-v0.1` | git tag `agent-v0.1`; per-dataset notes on what the dataset labels as routine or abnormal; runs `eval_runs/runs/20261113-*`, scores below |
| v0.2 (**default**) | `agent/prompts/classify_v0_2.py` | `classify-v0.2` | v0.1 with the explanation before the classification; runs `eval_runs/runs/20261117-*`, `20261120-*`, scores below |

| v1.0 (**candidate**) | `agent/prompts/agent_v1_0.py` + `agent/graph_v1.py` | `agent-v1.0` | v0.2's task with a `template_stats` tool loop; not the default; luna dev runs `eval_runs/runs/20261120-13*`, `20261120-1815*` to `20261120-1816*`, mimo dev runs `20261121-01*`, `20261121-02*`, scores below |
| v1.1 (**candidate**) | `agent/prompts/agent_v1_1.py` + `agent/graph_v1.py` | `agent-v1.1` | v1.0 with a TOOLS section that asks for a lookup whenever a line sounds alarming; luna dev runs `eval_runs/runs/20261120-14[3-5]*`, `20261120-1815*` to `20261120-1816*`, mimo dev runs `20261121-01*`, `20261121-03*`, scores below |

| v1.2 (**candidate**, branch `agent-v1.2`) | `agent/prompts/agent_v1_2.py` + `agent/graph_v1.py` | `agent-v1.2` | v1.1 plus a WRITING THE EXPLANATION section: the explanation never cites the lookup, the reference collection or the dataset notes, and every claim points to line numbers; mimo dev runs `20261121-17*`, results in "Results of `agent-v1.2`" |

Each prompt version is a frozen file and a registry entry in `agent/prompts/__init__.py`. `agent.prompt_version: default`
resolves to the newest version (`DEFAULT_VERSION`); the others are legacy and run with `--prompt-version <name>`, with their
own model via `--model <name>`. Results are cached per version and model. Agent v1 (tools decide) has its own version name,
`agent-v1.0` (and `agent-v1.1`), and one of them becomes the default once its eval is in (as v0.2 did). The v0.x prompt line is closed: v0.2 is its last version.

## v0 baseline (first real invocation)

Run on 2026-11-12: `azure/gpt-6-luna`, `reasoning_effort: high`, prompt `classify-v0`, `dev` split,
100 windows per dataset (one call each). Per-window results are in `eval_runs/runs/`.

| Dataset | Accuracy | Abnormal recall | Abnormal precision | Normal flagged abnormal | Parse failures |
|---|---:|---:|---:|---:|---:|
| BGL | 0.83 | 1.00 | 0.75 | 17 of 50 | 0 |
| HDFS | 0.47 | 0.72 | 0.48 | 39 of 50 | 0 |
| Thunderbird | 0.39 | 1.00 | 0.19 | 61 of 86 | 0 |

(The 4-window file `20261112-035956_bgl_dev.jsonl` is a smoke test, not part of the baseline.)

What it shows:

- Structured output works: no parse failures on 300 calls.
- v0 over-flags. It rarely misses an abnormal window (except HDFS, 14 of 50 missed), but it labels many normal windows abnormal.
  Thunderbird is the worst case: the explanations cite ordinary warnings such as gmetad "no answer" or sendmail retries as faults.
  Whether those windows are truly normal or the gold labels are lenient is not yet checked.
- Thunderbird has only 14 abnormal windows in the sample, so its recall (1.00) is not reliable.
- Cost: about 630k input and 145k output tokens for the 300 calls.

## v0.1 results

Run on 2026-11-13: `azure/gpt-6-luna`, `reasoning_effort: high`, prompt `classify-v0.1`, `dev` split, same 100 windows per dataset as the baseline.

| Dataset | Accuracy (v0 -> v0.1) | Abnormal recall | Abnormal precision | Normal flagged abnormal | Parse failures |
|---|---:|---:|---:|---:|---:|
| BGL | 0.83 -> 0.93 | 1.00 | 0.88 | 7 of 50 | 0 |
| HDFS | 0.47 -> 0.98 | 1.00 | 0.96 | 2 of 50 | 0 |
| Thunderbird | 0.39 -> 0.91 | 1.00 | 0.61 | 9 of 86 | 0 |

The notes were derived from the `dev` split and scored on a sample of it, so this overstates how well v0.1 generalises; the
`holdout` split is the check. About 720k input and 122k output tokens for the 300 calls.

To beat in step 6: the accuracy numbers above, on the same `--seed` and `--n`.

## v0.1 cross-model comparison

Same prompt (`classify-v0.1`), same `dev` samples (100 per dataset), `reasoning_effort: high`, 2026-11-13.
Runs: `eval_runs/runs/20261113-21*` (mimo), `20261113-222*` (glm), `20261113-2205*` (deepseek, BGL only — it was
not run on HDFS/Thunderbird). `azure/gpt-6-luna` row repeats the v0.1 results above for reference.

| Model | Dataset | Accuracy | Abnormal recall | Abnormal precision | Normal flagged abnormal | Parse failures |
|---|---|---:|---:|---:|---:|---:|
| azure/gpt-6-luna | BGL | 0.93 | 1.00 | 0.88 | 7 of 50 | 0 |
| azure/gpt-6-luna | HDFS | 0.98 | 1.00 | 0.96 | 2 of 50 | 0 |
| azure/gpt-6-luna | Thunderbird | 0.91 | 1.00 | 0.61 | 9 of 86 | 0 |
| mimo-2.6-flash | BGL | 0.96 | 1.00 | 0.93 | 4 of 50 | 0 |
| mimo-2.6-flash | HDFS | 0.98 | 1.00 | 0.96 | 2 of 50 | 0 |
| mimo-2.6-flash | Thunderbird | 0.99 | 1.00 | 0.93 | 1 of 86 | 0 |
| glm-5.3-flash | BGL | 0.93 | 0.98 | 0.89 | 6 of 50 | 0 |
| glm-5.3-flash | HDFS | 0.97 | 0.98 | 0.96 | 2 of 50 | 0 |
| glm-5.3-flash | Thunderbird | 0.95 | 1.00 | 0.74 | 5 of 86 | 0 |
| deepseek-v4.1-flash | BGL | 0.96 | 1.00 | 0.92 | 4 of 49 | 0 |

What it shows:

- On this sample, `mimo-2.6-flash` matches or beats `azure/gpt-6-luna` on all three datasets with the same prompt,
  most notably on Thunderbird (0.99 vs 0.91 accuracy, precision 0.93 vs 0.61 — far fewer normal windows flagged abnormal).
  `deepseek-v4.1-flash` is in the same range on BGL (its only dataset so far).
- `glm-5.3-flash` is close to `gpt-6-luna` on BGL/HDFS but is the one model that misses an abnormal BGL/HDFS window
  (recall 0.98, not 1.00) — worth checking whether that's a near-miss or a real gap before relying on it.
- Token cost per 300 calls: mimo 910k in / 106k out, glm 751k in / 76k out — both cheaper on output tokens than
  `gpt-6-luna`'s 720k in / 122k out for the same prompt and sample.
- Dropped `deepseek-v4.1-flash` from consideration: slow, pricing close to `gpt-6-luna`, and its BGL assessments were
  distrusted enough to not want them weighted in the agent. Not running it on HDFS/Thunderbird.

## v0.1 full-dev runs (mimo-2.6-flash)

Run on 2026-11-15: `mimo-2.6-flash`, `reasoning_effort: high`, prompt `classify-v0.1`, whole `dev` split (1500 windows per
dataset, 750 abnormal on BGL/HDFS, 215 on Thunderbird). Runs: `eval_runs/runs/20261115-211926_bgl*`,
`20261115-211931_hdfs*`, `20261115-220600_thunderbird*`. The earlier files from that day (`161344`, `164215`, `213913`) are
interrupted partial runs that the later runs resumed from the cache; they are not separate results. There is no
`gpt-6-luna` run at this size, so there is no same-size comparison with it yet.

| Dataset | n | Accuracy | Abnormal recall | Abnormal precision | Missed abnormal (FN) | Normal flagged abnormal (FP) | Parse failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| BGL | 1500 | 0.951 | 0.999 | 0.912 | 1 | 72 | 0 |
| HDFS | 1500 | 0.952 | 0.945 | 0.958 | 41 | 31 | 0 |
| Thunderbird | 1500 | 0.969 | 0.888 | 0.897 | 24 | 22 | 0 |

Tokens: BGL 4.8M in / 0.59M out, HDFS 4.8M in / 0.61M out, Thunderbird 3.9M in / 0.43M out.

What it shows:

- The n=100 results were optimistic. Recall of 1.00 on HDFS and Thunderbird does not hold at full size (0.945 and 0.888), and
  Thunderbird accuracy and precision fall from 0.99 and 0.93 to 0.97 and 0.90. The Thunderbird sample had only 14 abnormal
  windows, which is why its recall was flagged as unreliable.
- BGL errors are almost all false positives (72 vs 1 miss). The model flags normal windows that carry FATAL-level or "error"
  wording (e.g. ciod "Error creating node map", "Missing reverse cable", "program interrupt: fp compare").

### Finding: the explanation often contradicts the classification

`Verdict` has two fields, `classification` and `explanation`, and eval scores only `classification`. In 32 of 4500 rows
the explanation's own opening verdict ("This log sequence is abnormal because ...") disagrees with `classification`:

| Dataset | Rows where they disagree | Explanation matches gold | Classification matches gold |
|---|---:|---:|---:|
| BGL | 1 | 1 | 0 |
| HDFS | 12 | 12 | 0 |
| Thunderbird | 19 | 18 | 1 |

- Every contradiction has the same direction: `classification: normal` with an explanation that says abnormal. The reverse
  never happens.
- In 31 of the 32 the explanation is the correct one, and it usually names the real fault (e.g. Thunderbird
  "EXT3-fs error ... Journal has aborted", HDFS re-replication "ask ... to replicate" followed by "Transmitted block").
  These are missed abnormals that the reasoning did catch, not cases where the model never saw the evidence. In the one
  other case (Thunderbird) the classification was right and the explanation wrong.
- This accounts for 31 of the 66 misses (BGL 1 of 1, HDFS 12 of 41, Thunderbird 18 of 24). If the explanation's stated
  verdict were used instead, accuracy would be about BGL 0.952, HDFS 0.960, Thunderbird 0.981. This is a diagnostic based on
  the explanation's first words, not a scored result.
- Hypothesis, not tested: `Verdict` lists `classification` before `explanation`, so the model may commit to a label before
  it has reasoned. Putting the reasoning first, or deriving the label from it, is the first thing to try.

### Finding: stub explanations

Some rows have an explanation that is a placeholder or cut off, not an explanation. `eval.accuracy` and `eval.rescore` now
count these as `stubs` (explanation under 60 characters, or not ending in sentence punctuation):

| Dataset | Stub explanations | Of which the literal `placeholder` |
|---|---:|---:|
| BGL | 7 | 0 |
| HDFS | 22 | 14 |
| Thunderbird | 25 | 1 |

- All 15 `placeholder` rows but one are abnormal windows classified normal (13 of the 41 HDFS misses, 1 of the 24
  Thunderbird misses). The other 22 or so are cut off mid-sentence (for example ending in "(" or after "consists solely of"),
  mostly on normal windows that were classified correctly.
- Stubs parse fine, so "parse failures: 0" does not catch them. They are reported separately and do not change the
  headline accuracy. `--retry-stubs` calls the agent again for them.
- An earlier version of this note counted 8 HDFS and 3 Thunderbird cut-off rows; that check only looked at the length, and the
  punctuation check above finds more.

### Format fixes (eval checks, `classify-v0.2`)

- Eval now reports `contradictions`, `stubs` and `accuracy_by_explanation` next to the headline numbers
  (`python -m eval.rescore RUN.jsonl` re-reads finished runs with no model calls). The v0.1 numbers in the tables above are unchanged.
- `classify-v0.2` (candidate, not the default) is v0.1 with the explanation generated before the classification (new
  `ReasonedVerdict` schema, field order is generation order), a rule that the classification is copied from the explanation's
  first words, and a rule against placeholder or cut-off explanations. Dataset notes are v0.1's.
- Run on 2026-11-17 to 2026-11-20; results below. The commands are in [run-format-fix-evals.md](run-format-fix-evals.md).

## v0.2 full-dev runs

Run on `mimo-2.6-flash` (2026-11-17) and `azure/gpt-6-luna` (2026-11-20), both `reasoning_effort: high`, temperature 0,
prompt `classify-v0.2`, whole `dev` split (1500 windows per dataset). Runs: `eval_runs/runs/20261117-225442_hdfs*`,
`20261117-232459_thunderbird*` (mimo), `20261120-110029_hdfs*`, `20261120-112247_thunderbird*` (luna). The n=300 pilot runs
on `20261117-22*` are subsets of the same sample. No full-dev v0.2 run on BGL (n=300 only: accuracy 0.967 vs v0.1 0.970).

mimo-2.6-flash, v0.1 -> v0.2:

| Dataset | Accuracy | Abnormal recall | Missed abnormal (FN) | Normal flagged abnormal (FP) | Contradictions | Stubs |
|---|---:|---:|---:|---:|---:|---:|
| HDFS | 0.952 -> **0.977** | 0.945 -> 0.996 | 41 -> 3 | 31 -> 32 | 12 -> 0 | 22 -> 7 (1 after cleanup) |
| Thunderbird | 0.969 -> **0.983** | 0.888 -> 1.000 | 24 -> 0 | 22 -> 26 | 19 -> 0 | 25 -> 1 (0 after cleanup) |

`azure/gpt-6-luna`, v0.2, against mimo v0.2:

| Dataset | Accuracy (luna / mimo) | FP (luna / mimo) | FN (luna / mimo) | Precision (luna / mimo) | Stubs (luna) |
|---|---:|---:|---:|---:|---:|
| HDFS | 0.976 / 0.977 | 33 / 32 | 3 / 3 | 0.958 / 0.959 | 0 |
| Thunderbird | 0.955 / 0.983 | 68 / 26 | 0 / 0 | 0.760 / 0.892 | 0 |

Tokens (in / out): mimo HDFS 4.9M / 0.61M, Thunderbird 4.0M / 0.46M; luna HDFS 3.6M / 0.66M, Thunderbird 3.4M / 0.61M.

What it shows:

- The explanation-first order removes the contradiction problem: 31 contradictions at v0.1, 0 at v0.2, parse failures 0.
- The accuracy gain is all in missed abnormals (FN 41 -> 3 and 24 -> 0). False positives did not improve and are now the main
  error: BGL 72 (v0.1, full dev), HDFS 32, Thunderbird 26.
- On HDFS v0.2 (0.977) beats the v0.1 "explanation as label" ceiling (0.960), so reasoning first helped beyond making the label
  match the explanation. On Thunderbird it only matches that ceiling (0.981 -> 0.983).
- Same sample: on HDFS luna and mimo make the same errors (32 of luna's 33 FP are mimo's). On Thunderbird luna flags 68 normal
  windows to mimo's 26, and mimo's 26 are all among them. Many of luna's extra ones cite real-looking faults (NFS server not
  responding, syslog-ng "Too many open files", SCSI I/O errors); whether the gold labels are lenient there is not checked.
  This confirms the n=100 lead of mimo over luna at full size for HDFS and Thunderbird; BGL was not run with luna.
- The remaining mimo v0.2 "stubs" were mostly a format leak, not placeholders: 6 HDFS rows and 1 Thunderbird row have the label
  or a JSON closing appended to the explanation (`...\n"classification": normal}`, `...\n"}`), all on correctly classified
  normal windows. One HDFS row is a real cut-off. `clean_explanation` in `agent/graph.py` now strips the leak from new verdicts,
  and the stub check applies it too, so rescoring the old runs gives the "after cleanup" numbers above. Old cached rows keep
  the leak in the file.

### Decisions

- `classify-v0.2` is the default prompt (`DEFAULT_VERSION`); `classify-v0` and `classify-v0.1` are legacy. The v0.x prompt
  iteration stops here; work continues on the v1 agent (tools decide), which gets its own version name.
- Model: the final model is `mimo-2.6-flash`, and final tests use it. `azure/gpt-6-luna` stays the config default and is used for
  fast testing only; it is not used for final numbers. Anything compared with these results must name the model.
- The holdout split has not been run for v0.2. Run it once, with mimo, when the agent being evaluated is frozen.

## agent-v1.0 results (azure/gpt-6-luna, dev)

Run on 2026-11-20 with `azure/gpt-6-luna`, `reasoning_effort: high`, temperature 0, `agent.max_steps: 5`. mimo was not available, so these
are not final-model numbers. Every comparison below is luna against luna on the same window ids (the n=300 samples are subsets of
the full dev run). Runs: `eval_runs/runs/20261120-13*` and `20261120-135759_thunderbird*` (v1.0), `20261120-110029_hdfs*`,
`20261120-112247_thunderbird*`, `20261120-142013_bgl*`, `20261120-142418_hdfs*` (v0.2).

| Dataset | n | v0.2 acc / FP / FN | v1.0 acc / FP / FN | Windows that called the tool | v1.0 right, v0.2 wrong (tool called) | v0.2 right, v1.0 wrong |
|---|---:|---|---|---:|---:|---:|
| BGL | 300 | 0.927 / 22 / 0 | **0.970** / 9 / 0 | 23% | 13 | 0 |
| HDFS | 300 | 0.980 / 6 / 0 | 0.980 / 6 / 0 | 5% | 0 | 0 |
| Thunderbird | 300 | 0.927 / 22 / 0 | **0.997** / 1 / 0 | 19% | 21 | 0 |
| Thunderbird | 1500 | 0.955 / 68 / 0 | **0.998** / 3 / 0 | 19% (280) | 65 | 0 |

What it shows:

- The gain is all false positives, and all of it comes from windows where the model called `template_stats`. Where it did not call the
  tool, v1.0 answered exactly like v0.2 on every window of every dataset. Recall stays 1.00; parse failures 0; no tool errors, no
  format errors, no step-cap hits; at most 2 tool rounds (BGL), 1 elsewhere.
- The model calls the tool mostly on windows that are normal (BGL 59 of 68 tool windows, Thunderbird 56 of 57): it asks when a normal
  window has alarming-looking lines. Its explanations then cite the reference ("zero abnormal-side lines versus 72,601 normal lines") to
  dismiss lines such as "Out of memory" or "shutdown failed" that v0.2 treated as faults. About two thirds of the calls omit `lines`.
- Where the false positives remain, the tool mostly was not called: 8 of the 9 on BGL, 6 of 6 on HDFS, 1 of 3 on Thunderbird (full).
  An offline check with the reference index (no model calls) says that on BGL 6 of the 9 would have looked routine to the reference
  and no abnormal window does; on HDFS all 6 look suspect to it, so more tool use is not expected to help there. That is what v1.1 tries.
- Cost: input tokens per window about 1.5x v0.2 (BGL 2.7k -> 4.1k, HDFS 2.4k -> 3.2k, Thunderbird 2.3k -> 3.5k); output is about the
  same. A window that calls the tool uses about 6.4k to 7.0k input tokens.
- Caveats: HDFS shows nothing because the tool was used on only 16 windows; the BGL and Thunderbird gains are on dev, which is not the
  holdout; the abnormal class is small on Thunderbird (215 of 1500).

### Next

- ~~Run `agent-v1.1`~~ Done at n=300, see the v1.1 section below: the two are within noise there, so n=300 cannot choose between them.
- ~~Run **both `agent-v1.0` and `agent-v1.1` on the full dev split (1500 windows per dataset), first with luna, later with mimo**~~ Done, see the full-dev section at the end:
  (commands in `docs/run-format-fix-evals.md` section 8). Compare per dataset: accuracy, FP, FN, tool-use rate, input tokens, and
  the windows where the two disagree. Also run `classify-v0.2` on the same full dev as the baseline (BGL luna is the only one missing).
  Open questions for the full runs: does v1.1's extra tool use ever beat v1.0 outside noise (the n=300 gap was 1 to 3 windows), does
  the notes-versus-reference conflict on BGL (see the v1.1 section) show up more often at 1500, and is the mimo model more or less
  willing to let the reference override the notes than luna.
- Promote a v1 version to `DEFAULT_VERSION` (the full-dev luna and mimo results are in; recommendation in the last section), then use the mimo runs for the
  final numbers. The mimo bar: HDFS 0.977, Thunderbird 0.983 (full dev, v0.2), BGL 0.967 (v0.2, n=300).
- False positives are the open problem for every dataset, so v1 is judged on FP as well as accuracy.
- Not done: the holdout run and `glm-5.3-flash` on v0.2.


## agent-v1.1 results (azure/gpt-6-luna, dev, n=300)

Same setup as v1.0 (luna, `reasoning_effort: high`, temperature 0, `max_steps: 5`), same 300 window ids per dataset, so every comparison is
luna against luna. Runs: `eval_runs/runs/20261120-143700_bgl*`, `20261120-144637_hdfs*`, `20261120-145530_thunderbird*` (v1.1).
Not final-model numbers.

| Dataset | v0.2 acc / FP | v1.0 acc / FP | v1.1 acc / FP / FN | Windows that called the tool (v1.0 -> v1.1) | v1.1 right, v1.0 wrong | v1.0 right, v1.1 wrong |
|---|---|---|---|---:|---:|---:|
| BGL | 0.927 / 22 | 0.970 / 9 | **0.973** / 8 / 0 | 23% -> 92% | 1 | 0 |
| HDFS | 0.980 / 6 | 0.980 / 6 | 0.980 / 6 / 0 | 5% -> 97% | 0 | 0 |
| Thunderbird | 0.927 / 22 | **0.997** / 1 | 0.993 / 2 / 0 | 19% -> 85% | 1 | 2 |

What it shows:

- The prompt change does what it was written to do on tool use (about 4x more windows call the tool) and gains almost nothing: net +1
  window on BGL, 0 on HDFS, -1 on Thunderbird. Recall stays 1.00; parse failures 0; no format errors, no step-cap hits, no tool errors.
  Every tool window uses exactly one round, and every call omits `lines` (v1.0 omitted it in about two thirds).
- Windows without a tool call still answer exactly like v0.2 (BGL 23, HDFS 8, Thunderbird 45 windows, 0 differences).
- BGL: the hypothesis "the remaining false positives are windows where the tool was not called" is wrong. v1.1 calls the tool on all 8
  remaining FPs (7 of them had no call in v1.0) and still says abnormal. The explanations show why: the model reads the lookup (e.g. both
  templates have zero abnormal-side lines) and then overrides it with the BGL notes in the prompt ("program interrupt" and "data store
  interrupt" are abnormal events), saying so explicitly. The bottleneck is the notes outranking the tool, not tool use. The one BGL
  window v1.1 fixed is one where the model let the reference win.
- Thunderbird: the two new FPs and the one fix are noise-level swaps on windows where v1.0 had already called the tool (adagio_dp_opt_t
  segfaults, fiber-latch reports); the model reads the same reference and decides differently. This is the same
  evidence-versus-notes conflict, in both directions.
- HDFS: no change, as expected; the 6 FPs look suspect to the reference too.
- Cost: input tokens per window v0.2 -> v1.0 -> v1.1: BGL 2.7k -> 4.1k -> 7.1k, HDFS 2.4k -> 3.2k -> 7.5k, Thunderbird 2.3k -> 3.5k -> 6.5k,
  so v1.1 costs about 2.6x to 3.1x the input of v0.2 for the same accuracy as v1.0. Output tokens are +8% to +19% over v1.0.

Conclusion: v1.0 is the better candidate on cost and equal or better on accuracy; v1.1's "always look up" does not pay. The caveat is that
all deltas between v1.0 and v1.1 are 1 to 3 windows out of 300 and are within run noise.

## agent-v1.0 and v1.1 on the full dev split (luna and mimo)

Both models with `reasoning_effort: high`, temperature 0, `max_steps: 5`, prompts `classify-v0.2`, `agent-v1.0`, `agent-v1.1`, whole `dev` split
(1500 windows per dataset, 750 abnormal on BGL and HDFS, 215 on Thunderbird). Runs: luna `eval_runs/runs/20261120-181548` to `20261120-181618`;
mimo `20261121-010215` to `20261121-010231`, `20261121-014805_hdfs*` (v1.1), `20261121-023637` to `20261121-023640` and `20261121-031321_thunderbird*` (v1.1).
Where a run file of the same dataset, version and model exists more than once (n=300 pilots, partial or interrupted runs such as the 1427-row
`20261121-000043_bgl*` and the 227-row `20261121-004701_hdfs*`), the latest file with all 1500 windows is the one scored. Every comparison below is on the same window ids.
mimo is the final model; luna is the cheap-test model.

Accuracy (FP / FN). A parse failure counts as wrong and is in none of the two counts.

| Model | Dataset | classify-v0.2 | agent-v1.0 | agent-v1.1 |
|---|---|---|---|---|
| luna | BGL | 0.906 (141 / 0) | 0.955 (66 / 1) | **0.964** (54 / 0) |
| luna | HDFS | 0.976 (33 / 3) | 0.977 (32 / 3) | 0.977 (32 / 3) |
| luna | Thunderbird | 0.955 (68 / 0) | 0.998 (3 / 0) | 0.998 (3 / 0) |
| mimo | BGL | 0.958 (63 / 0) | 0.986 (21 / 0) | **0.992** (11 / 0), 1 parse failure |
| mimo | HDFS | 0.977 (32 / 3) | 0.977 (32 / 3) | 0.977 (32 / 3) |
| mimo | Thunderbird | 0.983 (26 / 0) | 0.999 (1 / 0), 1 parse failure | 0.999 (1 / 0) |

Windows that called `template_stats`, and input tokens per window (v0.2 / v1.0 / v1.1):

| Model | Dataset | Tool windows v1.0 -> v1.1 | Input tokens per window |
|---|---|---|---|
| luna | BGL | 26% -> 94% | 2.7k / 4.2k / 7.1k |
| luna | HDFS | 4% -> 97% | 2.4k / 3.1k / 7.4k |
| luna | Thunderbird | 19% -> 85% | 2.3k / 3.5k / 6.6k |
| mimo | BGL | 90% -> 100% | 3.3k / 8.2k / 8.9k |
| mimo | HDFS | 99% -> 100% | 3.3k / 9.5k / 10.1k |
| mimo | Thunderbird | 63% -> 84% | 2.7k / 6.4k / 7.7k |

What it shows:

- Both v1 versions beat v0.2 on BGL and Thunderbird with both models, and the gain is false positives only. mimo v1.1 against mimo v0.2: BGL FP 63 -> 11,
  Thunderbird 26 -> 1, recall 1.000 on both. The mimo bar from the v0.2 section (HDFS 0.977, Thunderbird 0.983, BGL 0.967 at n=300) is cleared on
  both; the full-dev BGL v0.2 number for mimo is 0.958, not 0.967. Windows that v0.2 got right and a v1 version got wrong: 0 to 3 per run (largest: luna BGL v1.0, 3), against 24 to 87 the other way on BGL and Thunderbird.
- HDFS does not move: the same 35 windows (32 FP, 3 FN) are wrong in all six runs (luna v0.2 has a 36th), i.e.
  for both models, with and without the tool, and mimo calls the tool on 99% to 100% of HDFS windows. HDFS is a floor, not a prompt or tool problem; why those 35
  are wrong (label noise or windows the reference cannot separate) is not looked at yet.
- v1.1 against v1.0 at 1500: the n=300 verdict "within noise" does not hold for BGL. Windows v1.1 gets right and v1.0 wrong / the reverse: luna BGL 16 / 3
  (exact sign test p = 0.004), mimo BGL 14 / 5 (p = 0.06). Thunderbird: luna 2 / 2, mimo 1 / 0, nothing. HDFS: 0 / 0 for both. So v1.1 helps on BGL only, by 0.6 to 0.9 points.
- The notes-versus-reference conflict is still the BGL bottleneck. All 54 remaining luna v1.1 FPs and all 11 remaining mimo v1.1 FPs called the tool. 8 of mimo's 11
  explanations mention the reference statistics (keyword check; the explanations were not read one by one). mimo lets the reference win more often than luna: 11 FPs
  against 54 on the same 750 normal windows, and 9 of mimo's 11 are also luna FPs.
- The two models use the tool differently under v1.0. luna calls it on 4% to 26% of windows, mimo on 63% to 99%, so mimo v1.0 already behaves like v1.1. That is why v1.1 is cheap on mimo
  (input +9% BGL, +6% HDFS, +21% Thunderbird over v1.0) and expensive on luna (x1.7, x2.4, x1.9). mimo's v1.0 calls pass `lines` in 57% to 78% of cases; its v1.1 calls pass it in 1% to 4% (luna v1.1: 0%).
  mimo v1.0 also costs the most output (HDFS 0.92k tokens per window, against 0.41k at v0.2).
- Reliability of the loop: no step-cap hits, at most 2 tool rounds, one tool error in all 18 runs (mimo Thunderbird v1.1: the model called a misspelled `submit_vercept_verdict`, then answered correctly), luna 0 format errors and 0 parse failures. mimo v1.0 has windows with a format error
  (reply without a verdict call; the graph nudges it and retries): BGL 16, HDFS 18, Thunderbird 27 windows, against 2, 0, 5 under v1.1. All but one of them ended with the right label.
  Two windows ended as parse failures (BGL v1.1 and Thunderbird v1.0, both gold normal, both "no tool call in the reply" after the retries) and count as wrong.
  Explanation checks: 0 contradictions (one each on mimo HDFS v1.0 and v1.1), stubs 0 to 4 per run (luna BGL v1.1 has 4).
- Caveats: dev split, not the holdout; abnormal class is small on Thunderbird (215); one run per cell at temperature 0, so the 3 to 5 window differences in the v1.0/v1.1 comparison are indicative only (except luna BGL).

### Recommendation

- With mimo, `agent-v1.1` is at least as accurate as `agent-v1.0` on every dataset, has fewer format errors, and costs 6% to 21% more input. With luna the gain on BGL costs 1.7x input, so v1.1 is only
  worth it on the final model. Take `agent-v1.1` + `mimo-2.6-flash` as the frozen candidate for the holdout run. `DEFAULT_VERSION` is not changed yet.
- The remaining errors are HDFS (35 windows, same for every variant) and BGL (11 FPs for mimo v1.1). Look at those two sets before adding anything; the BGL ones need a decision on the notes
  versus the reference (see the BGL findings above), the HDFS ones on whether the gold labels or the reference are the cause.
- Run the holdout split once, with mimo and the frozen agent, when that is settled. (done with `agent-v1.2`, see "Holdout: `agent-v1.2` + mimo")

## Why the judge fails the explanations, and `agent-v1.2`

Only the label had been measured; the explanations were checked for contradictions and stubs only. The mt-dataset 5-criterion judge
(`eval.judge`, `docs/running.md` section 9) was run on 100 mimo `agent-v1.1` dev windows per dataset. Findings (failure reasons read, keyword counts
below are over the reasons of the first run, which showed the judge parsed templates, so only the criteria it does not distort are quoted):

- The judge sees the numbered log lines, the per-line `[normal]`/`[abnormal]` tags (BGL, Thunderbird), a template frequency table (HDFS) and the
  label. It does not see the dataset notes or the `template_stats` result, which the agent used and cited.
- **Groundedness failed for 100 of 100 explanations on every dataset.** Part of it was an artifact of showing the judge templates instead of the
  raw lines the agent cited (fixed by `--view raw`); what remained in the 5-window raw smoke test (BGL) was the citation of the lookup and the notes.
- The same keyword check on all 1500 dev explanations (`eval.accuracy` now prints it: "explanations citing the dataset notes or the reference
  lookup") says how common that is for mimo: v0.2 BGL 61%, HDFS 25%, Thunderbird 49%; v1.0 99%, 100%, 89%; **v1.1 100%, 100%, 93%**. v1.0 and v1.1 tell the
  model "cite reference statistics as such", which is the instruction that makes it worse than v0.2.

What the failure reasons say, by theme (the tag theme and the HDFS table are what the judge adds over the agent's view):

| Theme | Where it fails | Example |
|---|---|---|
| Cites the lookup or reference counts | groundedness, speculation, contrast (BGL contrast 12 of 15, HDFS 10 of 12) | "zero abnormal-side lines", "58 normal windows"; a misquoted share ("22% of normal windows" against the table's 78%) |
| Cites the dataset notes | speculation (Thunderbird 12 of 61) | "the dataset flags re-replication", "designated routine in BGL" |
| Recites the usual order of events instead of the line order | HDFS sequence summary: 25 of 28 failures are about order or position, 13 the same one | "from allocation through replication" while line 1 is a receive before the allocation |
| Adds detail no line carries | BGL / Thunderbird sequence summary and speculation | "roughly 15-second intervals", "many nodes", "coordinated sweep", miscounted lines |
| Names a mechanism no line names | speculation (BGL 30, Thunderbird 37, HDFS 9 of the reasons mention an unsupported mechanism or inference) | "back-pressure", "DataBlockScanner", "dotted-zero format marks start-up dumps" |
| Folds neighbouring lines into the cause | root cause (Thunderbird 4 of 6) | an abnormal cause that includes the [normal] read-only remount line next to the [abnormal] journal abort |

`agent-v1.2` (`prompts/agent_v1_2.py`, branch `agent-v1.2`) is v1.1 with its closing "cite reference statistics" sentence removed and a
`## WRITING THE EXPLANATION` section added, one rule per theme: decide with everything, then write for a reader who has only the numbered lines;
no mention of the lookup, reference collection or notes; every claim points to line numbers; no purpose, mechanism, timing or cause-and-effect the lines do not state;
sentence 1 names only the deciding event; sentence 2 follows the line order and says how the window starts and ends; sentence 3 contrasts with something visible
in the lines; a final self-check pass. Same graph, tools, notes and nudges as v1.1.

- Designed for the strictest judge (`--evidence none`: lines, tags and label only), so it also holds if the lookup output is not shown to the judge.
  The `--evidence tools` option of `eval.judge` (shows the judge the lookup output) is the other way to the same goal and is not needed for v1.2.
- **Not run yet.** No LiteLLM access where it was written. The commands are in `docs/run-format-fix-evals.md` section 10: 100 windows per dataset with mimo,
  v1.1 from the cache for comparison, then the judge on both under the same settings. Open risks: accuracy could drop because the explanation is written
  first and now cannot lean on the lookup (watch FP and FN against v1.1: BGL 11 FP, HDFS 32 FP and 3 FN, Thunderbird 1 FP in full dev), and the cause of a notes-driven verdict can
  become circular (criterion 1).
- The keyword check is a diagnostic, not the judge: it finds citations of the notes and the lookup, not invented details or wrong order.
- Decision rule: if accuracy holds and groundedness and speculation approach the reference column, v1.2 replaces v1.1 as the candidate for the holdout run; if not, read
  the remaining failure reasons first (which theme is left) before changing the prompt.

### Results of `agent-v1.2` (mimo, dev)

Agent runs on 300 dev windows per dataset (`20261121-171024` BGL, `-171900` HDFS, `-173047` Thunderbird), judge on the first 100 of each (`--view raw --evidence none`,
the strictest setting: lines, tags and label only). Both are committed (`eval_runs/runs`, `eval_runs/judge`).

| | BGL | HDFS | Thunderbird |
|---|---|---|---|
| Accuracy v1.1 -> v1.2 (same 300 windows) | 0.990 -> 0.997 | 0.980 -> 0.980 | 1.000 -> 0.997 (one parse failure, not a wrong label) |
| Abnormal recall / false positives | 1.0 / 1 | 1.0 / 6 | 1.0 / 0 |
| Tool called | 300 of 300 | 300 of 300 | 251 of 300 |
| Judge: root cause (agent / reference) | 98% / 100% | 99% / 77% | 99% / 97% |
| Judge: sequence summary | 92% / 99% | **76%** / 99% | 86% / 97% |
| Judge: contrast | 99% / 98% | 99% / 56% | 95% / 98% |
| Judge: groundedness | 87% / 100% | 86% / 97% | 85% / 99% |
| Judge: speculation bounded | 94% / 100% | 100% / 100% | 99% / 100% |
| All five pass (of 100) | 80 / 97 | 68 / 54 | 72 / 94 |

- **Accuracy held.** The citation check dropped from 100/100/93% (v1.1) to near zero; the 10 BGL and 19 Thunderbird hits I read were log words ("statistics", "wording"), not the notes or the lookup.
- **The lookup and notes themes are gone.** Of 42 groundedness failures, 1 mentions the notes or lookup. Groundedness was 0% for v1.1 under the old judge view; a v1.1 baseline under the same raw, no-evidence settings
  was not run, so the size of the gain is not measured, only that the cited-source theme is gone.
- **What is left is line-level precision.** Timing ("within the same second" when the timestamps span two), counts ("three nodes" when two distinct addresses appear, "four INFO entries" when there are six),
  and order. The order failures dominate HDFS sequence summary (24 failures, 21 about order; 21 of the 50 abnormal windows fail it: 29 pass): the agent still tells the usual lifecycle order instead of the line order. Thunderbird adds "immediately followed" where other lines intervene.
- **HDFS reference is the weak side**: the human explanations fail root cause (77%) and contrast (56%), so the agent beats it on all-five pass (68 vs 54) while being behind on sequence summary.
- Decision: v1.2 is the candidate for the holdout run. Speculation is at the reference level; groundedness (85-87%) and sequence summary are below it, and the remaining failures are about counting and ordering lines, not about
  what the agent may cite. A rule against stating durations, counts of distinct hosts and ordering the lines do not show would target them (a possible v1.3); it is optional and would be developed on dev only.

## Holdout: `agent-v1.2` + mimo

Run once, 500 windows per dataset (`20261122-092435` BGL, `-093828` HDFS, `-095742` Thunderbird, `--split holdout --final`), judge on the first 100 of each
(`--view raw --evidence none`). Nothing was changed after seeing the results.

| | BGL | HDFS | Thunderbird |
|---|---|---|---|
| Accuracy (dev v1.2, 300 windows) | **0.988** (0.997) | **0.982** (0.980) | **0.998** (0.997) |
| Abnormal recall / precision | 0.996 / 0.984 | 0.988 / 0.976 | 1.0 / 1.0 |
| FP / FN / no verdict | 4 / 1 / 1 | 6 / 3 / 0 | 0 / 0 / 1 |
| Tool called | 499 of 500 | 500 of 500 | 429 of 500 |
| Contradictions / stubs / step cap | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Judge: root cause | 96% | 98% | 99% |
| Judge: sequence summary | 95% | 75% | 94% |
| Judge: contrast | 97% | 98% | 96% |
| Judge: groundedness (reference) | 87% (100%) | 84% (99%) | 79% (96%) |
| Judge: speculation | 92% | 100% | 97% |
| All five pass (reference) | 79 (96) | 65 (56) | 75 (89) |

- **The holdout matches dev.** Accuracy is within 1 point on every dataset (BGL 0.9 points lower, 4 FP and 1 FN). The two windows without a verdict (one BGL, one Thunderbird)
  ended the reply without calling `submit_verdict` ("no tool call in the reply") and count as wrong; no tool errors, no step caps, no contradictions or stubs.
- **Judge pass rates are the dev ones** (dev all five: 80 / 68 / 72), within what 100 windows can show. HDFS sequence summary is again the weak criterion (order of events),
  and the agent is ahead of the human reference on HDFS (root cause 98% against 81%, contrast 98% against 57%).
- **Thunderbird groundedness 79%** (dev 85%): 10 of 21 failure reasons are the same, an example list in sentence 3 ("aborted journal, offline device, ECC event") that
  no line carries. 82 of the 500 explanations name that same list: it comes from the dataset notes and is reused as the contrast, which the v1.2 rule "contrast with something visible in
  the lines" did not stop. None of the 21 reasons mentions the notes or the lookup. Not changed (the holdout is final); a known limit of v1.2.
- Caveats: one run per cell at temperature 0; the judge covers 100 windows per dataset and is not validated for this raw view; Thunderbird holdout has only 72 abnormal windows.

### Reading the gap to the reference, and a non-priority to-do

The reference column is not like-for-like, and each difference is against the agent: the reference explanations were written with the per-line
`[normal]`/`[abnormal]` tags in view and judged on the parsed templates, while the agent never sees the tags and is judged on the raw lines, a stricter view
where node ids, timestamps and counts can be checked (and the setup was not validated against the gold set). Coming within 14-17 points of the reference on all-five pass
(BGL, Thunderbird) and ahead of it on HDFS, with a root cause and contrast at the reference level, is therefore a good result for the agent.

- **To-do, non-priority (not run, not started):** add an option to `eval.judge` that judges the dataset's own reference explanations under the same settings as the agent
  (`--view raw --evidence none`, the same 100 windows per dataset), so the gap is measured and not estimated. About 300 judge calls, to run where LiteLLM is set up.

