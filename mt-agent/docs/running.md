# Running the agent and eval

All commands run from the repo root (`mt-agent/`).

## 1. One-time setup

```bash
uv sync
```

Create `.env` (git-ignored) with the LiteLLM proxy credentials:

```
LITELLM_API_KEY=...
LITELLM_API_BASE=...
```

Tests never need these; only `eval.accuracy` calls the real model.

```bash
uv run pytest        # fake model, no network
```

## 2. Choosing the model

The model is set in `config/default.yaml` (`models.agent`; `models.summarizer` is not used by the
eval). All names are LiteLLM proxy names from `docs/models.md`. For a single run, override it with
`--model <name>` instead of editing the YAML. A custom `--config` file must be a full copy, not a partial override.

Stage A is about 100 calls per dataset, and the inputs are small (20 log lines per window), so
context size and vision/PDF support do not matter. Only price, structured-output reliability and
accuracy do. The list has no prices, so cost below is judged by route, not by a measured number.

Try in this order, stopping when one is good enough:

| Order | `models.agent` | Why |
|---|---|---|
| 1 | `azure/gpt-6-luna` | Fast-testing model and the price bar (no longer the default; pass `--model`): nothing should cost more than this. |
| 2 | `free_qwen3.6-35b-a3b` | `free_` route, so no cost. Try first if you want zero spend. |
| 3 | `mimo-2.6-flash` | Current default and the final model. Small "flash" model, likely cheap. Supports `low`/`medium`/`high`. |
| 4 | `qwen3.8-flash-next`, `glm-5.3-flash`, `deepseek-v4.1-flash` | Other cheap-tier candidates. |

Avoid for the baseline: `azure/gpt-6-sol`, `azure/gpt-6.1-*`, `azure/gpt-5.4`, `google/claude-*`
and `google/gemini-2.5-pro` (all priced above the cheap tier).

Notes:

- `llm.reasoning_effort: high` works as is for most of these. Models without that level (or with
  no reasoning variants, like `qwen3.6-35b-a3b`) have the setting dropped by LiteLLM instead of failing.
  `deepseek-v4.1-flash` only offers `high`/`max`.
- Changing the model gives a fresh result cache automatically (the model name is part of the key), so
  runs of different models never mix. Compare models on the same `--seed` and `--n`.
- Check the BGL run first: if many windows show up as parse failures, that model does not follow
  the structured output format reliably, so move to the next one.

## 3. Splits

`splits/<dataset>.json` is committed and frozen: 3/4 `dev` (develop on it), 1/4 `holdout` (final check).
Regenerate only after the dataset grows. Existing assignments are kept, new records are placed per class.

```bash
uv run python -m eval.make_splits                # all datasets
uv run python -m eval.make_splits --dataset bgl  # one dataset
```

## 4. Stage A: iterate on the prompt (cheap)

100 windows per dataset, class-proportional (BGL / HDFS ~50/50, Thunderbird ~86/14). One call per window.

```bash
uv run python -m eval.accuracy --dataset bgl --split dev --n 100
uv run python -m eval.accuracy --dataset hdfs --split dev --n 100
uv run python -m eval.accuracy --dataset thunderbird --split dev --n 100
```

Start with BGL only (100 calls) to confirm structured output and the model settings work.
Thunderbird has only ~14 abnormal windows in 100, so judge its recall on a larger run, not this one.

Output: accuracy, abnormal recall, abnormal precision, confusion matrix (rows = gold), parse failures
(counted wrong). Per-window results, including the explanation, go to `eval_runs/runs/*.jsonl`.

Useful options:

| Flag | Effect |
|---|---|
| `--n 300` | Bigger sample. It extends a smaller one with the same `--seed`, so cached windows are reused. |
| `--abnormal-ratio 0.14` | Force the abnormal share (without `--n`, keeps all normal windows and subsamples abnormal). |
| `--seed 1` | A different sample. |
| `--config path.yaml` | Use another config file. |
| `--prompt-version classify-v0` | Run a legacy agent version instead of `agent.prompt_version` (`default` = newest). |
| `--model mimo-2.6-flash` | Use this model instead of `models.agent`. |
| `--retry-stubs` | Call the agent again for cached verdicts whose explanation is a placeholder or cut off. Other cached windows are reused. |
| `--workers 4` | Concurrent calls (default `summary.max_workers`, 8). Lower it if you run two evals at once or hit rate limits. |

### Explanation checks and rescoring

Besides the headline numbers, each run prints `contradictions` (the explanation opens with the opposite verdict to the
classification), `stubs` (placeholder, a few words, or cut off mid-sentence) and `accuracy_by_explanation` (the label read from the
explanation instead). These are diagnostics; the headline accuracy only uses the classification. To re-read finished runs with no
model calls (also works on run files from before these checks existed):

```bash
uv run python -m eval.rescore eval_runs/runs/<run>.jsonl [more runs ...]
```

### Agent versions: default and legacy

`agent.prompt_version` is `default` in the config: the newest version (`DEFAULT_VERSION` in
`src/mt_agent/agent/prompts/__init__.py`, now `classify-v0.2`). Every older version stays registered as legacy and
runs by name. Run two versions with different models, same sample:

```bash
uv run python -m eval.accuracy --dataset bgl --n 100 --prompt-version classify-v0 --model mimo-2.6-flash
uv run python -m eval.accuracy --dataset bgl --n 100 --prompt-version default --model azure/gpt-6-luna
```

`classify-v0.2` (explanation written before the classification) became the default after its full-dev eval; see "v0.2 full-dev
runs" in `docs/plan.md`. The earlier versions run with `--prompt-version classify-v0` or `classify-v0.1`.

Each combination of version and model has its own cache, and its run file name ends in `_<version>_<model>.jsonl`.
`default` and the concrete name (`classify-v0.2`) share a cache.

### After changing the prompt

Never edit an existing prompt file: copy the latest `src/mt_agent/agent/prompts/classify_v*.py` to a new file, change the copy,
register it in `prompts/__init__.py` and move `DEFAULT_VERSION` to it. The old default becomes legacy under its own name,
and `config/default.yaml` needs no change (the cache key also hashes the prompt text, so stale results are never reused either way).
Model, temperature and reasoning effort changes also get a fresh cache automatically.

### Interrupted run or API errors

Rerun the same command. Finished windows come from the cache (`cached=` in the output), and windows
that hit API errors (listed as a warning, excluded from the metrics) are retried.

## 5. Stage B: full dev run (about 1500 calls per dataset)

Only when the prompt looks settled and the call budget allows:

```bash
uv run python -m eval.accuracy --dataset bgl --split dev
```

## 6. Stage C: holdout (final check, run once)

The holdout is the 1/4 the agent was never developed on. It refuses to run without `--final`:

```bash
uv run python -m eval.accuracy --dataset bgl --split holdout --final
```

Do not tune anything after looking at this number.

## 7. Agent v1 (tool loop)

`agent-v1.0` is `classify-v0.2` plus a tool-calling loop (`src/mt_agent/agent/graph_v1.py`): the model may call `template_stats`,
sees the result, and ends by calling `submit_verdict`. It is a candidate: `default` is still `classify-v0.2`, and the v0 graph
(`graph.py`) is untouched, so every `classify-v*` version runs as before. Run it by name, with the final model, and compare on the
same `--seed` and `--n`:

```bash
uv run python -m eval.accuracy --dataset bgl --split dev --n 100 --prompt-version agent-v1.0 --model mimo-2.6-flash
uv run python -m eval.accuracy --dataset bgl --split dev --n 100 --prompt-version classify-v0.2 --model mimo-2.6-flash   # the bar
```

- It needs the reference index (`reference/<dataset>.json`, section 8). A missing index stops the run (counted as an API error), it is
  not hidden as a tool error.
- `agent.max_steps` (config, default 5) caps the tool rounds; after the last one only `submit_verdict` is offered. The cache key of
  `agent-v1.0` includes `max_steps` and a hash of the dataset's reference index, so changing either starts a fresh cache.
- Each run row has a `trace`: `tool_rounds`, `tool_calls` (name, arguments, `error` when the tool refused them), `format_errors` and
  `hit_step_cap`. Use it to see how often the model asks for the tool and whether it hits the cap.
- Library entry points are in `mt_agent.agent.versions` (`make_evaluator`, `evaluate_window`); they pick the graph by version. The
  ones in `graph.py` only know the v0 graph.

`agent-v1.1` is the same graph with a prompt that asks for `template_stats` whenever a line sounds alarming (`prompts/agent_v1_1.py`); run
it the same way with `--prompt-version agent-v1.1`. Both are candidates; `agent-v1.0` is not changed by v1.1.

`agent-v1.2` (branch `agent-v1.2`, `prompts/agent_v1_2.py`) is v1.1 with a section that makes the explanation rest only on the numbered log lines: it never cites the lookup,
the reference collection or the dataset notes, because the explanation judge (section 9) cannot see them. Run it with `--prompt-version agent-v1.2`. `eval.accuracy`
now also prints how many explanations cite the notes or the lookup (keyword check, no model calls; `eval.rescore` gives it for old runs).

## 8. Reference index for `template_stats`

Built once from the big unexplained pools in `mt-dataset` (1 to 5 GB each, streamed, a minute or two per dataset):

```bash
uv run python -m mt_agent.reference.build                      # every dataset
uv run python -m mt_agent.reference.build --dataset bgl        # one dataset
uv run python -m mt_agent.reference.build --fraction 0.5       # keep more of the pool reserved
```

It skips every id in `used_ids.json` and in the dev/holdout manifests, then keeps `reference.fraction` of the rest by id hash.
The windows left out are the reserve for growing dev/holdout. Draw new eval windows from those (ids whose
`mt_agent.reference.build.in_reference(id, fraction, seed)` is false and that are not in `used_ids.json`), run
`eval.make_splits`, and rebuild the index: any id that is in a manifest is skipped even if its hash puts it in the reference
share, so the index never learns from eval data. The output in `reference/<dataset>.json` is committed.

## 9. Judge the explanations (`eval.judge`)

`eval.accuracy` scores the label only. `eval.judge` scores the explanation of a finished run with the validated 5-criterion judge from
`../mt-dataset` (`deepseek-v4.1-flash`, temperature 0.25, prompt `deepseek_v7`, effort high): root cause, sequence summary, contrast,
groundedness, speculation bounded. It needs a checkout of `mt-dataset` next to this repo (`--mt-dataset <path>` otherwise) and the same
`LITELLM_API_KEY` / `LITELLM_API_BASE` in `.env`. Run it on dev explanations, not on a run you are about to freeze against.

```bash
# 1. count the calls first (no network); about 300 per run file at the default --n
uv run python -m eval.judge --estimate eval_runs/runs/20261121-010223_bgl_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-014805_hdfs_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-031321_thunderbird_dev_agent-v1.1_mimo-2.6-flash.jsonl

# 2. judge them (same command without --estimate)
uv run python -m eval.judge eval_runs/runs/20261121-010223_bgl_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-014805_hdfs_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-031321_thunderbird_dev_agent-v1.1_mimo-2.6-flash.jsonl
```

- `--n N` (default 300, `0` = all) takes the same class-proportional windows as `eval.accuracy --n N --seed S` when the run file is the
  whole split, so the judged windows are the ones from the n=300 pilots. Windows with no explanation (parse failures) are skipped.
- `--view raw` (default) shows the judge the lines the agent saw (raw text, label column stripped), with the per-line `[normal]` / `[abnormal]`
  tags kept on BGL and Thunderbird and the template frequency table on HDFS. `--view templates` shows the parsed templates the judge was
  validated on, but agent explanations cite node ids, timestamps and block ids that only the raw lines carry, so the judge fails them all as invented
  (groundedness 0% on every dataset). The judge prompt still says "parsed templates", so `raw` deviates from the validated setup.
  `--classification gold` (default) tells the judge the true label, so a wrong verdict fails; `--classification predicted` tells it the agent's own.
- `--evidence tools` (default) also shows the judge what the agent's `template_stats` calls returned, recomputed offline from the window, the call
  arguments in the run's `trace` and the committed index, in a section inserted before the explanation with one paragraph saying that claims matching
  it are grounded and not speculation (a misquoted count or class still is a fabrication). Without it the judge fails every explanation that quotes
  reference counts. The mt-dataset prompt files are not edited (the wrapper is in `eval/judge.py`), but this has not been validated against the human
  gold set: read criteria 4 and 5 as indicative. `--evidence none` is the unchanged judge.
- The report puts the agent's pass rates next to the **reference** explanation's on the same windows (judged when the dataset was built),
  so read HDFS against its own reference (about 50%), not against 100%. It also splits by label correct / wrong and by gold class.
- Per-window verdicts with the judge's reason for every failed criterion go to `eval_runs/judge/<run>_judge-n<N>-<classification>-<view>[-tools].jsonl`;
  verdicts are cached in `eval_runs/judge/cache/` (per view), so an interrupted run resumes and a rerun costs nothing. Judge failures are not cached.
- Caveat: explanations also cite the per-dataset notes in the agent's prompt ("the dataset notes list ... as abnormal"), which the judge does not see,
  so some groundedness failures can remain. Read the fail reasons before reading the rates.

## 10. The summary tree (`mt_agent.cli`)

A tree rolls many windows up into one verdict: every window gets the agent's verdict (leaf), every `fan_in` consecutive nodes
get a parent made by the summarizer, and so on up to one top node. Trees live in the store (`store.url`, SQLite file
`mt_agent.db` by default, git-ignored).

```bash
uv run python -m mt_agent.cli evaluate --source bgl --scope last=100 --prompt-version agent-v1.2 --model mimo-2.6-flash --summarizer-model mimo-2.6-flash
uv run python -m mt_agent.cli show                 # the top of the newest tree and its children
uv run python -m mt_agent.cli show <node_id> --depth 2 --full
uv run python -m mt_agent.cli trees                # every stored tree
```

`evaluate` prints the plan first (windows cached / to judge, parents to summarize, the minimum number of LLM calls), runs it, and
prints the top node. Windows come from the `--split` (default `dev`; `holdout` needs `--final`), in source order.

| Flag | Effect |
|---|---|
| `--scope last=N` / `first=N` / `ids=a,b,c` / `all` | Which windows, in source order. Dev and holdout are stored sorted by class, so `first=N` is all normal and `last=N` all abnormal. |
| `--scope sample=N[:seed]` | The first N windows of a seeded shuffle: classes mixed at their natural share, and `sample=100` is part of `sample=300`, so a bigger sample reuses the finished windows and parents of a smaller one. |
| `--fan-in 3` | Children per parent, at least 2 (default `tree.fan_in`, 5). |
| `--prompt-version`, `--model` | The agent that judges windows (default `agent.prompt_version`, `models.agent`). |
| `--summarizer-model` | The summarizer's model (default `models.summarizer`). |
| `--summarizer-version` | The summarizer prompt: `summary-v1.0` (default, `tree.summarizer_version`) or `summary-v1.1` (candidate). Part of every parent's id, so versions never share parents; the windows are reused. |
| `--workers 4` | Concurrent calls (default `summary.max_workers`). |
| `--yes` | Do not ask before a run that judges more than `summary.confirm_above_windows` (200) windows. |
| `--skip-failed` | Build the tree without windows that could not be judged (default: stop). |
| `--progress` | A progress bar (on stderr) and one summary line instead of the plan log and the top node; no explanations are printed. |
| `--log-file path` | Append the plan, progress milestones, summary and warnings (no explanations) to this file. |
| `--store sqlite:///other.db`, `--config` | Another database or config. |

- Everything is cached by what produced it: a window by dataset, id, agent version and model; a parent by its children, the summarizer
  version and the summarizer model. Rerunning, or asking for a bigger scope, only pays for what is new. An interrupted run continues.
- Growing a tree on the right edge (`first=10` then `first=15`) keeps the finished parents; the old top node stays in the store.
- The last group of a level may have fewer than `fan_in` children (summarized as a partial parent if it has at least two), a lone node
  is carried up to the next level.
- The datasets call a sequence abnormal when any line is. A parent whose classification contradicts its counts is reported as a
  `WARNING` after the run.
- The summarizer prompts are frozen like the agent prompts: `summary-v1.0` is `src/mt_agent/tree/summary_prompt.py`, `summary-v1.1`
  is `summary_prompt_v1_1.py`; a change goes into a new `summary_prompt_v*.py` file, a new `VERSION` and a line in `tree/summary_versions.py`.
- `summary-v1.1` (candidate) answers the BGL scale run of v1.0, whose tops claimed faults in "all 100 / 300 / 1000 sequences" with about half of them
  normal, listed every fault type and ran to 800-1400 characters: exact proportions (no "all"/"every" unless literally true), the one to three main
  faults, each abnormal child's own count, about 100 words, one-sentence contrast. Only the system prompt differs from v1.0.
  Compare on the same windows: `SUMMARIZER_VERSION=summary-v1.1 ./scripts/tree_scale.sh` (parents only, a few minutes), then read the new `.json`
  next to the v1.0 one: `overclaiming_parents` should be empty and `mean_explanation_chars_by_level` about 600-700.

### First real-model run

`scripts/tree_smoke.sh` is the smoke test for the tree on the real LLM (needs `.env`; models come from the config, `mimo-2.6-flash`; the agent is pinned to `agent-v1.2`).
Dev windows are stored sorted by class, so `first=N` is all normal and `last=N` all abnormal; the script therefore uses fixed `ids=` lists
(drawn with `eval.accuracy`'s sampler, seed 0) so the groups mix classes. It runs three trees, about 70 calls at least:

1. BGL, 25 windows (15 normal / 10 abnormal), `--fan-in 5`: two levels.
2. The same windows, `--fan-in 3`: leaves cached, three levels and a carried-up lone node.
3. Thunderbird, 20 windows (17 / 3), `--fan-in 5`: one abnormal child among normal ones must make its parent abnormal.

```bash
./scripts/tree_smoke.sh 2>&1 | tee tree_smoke.log
```

Read the `WARNING` lines (parent contradicts its counts) and the `show --full` output for parents with an abnormal child.

### Scale run (`scripts/tree_scale.sh`)

Three trees over nested `sample=N` scopes of one dataset (`1000` at fan-in 5, `300` and `100` at fan-in 3), biggest first, with a progress bar
only. The steps for another machine are at the top of the script; in short: `git pull`, `uv sync`, `.env`, then `./scripts/tree_scale.sh [bgl|hdfs|thunderbird]`.
Logs and the check of each finished tree go to `eval_runs/tree/<UTC time>_<dataset>_sample<N>_fan<K>.log` and `.json`, written by the script; commit them with
`git add eval_runs/tree`. The database (`eval_runs/tree/scale.db`) is git-ignored, and rerunning the script resumes from it.

`python -m eval.tree_check [--root <id>] [--out report.json]` checks any stored tree against the gold labels with no model calls: leaf accuracy,
the tree's abnormal count against the gold count, parents that contradict their counts, stub explanations and the mean explanation length per level.
