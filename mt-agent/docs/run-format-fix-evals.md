# Format-fix evals: run on another machine

Done (mimo 2026-11-17, gpt-6-luna 2026-11-20); results and the decision are in "v0.2 full-dev runs" in `docs/plan.md`. Kept as the
record of the commands.

What this checks: the v0.1 outputs sometimes contradict themselves (`classification: normal`, explanation says
"abnormal because") or have a placeholder or cut-off explanation (see "v0.1 full-dev runs" in `docs/plan.md`).
The eval now counts both, and `classify-v0.2` writes the explanation before the classification.

All commands run from the repo root. **Always pass `--model`**: without it the config default
(`azure/gpt-6-luna`) is used, which is how an unwanted gpt-6-luna run happened before.

## 0. Setup (once)

`mt-dataset` must sit next to the repo (`../mt-dataset`, as in `config/default.yaml`).

```bash
git pull
uv sync
uv run pytest                      # 42 tests, no network
```

`.env` in the repo root (git-ignored):

```
LITELLM_API_KEY=...
LITELLM_API_BASE=...
```

The cached v0.1 results come from `git pull` (`eval_runs/cache/` is tracked). Without them the retry in step 2 would call
every window again.

## 1. Rescore the existing runs (no model calls, any machine)

```bash
uv run python -m eval.rescore \
  eval_runs/runs/20261115-211926_bgl_dev_classify-v0.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261115-211931_hdfs_dev_classify-v0.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261115-220600_thunderbird_dev_classify-v0.1_mimo-2.6-flash.jsonl
```

Expected (already recorded in `docs/plan.md`): contradictions 1 / 12 / 19, stubs 7 / 22 / 25, accuracy_by_explanation
95.2% / 96.0% / 98.1% (BGL / HDFS / Thunderbird).

## 2. Re-call the stub windows with v0.1 (about 54 calls)

Same prompt, model and settings, so the cache is hit for every window except the stubs. No `--n`: the whole dev split.

```bash
uv run python -m eval.accuracy --dataset bgl --split dev --prompt-version classify-v0.1 --model mimo-2.6-flash --retry-stubs
uv run python -m eval.accuracy --dataset hdfs --split dev --prompt-version classify-v0.1 --model mimo-2.6-flash --retry-stubs
uv run python -m eval.accuracy --dataset thunderbird --split dev --prompt-version classify-v0.1 --model mimo-2.6-flash --retry-stubs
```

Check `cached=` in the output: it should be about 1500 minus the stub count for each dataset. Temperature is 0, so a retry can
reproduce the same stub; the new `stubs=` number says how many survived. These runs also give the corrected v0.1 headline
numbers.

## 3. v0.1 vs v0.2 pilot, n=300 per dataset (about 300 new calls per dataset)

The n=300 sample is a subset of the full dev run (same seed), so the v0.1 lines are served from the cache and cost nothing.
Run v0.1 first to get its numbers on exactly this sample, then v0.2:

```bash
for d in bgl hdfs thunderbird; do
  uv run python -m eval.accuracy --dataset $d --split dev --n 300 --prompt-version classify-v0.1 --model mimo-2.6-flash
  uv run python -m eval.accuracy --dataset $d --split dev --n 300 --prompt-version classify-v0.2 --model mimo-2.6-flash
done
```

Start with `bgl` alone if you want to confirm that v0.2 returns valid structured output (parse failures should stay 0).
Compare per dataset: `accuracy`, `abnormal_recall`, `contradictions`, `stubs`, `accuracy_by_explanation`.

Read it carefully: at v0.1 rates an n=300 sample has only about 2 to 4 contradictions and 4 to 5 stubs per dataset. This
pilot shows whether v0.2 regresses accuracy or breaks the output format. It cannot show that the contradiction rate fell.

## 4. Full dev run for v0.2 where the problem is (about 1500 calls per dataset, 200 cached from step 3)

Only if step 3 shows no regression:

```bash
uv run python -m eval.accuracy --dataset hdfs --split dev --prompt-version classify-v0.2 --model mimo-2.6-flash
uv run python -m eval.accuracy --dataset thunderbird --split dev --prompt-version classify-v0.2 --model mimo-2.6-flash
```

```bash
uv run python -m eval.accuracy --dataset hdfs --split dev --prompt-version classify-v0.2
uv run python -m eval.accuracy --dataset thunderbird --split dev --prompt-version classify-v0.2
```

Promote v0.2 (`DEFAULT_VERSION` in `src/mt_agent/agent/prompts/__init__.py`, and the test that pins the default) only if
contradictions and stubs fall and accuracy holds. Do not run the holdout split for this.

Cost per call at v0.1 was about 3.2k input and 0.4k output tokens for BGL and HDFS, 2.6k and 0.3k for Thunderbird. Lower
`--workers` (default 8) if the proxy rate-limits.

## 5. Agent v1.0 pilot (tool loop), n=100 then n=300

`agent-v1.0` is `classify-v0.2` plus a `template_stats` tool loop (see `docs/running.md` section 7). It is a candidate: it needs the
reference index (`reference/<dataset>.json`, committed) and is run by name. The v0.2 runs on the same sample are the bar; they are
served from the cache, so they cost nothing if step 3 or 4 already ran them.

```bash
# BGL only first: confirms that tool calling works with the model (look at `trace` in the run file)
uv run python -m eval.accuracy --dataset bgl --split dev --n 100 --prompt-version agent-v1.0 --model mimo-2.6-flash
uv run python -m eval.accuracy --dataset bgl --split dev --n 100 --prompt-version classify-v0.2 --model mimo-2.6-flash

# then all datasets at n=300, same sample as step 3
for d in bgl hdfs thunderbird; do
  uv run python -m eval.accuracy --dataset $d --split dev --n 300 --prompt-version agent-v1.0 --model mimo-2.6-flash
  uv run python -m eval.accuracy --dataset $d --split dev --n 300 --prompt-version classify-v0.2 --model mimo-2.6-flash
done
```

for d in bgl hdfs thunderbird; do
  uv run python -m eval.accuracy --dataset $d --split dev --n 300 --prompt-version classify-v0.2
done

Compare per dataset: `accuracy`, the false positives (the open problem for v0.2), `abnormal_recall`, `parse_failures`, `stubs`.
Also read the `trace` of each row in `eval_runs/runs/*agent-v1.0*.jsonl`: how many windows called `template_stats` at all, how many
rounds they used, how often `hit_step_cap` or `format_errors` is set. If the model rarely calls the tool, the loop changes little
and the accuracy gap to v0.2 says nothing about the tool. Parse failures that are not 0 usually mean the model does not end with
`submit_verdict`; check the `error` field of those rows. Cost is higher than v0.2: every tool round resends the window and the
growing conversation. Do not run the holdout split for this.

## 6. Agent v1.1 (prompt asks for the tool more often)

`agent-v1.1` is `agent-v1.0` with a stricter TOOLS section: call `template_stats` whenever any line has alarming wording, once for the
whole sequence. The v1.0 results (luna, `docs/plan.md`) are the bar. mimo is not available at the moment, so the commands name luna
explicitly; **always pass `--model`**. The n=300 samples and the v1.0 and v0.2 luna runs are cached, so only v1.1 costs calls (about
900, about 3.5k input tokens each).

```bash
for d in bgl hdfs thunderbird; do
  uv run python -m eval.accuracy --dataset $d --split dev --n 300 --prompt-version agent-v1.1 --model azure/gpt-6-luna
done
```

Compare with v1.0 per dataset: `accuracy`, FP, FN, and from the `trace` of each row the share of windows that called the tool (v1.0:
BGL 23%, HDFS 5%, Thunderbird 19%) and the rounds used. Expect more tool use; the question is whether it removes the remaining BGL false
positives (8 of 9 had no tool call) without adding false positives or misses on HDFS, where the tool is expected to help little. If
BGL and Thunderbird improve and HDFS does not get worse, run the full dev split for BGL and Thunderbird. Do not run the holdout split
for this.

## 7. Bring the results back

```bash
git add eval_runs
git commit -m "Record format-fix eval runs"
git push
```

Then pull on the first machine. If a run was interrupted, rerun the same command: finished windows come from the cache.

## 8. Agent v1.0 and v1.1 on the full dev split (luna first, then mimo)

The n=300 results (`docs/plan.md`) put v1.0 and v1.1 within noise of each other, so run both on the whole dev split (no `--n`: 1500
windows per dataset). The n=300 samples are subsets of it (same seed), so those windows come from the cache. Do not run the holdout split.

Luna first (already cached: v1.0 and v0.2 on full Thunderbird, v0.2 on full HDFS). New calls: about 1200 per dataset per version.

```bash
for d in bgl hdfs thunderbird; do
  for v in classify-v0.2 agent-v1.0 agent-v1.1; do
    uv run python -m eval.accuracy --dataset $d --split dev --prompt-version $v --model azure/gpt-6-luna
  done
done
```

```bash
for d in bgl hdfs thunderbird; do
  for v in classify-v0.2 agent-v1.0 agent-v1.1; do
    uv run python -m eval.accuracy --dataset $d --split dev --prompt-version $v --model mimo-2.6-flash
  done
done
```

Later, the same loop with `--model mimo-2.6-flash` once mimo is available. The mimo numbers are the final ones; luna is for choosing.

Compare per dataset and per model: accuracy, FP, FN, share of windows that called the tool and the rounds used, input tokens per
window, and the windows where v1.0 and v1.1 disagree. For the BGL false positives that remain, read the explanations: do they cite the
reference and then override it with the notes (the n=300 finding)?

## 9. Judge the agent-v1.1 explanations (mimo, dev)

`eval.accuracy` only scores the label; `eval.judge` scores the explanation with the 5-criterion judge from `../mt-dataset` (see
`docs/running.md` section 9). It needs `.env` as in step 0 and `mt-dataset` next to the repo. Do not run the holdout split for this.
The judge prompt files in `mt-dataset` are not modified; everything below is done in `eval/judge.py`.

What the first two judge runs showed, and what the command now does about it:

1. Run 1 (`eval_runs/judge/*-gold.jsonl`, no suffix) showed the judge the parsed templates (`CE sym <*>, ...`), but the agent's
   explanations cite node ids, timestamps and block ids from the raw lines, so every explanation failed groundedness (0% on all three
   datasets): an artifact. `--view raw` (default) shows the lines the agent saw, tags kept.
2. Run 2 (5 windows, `*-n5-gold-raw.jsonl`): no more complaints about hidden values, but all 5 still failed groundedness, now only
   because the explanations quote what `template_stats` returned ("58 normal windows", "392 abnormal lines"), which the judge never saw.
   `--evidence tools` (default) recomputes the tool output offline (same window, the `lines` arguments in the run's `trace`, the committed
   index; the agent saw exactly this text) and inserts it into the judge prompt before the explanation, with a paragraph saying that
   claims matching it are grounded and not speculation, while a misquoted count or class still is a fabrication.

Verdicts are cached per what the judge is shown, so none of the earlier ones are reused: the commands below make new calls.

Replace `<N>` with the number of parallel judge calls (default 8; the mt-dataset guide says to use 8 and go down to 4 on proxy 429s, so
do not raise it without checking).

```bash
# 1. smoke test: the same 5 windows as run 2, 5 judge calls. Groundedness should no longer fail for quoting the lookup;
#    read the fail reasons in the -raw-tools.jsonl file it writes
uv run python -m eval.judge --n 5 --view raw --evidence tools --workers <N> \
  eval_runs/runs/20261121-010223_bgl_dev_agent-v1.1_mimo-2.6-flash.jsonl

# 2. count the calls for the full run (no network): after step 1 expect 295 new calls (BGL 95 with 5 cached, 100 each for the others)
uv run python -m eval.judge --estimate --n 100 --view raw --evidence tools \
  eval_runs/runs/20261121-010223_bgl_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-014805_hdfs_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-031321_thunderbird_dev_agent-v1.1_mimo-2.6-flash.jsonl

# 3. the full run: 100 windows per dataset (the 5 from step 1 are cached)
uv run python -m eval.judge --n 100 --view raw --evidence tools --workers <N> \
  eval_runs/runs/20261121-010223_bgl_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-014805_hdfs_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-031321_thunderbird_dev_agent-v1.1_mimo-2.6-flash.jsonl
```

For each dataset it prints the agent's pass rate per criterion next to the reference explanation's on the same windows, how many windows were
shown the lookup output (windows where the agent made no tool call get the plain prompt), and writes
`eval_runs/judge/<run>_judge-n100-gold-raw-tools.jsonl` with the judge's reason for every failed criterion. Read the fail reasons before the rates.

Caveats for reading the numbers:

- **Not validated.** The judge was validated against the human gold set with the original prompt. The inserted lookup section changes what
  criteria 4 and 5 mean for claims about reference frequencies, and the judge was not re-checked against the gold set with it. Read the
  groundedness and speculation numbers as indicative, and spot-check a few fail reasons and a few passes. `--evidence none` is the unchanged judge.
- The judge prompt still calls the lines "parsed templates" and has rules about `<*>` hiding values, which do nothing on raw lines; on HDFS its
  frequency table is keyed on templates. The raw view is also a deviation from the validated setup.
- The reference column was judged on the templates with no lookup, so it is a rough guide, not a like-for-like comparison. Read HDFS against its own reference (about 50%).
- The agent's prompt also carries per-dataset notes (what the dataset labels routine or abnormal), and explanations cite them ("the dataset
  notes list ... as abnormal"). The judge does not see those, so some groundedness failures can remain; check how many fail reasons mention them.

Bring the results back (judge verdicts are cached and tracked, like `eval_runs/cache/`):

```bash
git add eval_runs/judge
git commit -m "Record agent-v1.1 mimo explanation judge runs with the raw view and lookup output"
git push
```

## 10. Agent v1.2: the explanation may only rest on what the judge sees (mimo, dev)

`agent-v1.2` is `agent-v1.1` with a prompt section that makes the explanation self-contained (see "Why the judge fails the explanations" in
`docs/plan.md`): no mention of the lookup, the reference collection or the dataset notes, line numbers for every claim, no mechanisms,
intervals or canonical lifecycle order that the lines do not show, and a cause that names only the deciding event. The model still decides
with the notes and the lookup. It is built on branch `agent-v1.2` and is a candidate; `default` is unchanged. Do not run the holdout split for this.

The judge side is run with `--evidence none` here on purpose: the judge sees only the lines, the tags and the label, which is the setup
the explanation has to hold up in. (`--evidence tools` would show it the lookup output as well, and v1.2 explanations do not cite it.)
Both versions are judged the same way on the same 100 windows per dataset (`--n 100` takes the same class-proportional windows as
`eval.accuracy --n 100`, seed 0), so the numbers compare directly.

Replace `<N>` with the number of parallel calls (default 8).

```bash
git pull && git checkout agent-v1.2 && uv sync && uv run pytest -q     # 96 tests, no network

# 1. BGL first (100 agent calls). Then the same sample for v1.1, which is served from the cache and costs nothing
uv run python -m eval.accuracy --dataset bgl --split dev --n 100 --prompt-version agent-v1.2 --model mimo-2.6-flash --workers <N>
uv run python -m eval.accuracy --dataset bgl --split dev --n 100 --prompt-version agent-v1.1 --model mimo-2.6-flash
```

Compare the two printed blocks. Look at: `accuracy`, FP and FN (v1.1 on BGL had 11 FP in the full dev run; a 1 to 2 window difference on 100 is noise),
`parse_failures`, the tool-use share in the `trace`, and the new line **"explanations citing the dataset notes or the reference lookup"**: for v1.1
it is 100% on BGL, v1.2 should be close to 0. If it is not, read those explanations in the run file (`grep -i reference`) before going on. Stop here if accuracy
fell by more than a few windows: the new section then costs more than it gives and needs a softer wording.

```bash
# 2. the other two datasets, v1.2 and the cached v1.1 on the same samples (200 agent calls)
for d in hdfs thunderbird; do
  uv run python -m eval.accuracy --dataset $d --split dev --n 100 --prompt-version agent-v1.2 --model mimo-2.6-flash --workers <N>
  uv run python -m eval.accuracy --dataset $d --split dev --n 100 --prompt-version agent-v1.1 --model mimo-2.6-flash
done

# 3. judge smoke test: 5 windows of the BGL v1.2 run, 5 judge calls. Read the fail reasons in the -raw.jsonl file it writes
V12_BGL=$(ls -t eval_runs/runs/*_bgl_dev_agent-v1.2_mimo-2.6-flash.jsonl | head -1)
uv run python -m eval.judge --n 5 --view raw --evidence none --workers <N> "$V12_BGL"

# 4. count the judge calls (no network): expect about 300 new calls per version
V12=$(for d in bgl hdfs thunderbird; do ls -t eval_runs/runs/*_${d}_dev_agent-v1.2_mimo-2.6-flash.jsonl | head -1; done)
uv run python -m eval.judge --estimate --n 100 --view raw --evidence none $V12 \
  eval_runs/runs/20261121-010223_bgl_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-014805_hdfs_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-031321_thunderbird_dev_agent-v1.1_mimo-2.6-flash.jsonl

# 5. judge both versions: v1.2 and the v1.1 baseline under the same judge settings (about 600 judge calls)
uv run python -m eval.judge --n 100 --view raw --evidence none --workers <N> $V12
uv run python -m eval.judge --n 100 --view raw --evidence none --workers <N> \
  eval_runs/runs/20261121-010223_bgl_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-014805_hdfs_dev_agent-v1.1_mimo-2.6-flash.jsonl \
  eval_runs/runs/20261121-031321_thunderbird_dev_agent-v1.1_mimo-2.6-flash.jsonl
```

Reading the judge numbers (per dataset, v1.1 against v1.2 against the reference column): `passed all five`, then groundedness and speculation, which
v1.1 fails for the reasons in the plan, then sequence summary (HDFS: v1.1 failed 28 of 100) and root cause. Open the `-raw.jsonl` files and read what
still fails: a remaining failure that quotes the lookup or the notes means the prompt did not hold; one that quotes a missing detail, an invented mechanism
or a wrong order means the model still adds meaning the lines do not carry. Note that classification and the explanation are still produced in one call,
so a verdict that only the notes or the lookup can justify now has a thinner explanation: check that the root cause is not circular (criterion 1).

Bring the results back:

```bash
git add eval_runs
git commit -m "Record agent-v1.2 mimo dev runs and explanation judge runs"
git push -u origin agent-v1.2
```

## 11. Holdout run: `agent-v1.2` with mimo, once

The frozen agent is `agent-v1.2` + `mimo-2.6-flash` (decision in "Results of `agent-v1.2`" in `docs/plan.md`; v1.3 is skipped). The holdout split is
500 windows per dataset (a quarter of the 2000, never used for developing the prompt or the reference index). **Run it once and do not change the prompt,
the notes or the tools afterwards**: if the numbers disappoint, report them as they are. `--final` is required on purpose; it is the only flag that
unlocks the split. No `--n`: the whole split, 1500 agent calls in total, no cache hits (the cache is per window id and holdout ids have never run).
`default` is not changed by this run.

Replace `<N>` with the number of parallel calls (default 8; use 4 if the proxy returns 429s). If a run is interrupted, rerun the same command:
finished windows come from the cache, so nothing is paid twice and the result is still one run per window.

```bash
git pull && git checkout agent-v1.2 && uv sync && uv run pytest -q     # no network
git status --short                                                    # must be clean: the run is tied to this commit

# 1. the holdout run, all three datasets, one version, one model
for d in bgl hdfs thunderbird; do
  uv run python -m eval.accuracy --dataset $d --split holdout --final --prompt-version agent-v1.2 --model mimo-2.6-flash --workers 8
done
```

Read per dataset, against the dev numbers (v1.2, 300 windows: BGL 0.997, HDFS 0.980, Thunderbird 0.997; full-dev v1.1: BGL 0.992, HDFS 0.977, Thunderbird 0.999):
`accuracy`, `abnormal_recall` and FP/FN (HDFS dev has about 35 windows wrong in every variant, so about 2% there is the expected level),
`parse_failures` (one on Thunderbird dev), `contradictions`, `stubs`, and the line "explanations citing the dataset notes or the reference lookup" (the keyword
check also fires on log words, so read a few hits before counting them). A drop of one or two points against dev is within what 500 windows can show;
a larger one on a single dataset means a distribution difference, not something to fix by editing the prompt. Thunderbird has few abnormal windows, so
read its recall as a handful of windows.

```bash
# 2. judge 100 windows per dataset with the strictest setting, as in section 10 (300 judge calls). Count them first (no network)
H=$(for d in bgl hdfs thunderbird; do ls -t eval_runs/runs/*_${d}_holdout_agent-v1.2_mimo-2.6-flash.jsonl | head -1; done)
uv run python -m eval.judge --estimate --n 100 --view raw --evidence none $H
uv run python -m eval.judge --n 100 --view raw --evidence none --workers <N> $H
```

Compare the judge's pass rates with the dev ones in `docs/plan.md` ("Results of `agent-v1.2`": all five pass 80 / 68 / 72 of 100 for BGL / HDFS / Thunderbird).
The same judge, view and settings are used, and the judge only scores the explanation; nothing here tunes the agent.

Bring the results back:

```bash
git add eval_runs
git commit -m "Record agent-v1.2 mimo holdout runs and explanation judge runs"
git push
```

## My fucking bash modifed scirpt (note for AI: do not fucking touch this!)

```bash
for d in bgl hdfs thunderbird; do
  uv run python -m eval.accuracy --dataset $d --split dev --n 6 --prompt-version agent-v1.2 --model mimo-2.6-flash --workers 8
done
```

```bash
uv run python -m eval.judge --view raw --workers 4 --evidence none eval_runs/runs/20261121-163155_bgl_dev_agent-v1.2_mimo-2.6-flash.jsonl
uv run python -m eval.judge --view raw --workers 4 --evidence none eval_runs/runs/20261121-163345_hdfs_dev_agent-v1.2_mimo-2.6-flash.jsonl
uv run python -m eval.judge --view raw --workers 4 --evidence none eval_runs/runs/20261121-163414_thunderbird_dev_agent-v1.2_mimo-2.6-flash.jsonl
```

```bash
uv run python -m eval.judge --view raw --workers 4 --evidence none --n 100 eval_runs/runs/20261121-171024_bgl_dev_agent-v1.2_mimo-2.6-flash.jsonl
uv run python -m eval.judge --view raw --workers 4 --evidence none --n 100 eval_runs/runs/20261121-171900_hdfs_dev_agent-v1.2_mimo-2.6-flash.jsonl
uv run python -m eval.judge --view raw --workers 4 --evidence none --n 100 eval_runs/runs/20261121-173047_thunderbird_dev_agent-v1.2_mimo-2.6-flash.jsonl
```

```bash
uv run python -m eval.judge --view raw --workers 4 --evidence none --n 100 eval_runs/runs/20261122-092435_bgl_holdout_agent-v1.2_mimo-2.6-flash.jsonl
uv run python -m eval.judge --view raw --workers 4 --evidence none --n 100 eval_runs/runs/20261122-093828_hdfs_holdout_agent-v1.2_mimo-2.6-flash.jsonl
uv run python -m eval.judge --view raw --workers 4 --evidence none --n 100 eval_runs/runs/20261122-095742_thunderbird_holdout_agent-v1.2_mimo-2.6-flash.jsonl
```