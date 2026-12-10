# Design

Decisions from the design session. Open items are listed at the end.

## Pipeline

```
LogSource -> windows -> Watcher (EW, stub) -> Agent (T -> A -> O loop) -> Verdict -> tree leaf
                                                  ^ tools: template_stats, open_node
                         Summary (S): scope -> plan -> agent runs -> tree parents -> top summary
```

## Decisions

| Area | Decision |
|---|---|
| Repo | Standalone Python 3.12 / `uv` package. Reads `mt-dataset` JSON, never imports its code. |
| Unit | BGL / Thunderbird: 20 lines. HDFS: one whole block. Set per dataset in `config/default.yaml`. |
| Agent input | Raw log lines (templates optional). Detector score is an optional hint, not required. |
| Agent output | `classification` (`normal`/`abnormal`) + 3-sentence explanation: root cause, sequence summary, contrast with the opposite verdict. Same contract as mt-dataset. |
| Agent loop | LangGraph + LangChain, models via the LiteLLM proxy, capped at `agent.max_steps` tool rounds. v1.0: `agent -> tools -> agent -> end`; the model's reasoning and its tool call are one LLM call, it ends by calling `submit_verdict` (arguments = the Verdict). v1.1: the same graph with a prompt that asks for the tool more often. v2.0 (planned): the explicit T = Thought, A = Action (tool call), O = Observation graph, to compare against v1.x. Each graph is its own versioned module (`graph.py` v0, `graph_v1.py`) so older versions stay runnable; `agent/versions.py` picks the graph from the prompt module's `GRAPH`. |
| Tools | `template_stats` (classifier) and `open_node` (summarizer) first. New tool = one file + registration in `tools/registry.py`. `get_raw_lines` was dropped: dataset records are independent windows, so there is no surrounding context to fetch. |
| Reference pool | `template_stats` reads an index of template counts per label built from `mt-dataset` `full_not_explained.json`, minus every id in `used_ids.json` and the dev/holdout manifest. Of the remaining windows a stable id hash puts 70% (`reference.fraction`) into the index and keeps 30% reserved for growing dev/holdout; the index never sees them. The class mix is left natural: counts are per label and the tool reports each label's share of its own lines/windows, so the mix does not skew them. Rebuild with `python -m mt_agent.reference.build`; the indexes are small (under 0.2 MB) and committed in `reference/`. |
| Line labels | BGL / Thunderbird: a line is normal iff its own tag is `-`; a window is abnormal iff any line is tagged (holds on all 4000 production records checked). HDFS has block labels only, so line counts use the block's label: exact for normal blocks, "occurs in an abnormal block" (not "is the faulty line") for abnormal ones. |
| Agent tool input | The agent keeps seeing raw lines only. `template_stats(lines=[...])` takes line numbers; the tool maps them to `Window.templates` (index-aligned with `raw_lines` in every record checked) and never asks the model to copy a template. Live data needs the same parser that built the index. |
| Tree | Leaf = one window's verdict. Parent = verdict of a separate summarizer agent over `fan_in` consecutive children (`tree.fan_in`, default 5, at least 2, CLI `--fan-in`), reading verdicts only; `open_node` shows what is below a child (a parent's children, a leaf's raw lines). Built bottom-up; the counts (normal/abnormal windows below) and the time span of a parent are computed in code, not by the LLM. Right edge stays open: a last group of 2 or more children is summarized as a partial parent, a lone last node is carried up unchanged (so a parent's level is one above its highest child). Node ids are hashes of what produced them (leaf: dataset, window, agent version and model; parent: child ids, summarizer version and model), so the layout and the number of LLM calls are known before the run and finished nodes are reused. The datasets call a sequence abnormal when any line is: the summarizer prompt states that rule and the LLM decides; a parent that contradicts its counts is flagged in the output, not corrected. |
| Summary (S) | Lazy. Takes a scope (`last=N`, `first=N`, `ids=a,b,c`, `all`; replayed datasets have no real timeline, so source order stands for time), finds existing nodes in the store, runs the agent on missing windows in parallel, builds parents level by level, returns the top node. Asks for confirmation when more than 200 windows (`summary.confirm_above_windows`) still have to be judged (cached ones cost nothing); `--yes` skips it. A window that cannot be judged stops the run (judged ones stay stored); `--skip-failed` builds the tree without it. |
| Storage | SQLite behind the `Store` interface (`store/base.py`). Tables `nodes`, `node_children`, `windows` (the raw lines of every judged window, so a stored tree is self-contained and `open_node` works on leaves) and `trees` (top node and scope of each built tree). `open_store(url)` picks the backend by URL scheme; a new backend (remote SQL) is one `Store` class plus `register_backend`, and has to pass the shared checks in `tests/test_store.py`. |
| Models | One per role (`agent`, `summarizer`), config default `mimo-2.6-flash` (the final model); `azure/gpt-6-luna` is for fast testing only (pass `--model`). |
| Detector / embedder | External. Only a `Detector` interface with a no-op default. Retraining is outside this repo. |
| EW | Stub: `Watcher` interface + `NoopWatcher`, optional `novelty` on `Window`, nullable `novel_count` on `TreeNode`. |
| Labels | `anomaly` (HDFS) is normalized to `abnormal`. |
| Eval | Classification accuracy per dataset + recall on the abnormal class, against dataset labels. Dataset path/split from config (data will be split into test/validation and enlarged). |
| Splits | Per dataset, stratified per class: 3/4 `dev` (develop prompt and agent on it), 1/4 `holdout` (final check, needs `--final`). Frozen manifest in `splits/<dataset>.json`; rerunning `python -m eval.make_splits` keeps existing assignments and places only new records. Whole pool is kept (no class-ratio forcing); `--abnormal-ratio` subsamples at run time. |
| Label leak | BGL / Thunderbird raw lines start with the dataset's own label column (`-` = normal); `DatasetReplaySource` strips it so the agent never sees it. |
| Agent v0 | One shared zero-shot prompt (`agent/prompts/classify_v0.py`, frozen; later versions live in sibling `classify_v*.py` files; the newest is the `default` agent, older ones stay runnable as legacy), adapted from the mt-dataset generation prompt. Reference BGL/Thunderbird explanations were written with per-line tags in view, so wording will not match exactly. Structured output + one retry; no guessing on failure. |
| Interface | CLI + Python library. No server or UI yet. |

## Open

- What EW detects and how (templates vs embeddings), what it triggers.
- Quality metrics for tree summaries (no ground truth yet).
- Eager tree building (continuous, per arriving window).
- Judge-based scoring of explanations (the 5-criterion judge from mt-dataset).
