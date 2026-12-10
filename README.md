## About

This repository contains the research and implementation artifacts for the master's thesis
**"Exploiting Artificial Intelligence in Software Development"** at Comenius University in Bratislava.

The thesis explores the use of large language models in the domain of **log anomaly detection**.
The goal is to design and develop an agentic AI system capable of analyzing log sequences and
producing both an **anomaly classification** and a **natural language explanation** of the
detected issue — moving beyond simple detection towards interpretable, human-readable diagnostics.

The ultimate objective is to deliver a **runnable, user-friendly framework** that can be applied
to real-world log data with minimal setup. Key design principles guiding the development are:

- **Generalizability** — the framework should perform well on unseen data and new environments
  without requiring extensive fine-tuning or retraining.
- **Robustness** — the system should maintain consistent performance even when the structure or
  format of incoming logs changes over time.
- **Accessibility** — the framework should be easy to run on custom data, with as little
  model fine-tuning required from the user as possible, ideally none at all.

These principles represent our **aspirational targets** rather than guaranteed outcomes. The aim
is to design the agentic system in a way that incorporates as many of these properties as
feasibly possible, to the best of our ability within the scope of the thesis.

The system is built and evaluated on three publicly available log datasets (HDFS, BGL and
Thunderbird from LogHub) and assessed using both classification metrics and explanation quality
benchmarks. It needs no training: a prompted, tool-using agent classifies each log sequence and
writes a three-sentence explanation.

## Goal

Deliver a **runnable, user-friendly agentic AI framework** for log anomaly detection that is
**generalizable** to unseen environments, **robust** to evolving log formats,
and **accessible** with minimal to no fine-tuning required — to the best of our
ability within the scope of this thesis.

## Results so far

| | BGL | HDFS | Thunderbird |
|---|---:|---:|---:|
| Accuracy of the first baseline (single call, no tools) | 0.83 | 0.47 | 0.39 |
| **Accuracy of the final agent on the holdout** (500 sequences per dataset) | **0.988** | **0.982** | **0.998** |

- Explanation dataset: 6000 production sequences (2000 per dataset) with LLM-written explanations, all judged by a second
  LLM that was validated against 210 human-reviewed sequences. 79.7% of the explanations pass all five criteria
  (BGL 97.0%, Thunderbird 92.8%, HDFS 49.4%).
- Agent: five prompt/agent versions (v0 to v1.2), a `template_stats` tool that looks up how often a log line occurs in
  normal and abnormal reference data, and a summary tree that rolls many verdicts up into one overview.
- Thesis: the dataset chapter and parts of the implementation chapter are written; background, evaluation and
  conclusion are still to do (see [Planned tasks](#planned-tasks)).

## Documents

| Document | Link |
|---|---|
| 📄 Thesis (in progress, 61 pages) | [thesis.pdf](thesis.pdf) |
| 📊 Presentation (December demo) | [presentation.pdf](presentation.pdf) |
| 🗂️ Explanation dataset and LLM judge (copy of `mt-dataset`) | [mt-dataset/](mt-dataset) |
| 🤖 Agent, evaluation and summary tree (copy of `mt-agent`) | [mt-agent/](mt-agent) |

The two copies are snapshots of the working repositories as of 2026-12-10, without virtual environments, `.env` files
and editor/assistant configuration.

## Task Calendar

The calendar starts on Monday **22 Jun 2026**, the week `mt-dataset` was started, and runs week by week.

### ✅ Completed Tasks

| Week | Dates | Task |
|------|-------|------|
| Week 1 | Jun 22 – Jun 28 | **`mt-dataset` started**: structure and base seeds for BGL, HDFS and Thunderbird, metadata and output-splitting scripts, JSON helpers, log windowizer and parsing of raw BGL sequences |
| Week 2 | Jun 29 – Jul 5 | Scripts that build fixed-window datasets from raw and structured logs; first explanations written with an LLM for Thunderbird; first human-review script and reviewed Thunderbird set |
| Week 3 | Jul 6 – Jul 12 | First LLM-as-judge script (Thunderbird) |
| Week 4 | Jul 13 – Jul 19 | Comparison of the judge verdicts with the human review; first disagreements collected |
| Week 5 | Jul 20 – Jul 26 | Plan for validating the judge: what to measure and which gold set is needed |
| Week 6 | Jul 27 – Aug 2 | Validation plan for the LLM judge written down; evaluation extended to BGL and HDFS |
| Week 7 | Aug 3 – Aug 9 | New explanation-creation prompt; sampling rewritten as deduplicated gold and production draws with an id ledger; human review scored on a five-criterion binary vector; BGL supplemental gold stratum and pilot review findings |
| Week 8 | Aug 10 – Aug 16 | Human review of the BGL gold explanations |
| Week 9 | Aug 17 – Aug 23 | Human review of the BGL gold explanations (continued); review rules written down |
| Week 10 | Aug 24 – Aug 30 | Generation of HDFS gold explanations |
| Week 11 | Aug 31 – Sep 6 | Human review of the HDFS gold explanations |
| Week 12 | Sep 7 – Sep 13 | Human review of the HDFS gold explanations (continued) |
| Week 13 | Sep 14 – Sep 20 | Generation and review of the Thunderbird gold explanations |
| Week 14 | Sep 21 – Sep 27 | Merging the reviewed sets into one 210-sequence gold pool |
| Week 15 | Sep 28 – Oct 4 | Design of the judge-configuration search (model, prompt, effort, temperature) |
| Week 16 | Oct 5 – Oct 11 | Gold pool and search scaffolding, genetic-algorithm and random-search baselines scored with Youden's J, first test run and grid search results |
| Week 17 | Oct 12 – Oct 18 | Relabeled gold with a rule for ambiguous causes; DeepSeek judge prompts v2 and v3; 2/3–1/3 search/held-out split of the gold set; grid search run 1 write-up |
| Week 18 | Oct 19 – Oct 25 | Judge prompt refinement v3 to v7; two label rules applied to the gold set (`final_gold.json`) |
| Week 19 | Oct 26 – Nov 1 | `deepseek_v7` chosen as the final judge; production sets drawn (BGL, HDFS, Thunderbird); explanations generated for all 6000 sequences; judge cost estimate and run guide; judge validation results |
| Week 20 | Nov 2 – Nov 8 | Production judging finished and the results report written (79.7% of explanations pass all five criteria) |
| Week 21 | Nov 9 – Nov 15 | **`mt-agent` started**: scaffold, agent v0, frozen dev/holdout splits, accuracy eval, first baseline (0.83 / 0.47 / 0.39); agent v0.1 with dataset notes; cross-model comparison; first full-dev run |
| Week 22 | Nov 16 – Nov 22 | Agent v0.2 (explanation before label), `template_stats` tool, tool-calling agent v1.0, v1.1 and v1.2, explanation judge for agent output, **single holdout run** |
| Week 23 | Nov 23 – Nov 29 | Agent progress report; thesis repository created with chapter template and writing rules; thesis chapter 3 (dataset) drafted; summary tree built (store, builder, `open_node`, CLI) |
| Week 24 | Nov 30 – Dec 6 | Summary tree run with a real model (smoke test, scale runs on BGL, Thunderbird and HDFS, summary prompt v1.1); thesis sections 3.4 to 3.6 (explanation generation, LLM judge, production set), abstracts |
| Week 25 | Dec 7 – Dec 13 *(current)* | First presentation and demo; measurement scripts and figures for the dataset chapter; thesis chapter 4 (pipeline design, summary tree); formatting and rebuilt `thesis.pdf` |

### 🗓️ Planned Tasks

| # | Task |
|---|------|
| 1 | Write the remaining thesis chapters: background, evaluation (methodology, benchmark results, comparison with existing solutions), result interpretation and conclusion |
| 2 | Complete the implementation chapter: model selection, tool design, prompt and agent iterations |
| 3 | Improve explanation quality: counts, timing and event order are the weak points found by the judge |
| 4 | Optional: run one of the published LLM-based detectors (e.g. LogLLM) for the comparison with existing solutions |
| 5 | Final read-through, supervisor feedback and submission |

## Links & Resources

### 📄 Research Papers
| Paper | Description |
|-------|-------------|
| [LogGPT](https://ieeexplore.ieee.org/document/10466820) | Log anomaly detection using GPT-based large language models |
| [LLM Prompt Patterns](https://dl.acm.org/doi/10.5555/3721041.3721046) | A catalog of prompt patterns for enhancing prompt engineering with ChatGPT |
| [LogRESP-Agent](https://doi.org/10.3390/app15137237) | Agentic approach to log-based anomaly detection and response |
| [LLM-LADE](https://doi.org/10.1016/j.knosys.2025.114064) | LLM-based log anomaly detection and explanation |
| [LogLLM](https://arxiv.org/abs/2405.14328) | Log anomaly detection using Llama and BERT |

### 🗂️ Datasets
| Resource | Description |
|----------|-------------|
| [LogHub](https://github.com/logpai/loghub) | Collection of publicly available log datasets (HDFS, BGL, Thunderbird, etc.) |
| [LLM-LADE Seed Data](https://github.com/sleep-zzw-bot/LLM-LADE/tree/master/seed_data) | Annotated log sequences from LogHub labeled by LLM-LADE |
| [mt-dataset/dataset_short](mt-dataset/dataset_short) | The explanation dataset: gold sets, production sets, judge verdicts |

### 💻 Implementation
| Resource | Description |
|----------|-------------|
| [mt-dataset](mt-dataset) | Pipeline for the explanation dataset: windowing, sampling, explanation generation, LLM judge and its validation ([docs](mt-dataset/docs)) |
| [mt-agent](mt-agent) | The agent: prompts, `template_stats` tool, summary tree, evaluation harness and tests ([docs](mt-agent/docs)) |

### 📊 Results
| Resource | Description |
|----------|-------------|
| [Agent results and decisions](mt-agent/docs/plan.md) | Every dev and holdout result for agent v0 to v1.2, with the reasoning behind each version |
| [Evaluation runs](mt-agent/eval_runs) | Per-sequence agent outputs and judge runs |
| [Production judge report](mt-dataset/docs/production_judge_report.md) | Judge verdicts for the 6000 production explanations |
| [Judge grid search](mt-dataset/docs/llm_judge_grid_search_run1.md) | Search for the judge configuration and prompt |
| [Prototype v1 results](agentic_ai/prototype/v1) | Benchmark results of the first prototype, one folder per dataset |
