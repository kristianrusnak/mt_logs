# mt-agent

Agent that classifies and explains log sequences (`normal` / `abnormal` + a 3-sentence explanation),
plus a summary tree that rolls many sequences up into higher-level verdicts.

Standalone package: it reads `mt-dataset` JSON files as test data but never imports its code.

- Design decisions: [docs/design.md](docs/design.md)
- Build order: [docs/plan.md](docs/plan.md)
- How to run the eval: [docs/running.md](docs/running.md)

```bash
uv sync
uv run pytest
uv run mt-agent --help          # evaluate (build a summary tree), show, trees
```

Status: agent v0 (single LLM call, no tools), agent v1.0 and v1.1 (candidates: tool-calling loop with `template_stats`; v1.0 cut false positives on dev with luna, see docs/plan.md) and the eval harness exist; the summary tree (store, summarizer, `mt_agent.cli`) is built and tested offline, not yet run against a real model.

```bash
uv run python -m eval.make_splits                                  # once: frozen dev/holdout manifests
uv run python -m eval.accuracy --dataset bgl --split dev --n 100   # needs LITELLM_API_KEY / LITELLM_API_BASE in .env
```
