# Widen mimo-2.6-flash dev eval to n=300

Same seed (default 0) so the existing 100-window results per dataset are reused from cache;
only the extra 200 windows per dataset run fresh.

```bash
uv run python -m eval.accuracy --dataset bgl --split dev --n 300 --prompt-version classify-v0.1 --model mimo-2.6-flash
uv run python -m eval.accuracy --dataset hdfs --split dev --n 300 --prompt-version classify-v0.1 --model mimo-2.6-flash
uv run python -m eval.accuracy --dataset thunderbird --split dev --n 300 --prompt-version classify-v0.1 --model mimo-2.6-flash
```

Requires `.env` with `LITELLM_API_KEY` / `LITELLM_API_BASE` in the repo root. Results land in
`eval_runs/runs/` and `eval_runs/cache/`; commit them so they can be pulled back for comparison.
