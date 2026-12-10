#!/usr/bin/env bash
# Scale run of the summary tree on the real LLM: three trees over nested samples of each dataset, progress bar only.
#
#   ./scripts/tree_scale.sh                    Thunderbird, then HDFS (the default), with summarizer summary-v1.1
#   ./scripts/tree_scale.sh bgl                one or more named datasets instead: bgl, hdfs, thunderbird
#   SUMMARIZER_VERSION=summary-v1.0 ./scripts/tree_scale.sh bgl     another summarizer prompt (names in src/mt_agent/tree/summary_versions.py)
#
# Per dataset, three trees (biggest first):
#   1000 windows, fan-in 5   (5 levels, 1251 LLM calls at least)
#    300 windows, fan-in 3   (6 levels, 150 more calls: the windows are judged already)
#    100 windows, fan-in 3   (5 levels, a few more calls)
# The samples are `sample=N` scopes: the first N windows of a seeded shuffle of the dev split, so they mix the classes at their natural
# share (Thunderbird about 14% abnormal, HDFS 50%) and the smaller ones are part of the bigger ones.
# Time: BGL took about 45 minutes for the 1000 tree. Plan on about an hour per dataset; HDFS windows are whole blocks and may be slower.
#
# ON ANOTHER MACHINE
#   1. git pull                       (branch agent-v1.2) and `uv sync`
#   2. mt-agent/.env must hold LITELLM_API_KEY and LITELLM_API_BASE, and the datasets must sit next to this repo
#      (../mt-dataset/dataset_short/<dataset>/production_judged.json).
#   3. ./scripts/tree_scale.sh
#      On a laptop: `caffeinate -i ./scripts/tree_scale.sh` so it does not sleep. Inside tmux/screen if the session may drop.
#   4. Stop it with Ctrl-C whenever you like; it stops at once. Run the same command again to resume: finished windows and parents are in
#      eval_runs/tree/scale.db and are reused.
#   5. When it prints "ALL DONE", send the results back:
#        git add eval_runs/tree && git commit -m "Tree scale run" && git push
#
# The terminal shows a progress bar and one summary line per tree, never the model's explanations. Everything is also written to
# eval_runs/tree/<UTC time>_<dataset>_sample<N>_fan<K>_<summarizer version>.log (plan, progress, summary; no explanations) and `.json` (the check
# of the finished tree against the gold labels, with the top node's explanation). The database eval_runs/tree/scale.db is git-ignored.
set -euo pipefail
cd "$(dirname "$0")/.."

DATASETS=("$@")
((${#DATASETS[@]})) || DATASETS=(thunderbird hdfs)
AGENT_VERSION="agent-v1.2"
MODEL="mimo-2.6-flash"            # agent and summarizer
SUMMARIZER_VERSION="${SUMMARIZER_VERSION:-summary-v1.1}"
OUT="eval_runs/tree"
STORE="sqlite:///$OUT/scale.db"
RUNS=("1000 5" "300 3" "100 3")   # "<windows> <fan-in>", biggest first
TRIES=3                           # plain tries per tree (each retries only what failed) before windows are left out with --skip-failed
STAMP="$(date -u +%Y%m%d-%H%M%S)"

die() { echo "ERROR: $*" >&2; exit 1; }

# Ctrl-C (or a kill) stops the whole script, not just the try that was running; the retry loop below must not swallow it.
trap 'echo; echo "Interrupted. Run the same command again to resume; finished work is kept." >&2; exit 130' INT TERM

for dataset in "${DATASETS[@]}"; do
  case "$dataset" in bgl|hdfs|thunderbird) ;; *) die "unknown dataset '$dataset' (bgl, hdfs or thunderbird)";; esac
done
command -v uv >/dev/null || die "uv is not installed"
[[ -n "${LITELLM_API_KEY:-}" ]] || grep -qs '^LITELLM_API_KEY=' .env || die "no LITELLM_API_KEY in the environment or in .env (see step 2 at the top of this script)"
[[ -n "${LITELLM_API_BASE:-}" ]] || grep -qs '^LITELLM_API_BASE=' .env || die "no LITELLM_API_BASE in the environment or in .env (see step 2 at the top of this script)"
for dataset in "${DATASETS[@]}"; do
  uv run python - "$dataset" <<'PY' || die "dataset file for '$dataset' not found: put mt-dataset next to this repo (step 2 at the top of this script)"
import sys
from mt_agent.config import load_config
path = load_config().eval.dataset_path(sys.argv[1])
sys.exit(0 if path.exists() else 1)
PY
done

mkdir -p "$OUT"
echo "tree scale run: ${DATASETS[*]}; agent $AGENT_VERSION, summarizer $SUMMARIZER_VERSION, model $MODEL; ${#RUNS[@]} trees each; logs in $OUT/${STAMP}_*"

evaluate() {   # evaluate <scope> <fan-in> <log> [extra flags]
  local scope="$1" fan="$2" log="$3"; shift 3
  uv run python -m mt_agent.cli evaluate --source "$DATASET" --scope "$scope" --fan-in "$fan" \
    --prompt-version "$AGENT_VERSION" --model "$MODEL" --summarizer-model "$MODEL" --summarizer-version "$SUMMARIZER_VERSION" \
    --store "$STORE" --yes --progress --log-file "$log" "$@"
}

for DATASET in "${DATASETS[@]}"; do
  i=0
  for run in "${RUNS[@]}"; do
    read -r n fan <<<"$run"
    i=$((i + 1))
    name="${DATASET}_sample${n}_fan${fan}_${SUMMARIZER_VERSION}"
    log="$OUT/${STAMP}_${name}.log"
    echo
    echo "[$DATASET $i/${#RUNS[@]}] $name"
    ok=0
    for ((try = 1; try <= TRIES; try++)); do
      rc=0
      evaluate "sample=$n" "$fan" "$log" || rc=$?
      if ((rc == 0)); then ok=1; break; fi
      ((rc < 128)) || { echo; echo "Interrupted (exit $rc). Run the same command again to resume." >&2; exit "$rc"; }
      echo "  try $try/$TRIES did not finish; retrying what is missing" >&2
    done
    if ((ok == 0)); then
      echo "  leaving out the windows that cannot be judged (--skip-failed)" >&2
      evaluate "sample=$n" "$fan" "$log" --skip-failed || die "$name failed; see $log, then run this script again"
    fi
    uv run python -m eval.tree_check --store "$STORE" --out "$OUT/${STAMP}_${name}.json" | tee -a "$log" | sed "s/^/  /"
  done
done

echo
echo "ALL DONE (${DATASETS[*]}). Send the results back:"
echo "  git add $OUT && git commit -m \"Tree scale run ${DATASETS[*]}\" && git push"
