"""
CLI for the judge-config search (plan steps 3-5). Run from the repo root:

    uv run python -m src.review.validate_judge.search estimate
    uv run python -m src.review.validate_judge.search grid
    uv run python -m src.review.validate_judge.search grid --split search     # rank on the 2/3 search part
    uv run python -m src.review.validate_judge.search grid --split held_out   # check on the 1/3 held-out part
    uv run python -m src.review.validate_judge.search ga --seed 0
    uv run python -m src.review.validate_judge.search random --seed 0
    uv run python -m src.review.validate_judge.search pso --seed 0   # once pso.py is filled in

All searches resume where they left off if interrupted (judge calls via the per-config run files,
the algorithm's own state via --state_path, which defaults to one file per algorithm and seed).
Fitness is the mean Youden's J over the 5 criteria (see metrics.py), range [-1, 1].

The judge needs LITELLM_API_KEY / LITELLM_API_BASE in the environment (same as the existing
llm_as_judge scripts). `estimate` makes no LLM calls.
"""

import argparse
from datetime import datetime, timezone

from dotenv import load_dotenv

from src.help_functions.manifest_log import append_manifest_entry
from src.review.validate_judge.evaluator import Evaluator
from src.review.validate_judge.genetic import GAParams, GeneticAlgorithm
from src.review.validate_judge.gold import (
    DATASETS, DEFAULT_GOLD_FILE, DEFAULT_SPLIT_FILE, SPLIT_PARTS, load_gold, select_split,
)
from src.review.validate_judge.grid_search import run_grid
from src.review.validate_judge.pso import PSO, PSOParams
from src.review.validate_judge.random_search import RandomParams, RandomSearch
from src.review.validate_judge.search_algorithm import run_search
from src.review.validate_judge.search_space import SearchSpace


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    parser = argparse.ArgumentParser(description="Search the llm_as_judge config space against human verdicts.")
    parser.add_argument("mode", choices=["estimate", "grid", "ga", "random", "pso"])
    parser.add_argument("--space", default="src/review/validate_judge/search_space.json")
    parser.add_argument("--root", default="dataset_short")
    parser.add_argument("--runs_dir", default="dataset_short/judge_runs")
    parser.add_argument("--manifest", default="docs/llm_judge_validation_log.json")
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--gold_file", default=DEFAULT_GOLD_FILE,
                        help="Gold file name inside each dataset folder, e.g. final_gold.json.")
    parser.add_argument("--split", choices=SPLIT_PARTS, default="all",
                        help="Which part of the gold split to score: 'search' (2/3, rank configs here), "
                             "'held_out' (1/3, confirm the winner) or 'all'. Make the split with "
                             "`python -m src.sampling.split_gold`.")
    parser.add_argument("--split_file", default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--max_workers", type=int, default=8, help="Parallel judge calls per config.")
    parser.add_argument("--state_path", default=None,
                        help="Where the algorithm saves its progress. Default: <runs_dir>/<mode>_seed<seed>_state.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pop_size", type=int, default=8, help="Configs per round (population / swarm size).")
    parser.add_argument("--generations", type=int, default=6, help="Rounds after the initial one.")
    args = parser.parse_args()

    load_dotenv()
    space = SearchSpace.from_json(args.space)
    items = select_split(load_gold(args.datasets, args.root, args.gold_file), args.split, args.split_file)
    n_configs = len(space.all_configs())

    if args.mode == "estimate":
        print(f"Gold pool: {len(items)} items across {args.datasets} (split: {args.split})")
        mode_efforts = sum(len(m.efforts) for m in space.modes)
        print(f"Grid space: {len(space.modes)} modes (model + prompt) with {mode_efforts} mode-effort pairs in total x "
              f"{len(space.temperatures)} temperatures (step {space.temp_step}) = {n_configs} configs "
              f"-> {n_configs * len(items)} judge calls")
        print(f"GA / random space: temperature {space.temp_min}-{space.temp_max} at 2 decimals -> "
              f"{len(space.all_genomes())} possible configs")
        print(f"Search algorithm upper bound (population x rounds, ignoring repeats): "
              f"{args.pop_size * (args.generations + 1) * len(items)} judge calls")
        return

    gold_inputs = [f"{args.root}/{d}/{args.gold_file}" for d in args.datasets]
    if args.split != "all":
        gold_inputs.append(args.split_file)
    evaluator = Evaluator(items, args.runs_dir, args.manifest, max_workers=args.max_workers,
                          search_algorithm=args.mode, gold_inputs=gold_inputs)

    if args.mode == "grid":
        ranked = run_grid(evaluator, space)
        best, best_fit = ranked[0]
        search_notes = {"configs_evaluated": len(ranked), "top5": [(c.key, f) for c, f in ranked[:5]]}
        params = {}
    else:
        if args.mode == "ga":
            algo = GeneticAlgorithm(GAParams(pop_size=args.pop_size, generations=args.generations, seed=args.seed), space)
        elif args.mode == "random":
            algo = RandomSearch(RandomParams(pop_size=args.pop_size, generations=args.generations, seed=args.seed), space)
        else:
            algo = PSO(PSOParams(swarm_size=args.pop_size, iterations=args.generations, seed=args.seed))
        state_path = args.state_path or f"{args.runs_dir}/{args.mode}_seed{args.seed}_state.json"
        result = run_search(algo, evaluator, space, state_path)
        best, best_fit = result["best_config"], result["best_fitness"]
        search_notes = {"unique_configs_evaluated": result["unique_configs_evaluated"],
                        "space_size": n_configs, "history": result["history"]}
        params = algo.params()

    print(f"\nBest: {best.key}  fitness={best_fit:.4f}")
    append_manifest_entry(args.manifest, {
        "step": 3,
        "action": f"{args.mode}_search",
        "timestamp": _now_iso(),
        "dataset": "all" if len(args.datasets) > 1 else args.datasets[0],
        "params": {**best.as_params(), "search_algorithm": args.mode, "search_params": params, "split": args.split},
        "inputs": [args.space] + gold_inputs,
        "outputs": [args.runs_dir],
        "metrics": {"fitness": best_fit, "detail": search_notes},
        "notes": "Best config found by this search run (params above are the winner's, search_params the search's). "
                 f"Scored on the '{args.split}' part of the gold pool ({len(items)} items).",
    })


if __name__ == "__main__":
    main()
