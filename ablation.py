#!/usr/bin/env python3
"""Full-factorial ablation driver for the BBOB evolution-strategy experiments.

Builds every configuration of the ablation grid, prepares one experiment
folder per configuration (each with its own config.json manifest), and runs
all pending problem folders through a single shared process pool so workers
stay busy across configuration boundaries. Problem folders that already exist
are skipped, so an interrupted ablation resumes where it stopped.

Grid: selection (comma/plus) x initialization sampling (random/Sobol) x
step-size adaptation (global/individual/correlated) x position recombination
(intermediary/discrete) x step-size recombination (intermediary/discrete).
Angle recombination (copy/discrete) only varies within the correlated
step-size mode, because the remaining modes carry no angles; crossing it
elsewhere would only rerun identical behavior under different folder names.

``--smoke`` runs the whole grid on a tiny budget into a separate data root
(default ``data/ablation_smoke``) so the output layout can be inspected
without polluting real experiments.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from itertools import product
from typing import Sequence

import numpy as np

from config import (
    ALGORITHM_VERSION,
    EvolutionStrategyConfig,
    config_hash,
    experiment_dirname,
)
from ES import EVALUATIONS_PER_DIMENSION, EvolutionStrategy
from experiment_runner import (
    DIMENSIONS,
    INSTANCE_IDS,
    PROBLEM_IDS,
    ProblemFolderTask,
    _run_problem_folder,
    prepare_experiment_dir,
)

MANIFEST_NAME = "ablation_manifest.json"
SMOKE_DATA_ROOT = os.path.join("data", "ablation_smoke")
SMOKE_MAX_EVALUATIONS = 300

SELECTION_LEVELS = ("comma", "plus")
SAMPLING_LEVELS = (("random", False), ("sobol", True))
STEP_SIZE_LEVELS = ("global", "individual", "correlated")
RECOMBINATION_LEVELS = ("intermediary", "discrete")
STEP_RECOMBINATION_LEVELS = (("intermediary", True), ("discrete", False))
ANGLE_RECOMBINATION_LEVELS = (("copy", False), ("discrete", True))


def build_ablation_configs() -> list[EvolutionStrategyConfig]:
    """One EvolutionStrategyConfig per cell of the pruned ablation grid.

    All non-ablated fields keep their dataclass defaults (mu=15, lam=100,
    seed=42, two-distinct-parent recombination, initial step size 1).
    """
    configs: list[EvolutionStrategyConfig] = []
    for (
        selection_mode,
        (_, sobol_initialization),
        step_size_mode,
        recombination_mode,
        (_, step_size_recombination),
    ) in product(
        SELECTION_LEVELS,
        SAMPLING_LEVELS,
        STEP_SIZE_LEVELS,
        RECOMBINATION_LEVELS,
        STEP_RECOMBINATION_LEVELS,
    ):
        angle_levels = (
            ANGLE_RECOMBINATION_LEVELS
            if step_size_mode == "correlated"
            else (("copy", False),)
        )
        for _, angle_recombination in angle_levels:
            configs.append(
                EvolutionStrategyConfig(
                    step_size_mode=step_size_mode,
                    recombination_mode=recombination_mode,
                    selection_mode=selection_mode,
                    sobol_initialization=sobol_initialization,
                    recombine_step_sizes_intermediary=step_size_recombination,
                    recombine_angles=angle_recombination,
                )
            )
    return configs


def config_factors(config: EvolutionStrategyConfig) -> dict[str, str]:
    """Named factor levels of a grid configuration for tables and plots."""
    return {
        "selection": config.selection_mode,
        "sampling": "sobol" if config.sobol_initialization else "random",
        "step_size": config.step_size_mode,
        "recombination": config.recombination_mode,
        "step_size_recombination": (
            "intermediary" if config.recombine_step_sizes_intermediary else "discrete"
        ),
        "angle_recombination": (
            ("discrete" if config.recombine_angles else "copy")
            if config.step_size_mode == "correlated"
            else "n/a"
        ),
    }


def write_ablation_manifest(
    data_root: str,
    configs: Sequence[EvolutionStrategyConfig],
    *,
    max_evaluations: int | None,
    dimensions: Sequence[int],
    problems: Sequence[int],
    instances: Sequence[int],
) -> str:
    """Write or merge into ablation_manifest.json under the data root.

    The manifest lists every grid configuration with its folder name and hash
    so post-processing can find the experiment folders without parsing labels.
    On re-invocation an existing manifest is preserved: configs are merged by
    folder name and the original creation timestamp is kept.
    """
    manifest_path = os.path.join(data_root, MANIFEST_NAME)
    now = datetime.now().isoformat(timespec="seconds")
    entries = [
        {
            "dirname": experiment_dirname(config),
            "hash": config_hash(config),
            "config": asdict(config),
        }
        for config in configs
    ]
    manifest = {
        "algorithm_version": ALGORITHM_VERSION,
        "max_evaluations": max_evaluations,
        "scope": {
            "dimensions": list(dimensions),
            "problems": list(problems),
            "instances": list(instances),
        },
        "configs": entries,
        "created": now,
        "updated": now,
    }
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, encoding="utf-8") as handle:
                existing = json.load(handle)
        except (OSError, json.JSONDecodeError):
            existing = {}
        manifest["created"] = existing.get("created", now)
        merged = {entry["dirname"]: entry for entry in existing.get("configs", [])}
        merged.update({entry["dirname"]: entry for entry in entries})
        manifest["configs"] = [merged[key] for key in sorted(merged)]
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    return manifest_path


def _format_task_summary(
    dimension: int, problem_id: int, instance_results: Sequence
) -> str:
    if any(result.optimal_value is None for result in instance_results):
        return f"dim {dimension:2d} F{problem_id:02d} (optimum value missing)"
    errors = np.array(
        [
            max(0.0, result.best_fitness - result.optimal_value)
            for result in instance_results
        ],
        dtype=float,
    )
    mean_error = float(np.mean(errors))
    std_error = float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0
    return (
        f"dim {dimension:2d} F{problem_id:02d} | "
        f"error mean = {mean_error:.3e}, std = {std_error:.3e}"
    )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full-factorial ES ablation study on BBOB.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="root folder for experiment directories (default: data, or "
        "data/ablation_smoke with --smoke)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of parallel worker processes, one problem folder per worker",
    )
    parser.add_argument("--dimensions", type=int, nargs="+", default=None)
    parser.add_argument("--problems", type=int, nargs="+", default=None)
    parser.add_argument("--instances", type=int, nargs="+", default=None)
    parser.add_argument(
        "--max-evaluations",
        type=int,
        default=None,
        help="evaluation budget per run (default: 10000 x dimension, or 300 "
        "with --smoke); incomplete runs are logged as such",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny smoke run of the whole grid: defaults to dimension 2, "
        "problem 1, instances 1-2, a 300-evaluation budget and the "
        "data/ablation_smoke root",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")

    dimensions = list(
        args.dimensions
        if args.dimensions is not None
        else ([2] if args.smoke else DIMENSIONS)
    )
    problems = list(
        args.problems if args.problems is not None else ([1] if args.smoke else PROBLEM_IDS)
    )
    instances = list(
        args.instances
        if args.instances is not None
        else ([1, 2] if args.smoke else INSTANCE_IDS)
    )
    if not dimensions or not problems or not instances:
        raise SystemExit("--dimensions, --problems and --instances must be non-empty")

    data_root = args.data_root or (SMOKE_DATA_ROOT if args.smoke else "data")
    max_evaluations = (
        args.max_evaluations
        if args.max_evaluations is not None
        else (SMOKE_MAX_EVALUATIONS if args.smoke else None)
    )

    configs = build_ablation_configs()
    for config in configs:
        prepare_experiment_dir(config, data_root=data_root)

    tasks: list[ProblemFolderTask] = []
    metas: list[tuple[str, int, int]] = []
    skipped = 0
    for dimension in dimensions:
        budget = (
            max_evaluations
            if max_evaluations is not None
            else EVALUATIONS_PER_DIMENSION * dimension
        )
        for config in configs:
            experiment_dir = os.path.join(data_root, experiment_dirname(config))
            for problem_id in problems:
                problem_dir = os.path.join(
                    experiment_dir, f"problem_{problem_id}_dim_{dimension}"
                )
                if os.path.isdir(problem_dir):
                    skipped += 1
                    continue
                tasks.append(
                    ProblemFolderTask(
                        problem_id=problem_id,
                        problem_dimension=dimension,
                        es_config=config,
                        output_root=experiment_dir,
                        instance_ids=instances,
                        budget=budget,
                        algorithm_name="evolution strategy",
                        algorithm_info=(
                            f"Ablation study | {experiment_dirname(config)}"
                        ),
                        es_class=EvolutionStrategy,
                    )
                )
                metas.append((experiment_dirname(config), dimension, problem_id))

    write_ablation_manifest(
        data_root,
        configs,
        max_evaluations=max_evaluations,
        dimensions=dimensions,
        problems=problems,
        instances=instances,
    )

    total = len(tasks)
    print(
        f"ablation grid: {len(configs)} configurations, "
        f"{len(dimensions)} dimension(s) x {len(problems)} problem(s) x "
        f"{len(instances)} instance(s); {total} pending task(s), "
        f"{skipped} existing problem folder(s) skipped; data root: {data_root}",
        flush=True,
    )

    completed = 0
    failures: list[tuple[tuple[str, int, int], Exception]] = []

    def _handle_result(meta: tuple[str, int, int], problem_id: int, instance_results) -> None:
        nonlocal completed
        completed += 1
        label, dimension, _ = meta
        print(
            f"[{completed}/{total}] {label} -> "
            f"{_format_task_summary(dimension, problem_id, instance_results)}",
            flush=True,
        )

    if args.workers > 1 and total > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(_run_problem_folder, task): meta
                for task, meta in zip(tasks, metas)
            }
            for future in as_completed(futures):
                meta = futures[future]
                try:
                    problem_id, instance_results = future.result()
                except Exception as error:
                    failures.append((meta, error))
                    completed += 1
                    print(
                        f"[{completed}/{total}] FAILED {meta[0]} dim {meta[1]} "
                        f"F{meta[2]}: {error}",
                        flush=True,
                    )
                    continue
                _handle_result(meta, problem_id, instance_results)
    else:
        for task, meta in zip(tasks, metas):
            try:
                problem_id, instance_results = _run_problem_folder(task)
            except Exception as error:
                failures.append((meta, error))
                completed += 1
                print(
                    f"[{completed}/{total}] FAILED {meta[0]} dim {meta[1]} "
                    f"F{meta[2]}: {error}",
                    flush=True,
                )
                continue
            _handle_result(meta, problem_id, instance_results)

    if failures:
        print(
            f"{len(failures)} task(s) failed; their problem folders may be "
            "incomplete and will be skipped on resume — delete those folders "
            "to re-run them.",
            file=sys.stderr,
        )
        return 1
    print(f"ablation complete: {completed} task(s) finished", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
