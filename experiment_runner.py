"""BBOB experiment runner for the evolution strategy in ES.py.

Holds everything benchmark-related: single-problem runs with IOH logging,
resumable experiment folders keyed by a configuration hash, the per-problem
worker used by the process pool, and the command-line interface. The
algorithm itself lives in ES.py.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version as package_version
from typing import NamedTuple

# must run before numpy is imported so worker processes inherit single-threaded
# BLAS instead of oversubscribing cores alongside other pool workers
for _blas_thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_thread_var, "1")

import numpy as np
# you need to install this package `ioh`. Please see documentations here: 
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
from ioh import get_problem, logger, ProblemClass

from ES import EVALUATIONS_PER_DIMENSION, EvolutionStrategy
from config import (
    ALGORITHM_VERSION,
    EvolutionStrategyConfig,
    OptimizationResult,
    config_hash,
    experiment_dirname,
)

DIMENSIONS = [2,5,20]
INSTANCE_IDS = range(1,26)
PROBLEM_IDS = range(1,25)


def run_single_problem_instance(
    problem_id: int,
    instance_id: int,
    problem_dimension: int,
    es_class: type[EvolutionStrategy],
    es_config: EvolutionStrategyConfig,
    max_evaluations: int | None = None,
    problem_logger: logger.Analyzer | None = None,
) -> OptimizationResult:
    """Run a single ES optimization on a fresh BBOB problem instance.

    A new problem object is constructed per instance because ``set_instance``
    on an existing problem does not reconfigure the BBOB transformations in
    ioh 0.4.2, so only a freshly created problem carries this instance's
    objective and optimum. The IOH logger, when given, is attached to the
    fresh problem. Each instance gets its own random stream derived from
    (config.seed, instance_id) so runs are independent yet reproducible.
    """
    problem = get_problem(
        fid=problem_id,
        dimension=problem_dimension,
        instance=instance_id,
        problem_class=ProblemClass.BBOB,
    )
    if problem_logger is not None:
        problem.attach_logger(problem_logger)
    optimal_value = float(problem.optimum.y)

    rng_seed = None if es_config.seed is None else [es_config.seed, instance_id]
    optimizer = es_class(
        problem_dimension=problem_dimension,
        config=es_config,
        rng_seed=rng_seed,
    )
    result = optimizer.optimize(
        objective_function=problem,
        max_evaluations=max_evaluations,
    )
    result.optimal_value = optimal_value
    problem.reset()
    return result


def prepare_experiment_dir(
    es_config: EvolutionStrategyConfig, data_root: str = "data"
) -> str:
    """Create or verify the experiment folder for this configuration and return its path.

    The folder name is a readable config label plus a hash of the configuration
    and algorithm version. A config.json manifest records the exact parameters;
    on re-invocation the existing manifest is verified and a mismatch raises
    RuntimeError so different configurations can never silently share a folder.
    """
    experiment_dir = os.path.join(data_root, experiment_dirname(es_config))
    manifest_path = os.path.join(experiment_dir, "config.json")
    manifest = {
        "hash": config_hash(es_config),
        "algorithm_version": ALGORITHM_VERSION,
        "config": asdict(es_config),
        "created": datetime.now().isoformat(timespec="seconds"),
        "numpy_version": np.__version__,
        "ioh_version": package_version("ioh"),
    }
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, encoding="utf-8") as manifest_file:
                existing_manifest = json.load(manifest_file)
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"unreadable experiment manifest {manifest_path}: {error}"
            ) from error
        if existing_manifest.get("hash") != manifest["hash"]:
            raise RuntimeError(
                f"{experiment_dir}: existing manifest belongs to another "
                f"configuration (hash {existing_manifest.get('hash')}); "
                "refusing to mix runs in one folder"
            )
    else:
        os.makedirs(experiment_dir, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as manifest_file:
            json.dump(manifest, manifest_file, indent=2, sort_keys=True)
    return experiment_dir


class ProblemFolderTask(NamedTuple):
    """One unit of parallel work: all instances of a single BBOB problem."""

    problem_id: int
    problem_dimension: int
    es_config: EvolutionStrategyConfig
    output_root: str
    instance_ids: list[int]
    budget: int
    algorithm_name: str
    algorithm_info: str
    es_class: type[EvolutionStrategy]


def _run_problem_folder(
    task: ProblemFolderTask,
) -> tuple[int, list[OptimizationResult]]:
    """Run every instance of one BBOB problem, logging into its own run folder.

    Each task owns exactly one problem folder and thus one IOH logger, so
    parallel workers never write to the same folder; the instances of a folder
    are executed sequentially, matching the serial execution order.
    """
    problem_run_folder = f"problem_{task.problem_id}_dim_{task.problem_dimension}"
    problem_logger = logger.Analyzer(
        root=task.output_root,
        folder_name=problem_run_folder,
        algorithm_name=task.algorithm_name,
        algorithm_info=task.algorithm_info,
    )

    instance_results: list[OptimizationResult] = []
    for instance_id in task.instance_ids:
        instance_results.append(
            run_single_problem_instance(
                problem_id=task.problem_id,
                instance_id=instance_id,
                problem_dimension=task.problem_dimension,
                es_class=task.es_class,
                es_config=task.es_config,
                max_evaluations=task.budget,
                problem_logger=problem_logger,
            )
        )

    problem_logger.close()
    return task.problem_id, instance_results


def run_bbob_experiment(
    problem_dimension: int,
    es_config: EvolutionStrategyConfig,
    problem_ids: range | list[int] = range(1, 25),
    instance_ids: range | list[int] = range(1, 26),
    output_root: str = "data",
    algorithm_name: str = "evolution strategy",
    algorithm_info: str = "Practical assignment part 2 of the EA course",
    es_class: type[EvolutionStrategy] = EvolutionStrategy,
    workers: int = 1,
) -> dict[int, list[OptimizationResult]]:
    """Run the ES algorithm across all specified BBOB problems and 25 instances with IOH logging.

    Creates a dedicated IOHanalyzer run folder per problem ID so all instances of
    a problem are recorded together; each instance runs on a freshly constructed
    problem object (see run_single_problem_instance) and returns all instance
    results keyed by problem ID. Problem folders that already exist under
    output_root are skipped entirely, so re-invocations resume an experiment
    instead of appending duplicate runs.

    With workers > 1 the pending problem folders are distributed over a process
    pool, one folder per task, so each worker process writes to its own folder.
    The returned mapping always follows the order of problem_ids.
    """
    experiment_results: dict[int, list[OptimizationResult]] = {}
    budget = EVALUATIONS_PER_DIMENSION * problem_dimension
    experiment_info = f"{algorithm_info} | {experiment_dirname(es_config)}"

    pending_tasks: list[ProblemFolderTask] = []
    for problem_id in problem_ids:
        problem_run_folder = f"problem_{problem_id}_dim_{problem_dimension}"
        problem_dir = os.path.join(output_root, problem_run_folder)
        if os.path.isdir(problem_dir):
            print(f"skipping existing {problem_dir}")
            continue
        pending_tasks.append(
            ProblemFolderTask(
                problem_id=problem_id,
                problem_dimension=problem_dimension,
                es_config=es_config,
                output_root=output_root,
                instance_ids=list(instance_ids),
                budget=budget,
                algorithm_name=algorithm_name,
                algorithm_info=experiment_info,
                es_class=es_class,
            )
        )

    if workers > 1 and len(pending_tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_run_problem_folder, task) for task in pending_tasks]
            for future in as_completed(futures):
                problem_id, instance_results = future.result()
                experiment_results[problem_id] = instance_results
    else:
        for task in pending_tasks:
            problem_id, instance_results = _run_problem_folder(task)
            experiment_results[problem_id] = instance_results

    return {
        problem_id: experiment_results[problem_id]
        for problem_id in problem_ids
        if problem_id in experiment_results
    }


def print_problem_summary(
    problem_id: int,
    dimension: int,
    instance_results: list[OptimizationResult],
) -> None:
    """Print formatted mean and standard deviation of optimum error across instances for a problem."""
    if any(result.optimal_value is None for result in instance_results):
        raise ValueError(
            "instance results are missing optimal_value; "
            "they must come from run_single_problem_instance"
        )
    errors = np.array(
        [
            max(0.0, result.best_fitness - result.optimal_value)
            for result in instance_results
        ],
        dtype=float,
    )
    mean_error = float(np.mean(errors))
    std_error = float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0
    print(
        f"Dim {dimension:2d} | Problem F{problem_id:02d} | "
        f"Optimum Error: mean = {mean_error:.6e}, std = {std_error:.6e}"
    )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the evolution strategy on BBOB with IOH logging."
    )
    parser.add_argument(
        "--data-root", default="data", help="root folder for experiment directories"
    )
    parser.add_argument("--dimensions", type=int, nargs="+", default=list(DIMENSIONS))
    parser.add_argument("--problems", type=int, nargs="+", default=list(PROBLEM_IDS))
    parser.add_argument("--instances", type=int, nargs="+", default=list(INSTANCE_IDS))
    parser.add_argument(
        "--seed", default="42", help="base RNG seed, or 'none' for unseeded runs"
    )
    parser.add_argument("--parents", type=int, default=15)
    parser.add_argument("--offspring", type=int, default=100)
    parser.add_argument(
        "--step-size-mode",
        choices=("global", "individual", "correlated"),
        default="individual",
    )
    parser.add_argument(
        "--selection-mode", choices=("comma", "plus"), default="comma"
    )
    parser.add_argument(
        "--recombination-mode",
        choices=("intermediary", "discrete"),
        default="intermediary",
    )
    parser.add_argument("--initial-step-size", type=float, default=1.0)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of parallel worker processes, one problem folder per worker",
    )
    parser.add_argument(
        "--sobol-init",
        action="store_true",
        dest="sobol_initialization",
        help="initialize the parent population from a scrambled Sobol sequence",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> EvolutionStrategyConfig:
    seed = None if str(args.seed).lower() == "none" else int(args.seed)
    return EvolutionStrategyConfig(
        parent_count=args.parents,
        offspring_count=args.offspring,
        step_size_mode=args.step_size_mode,
        recombination_mode=args.recombination_mode,
        selection_mode=args.selection_mode,
        initial_step_size=args.initial_step_size,
        sobol_initialization=args.sobol_initialization,
        seed=seed,
    )


def main() -> None:
    cli_args = build_cli_parser().parse_args()
    es_config = config_from_args(cli_args)
    if es_config.selection_mode == "comma" and es_config.offspring_count < es_config.parent_count:
        raise SystemExit("--offspring must be >= --parents for comma selection")
    if cli_args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    experiment_dir = prepare_experiment_dir(es_config, data_root=cli_args.data_root)
    print(f"experiment folder: {experiment_dir}")
    for dimension in cli_args.dimensions:
        print(f"=== Starting BBOB experiment for dimension n = {dimension} ===")
        experiment_results = run_bbob_experiment(
            problem_dimension=dimension,
            es_config=es_config,
            problem_ids=cli_args.problems,
            instance_ids=cli_args.instances,
            output_root=experiment_dir,
            workers=cli_args.workers,
        )
        for problem_id, instance_results in experiment_results.items():
            print_problem_summary(
                problem_id=problem_id,
                dimension=dimension,
                instance_results=instance_results,
            )
        print()


if __name__ == "__main__":
    main()
