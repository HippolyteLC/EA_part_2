from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version as package_version
from typing import Callable, Literal, Sequence

import numpy as np
from scipy.stats import qmc
# you need to install this package `ioh`. Please see documentations here: 
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
from ioh import get_problem, logger, ProblemClass

from config import (
    ALGORITHM_VERSION,
    EvolutionStrategyConfig,
    OptimizationResult,
    config_hash,
    experiment_dirname,
)

SEARCH_SPACE_MIN: float = -5.0
SEARCH_SPACE_MAX: float = 5.0
EVALUATIONS_PER_DIMENSION: int = 10000
DIMENSIONS = [2,5,20]
INSTANCE_IDS = range(1,26)
PROBLEM_IDS = range(1,25)

StepSizeMode = Literal["global", "individual", "correlated"]
RecombinationMode = Literal["intermediary", "discrete"]
SelectionMode = Literal["comma", "plus"]


def _sobol_initial_positions(
    rng: np.random.Generator,
    dimension: int,
    pop_size: int,
) -> np.ndarray:
    """Scrambled Sobol points scaled to the search-space bounds.

    Owen scrambling, seeded by the algorithm's rng, keeps the points
    reproducible per instance while randomizing away the deterministic
    imbalance the first n points of a Sobol sequence have whenever n is not a
    power of two, so scipy's balance warning is suppressed here.
    """
    sampler = qmc.Sobol(d=dimension, scramble=True, seed=rng)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*balance properties of Sobol.*",
            category=UserWarning,
        )
        unit_points = sampler.random(pop_size)
    return SEARCH_SPACE_MIN + unit_points * (SEARCH_SPACE_MAX - SEARCH_SPACE_MIN)


class EvolutionStrategy:
    """Self-adaptive Evolution Strategy for continuous black-box minimization."""

    def __init__(
        self,
        problem_dimension: int,
        config: EvolutionStrategyConfig,
        rng_seed: int | Sequence[int] | None = None,
    ) -> None:
        if problem_dimension < 1:
            raise ValueError("problem_dimension must be at least 1.")
        if config.offspring_count < 1:
            raise ValueError("offspring_count must be at least 1.")
        if config.selection_mode == "comma" and config.offspring_count < config.parent_count:
            raise ValueError("offspring_count must be >= parent_count for comma selection.")

        self.problem_dimension = problem_dimension
        self.config = config
        self.rng = np.random.default_rng(config.seed if rng_seed is None else rng_seed)

        self.angle_count = problem_dimension * (problem_dimension - 1) // 2
        self.single_learning_rate = (
            1.0 / math.sqrt(problem_dimension)
            if config.single_step_learning_rate is None
            else config.single_step_learning_rate
        )
        self.global_learning_rate = (
            1.0 / math.sqrt(2.0 * problem_dimension)
            if config.global_learning_rate is None
            else config.global_learning_rate
        )
        self.local_learning_rate = (
            1.0 / math.sqrt(2.0 * math.sqrt(problem_dimension))
            if config.local_learning_rate is None
            else config.local_learning_rate
        )

    def _initialize_population(
        self,
        objective_function: Callable[[np.ndarray], float],
        max_evaluations: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, int]:
        pop_size = self.config.parent_count
        if self.config.sobol_initialization:
            positions = _sobol_initial_positions(
                self.rng, self.problem_dimension, pop_size
            )
        else:
            positions = self.rng.uniform(
                SEARCH_SPACE_MIN,
                SEARCH_SPACE_MAX,
                size=(pop_size, self.problem_dimension),
            )

        if self.config.step_size_mode == "global":
            step_sizes = np.full((pop_size, 1), self.config.initial_step_size, dtype=float)
            angles = None
        elif self.config.step_size_mode == "individual":
            step_sizes = np.full(
                (pop_size, self.problem_dimension),
                self.config.initial_step_size,
                dtype=float,
            )
            angles = None
        else:
            step_sizes = np.full(
                (pop_size, self.problem_dimension),
                self.config.initial_step_size,
                dtype=float,
            )
            angles = np.zeros((pop_size, self.angle_count), dtype=float)

        fitnesses = np.empty(pop_size, dtype=float)
        evaluations_used = 0
        for index in range(pop_size):
            if evaluations_used >= max_evaluations:
                fitnesses[index:] = np.inf
                break
            fitnesses[index] = float(objective_function(positions[index]))
            evaluations_used += 1

        return positions, step_sizes, angles, fitnesses, evaluations_used

    def _recombine_vector(self, parent_values: np.ndarray, mode: RecombinationMode) -> np.ndarray:
        num_parents, width = parent_values.shape
        if num_parents == 1:
            return parent_values[0].copy()

        if self.config.global_recombination:
            if mode == "intermediary":
                return np.mean(parent_values, axis=0)
            parent_indices = self.rng.integers(0, num_parents, size=width)
            return parent_values[parent_indices, np.arange(width)]

        first_idx, second_idx = self.rng.choice(num_parents, size=2, replace=False)
        first_parent = parent_values[first_idx]
        second_parent = parent_values[second_idx]
        if mode == "intermediary":
            return (first_parent + second_parent) / 2
        mask = self.rng.integers(0, 2, size=width).astype(bool)
        return np.where(mask, first_parent, second_parent)

    def _apply_correlated_rotation(
        self,
        uncorrelated_step: np.ndarray,
        offspring_angles: np.ndarray,
    ) -> np.ndarray:
        rotated_step = uncorrelated_step.copy()
        angle_index = 0
        for idx_low in range(self.problem_dimension - 1):
            for idx_high in range(idx_low + 1, self.problem_dimension):
                angle = offspring_angles[angle_index] * self.config.rotation_factor
                cos_a = math.cos(angle)
                sin_a = math.sin(angle)
                val_low = rotated_step[idx_low]
                val_high = rotated_step[idx_high]
                rotated_step[idx_high] = val_low * sin_a + val_high * cos_a
                rotated_step[idx_low] = val_low * cos_a - val_high * sin_a
                angle_index += 1
        return rotated_step

    def _generate_offspring(
        self,
        parent_positions: np.ndarray,
        parent_step_sizes: np.ndarray,
        parent_angles: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        recombined_position = self._recombine_vector(
            parent_positions,
            self.config.recombination_mode,
        )

        step_recomb_mode: RecombinationMode = (
            "intermediary" if self.config.recombine_step_sizes_intermediary else "discrete"
        )
        recombined_step = self._recombine_vector(parent_step_sizes, step_recomb_mode)

        if self.config.step_size_mode == "global":
            perturbation = math.exp(self.single_learning_rate * float(self.rng.standard_normal()))
            offspring_step = np.array([float(recombined_step[0]) * perturbation], dtype=float)
            gaussian_noise = self.rng.standard_normal(self.problem_dimension)
            offspring_position = recombined_position + offspring_step[0] * gaussian_noise
            return offspring_position, offspring_step, None

        global_noise = float(self.rng.standard_normal())
        local_noise = self.rng.standard_normal(self.problem_dimension)
        step_multiplier = np.exp(
            self.global_learning_rate * global_noise + self.local_learning_rate * local_noise
        )
        offspring_step = recombined_step * step_multiplier

        if self.config.step_size_mode == "individual" or parent_angles is None:
            gaussian_noise = self.rng.standard_normal(self.problem_dimension)
            offspring_position = recombined_position + offspring_step * gaussian_noise
            return offspring_position, offspring_step, None

        if self.config.recombine_angles:
            recombined_angles = self._recombine_vector(parent_angles, "discrete")
        else:
            # copy a parent's angles otherwise
            chosen_parent = int(self.rng.integers(0, parent_angles.shape[0]))
            recombined_angles = parent_angles[chosen_parent].copy()

        angle_noise = self.rng.normal(0.0, self.config.angle_learning_rate, size=self.angle_count)
        offspring_angles = recombined_angles + angle_noise
        wrapped_mask = np.abs(offspring_angles) > math.pi
        offspring_angles[wrapped_mask] -= 2.0 * math.pi * np.sign(offspring_angles[wrapped_mask])

        uncorrelated_mutation = offspring_step * self.rng.standard_normal(self.problem_dimension)
        correlated_mutation = self._apply_correlated_rotation(uncorrelated_mutation, offspring_angles)
        offspring_position = recombined_position + correlated_mutation
        return offspring_position, offspring_step, offspring_angles

    def optimize(
        self,
        objective_function: Callable[[np.ndarray], float],
        max_evaluations: int | None = None,
    ) -> OptimizationResult:
        budget = (
            EVALUATIONS_PER_DIMENSION * self.problem_dimension
            if max_evaluations is None
            else max_evaluations
        )

        (
            parent_positions,
            parent_step_sizes,
            parent_angles,
            parent_fitnesses,
            evaluations_used,
        ) = self._initialize_population(objective_function, budget)

        best_index = int(np.argmin(parent_fitnesses))
        best_solution = parent_positions[best_index].copy()
        best_fitness = float(parent_fitnesses[best_index])

        while evaluations_used < budget:
            remaining_budget = budget - evaluations_used
            batch_size = min(self.config.offspring_count, remaining_budget)

            offspring_positions = np.empty((batch_size, self.problem_dimension), dtype=float)
            step_cols = 1 if self.config.step_size_mode == "global" else self.problem_dimension
            offspring_step_sizes = np.empty((batch_size, step_cols), dtype=float)
            offspring_angles = (
                np.empty((batch_size, self.angle_count), dtype=float)
                if self.config.step_size_mode == "correlated"
                else None
            )
            offspring_fitnesses = np.empty(batch_size, dtype=float)

            for idx in range(batch_size):
                pos_c, step_c, ang_c = self._generate_offspring(
                    parent_positions,
                    parent_step_sizes,
                    parent_angles,
                )
                offspring_positions[idx] = pos_c
                offspring_step_sizes[idx] = step_c
                if offspring_angles is not None and ang_c is not None:
                    offspring_angles[idx] = ang_c

                fitness_val = float(objective_function(pos_c))
                offspring_fitnesses[idx] = fitness_val
                evaluations_used += 1

                if fitness_val < best_fitness:
                    best_fitness = fitness_val
                    best_solution = pos_c.copy()

            if self.config.selection_mode == "plus":
                combined_positions = np.vstack((parent_positions, offspring_positions))
                combined_steps = np.vstack((parent_step_sizes, offspring_step_sizes))
                combined_fitnesses = np.concatenate((parent_fitnesses, offspring_fitnesses))
                combined_angles = (
                    np.vstack((parent_angles, offspring_angles))
                    if parent_angles is not None and offspring_angles is not None
                    else None
                )
            else:
                if batch_size < self.config.parent_count:
                    # if there are less parents available than we need for a new gen, stop
                    break
                combined_positions = offspring_positions
                combined_steps = offspring_step_sizes
                combined_fitnesses = offspring_fitnesses
                combined_angles = offspring_angles

            survivor_indices = np.argsort(combined_fitnesses)[: self.config.parent_count]
            parent_positions = combined_positions[survivor_indices]
            parent_step_sizes = combined_steps[survivor_indices]
            parent_fitnesses = combined_fitnesses[survivor_indices]
            if combined_angles is not None:
                parent_angles = combined_angles[survivor_indices]

        return OptimizationResult(
            best_solution=best_solution,
            best_fitness=best_fitness,
            evaluations_used=evaluations_used,
        )


# To make your results reproducible (not required by the assignment), you could set the random seed by
# `np.random.seed(some integer, e.g., 42)`

def studentnumber1_studentnumber2_ES(problem):

    num_parents = 15
    num_offspring = 100
    parents = ... # select num_parents values, each value is within the bounds of the coco bbob problem
    # evaluate all parents fitness  

    while problem.state.evaluations < budget:

        # select parents
        offspring = []
        while len(offspring) < num_offspring:
            p1, p2 = ... #random select 2 parents from parents
            child = ...#recombine function (takes p1, p2 input, uses intermediary evolution)
            mutation_step_size = ... #recombine the mutation step sizes
            rotation 


def run_single_problem_instance(
    problem,
    instance_id: int,
    problem_dimension: int,
    es_class: type[EvolutionStrategy],
    es_config: EvolutionStrategyConfig,
    max_evaluations: int | None = None,
) -> OptimizationResult:
    """Run a single ES optimization on a specific BBOB problem instance attached to an IOH logger.

    Sets the problem instance, executes the ES optimizer within the evaluation
    budget, and resets the problem state before returning the optimization result.
    Each instance gets its own random stream derived from (config.seed,
    instance_id) so runs are independent yet reproducible.
    """
    problem.set_instance(instance_id)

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


def run_bbob_experiment(
    problem_dimension: int,
    es_config: EvolutionStrategyConfig,
    problem_ids: range | list[int] = range(1, 25),
    instance_ids: range | list[int] = range(1, 26),
    output_root: str = "data",
    algorithm_name: str = "evolution strategy",
    algorithm_info: str = "Practical assignment part 2 of the EA course",
    es_class: type[EvolutionStrategy] = EvolutionStrategy,
) -> dict[int, list[OptimizationResult]]:
    """Run the ES algorithm across all specified BBOB problems and 25 instances with IOH logging.

    Creates a dedicated IOHanalyzer run folder per problem ID so all instances of
    a problem are recorded together, resets each problem after its instances finish,
    and returns all instance results keyed by problem ID. Problem folders that
    already exist under output_root are skipped entirely, so re-invocations
    resume an experiment instead of appending duplicate runs.
    """
    experiment_results: dict[int, list[OptimizationResult]] = {}
    budget = EVALUATIONS_PER_DIMENSION * problem_dimension
    experiment_info = f"{algorithm_info} | {experiment_dirname(es_config)}"

    for problem_id in problem_ids:
        problem_run_folder = f"problem_{problem_id}_dim_{problem_dimension}"
        problem_dir = os.path.join(output_root, problem_run_folder)
        if os.path.isdir(problem_dir):
            print(f"skipping existing {problem_dir}")
            continue
        problem = get_problem(
            fid=problem_id,
            dimension=problem_dimension,
            instance=instance_ids[0],
            problem_class=ProblemClass.BBOB,
        )
        problem_logger = logger.Analyzer(
            root=output_root,
            folder_name=problem_run_folder,
            algorithm_name=algorithm_name,
            algorithm_info=experiment_info,
        )
        problem.attach_logger(problem_logger)

        instance_results: list[OptimizationResult] = []
        for instance_id in instance_ids:
            single_result = run_single_problem_instance(
                problem=problem,
                instance_id=instance_id,
                problem_dimension=problem_dimension,
                es_class=es_class,
                es_config=es_config,
                max_evaluations=budget,
            )
            instance_results.append(single_result)

        problem.reset()
        problem_logger.close()
        experiment_results[problem_id] = instance_results

    return experiment_results


def compute_instance_optimum_error(
    problem_id: int,
    instance_id: int,
    dimension: int,
    best_fitness: float,
) -> float:
    """Compute the non-negative objective error against the known BBOB optimum for an instance."""
    reference_problem = get_problem(
        fid=problem_id,
        dimension=dimension,
        instance=instance_id,
        problem_class=ProblemClass.BBOB,
    )
    optimal_value = float(reference_problem.optimum.y)
    return max(0.0, best_fitness - optimal_value)


def print_problem_summary(
    problem_id: int,
    dimension: int,
    instance_results: list[OptimizationResult],
    instance_ids: Sequence[int] = INSTANCE_IDS,
) -> None:
    """Print formatted mean and standard deviation of optimum error across instances for a problem."""
    errors = np.array(
        [
            compute_instance_optimum_error(
                problem_id=problem_id,
                instance_id=instance_id,
                dimension=dimension,
                best_fitness=result.best_fitness,
            )
            for instance_id, result in zip(instance_ids, instance_results)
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


if __name__ == "__main__":
    cli_args = build_cli_parser().parse_args()
    es_config = config_from_args(cli_args)
    if es_config.selection_mode == "comma" and es_config.offspring_count < es_config.parent_count:
        raise SystemExit("--offspring must be >= --parents for comma selection")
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
        )
        for problem_id, instance_results in experiment_results.items():
            print_problem_summary(
                problem_id=problem_id,
                dimension=dimension,
                instance_results=instance_results,
                instance_ids=cli_args.instances,
            )
        print()
