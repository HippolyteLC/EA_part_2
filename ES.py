from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version as package_version
from typing import Callable, Literal, NamedTuple, Sequence

# must run before numpy is imported so worker processes inherit single-threaded
# BLAS instead of oversubscribing cores alongside other pool workers
for _blas_thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_thread_var, "1")

import numba
import numpy as np
from scipy.stats import qmc
# you need to install this package `ioh`. Please see documentations here: 
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
from ioh import get_problem, logger, ProblemClass
from ioh.iohcpp.problem import RealSingleObjective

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


@numba.njit(cache=True)
def _givens_rotate_kernel(uncorrelated_step, cosines, sines, rotation_pairs):
    """Apply the sequential Givens rotations to every row of a batch in-place.

    Compiled kernel for _apply_correlated_rotation: loops over the batch
    (outer) and the rotation pairs (inner) so each mutated row stays in L1
    cache. Performs exactly the same floating-point operations in the same
    order as the vectorized reference implementation, without fast-math, so
    results match bit for bit.
    """
    batch_size, angle_count = cosines.shape
    for row in range(batch_size):
        for angle_index in range(angle_count):
            idx_low = rotation_pairs[angle_index, 0]
            idx_high = rotation_pairs[angle_index, 1]
            val_low = uncorrelated_step[row, idx_low]
            val_high = uncorrelated_step[row, idx_high]
            uncorrelated_step[row, idx_high] = (
                val_low * sines[row, angle_index]
                + val_high * cosines[row, angle_index]
            )
            uncorrelated_step[row, idx_low] = (
                val_low * cosines[row, angle_index]
                - val_high * sines[row, angle_index]
            )
    return uncorrelated_step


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


def _evaluate_batch(
    objective_function: Callable[[np.ndarray], float | np.ndarray],
    candidates: np.ndarray,
) -> np.ndarray:
    """Evaluate a (batch_size, dimension) array of candidate solutions.

    ioh problems support native batch evaluation through a single 2-D call,
    which avoids per-individual call overhead; any other callable is evaluated
    row by row so arbitrary single-solution objectives keep working.
    """
    if isinstance(objective_function, RealSingleObjective):
        return np.asarray(objective_function(candidates), dtype=float)
    return np.fromiter(
        (objective_function(row) for row in candidates),
        dtype=float,
        count=candidates.shape[0],
    )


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
        self.rotation_pairs = np.array(
            [
                (idx_low, idx_high)
                for idx_low in range(problem_dimension - 1)
                for idx_high in range(idx_low + 1, problem_dimension)
            ],
            dtype=np.int64,
        ).reshape(self.angle_count, 2)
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

        fitnesses = np.full(pop_size, np.inf)
        initial_count = min(pop_size, max_evaluations)
        if initial_count > 0:
            fitnesses[:initial_count] = _evaluate_batch(
                objective_function, positions[:initial_count]
            )
        evaluations_used = initial_count

        return positions, step_sizes, angles, fitnesses, evaluations_used

    def _recombine_matrix(
        self, parent_values: np.ndarray, mode: RecombinationMode, batch_size: int
    ) -> np.ndarray:
        """Recombine parents into a (batch_size, width) array of offspring values."""
        num_parents, width = parent_values.shape
        if num_parents == 1:
            return np.repeat(parent_values, batch_size, axis=0)

        if self.config.global_recombination:
            if mode == "intermediary":
                return np.broadcast_to(
                    parent_values.mean(axis=0), (batch_size, width)
                ).copy()
            parent_indices = self.rng.integers(0, num_parents, size=(batch_size, width))
            return parent_values[parent_indices, np.arange(width)]

        # two distinct parents per offspring: drawing the second parent from
        # num_parents - 1 slots and shifting it past the first parent yields
        # the same uniformly random ordered pair as sorting random scores
        first_idx = self.rng.integers(0, num_parents, size=batch_size)
        second_idx = self.rng.integers(0, num_parents - 1, size=batch_size)
        second_idx += second_idx >= first_idx
        first_parent = parent_values[first_idx]
        second_parent = parent_values[second_idx]
        if mode == "intermediary":
            return (first_parent + second_parent) / 2
        mask = self.rng.integers(0, 2, size=(batch_size, width)).astype(bool)
        return np.where(mask, first_parent, second_parent)

    def _apply_correlated_rotation(
        self,
        uncorrelated_step: np.ndarray,
        offspring_angles: np.ndarray,
    ) -> np.ndarray:
        """Apply the angle-parameterised Givens rotations to mutation vectors.

        Accepts either a single step vector with its angle vector, or a whole
        (batch_size, dimension) batch with (batch_size, angle_count) angles.
        The rotations must be applied sequentially per pair; the compiled
        kernel applies each pair to every row of the batch.
        """
        single = uncorrelated_step.ndim == 1
        if single:
            uncorrelated_step = uncorrelated_step.reshape(1, -1)
            offspring_angles = offspring_angles.reshape(1, -1)

        # the kernel mutates its input, so rotate a contiguous copy
        work = np.array(uncorrelated_step, dtype=float, order="C", copy=True)
        scaled_angles = offspring_angles * self.config.rotation_factor
        cosines = np.cos(scaled_angles)
        sines = np.sin(scaled_angles)
        rotated = _givens_rotate_kernel(work, cosines, sines, self.rotation_pairs)
        return rotated[0] if single else rotated

    def _generate_offspring_batch(
        self,
        parent_positions: np.ndarray,
        parent_step_sizes: np.ndarray,
        parent_angles: np.ndarray | None,
        batch_size: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Generate a whole batch of offspring as (batch_size, dimension) arrays."""
        recombined_position = self._recombine_matrix(
            parent_positions,
            self.config.recombination_mode,
            batch_size,
        )

        step_recomb_mode: RecombinationMode = (
            "intermediary" if self.config.recombine_step_sizes_intermediary else "discrete"
        )
        recombined_step = self._recombine_matrix(parent_step_sizes, step_recomb_mode, batch_size)

        if self.config.step_size_mode == "global":
            # one flat block keeps the per-offspring draw order: first the step
            # perturbation, then the position noise
            draws = self.rng.standard_normal((batch_size, 1 + self.problem_dimension))
            perturbation = np.exp(self.single_learning_rate * draws[:, 0])
            offspring_step = recombined_step * perturbation[:, None]
            offspring_position = recombined_position + offspring_step * draws[:, 1:]
            return offspring_position, offspring_step, None

        # one flat block keeps the per-offspring draw order: global noise, local
        # noise, then the position noise
        draws = self.rng.standard_normal(
            (batch_size, 1 + 2 * self.problem_dimension)
        )
        global_noise = draws[:, 0]
        local_noise = draws[:, 1 : self.problem_dimension + 1]
        gaussian_noise = draws[:, self.problem_dimension + 1 :]
        step_multiplier = np.exp(
            self.global_learning_rate * global_noise[:, None]
            + self.local_learning_rate * local_noise
        )
        offspring_step = recombined_step * step_multiplier

        if self.config.step_size_mode == "individual" or parent_angles is None:
            offspring_position = recombined_position + offspring_step * gaussian_noise
            return offspring_position, offspring_step, None

        if self.config.recombine_angles:
            recombined_angles = self._recombine_matrix(parent_angles, "discrete", batch_size)
        else:
            # copy a parent's angles otherwise
            chosen_parents = self.rng.integers(0, parent_angles.shape[0], size=batch_size)
            recombined_angles = parent_angles[chosen_parents]

        angle_noise = self.rng.normal(
            0.0, self.config.angle_learning_rate, size=(batch_size, self.angle_count)
        )
        offspring_angles = recombined_angles + angle_noise
        wrapped_mask = np.abs(offspring_angles) > math.pi
        correction = 2.0 * math.pi * np.sign(offspring_angles)
        offspring_angles = np.where(
            wrapped_mask, offspring_angles - correction, offspring_angles
        )

        uncorrelated_mutation = (
            offspring_step * self.rng.standard_normal((batch_size, self.problem_dimension))
        )
        correlated_mutation = self._apply_correlated_rotation(
            uncorrelated_mutation, offspring_angles
        )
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

            offspring_positions, offspring_step_sizes, offspring_angles = (
                self._generate_offspring_batch(
                    parent_positions,
                    parent_step_sizes,
                    parent_angles,
                    batch_size,
                )
            )
            offspring_fitnesses = _evaluate_batch(objective_function, offspring_positions)
            evaluations_used += batch_size

            batch_best = int(np.argmin(offspring_fitnesses))
            if float(offspring_fitnesses[batch_best]) < best_fitness:
                best_fitness = float(offspring_fitnesses[batch_best])
                best_solution = offspring_positions[batch_best].copy()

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


if __name__ == "__main__":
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
