import argparse
import json
import math
import os
import warnings

import numpy as np
import pytest
from ioh import ProblemClass, get_problem

import ES
import experiment_runner
from config import (
    ALGORITHM_VERSION,
    EvolutionStrategyConfig,
    OptimizationResult,
    config_hash,
)
from ES import (
    EVALUATIONS_PER_DIMENSION,
    SEARCH_SPACE_MAX,
    SEARCH_SPACE_MIN,
    EvolutionStrategy,
)
from experiment_runner import (
    config_from_args,
    prepare_experiment_dir,
    run_bbob_experiment,
    run_single_problem_instance,
)
from s4099699_s2358093_ES import s4099699_s2358093_ES


def make_es(dimension: int, **overrides) -> EvolutionStrategy:
    config = EvolutionStrategyConfig(step_size_mode="correlated", **overrides)
    return EvolutionStrategy(dimension, config)


def _quadratic(position: np.ndarray) -> float:
    return float(np.sum(np.asarray(position) ** 2))


def _reference_rotation(
    uncorrelated_step: np.ndarray,
    offspring_angles: np.ndarray,
    rotation_pairs: list[tuple[int, int]],
    rotation_factor: float,
) -> np.ndarray:
    """The original pure-NumPy rotation implementation, kept as reference."""
    single = uncorrelated_step.ndim == 1
    if single:
        uncorrelated_step = uncorrelated_step.reshape(1, -1)
        offspring_angles = offspring_angles.reshape(1, -1)
    rotated_step = np.ascontiguousarray(uncorrelated_step.T)
    scaled_angles = offspring_angles.T * rotation_factor
    cosines = np.cos(scaled_angles)
    sines = np.sin(scaled_angles)
    rows = list(rotated_step)
    buf_high = np.empty_like(rows[0])
    buf_low = np.empty_like(rows[0])
    buf_swap = np.empty_like(rows[0])
    multiply, add, subtract = np.multiply, np.add, np.subtract
    for angle_index, (idx_low, idx_high) in enumerate(rotation_pairs):
        cos_a = cosines[angle_index]
        sin_a = sines[angle_index]
        val_low = rows[idx_low]
        val_high = rows[idx_high]
        multiply(val_low, sin_a, out=buf_high)
        multiply(val_high, cos_a, out=buf_swap)
        add(buf_high, buf_swap, out=buf_high)
        multiply(val_low, cos_a, out=buf_swap)
        multiply(val_high, sin_a, out=buf_low)
        subtract(buf_swap, buf_low, out=buf_swap)
        rows[idx_high][:] = buf_high
        rows[idx_low][:] = buf_swap
    rotated = rotated_step.T
    return rotated[0] if single else rotated


def test_apply_correlated_rotation_matches_numpy_reference():
    rng = np.random.default_rng(1)
    for dimension in (1, 2, 5, 20):
        es = make_es(dimension)
        pairs = [
            (low, high)
            for low in range(dimension - 1)
            for high in range(low + 1, dimension)
        ]
        steps = rng.standard_normal((64, dimension))
        angles = rng.normal(size=(64, es.angle_count))
        actual = es._apply_correlated_rotation(steps.copy(), angles)
        reference = _reference_rotation(
            steps.copy(), angles, pairs, es.config.rotation_factor
        )
        assert np.allclose(actual, reference, atol=1e-12)
        assert np.array_equal(actual, reference)
        single_actual = es._apply_correlated_rotation(steps[0].copy(), angles[0])
        single_reference = _reference_rotation(
            steps[0].copy(), angles[0], pairs, es.config.rotation_factor
        )
        assert np.array_equal(single_actual, single_reference)


def _recombine_es(num_parents: int, **overrides) -> EvolutionStrategy:
    config = EvolutionStrategyConfig(
        step_size_mode="individual",
        global_recombination=False,
        parent_count=num_parents,
        **overrides,
    )
    return EvolutionStrategy(2, config)


def test_recombine_without_global_recombination_pairs_distinct_parents():
    es = _recombine_es(3, seed=5)
    parent_values = np.array([[1.0, 10.0], [2.0, 20.0], [4.0, 40.0]])
    batch_size = 30_000
    offspring = es._recombine_matrix(parent_values, "intermediary", batch_size)
    pair_indices = ((0, 1), (0, 2), (1, 2))
    pair_means = [
        (parent_values[i] + parent_values[j]) / 2 for i, j in pair_indices
    ]
    counts = []
    for row in offspring:
        matches = [
            index for index, mean in enumerate(pair_means) if np.array_equal(row, mean)
        ]
        assert len(matches) == 1
        counts.append(matches[0])
    counts = np.asarray(counts)
    # uniform pair choice: 10000 per pair, 3 sigma ~ 245
    assert np.all(np.abs(np.bincount(counts, minlength=3) - batch_size / 3) < 600)


def test_recombine_without_global_recombination_two_parents_exact():
    es = _recombine_es(2, seed=3)
    parent_values = np.array([[1.0, 1.0], [3.0, 3.0]])
    offspring = es._recombine_matrix(parent_values, "intermediary", 100)
    assert np.array_equal(offspring, np.repeat([[2.0, 2.0]], 100, axis=0))


def test_recombine_without_global_recombination_is_deterministic():
    parent_values = np.arange(10, dtype=float).reshape(5, 2)
    first = _recombine_es(5, seed=11)._recombine_matrix(
        parent_values, "discrete", 64
    )
    second = _recombine_es(5, seed=11)._recombine_matrix(
        parent_values, "discrete", 64
    )
    assert np.array_equal(first, second)


def test_rotation_rotates_first_pair_by_given_angle():
    es = make_es(2)
    step = np.array([1.0, 0.0])
    rotated = es._apply_correlated_rotation(step.copy(), np.array([math.pi / 2]))
    assert np.allclose(rotated, np.array([0.0, 1.0]))


def test_rotation_uses_canonical_pair_order():
    es = make_es(3)
    step = np.array([1.0, 2.0, 3.0])
    half_pi = math.pi / 2
    # angle order: (0,1), (0,2), (1,2)
    rotated = es._apply_correlated_rotation(step.copy(), np.array([half_pi, 0.0, 0.0]))
    assert np.allclose(rotated, np.array([-2.0, 1.0, 3.0]))
    rotated = es._apply_correlated_rotation(step.copy(), np.array([0.0, half_pi, 0.0]))
    assert np.allclose(rotated, np.array([-3.0, 2.0, 1.0]))
    rotated = es._apply_correlated_rotation(step.copy(), np.array([0.0, 0.0, half_pi]))
    assert np.allclose(rotated, np.array([1.0, -3.0, 2.0]))


def test_rotation_with_zero_angles_is_identity():
    es = make_es(5)
    step = np.array([1.0, -2.0, 3.0, 0.5, -1.5])
    rotated = es._apply_correlated_rotation(step.copy(), np.zeros(10))
    assert np.allclose(rotated, step)


def test_rng_seed_derives_independent_deterministic_streams():
    config = EvolutionStrategyConfig(seed=42)
    first = EvolutionStrategy(2, config, rng_seed=[42, 1])
    second = EvolutionStrategy(2, config, rng_seed=[42, 1])
    other = EvolutionStrategy(2, config, rng_seed=[42, 2])
    assert np.array_equal(first.rng.uniform(-5, 5, 4), second.rng.uniform(-5, 5, 4))
    assert not np.array_equal(first.rng.uniform(-5, 5, 4), other.rng.uniform(-5, 5, 4))


def test_rng_seed_defaults_to_config_seed():
    config = EvolutionStrategyConfig(seed=42)
    default_es = EvolutionStrategy(2, config)
    reference = np.random.default_rng(42).uniform(-5, 5, 4)
    assert np.array_equal(default_es.rng.uniform(-5, 5, 4), reference)


def test_config_from_args_maps_none_seed():
    args = argparse.Namespace(
        parents=20,
        offspring=100,
        step_size_mode="individual",
        selection_mode="comma",
        recombination_mode="intermediary",
        initial_step_size=0.5,
        sobol_initialization=False,
        seed="none",
    )
    config = config_from_args(args)
    assert config.seed is None
    assert config.parent_count == 20
    assert config.initial_step_size == 0.5
    assert config.sobol_initialization is False


def test_prepare_experiment_dir_creates_manifest_once(tmp_path):
    config = EvolutionStrategyConfig()
    experiment_dir = prepare_experiment_dir(config, data_root=str(tmp_path))
    assert os.path.basename(experiment_dir) == (
        "mu15_lam100_individual_intermediary_comma_seed42_" + config_hash(config)
    )
    manifest_path = os.path.join(experiment_dir, "config.json")
    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    assert manifest["hash"] == config_hash(config)
    assert manifest["algorithm_version"] == ALGORITHM_VERSION
    assert manifest["config"]["parent_count"] == 15
    created = manifest["created"]
    assert prepare_experiment_dir(config, data_root=str(tmp_path)) == experiment_dir
    with open(manifest_path, encoding="utf-8") as manifest_file:
        assert json.load(manifest_file)["created"] == created


def test_prepare_experiment_dir_rejects_conflicting_manifest(tmp_path):
    config = EvolutionStrategyConfig()
    experiment_dir = prepare_experiment_dir(config, data_root=str(tmp_path))
    manifest_path = os.path.join(experiment_dir, "config.json")
    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    manifest["hash"] = "deadbeefdead"
    with open(manifest_path, "w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file)
    with pytest.raises(RuntimeError):
        prepare_experiment_dir(config, data_root=str(tmp_path))


def test_run_bbob_experiment_skips_existing_problem_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment_runner, "EVALUATIONS_PER_DIMENSION", 200)
    config = EvolutionStrategyConfig(parent_count=2, offspring_count=4, seed=1)
    run_bbob_experiment(
        problem_dimension=2,
        es_config=config,
        problem_ids=[1],
        instance_ids=[1, 2],
        output_root=str(tmp_path),
    )
    problem_dir = tmp_path / "problem_1_dim_2"
    assert problem_dir.is_dir()
    dat_files = list(problem_dir.rglob("*.dat"))
    assert len(dat_files) == 1
    first_bytes = dat_files[0].read_bytes()
    second_results = run_bbob_experiment(
        problem_dimension=2,
        es_config=config,
        problem_ids=[1],
        instance_ids=[1, 2],
        output_root=str(tmp_path),
    )
    assert second_results == {}
    assert dat_files[0].read_bytes() == first_bytes


def test_instances_run_on_distinct_fresh_problems(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment_runner, "EVALUATIONS_PER_DIMENSION", 200)
    config = EvolutionStrategyConfig(parent_count=2, offspring_count=4, seed=1)
    results = run_bbob_experiment(
        problem_dimension=2,
        es_config=config,
        problem_ids=[1],
        instance_ids=[1, 2],
        output_root=str(tmp_path),
    )
    reference_optima = {
        instance_id: float(
            get_problem(
                fid=1, dimension=2, instance=instance_id, problem_class=ProblemClass.BBOB
            ).optimum.y
        )
        for instance_id in (1, 2)
    }
    assert reference_optima[1] != reference_optima[2]
    for instance_id, result in zip((1, 2), results[1]):
        assert result.optimal_value == reference_optima[instance_id]


def test_print_problem_summary_uses_stored_optimal_value(capsys):
    result = OptimizationResult(
        best_solution=np.zeros(2),
        best_fitness=10.5,
        evaluations_used=5,
        optimal_value=0.25,
    )
    experiment_runner.print_problem_summary(problem_id=1, dimension=2, instance_results=[result])
    captured = capsys.readouterr()
    assert "1.025000e+01" in captured.out


def test_print_problem_summary_requires_optimal_value():
    result = OptimizationResult(
        best_solution=np.zeros(2), best_fitness=1.0, evaluations_used=1
    )
    with pytest.raises(ValueError):
        experiment_runner.print_problem_summary(
            problem_id=1, dimension=2, instance_results=[result]
        )


def test_sobol_initialization_reproducible_and_in_bounds():
    config = EvolutionStrategyConfig(sobol_initialization=True, parent_count=15)
    positions, _, _, _, used = EvolutionStrategy(
        3, config, rng_seed=[42, 1]
    )._initialize_population(_quadratic, 10_000)
    repeat_positions, _, _, _, _ = EvolutionStrategy(
        3, config, rng_seed=[42, 1]
    )._initialize_population(_quadratic, 10_000)
    other_positions, _, _, _, _ = EvolutionStrategy(
        3, config, rng_seed=[42, 2]
    )._initialize_population(_quadratic, 10_000)

    assert positions.shape == (15, 3)
    assert np.all(positions >= SEARCH_SPACE_MIN)
    assert np.all(positions < SEARCH_SPACE_MAX)
    assert used == 15
    assert np.array_equal(positions, repeat_positions)
    assert not np.array_equal(positions, other_positions)


def test_sobol_initialization_differs_from_uniform():
    sobol_positions, _, _, _, _ = EvolutionStrategy(
        3, EvolutionStrategyConfig(sobol_initialization=True), rng_seed=[42, 1]
    )._initialize_population(_quadratic, 10_000)
    uniform_positions, _, _, _, _ = EvolutionStrategy(
        3, EvolutionStrategyConfig(), rng_seed=[42, 1]
    )._initialize_population(_quadratic, 10_000)
    assert not np.array_equal(sobol_positions, uniform_positions)


def test_sobol_initialization_suppresses_balance_warning():
    config = EvolutionStrategyConfig(sobol_initialization=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        EvolutionStrategy(3, config, rng_seed=[42, 1])._initialize_population(
            _quadratic, 10_000
        )
    assert not any(issubclass(w.category, UserWarning) for w in caught)


def test_run_bbob_experiment_with_sobol_initialization(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment_runner, "EVALUATIONS_PER_DIMENSION", 200)
    config = EvolutionStrategyConfig(
        parent_count=2, offspring_count=4, seed=1, sobol_initialization=True
    )
    results = run_bbob_experiment(
        problem_dimension=2,
        es_config=config,
        problem_ids=[1],
        instance_ids=[1, 2],
        output_root=str(tmp_path),
    )
    assert set(results) == {1}
    assert [len(instances) for instances in results.values()] == [2]
    assert list((tmp_path / "problem_1_dim_2").rglob("*.dat"))


@pytest.mark.parametrize("step_size_mode", ["global", "individual", "correlated"])
def test_optimize_respects_evaluation_budget_with_batching(step_size_mode):
    config = EvolutionStrategyConfig(
        parent_count=3, offspring_count=7, step_size_mode=step_size_mode
    )
    result = EvolutionStrategy(3, config, rng_seed=[42, 1]).optimize(
        _quadratic, max_evaluations=23
    )
    assert result.evaluations_used == 23
    assert np.isfinite(result.best_fitness)


def test_apply_correlated_rotation_batch_matches_single_rows():
    es = make_es(4)
    rng = np.random.default_rng(0)
    steps = rng.normal(size=(7, 4))
    angles = rng.normal(size=(7, es.angle_count))
    batch_rotated = es._apply_correlated_rotation(steps.copy(), angles)
    assert batch_rotated.shape == (7, 4)
    for row in range(7):
        single_rotated = es._apply_correlated_rotation(steps[row].copy(), angles[row])
        assert np.allclose(batch_rotated[row], single_rotated)


def test_parallel_workers_match_serial_results(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment_runner, "EVALUATIONS_PER_DIMENSION", 200)
    config = EvolutionStrategyConfig(parent_count=2, offspring_count=4, seed=1)
    serial_results = run_bbob_experiment(
        problem_dimension=2,
        es_config=config,
        problem_ids=[1, 2],
        instance_ids=[1, 2],
        output_root=str(tmp_path / "serial"),
    )
    parallel_results = run_bbob_experiment(
        problem_dimension=2,
        es_config=config,
        problem_ids=[1, 2],
        instance_ids=[1, 2],
        output_root=str(tmp_path / "parallel"),
        workers=2,
    )
    assert set(serial_results) == set(parallel_results) == {1, 2}
    for problem_id in (1, 2):
        assert [r.best_fitness for r in serial_results[problem_id]] == [
            r.best_fitness for r in parallel_results[problem_id]
        ]
        assert [r.evaluations_used for r in serial_results[problem_id]] == [
            r.evaluations_used for r in parallel_results[problem_id]
        ]
    for serial_dat, parallel_dat in zip(
        sorted((tmp_path / "serial").rglob("*.dat")),
        sorted((tmp_path / "parallel").rglob("*.dat")),
    ):
        assert serial_dat.read_bytes() == parallel_dat.read_bytes()


def test_assignment_class_runs_full_budget_without_setup():
    problem = get_problem(fid=1, dimension=2, instance=1, problem_class=ProblemClass.BBOB)
    result = s4099699_s2358093_ES()(problem)
    assert result is None
    assert problem.state.evaluations == EVALUATIONS_PER_DIMENSION * 2


def test_assignment_class_respects_custom_budget():
    problem = get_problem(fid=2, dimension=5, instance=3, problem_class=ProblemClass.BBOB)
    s4099699_s2358093_ES(budget=50)(problem)
    assert problem.state.evaluations == 50


def test_assignment_class_defaults_match_config_defaults():
    assert s4099699_s2358093_ES().config == EvolutionStrategyConfig()
