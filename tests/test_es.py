import argparse
import json
import math
import os
import warnings

import numpy as np
import pytest
from ioh import ProblemClass, get_problem

import ES
from config import (
    ALGORITHM_VERSION,
    EvolutionStrategyConfig,
    OptimizationResult,
    config_hash,
)
from ES import (
    SEARCH_SPACE_MAX,
    SEARCH_SPACE_MIN,
    EvolutionStrategy,
    config_from_args,
    prepare_experiment_dir,
    run_bbob_experiment,
    run_single_problem_instance,
)


def make_es(dimension: int, **overrides) -> EvolutionStrategy:
    config = EvolutionStrategyConfig(step_size_mode="correlated", **overrides)
    return EvolutionStrategy(dimension, config)


def _quadratic(position: np.ndarray) -> float:
    return float(np.sum(np.asarray(position) ** 2))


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
    monkeypatch.setattr(ES, "EVALUATIONS_PER_DIMENSION", 200)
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
    monkeypatch.setattr(ES, "EVALUATIONS_PER_DIMENSION", 200)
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
    ES.print_problem_summary(problem_id=1, dimension=2, instance_results=[result])
    captured = capsys.readouterr()
    assert "1.025000e+01" in captured.out


def test_print_problem_summary_requires_optimal_value():
    result = OptimizationResult(
        best_solution=np.zeros(2), best_fitness=1.0, evaluations_used=1
    )
    with pytest.raises(ValueError):
        ES.print_problem_summary(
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
    monkeypatch.setattr(ES, "EVALUATIONS_PER_DIMENSION", 200)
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
    monkeypatch.setattr(ES, "EVALUATIONS_PER_DIMENSION", 200)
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
