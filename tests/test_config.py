from config import (
    EvolutionStrategyConfig,
    config_hash,
    config_label,
    experiment_dirname,
)


def test_config_hash_is_stable_and_distinct():
    assert len(config_hash(EvolutionStrategyConfig())) == 12
    assert config_hash(EvolutionStrategyConfig()) == config_hash(EvolutionStrategyConfig())
    assert config_hash(EvolutionStrategyConfig(seed=1)) != config_hash(EvolutionStrategyConfig())


def test_experiment_dirname_combines_label_and_hash():
    config = EvolutionStrategyConfig()
    dirname = experiment_dirname(config)
    assert dirname.startswith(config_label(config))
    assert dirname.endswith(config_hash(config))


def test_config_label_includes_key_parameters():
    assert config_label(EvolutionStrategyConfig()) == (
        "mu15_lam100_individual_intermediary_comma_seed42"
    )


def test_sobol_flag_reflected_in_label_and_hash():
    plain = EvolutionStrategyConfig()
    sobol = EvolutionStrategyConfig(sobol_initialization=True)
    assert "_sobol" not in config_label(plain)
    assert config_label(sobol).endswith("_sobol")
    assert config_hash(sobol) != config_hash(plain)
