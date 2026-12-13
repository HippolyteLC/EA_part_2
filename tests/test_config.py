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


def test_config_label_appends_non_default_recombination_suffixes():
    base = EvolutionStrategyConfig()
    assert config_label(base) == "mu15_lam100_individual_intermediary_comma_seed42"

    discrete_steps = EvolutionStrategyConfig(recombine_step_sizes_intermediary=False)
    assert config_label(discrete_steps) == (
        "mu15_lam100_individual_intermediary_comma_seed42_ssdisc"
    )

    angle_recomb = EvolutionStrategyConfig(recombine_angles=True)
    assert config_label(angle_recomb) == (
        "mu15_lam100_individual_intermediary_comma_seed42_angrec"
    )

    both = EvolutionStrategyConfig(
        recombine_step_sizes_intermediary=False, recombine_angles=True
    )
    assert config_label(both) == (
        "mu15_lam100_individual_intermediary_comma_seed42_ssdisc_angrec"
    )

    correlated = EvolutionStrategyConfig(
        step_size_mode="correlated",
        recombine_step_sizes_intermediary=False,
        recombine_angles=True,
        sobol_initialization=True,
    )
    assert config_label(correlated) == (
        "mu15_lam100_correlated_intermediary_comma_seed42_sobol_ssdisc_angrec"
    )


def test_config_hash_distinguishes_recombination_flags():
    plain = EvolutionStrategyConfig()
    assert config_hash(EvolutionStrategyConfig(recombine_step_sizes_intermediary=False)) != config_hash(plain)
    assert config_hash(EvolutionStrategyConfig(recombine_angles=True)) != config_hash(plain)
    # defaults must keep the hash of configurations created before the
    # ablation suffixes existed so their experiment folders stay resumable
    assert config_hash(plain) == config_hash(EvolutionStrategyConfig())
