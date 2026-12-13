from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np


StepSizeMode = Literal["global", "individual", "correlated"]
RecombinationMode = Literal["intermediary", "discrete"]
SelectionMode = Literal["comma", "plus"]

ALGORITHM_VERSION = "4"

@dataclass
class EvolutionStrategyConfig:
    parent_count: int = 15
    offspring_count: int = 100
    step_size_mode: StepSizeMode = "individual"
    recombination_mode: RecombinationMode = "intermediary"
    global_recombination: bool = False
    recombine_step_sizes_intermediary: bool = True
    recombine_angles: bool = False
    selection_mode: SelectionMode = "comma"
    initial_step_size: float = 1.0
    global_learning_rate: float | None = None
    local_learning_rate: float | None = None
    single_step_learning_rate: float | None = None
    angle_learning_rate: float = math.pi / 36.0
    rotation_factor: float = 1.0
    sobol_initialization: bool = False
    seed: int | None = 42


def config_label(config: EvolutionStrategyConfig) -> str:
    """Human-readable, abbreviated description of the configuration.

    Non-default recombination flags get a suffix: ``_ssdisc`` for discrete
    step-size recombination and ``_angrec`` for discrete angle recombination.
    Both are omitted at their defaults so labels of experiment folders created
    before these suffixes existed stay unchanged (and remain resumable).
    """
    seed = "rand" if config.seed is None else str(config.seed)
    sobol = "_sobol" if config.sobol_initialization else ""
    step_recomb = "" if config.recombine_step_sizes_intermediary else "_ssdisc"
    angle_recomb = "_angrec" if config.recombine_angles else ""
    return (
        f"mu{config.parent_count}_lam{config.offspring_count}"
        f"_{config.step_size_mode}_{config.recombination_mode}"
        f"_{config.selection_mode}_seed{seed}{sobol}{step_recomb}{angle_recomb}"
    )


def config_hash(config: EvolutionStrategyConfig) -> str:
    """Deterministic 12-hex-character hash of the configuration and algorithm version.

    sobol_initialization is excluded while it is off so that configurations
    created before the flag existed keep their hash (and experiment folders
    stay resumable); enabling it yields a new hash and folder.
    """
    config_dict = asdict(config)
    if not config_dict.get("sobol_initialization", False):
        config_dict.pop("sobol_initialization", None)
    payload = json.dumps(
        {"algorithm_version": ALGORITHM_VERSION, "config": config_dict},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def experiment_dirname(config: EvolutionStrategyConfig) -> str:
    """Folder name under the data root for experiments with this configuration."""
    return f"{config_label(config)}_{config_hash(config)}"


@dataclass
class OptimizationResult:
    best_solution: np.ndarray
    best_fitness: float
    evaluations_used: int
    optimal_value: float | None = None
