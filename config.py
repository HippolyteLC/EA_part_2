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

ALGORITHM_VERSION = "1"

@dataclass
class EvolutionStrategyConfig:
    parent_count: int = 15
    offspring_count: int = 100
    step_size_mode: StepSizeMode = "individual"
    recombination_mode: RecombinationMode = "intermediary"
    global_recombination: bool = True
    recombine_step_sizes_intermediary: bool = True
    recombine_angles: bool = False
    selection_mode: SelectionMode = "comma"
    initial_step_size: float = 1.0
    global_learning_rate: float | None = None
    local_learning_rate: float | None = None
    single_step_learning_rate: float | None = None
    angle_learning_rate: float = math.pi / 36.0
    rotation_factor: float = 1.0
    seed: int | None = 42


def config_label(config: EvolutionStrategyConfig) -> str:
    """Human-readable, abbreviated description of the configuration."""
    seed = "rand" if config.seed is None else str(config.seed)
    return (
        f"mu{config.parent_count}_lam{config.offspring_count}"
        f"_{config.step_size_mode}_{config.recombination_mode}"
        f"_{config.selection_mode}_seed{seed}"
    )


def config_hash(config: EvolutionStrategyConfig) -> str:
    """Deterministic 12-hex-character hash of the configuration and algorithm version."""
    payload = json.dumps(
        {"algorithm_version": ALGORITHM_VERSION, "config": asdict(config)},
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
