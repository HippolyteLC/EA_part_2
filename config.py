from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import math
import numpy as np


StepSizeMode = Literal["global", "individual", "correlated"]
RecombinationMode = Literal["intermediary", "discrete"]
SelectionMode = Literal["comma", "plus"]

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
    seed: int | None = None


@dataclass
class OptimizationResult:
    best_solution: np.ndarray
    best_fitness: float
    evaluations_used: int
