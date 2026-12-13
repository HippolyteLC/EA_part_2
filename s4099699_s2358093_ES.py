"""Assignment-facing evolution strategy for the EA course, part 2.

Usable with no prior setup:

    es = s4099699_s2358093_ES()
    es(problem)  # optimize the ioh problem; every evaluation is logged on it

The hyperparameters below are explicit and shared by every instance; keyword
arguments to the constructor override them individually. ``budget`` caps the
number of evaluations and defaults to 10,000 per problem dimension. Results
are reproducible because the RNG is seeded (pass seed=None to disable).
"""

from __future__ import annotations

from ES import EvolutionStrategy
from config import EvolutionStrategyConfig


class s4099699_s2358093_ES:
    """Self-adaptive evolution strategy for BBOB problems, ready to run."""

    parent_count = 15
    offspring_count = 100
    step_size_mode = "individual"
    recombination_mode = "intermediary"
    selection_mode = "comma"
    initial_step_size = 1.0
    seed = 42

    _HYPERPARAMETERS = (
        "parent_count",
        "offspring_count",
        "step_size_mode",
        "recombination_mode",
        "selection_mode",
        "initial_step_size",
        "seed",
    )

    def __init__(self, budget: int | None = None, **overrides) -> None:
        hyperparameters = {name: getattr(self, name) for name in self._HYPERPARAMETERS}
        hyperparameters.update(overrides)
        self.config = EvolutionStrategyConfig(**hyperparameters)
        self.budget = budget

    def __call__(self, problem) -> None:
        """Run the optimization on the given ioh problem in place."""
        dimension = problem.meta_data.n_variables
        optimizer = EvolutionStrategy(problem_dimension=dimension, config=self.config)
        optimizer.optimize(objective_function=problem, max_evaluations=self.budget)
