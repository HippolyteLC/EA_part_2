#!/usr/bin/env python3
"""Parse IOHprofiler BBOB logs in a data folder and generate ERT / ECDF figures.

Reads the run data (.dat) written by the IOH logger under a data root (one
folder per problem and dimension, 25 instances per folder), computes
fixed-target ERT and ECDF statistics, and writes PNG figures to the output
folder. Existing files are never modified; only new figures are created.

Notes on the IOH log format:
- The logged "raw_y" column already stores the error relative to the instance
  optimum (y - f_opt), so target precisions apply directly to these values.
- The logger records an evaluation whenever the penalized fitness improves,
  plus the final evaluation of the run (which can be worse than the best).
  The best-so-far sequence is therefore the running minimum of raw_y.
- For evaluations outside the box [-5, 5]^d the logged value is unpenalized
  and can be better than what the algorithm actually observed (the metadata
  .json reports the penalized best). Such runs are counted and reported as
  warnings, but the logged values are used as-is, matching standard IOH
  post-processing.

Targets follow the COCO convention: Deltaf = 10^(k/5) for k = -40..10, i.e.
target precisions from 1e-8 to 1e2 relative to the optimum of each instance.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from dataclasses import dataclass

import matplotlib
import numpy as np

EVALS_PER_DIMENSION = 10_000
INSTANCE_COUNT = 25
MANIFEST_NAME = "config.json"
DEFAULT_TARGET_EXPONENTS = np.arange(-40, 11) / 5.0
SELECTED_TARGET_EXPONENTS = (-40, -20, 0, 10)
FOLDER_PATTERN = re.compile(r"problem_(\d+)_dim_(\d+)$")


@dataclass
class RunData:
    instance: int
    evals: np.ndarray
    best_y: np.ndarray
    complete: bool


@dataclass
class ProblemData:
    problem_id: int
    dimension: int
    function_name: str
    runs: list[RunData]


@dataclass
class DimensionStats:
    dimension: int
    targets: np.ndarray
    hits: np.ndarray
    budget: float

    @property
    def n_runs(self) -> int:
        return self.hits.shape[0]


def parse_dat(path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a .dat file into runs; a new run starts when evaluations reset."""
    runs: list[tuple[np.ndarray, np.ndarray]] = []
    evals: list[float] = []
    values: list[float] = []
    prev_eval: float | None = None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            parts = line.split()
            if parts[0].lower() == "evaluations":
                continue
            try:
                evaluation, y = float(parts[0]), float(parts[1])
            except (ValueError, IndexError):
                continue
            if prev_eval is not None and evaluation < prev_eval:
                runs.append(finalize_run(evals, values))
                evals, values = [], []
            evals.append(evaluation)
            values.append(y)
            prev_eval = evaluation
    if evals:
        runs.append(finalize_run(evals, values))
    return runs


def finalize_run(evals: list[float], values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    evals_array = np.asarray(evals, dtype=float)
    values_array = np.asarray(values, dtype=float)
    order = np.argsort(evals_array, kind="stable")
    evals_array, values_array = evals_array[order], values_array[order]
    unique_evals, group_starts = np.unique(evals_array, return_index=True)
    best_so_far = np.minimum.reduceat(values_array, group_starts)
    best_so_far = np.minimum.accumulate(best_so_far)
    return unique_evals, best_so_far


def load_json_info(folder: str) -> dict | None:
    candidates = sorted(glob.glob(os.path.join(folder, "IOHprofiler_f*.json")))
    if not candidates:
        return None
    try:
        with open(candidates[0], encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def discover_problem_folders(data_dir: str) -> list[tuple[int, int, str]]:
    entries = []
    for name in sorted(os.listdir(data_dir)):
        folder = os.path.join(data_dir, name)
        match = FOLDER_PATTERN.match(name)
        if match and os.path.isdir(folder):
            entries.append((int(match.group(1)), int(match.group(2)), folder))
    return entries


def load_problem_data(data_dir: str) -> tuple[list[ProblemData], list[str]]:
    problems: list[ProblemData] = []
    warnings: list[str] = []
    if not os.path.isdir(data_dir):
        return problems, [f"data directory not found: {data_dir}"]
    for problem_id, dimension, folder in discover_problem_folders(data_dir):
        dat_candidates = sorted(
            glob.glob(os.path.join(folder, "data_f*", "IOHprofiler_f*_DIM*.dat"))
        )
        if not dat_candidates:
            warnings.append(f"{folder}: no IOHprofiler .dat file, skipped")
            continue
        if len(dat_candidates) > 1:
            warnings.append(
                f"{folder}: multiple .dat files, using {os.path.basename(dat_candidates[0])}"
            )
        dat_path = dat_candidates[0]
        parsed = parse_dat(dat_path)
        if not parsed:
            warnings.append(f"{dat_path}: no runs parsed, skipped")
            continue
        budget = EVALS_PER_DIMENSION * dimension
        info = load_json_info(folder)
        function_name = ""
        json_runs: list[dict] = []
        if info is None:
            warnings.append(f"{folder}: metadata .json missing")
        else:
            function_name = str(info.get("function_name", ""))
            scenarios = info.get("scenarios") or [{}]
            json_runs = scenarios[0].get("runs", []) if scenarios else []
            if len(json_runs) != len(parsed):
                warnings.append(
                    f"{dat_path}: {len(parsed)} runs parsed vs {len(json_runs)} in metadata"
                )
        runs: list[RunData] = []
        artifact_instances = 0
        for index, (evals, best_y) in enumerate(parsed, start=1):
            if index > INSTANCE_COUNT:
                warnings.append(f"{dat_path}: ignoring extra run {index}")
                break
            runs.append(
                RunData(
                    instance=index,
                    evals=evals,
                    best_y=best_y,
                    complete=bool(evals[-1] >= budget),
                )
            )
            if index <= len(json_runs):
                json_y = (json_runs[index - 1].get("best") or {}).get("y")
                if json_y is not None:
                    dat_min = float(best_y[-1])
                    json_best = float(json_y)
                    tolerance = 1e-8 + 1e-9 * abs(json_best)
                    if dat_min > json_best + tolerance:
                        warnings.append(
                            f"{dat_path}: instance {index} logged best exceeds metadata best"
                        )
                    elif dat_min < json_best - tolerance:
                        artifact_instances += 1
        if artifact_instances:
            warnings.append(
                f"{dat_path}: {artifact_instances} instance(s) dip below the metadata "
                "best (out-of-bounds logging artifact)"
            )
        incomplete = [run.instance for run in runs if not run.complete]
        if incomplete:
            warnings.append(
                f"{dat_path}: incomplete runs (instances {incomplete}) "
                "treated as full-budget failures"
            )
        problems.append(
            ProblemData(
                problem_id=problem_id,
                dimension=dimension,
                function_name=function_name,
                runs=runs,
            )
        )
    return problems, warnings


def first_hit_evals(
    evals: np.ndarray, best_y: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """First evaluation count at which each target precision is reached (NaN if never).

    The logged values already are errors relative to the instance optimum.
    """
    idx = np.searchsorted(-best_y, -targets, side="left")
    within = idx < best_y.size
    hits = np.full(targets.shape, np.nan)
    hits[within] = evals[idx[within]]
    return hits


def run_hits(runs: list[RunData], targets: np.ndarray) -> np.ndarray:
    hits = np.full((len(runs), targets.size), np.nan)
    for row, run in enumerate(runs):
        hits[row] = first_hit_evals(run.evals, run.best_y, targets)
    return hits


def build_dimension_stats(
    problems: list[ProblemData], targets: np.ndarray
) -> list[DimensionStats]:
    stats = []
    for dimension in sorted({problem.dimension for problem in problems}):
        runs = [
            run for problem in problems if problem.dimension == dimension for run in problem.runs
        ]
        if not runs:
            continue
        hits = run_hits(runs, targets)
        stats.append(
            DimensionStats(
                dimension=dimension,
                targets=targets,
                hits=hits,
                budget=EVALS_PER_DIMENSION * dimension,
            )
        )
    return stats


def expected_running_time(hit_evals: np.ndarray, budget: float) -> float:
    solved = hit_evals[~np.isnan(hit_evals)]
    if solved.size == 0:
        return math.nan
    return (solved.sum() + (hit_evals.size - solved.size) * budget) / solved.size


def ecdf_curve(
    hit_values: np.ndarray,
    total: int,
    x_left: float | None = None,
    x_right: float | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Solved fraction as a step curve, optionally flattened out to x_left/x_right."""
    solved = np.sort(hit_values[~np.isnan(hit_values)])
    if solved.size == 0:
        return None
    xs = [float(value) for value in solved]
    ys = [float(fraction) for fraction in np.arange(1, solved.size + 1) / total]
    left = solved[0] * 0.5 if x_left is None else x_left
    if left < solved[0]:
        xs.insert(0, left)
        ys.insert(0, 0.0)
    if x_right is not None and x_right > solved[-1]:
        xs.append(x_right)
        ys.append(ys[-1])
    return np.asarray(xs), np.asarray(ys)


def target_index(targets: np.ndarray, exponent: int) -> int:
    log_targets = np.log10(targets)
    return int(np.argmin(np.abs(log_targets - exponent / 5.0)))


def plot_ecdf(plt, stats: DimensionStats, out_dir: str) -> str:
    budget_per_dim = stats.budget / stats.dimension
    x_right = budget_per_dim * 1.05
    series: list[tuple[np.ndarray, int, str, dict]] = []
    aggregated = stats.hits.flatten() / stats.dimension
    if not np.isnan(aggregated).all():
        series.append(
            (
                aggregated,
                stats.n_runs * stats.targets.size,
                f"all {stats.targets.size} targets",
                {"color": "black", "linewidth": 2.0},
            )
        )
    for exponent in SELECTED_TARGET_EXPONENTS:
        column = stats.hits[:, target_index(stats.targets, exponent)] / stats.dimension
        if np.isnan(column).all():
            continue
        series.append((column, stats.n_runs, f"Δf ≤ 1e{exponent // 5}", {}))
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    if series:
        x_left = 0.5 * min(float(np.nanmin(hits)) for hits, _, _, _ in series)
        for hits, total, label, style in series:
            xs, ys = ecdf_curve(hits, total, x_left=x_left, x_right=x_right)
            ax.plot(xs, ys, label=label, **style)
        ax.set_xlim(left=x_left, right=x_right)
    else:
        ax.set_xlim(right=x_right)
    ax.set_xscale("log")
    ax.set_xlabel("Evaluations / dimension")
    ax.set_ylabel("Fraction solved")
    ax.set_title(f"BBOB ECDF — F1–F24, 25 instances, n = {stats.dimension}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    path = os.path.join(out_dir, f"ecdf_dim{stats.dimension}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_ert(plt, stats_by_dim: list[DimensionStats], out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    for stats in stats_by_dim:
        ert = np.array(
            [
                expected_running_time(stats.hits[:, column], stats.budget)
                for column in range(stats.targets.size)
            ]
        )
        ax.plot(
            stats.targets,
            ert / stats.dimension,
            marker="o",
            markersize=3.0,
            linewidth=1.2,
            label=f"n = {stats.dimension}",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Target precision Δf")
    ax.set_ylabel("ERT / dimension")
    ax.set_title("ERT on BBOB f1–f24, 25 instances per problem")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "ert_targets.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_ert_grid(plt, problems: list[ProblemData], targets: np.ndarray, out_dir: str) -> str:
    dimensions = sorted({problem.dimension for problem in problems})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    dim_color = {dim: colors[i % len(colors)] for i, dim in enumerate(dimensions)}
    grouped: dict[int, dict[int, ProblemData]] = {}
    for problem in problems:
        grouped.setdefault(problem.problem_id, {})[problem.dimension] = problem
    fig, axes = plt.subplots(6, 4, figsize=(14.0, 18.0), layout="constrained")
    for problem_id in range(1, 25):
        ax = axes[(problem_id - 1) // 4][(problem_id - 1) % 4]
        group = grouped.get(problem_id, {})
        if not group:
            ax.set_visible(False)
            continue
        function_name = next(iter(group.values())).function_name
        ax.set_title(f"F{problem_id} {function_name}".strip(), fontsize=9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.tick_params(labelsize=8)
        hardest: float | None = None
        easiest: float | None = None
        for dimension in dimensions:
            problem = group.get(dimension)
            if problem is None:
                continue
            hits = run_hits(problem.runs, targets)
            ert = np.array(
                [
                    expected_running_time(hits[:, column], EVALS_PER_DIMENSION * dimension)
                    for column in range(targets.size)
                ]
            ) / dimension
            if np.isnan(ert).all():
                continue
            ax.plot(
                targets,
                ert,
                marker="o",
                markersize=3.0,
                linewidth=1.2,
                color=dim_color[dimension],
            )
            finite = targets[~np.isnan(ert)]
            if finite.size:
                hardest = finite.min() if hardest is None else min(hardest, float(finite.min()))
                easiest = finite.max() if easiest is None else max(easiest, float(finite.max()))
        if hardest is not None:
            ax.set_xlim(easiest * 1.3, hardest * 0.7)
    for row in range(6):
        axes[row][0].set_ylabel("ERT / dimension", fontsize=10)
    for col in range(4):
        axes[5][col].set_xlabel("target precision Δf", fontsize=10)
    legend_handles = [
        plt.Line2D([], [], color=dim_color[dimension], label=f"n = {dimension}")
        for dimension in dimensions
    ]
    fig.suptitle("ERT per problem — BBOB F1–F24, 25 instances", fontsize=14)
    fig.legend(handles=legend_handles, loc="outside center right")
    path = os.path.join(out_dir, "ert_grid.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def parse_targets(text: str | None) -> np.ndarray:
    if text is None:
        return np.power(10.0, DEFAULT_TARGET_EXPONENTS)
    values = sorted({float(part) for part in text.split(",") if part.strip()})
    if not values or any(value <= 0 for value in values):
        raise SystemExit("--targets must be positive comma-separated numbers")
    return np.asarray(values, dtype=float)


def print_summary(
    stats_by_dim: list[DimensionStats], figures: list[str], warnings: list[str]
) -> None:
    total_runs = sum(stats.n_runs for stats in stats_by_dim)
    print(f"Parsed {len(stats_by_dim)} dimension group(s), {total_runs} runs.")
    for stats in stats_by_dim:
        print(f"dimension {stats.dimension:2d} | {stats.n_runs} runs")
        for exponent in SELECTED_TARGET_EXPONENTS:
            column = stats.hits[:, target_index(stats.targets, exponent)]
            solved = int(np.sum(~np.isnan(column)))
            ert = expected_running_time(column, stats.budget) / stats.dimension
            ert_text = f"{ert:.3e}" if not math.isnan(ert) else "unreachable"
            print(f"  Δf ≤ 1e{exponent // 5:>3}: solved {solved}/{stats.n_runs}, ERT/dim = {ert_text}")
    for path in figures:
        print(f"wrote {path}")
    if warnings:
        print(f"{len(warnings)} warning(s):")
        for warning in warnings:
            print(f"  - {warning}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", default="data", help="IOH log root folder")
    parser.add_argument(
        "--out-dir",
        default="plots",
        help="root folder for PNG figures; --experiment figures go into a subfolder named after the experiment",
    )
    parser.add_argument(
        "--targets",
        default=None,
        help="comma-separated target precisions; default COCO grid 10^(k/5), k=-40..10",
    )
    parser.add_argument("--show", action="store_true", help="open figures in windows after saving")
    parser.add_argument(
        "--experiment",
        default=None,
        help=(
            "experiment folder name (or unique prefix) under --data-dir containing a "
            "config.json manifest; default: legacy layout with problem folders "
            "directly under --data-dir"
        ),
    )
    parser.add_argument(
        "--list", action="store_true", help="list experiments under --data-dir and exit"
    )
    return parser.parse_args(argv)


def list_experiments(data_dir: str) -> None:
    """Print one line per experiment folder containing a config.json manifest."""
    found = False
    for entry in sorted(os.listdir(data_dir)):
        manifest_path = os.path.join(data_dir, entry, MANIFEST_NAME)
        if not os.path.isfile(manifest_path):
            continue
        found = True
        try:
            with open(manifest_path, encoding="utf-8") as manifest_file:
                manifest = json.load(manifest_file)
        except (OSError, json.JSONDecodeError):
            print(f"{entry}  (unreadable manifest)")
            continue
        config_info = manifest.get("config", {})
        print(
            f"{entry}  created={manifest.get('created', '?')}  "
            f"mu={config_info.get('parent_count', '?')} "
            f"lam={config_info.get('offspring_count', '?')} "
            f"step={config_info.get('step_size_mode', '?')} "
            f"sel={config_info.get('selection_mode', '?')} "
            f"seed={config_info.get('seed', '?')}"
        )
    if not found:
        print(f"no experiments (folders with {MANIFEST_NAME}) found in {data_dir}")


def resolve_experiment_dir(data_dir: str, experiment: str) -> tuple[str, list[str]]:
    """Resolve --experiment to a folder under data_dir and cross-check its manifest.

    Accepts an exact folder name or a unique prefix. Returns the folder path
    plus manifest warnings; raises SystemExit if nothing or several folders match.
    """
    exact_dir = os.path.join(data_dir, experiment)
    if os.path.isdir(exact_dir):
        experiment_dir = exact_dir
    else:
        prefix_matches = sorted(
            entry
            for entry in os.listdir(data_dir)
            if entry.startswith(experiment)
            and os.path.isdir(os.path.join(data_dir, entry))
            and os.path.isfile(os.path.join(data_dir, entry, MANIFEST_NAME))
        )
        if len(prefix_matches) == 1:
            experiment_dir = os.path.join(data_dir, prefix_matches[0])
        elif not prefix_matches:
            raise SystemExit(f"no experiment matching '{experiment}' under {data_dir}")
        else:
            raise SystemExit(
                f"ambiguous experiment '{experiment}': matches {prefix_matches}"
            )
    warnings: list[str] = []
    manifest_path = os.path.join(experiment_dir, MANIFEST_NAME)
    try:
        with open(manifest_path, encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
    except (OSError, json.JSONDecodeError) as error:
        warnings.append(
            f"{manifest_path} unreadable ({error}); plotting without manifest"
        )
        return experiment_dir, warnings
    recorded_hash = manifest.get("hash")
    name_hash = os.path.basename(experiment_dir).rsplit("_", 1)[-1]
    if recorded_hash and recorded_hash != name_hash:
        warnings.append(
            f"manifest hash {recorded_hash} does not match folder name suffix {name_hash}"
        )
    print(
        f"experiment {os.path.basename(experiment_dir)}: "
        f"created {manifest.get('created', '?')}, "
        f"algorithm version {manifest.get('algorithm_version', '?')}"
    )
    return experiment_dir, warnings


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.list:
        list_experiments(args.data_dir)
        return 0

    targets = parse_targets(args.targets)
    data_dir = args.data_dir
    manifest_warnings: list[str] = []
    if args.experiment is not None:
        data_dir, manifest_warnings = resolve_experiment_dir(args.data_dir, args.experiment)
    problems, warnings = load_problem_data(data_dir)
    warnings = manifest_warnings + warnings
    if not problems:
        print(f"no parsable problem data found in {data_dir}", file=sys.stderr)
        return 1
    stats_by_dim = build_dimension_stats(problems, targets)
    out_dir = args.out_dir
    if args.experiment is not None:
        out_dir = os.path.join(out_dir, os.path.basename(os.path.normpath(data_dir)))
    os.makedirs(out_dir, exist_ok=True)
    figures = [plot_ecdf(plt, stats, out_dir) for stats in stats_by_dim]
    figures.append(plot_ert(plt, stats_by_dim, out_dir))
    figures.append(plot_ert_grid(plt, problems, targets, out_dir))
    print_summary(stats_by_dim, figures, warnings)
    if args.show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
