#!/usr/bin/env python3
"""Summarize a completed ablation study and produce comparison figures.

Reads ablation_manifest.json under the data root (written by ablation.py),
parses the IOHprofiler logs of every listed experiment folder, and writes:

- ablation_summary.csv       one row per configuration and dimension
- ablation_detail.csv        one row per configuration, dimension and problem
- factor_summary.csv         pooled solved fraction / ERT per factor level
- ecdf_overlay_dim<d>.png    every configuration on one ECDF per dimension
- factor_marginals_dim<d>.png per-factor level ECDFs pooled across the grid

Targets follow the COCO convention (see plot_results); the headline metric is
the fraction of runs reaching Deltaf <= 1e-8 within the budget. Angle
recombination is reported as "n/a" for the global/individual step-size modes,
where the factor is inert by construction.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass

import matplotlib
import numpy as np

from ablation import MANIFEST_NAME, config_factors
from config import EvolutionStrategyConfig
from plot_results import (
    EVALS_PER_DIMENSION,
    DimensionStats,
    ProblemData,
    build_dimension_stats,
    ecdf_curve,
    expected_running_time,
    load_problem_data,
    parse_targets,
    run_hits,
    target_index,
)

SOLVED_TARGET_EXPONENT = -40
FACTOR_ORDER = (
    "selection",
    "sampling",
    "step_size",
    "recombination",
    "step_size_recombination",
    "angle_recombination",
)

# colorblind-safe Okabe-Ito palette; FACTOR_LEVEL_COLORS assigns a fixed color
# to every ablation factor level so curves keep their color across panels,
# dimensions and figures
OKABE_ITO = (
    "#000000",
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
)
FACTOR_LEVEL_COLORS = {
    "selection": {"comma": "#0072B2", "plus": "#E69F00"},
    "sampling": {"random": "#0072B2", "sobol": "#E69F00"},
    "step_size": {
        "global": "#E69F00",
        "individual": "#CC79A7",
        "correlated": "#0072B2",
    },
    "recombination": {"intermediary": "#0072B2", "discrete": "#E69F00"},
    "step_size_recombination": {"intermediary": "#0072B2", "discrete": "#E69F00"},
    "angle_recombination": {"copy": "#0072B2", "discrete": "#E69F00"},
}


def _level_color(factor: str, level: str, index: int = 0) -> str:
    """Color for a factor level; falls back to the palette for unknown levels."""
    mapping = FACTOR_LEVEL_COLORS.get(factor, {})
    if level in mapping:
        return mapping[level]
    return OKABE_ITO[index % len(OKABE_ITO)]


@dataclass
class AblationCell:
    label: str
    dirname: str
    factors: dict[str, str]
    stats_by_dim: dict[int, DimensionStats]
    problems: list[ProblemData]


def load_cells(
    data_root: str, manifest_path: str, targets: np.ndarray
) -> tuple[list[AblationCell], list[str]]:
    """Parse every experiment folder listed in the manifest into a cell."""
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    cells: list[AblationCell] = []
    warnings: list[str] = []
    for entry in manifest.get("configs", []):
        config = EvolutionStrategyConfig(**entry["config"])
        config_dir = os.path.join(data_root, entry["dirname"])
        problems, problem_warnings = load_problem_data(config_dir)
        warnings.extend(
            f"{entry['dirname']}: {warning}" for warning in problem_warnings
        )
        if not problems:
            warnings.append(f"{entry['dirname']}: no parsable problem data, skipped")
            continue
        cells.append(
            AblationCell(
                label=entry["dirname"].rsplit("_", 1)[0],
                dirname=entry["dirname"],
                factors=config_factors(config),
                stats_by_dim={
                    stats.dimension: stats
                    for stats in build_dimension_stats(problems, targets)
                },
                problems=problems,
            )
        )
    return cells, warnings


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(value) for key, value in row.items()})


def _solved_column(hits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return hits[:, target_index(targets, SOLVED_TARGET_EXPONENT)]


def _final_errors(cell: AblationCell, dimension: int) -> np.ndarray:
    return np.array(
        [
            max(0.0, float(run.best_y[-1]))
            for problem in cell.problems
            if problem.dimension == dimension
            for run in problem.runs
        ],
        dtype=float,
    )


def build_summary_rows(cells: list[AblationCell], targets: np.ndarray) -> list[dict]:
    rows = []
    for cell in cells:
        for dimension, stats in sorted(cell.stats_by_dim.items()):
            column = _solved_column(stats.hits, targets)
            ert = expected_running_time(column, stats.budget) / stats.dimension
            finals = _final_errors(cell, dimension)
            rows.append(
                {
                    "label": cell.label,
                    "dirname": cell.dirname,
                    **cell.factors,
                    "dimension": dimension,
                    "n_runs": stats.n_runs,
                    "solved_1e-8": int(np.sum(~np.isnan(column))),
                    "solved_fraction_1e-8": float(np.mean(~np.isnan(column))),
                    "ert_1e-8_per_dim": ert,
                    "mean_final_error": float(np.mean(finals)) if finals.size else math.nan,
                    "std_final_error": (
                        float(np.std(finals, ddof=1)) if finals.size > 1 else 0.0
                    ),
                }
            )
    return rows


def build_detail_rows(cells: list[AblationCell], targets: np.ndarray) -> list[dict]:
    rows = []
    for cell in cells:
        for problem in cell.problems:
            dimension = problem.dimension
            hits = run_hits(problem.runs, targets)
            column = _solved_column(hits, targets)
            ert = expected_running_time(column, EVALS_PER_DIMENSION * dimension) / dimension
            finals = np.array(
                [max(0.0, float(run.best_y[-1])) for run in problem.runs], dtype=float
            )
            rows.append(
                {
                    "label": cell.label,
                    **cell.factors,
                    "dimension": dimension,
                    "problem": problem.problem_id,
                    "n_runs": len(problem.runs),
                    "incomplete_runs": sum(not run.complete for run in problem.runs),
                    "solved_1e-8": int(np.sum(~np.isnan(column))),
                    "ert_1e-8_per_dim": ert,
                    "mean_final_error": float(np.mean(finals)) if finals.size else math.nan,
                    "std_final_error": (
                        float(np.std(finals, ddof=1)) if finals.size > 1 else 0.0
                    ),
                }
            )
    return rows


def build_factor_rows(cells: list[AblationCell], targets: np.ndarray) -> list[dict]:
    rows = []
    dimensions = sorted({dim for cell in cells for dim in cell.stats_by_dim})
    for factor in FACTOR_ORDER:
        levels = sorted(
            {
                cell.factors[factor]
                for cell in cells
                if cell.factors.get(factor) not in (None, "n/a")
            }
        )
        for level in levels:
            for dimension in dimensions:
                grouped = [
                    cell.stats_by_dim[dimension]
                    for cell in cells
                    if cell.factors[factor] == level and dimension in cell.stats_by_dim
                ]
                if not grouped:
                    continue
                hits = np.vstack([stats.hits for stats in grouped])
                column = _solved_column(hits, targets)
                ert = (
                    expected_running_time(column, EVALS_PER_DIMENSION * dimension)
                    / dimension
                )
                rows.append(
                    {
                        "factor": factor,
                        "level": level,
                        "dimension": dimension,
                        "n_configs": len(grouped),
                        "n_runs": hits.shape[0],
                        "solved_fraction_1e-8": float(np.mean(~np.isnan(column))),
                        "ert_1e-8_per_dim": ert,
                    }
                )
    return rows


def _pooled_level_curves(
    cells: list[AblationCell], dimension: int, factor: str
) -> list[tuple[np.ndarray, int, str, int]]:
    curves = []
    for level in sorted(
        {
            cell.factors[factor]
            for cell in cells
            if cell.factors.get(factor) not in (None, "n/a")
            and dimension in cell.stats_by_dim
        }
    ):
        grouped = [
            cell.stats_by_dim[dimension]
            for cell in cells
            if cell.factors[factor] == level and dimension in cell.stats_by_dim
        ]
        if not grouped:
            continue
        hits = np.vstack([stats.hits for stats in grouped])
        aggregated = hits.flatten() / dimension
        if np.isnan(aggregated).all():
            continue
        curves.append((aggregated, hits.size, level, len(grouped)))
    return curves


def plot_ecdf_overlay(plt, cells: list[AblationCell], dimension: int, out_dir: str) -> str:
    cells_with_dim = [cell for cell in cells if dimension in cell.stats_by_dim]
    x_right = EVALS_PER_DIMENSION * 1.05
    step_levels = sorted({cell.factors["step_size"] for cell in cells_with_dim})
    color_of = {
        level: _level_color("step_size", level, index)
        for index, level in enumerate(step_levels)
    }
    curves = []
    x_left = 1.0
    for cell in cells_with_dim:
        stats = cell.stats_by_dim[dimension]
        aggregated = stats.hits.flatten() / stats.dimension
        if np.isnan(aggregated).all():
            continue
        curves.append((aggregated, stats.hits.size, cell))
        x_left = min(x_left, float(np.nanmin(aggregated)))
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    for aggregated, total, cell in curves:
        xs, ys = ecdf_curve(aggregated, total, x_left=0.5 * x_left, x_right=x_right)
        ax.plot(
            xs,
            ys,
            color=color_of[cell.factors["step_size"]],
            alpha=0.35,
            linewidth=1.0,
        )
    ax.set_xlim(left=0.5 * x_left, right=x_right)
    ax.set_xscale("log")
    ax.set_xlabel("Evaluations / dimension")
    ax.set_ylabel("Fraction solved")
    ax.set_title(
        f"BBOB ablation ECDF — {len(curves)} configurations, n = {dimension}"
    )
    ax.grid(True, which="both", alpha=0.3)
    handles = [
        plt.Line2D([], [], color=color_of[level], label=f"step size: {level}")
        for level in step_levels
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    fig.tight_layout()
    path = os.path.join(out_dir, f"ecdf_overlay_dim{dimension}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_factor_marginals(
    plt, cells: list[AblationCell], dimension: int, out_dir: str
) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), layout="constrained")
    x_right = EVALS_PER_DIMENSION * 1.05
    for ax, factor in zip(axes.flat, FACTOR_ORDER):
        curves = _pooled_level_curves(cells, dimension, factor)
        x_left = 1.0
        for aggregated, _, _, _ in curves:
            x_left = min(x_left, float(np.nanmin(aggregated)))
        for index, (aggregated, total, level, count) in enumerate(curves):
            xs, ys = ecdf_curve(aggregated, total, x_left=0.5 * x_left, x_right=x_right)
            ax.plot(
                xs,
                ys,
                color=_level_color(factor, level, index),
                label=f"{level} ({count} cfg)",
                linewidth=1.5,
            )
        ax.set_title(factor.replace("_", " "), fontsize=10)
        ax.set_xscale("log")
        ax.set_xlabel("Evaluations / dimension", fontsize=8)
        ax.set_ylabel("Fraction solved", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(True, which="both", alpha=0.3)
        ax.set_xlim(left=0.5 * x_left, right=x_right)
        if curves:
            ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(
        f"BBOB ablation factor marginals — n = {dimension}", fontsize=13
    )
    path = os.path.join(out_dir, f"factor_marginals_dim{dimension}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def print_factor_summary(rows: list[dict]) -> None:
    print(
        f"{'factor':<24}{'level':<13}{'dim':>4}{'cfg':>6}{'runs':>8}"
        f"{'solved@1e-8':>13}{'ERT/dim':>12}"
    )
    for row in rows:
        ert = row["ert_1e-8_per_dim"]
        ert_text = f"{ert:.2e}" if not math.isnan(ert) else "unreachable"
        print(
            f"{row['factor']:<24}{row['level']:<13}{row['dimension']:>4}"
            f"{row['n_configs']:>6}{row['n_runs']:>8}"
            f"{row['solved_fraction_1e-8']:>13.3f}{ert_text:>12}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", default="data", help="root folder of the ablation")
    parser.add_argument(
        "--manifest",
        default=None,
        help=f"ablation manifest path (default: {MANIFEST_NAME} under --data-root)",
    )
    parser.add_argument(
        "--out-dir",
        default="plots/ablation",
        help="folder for the CSV files and PNG figures",
    )
    parser.add_argument(
        "--targets",
        default=None,
        help="comma-separated target precisions; default COCO grid 10^(k/5), k=-40..10",
    )
    parser.add_argument(
        "--show", action="store_true", help="open figures in windows after saving"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest_path = args.manifest or os.path.join(args.data_root, MANIFEST_NAME)
    if not os.path.isfile(manifest_path):
        print(
            f"no ablation manifest at {manifest_path}; run ablation.py first",
            file=sys.stderr,
        )
        return 1

    targets = parse_targets(args.targets)
    cells, warnings = load_cells(args.data_root, manifest_path, targets)
    if not cells:
        print("no parsable ablation data found", file=sys.stderr)
        return 1

    os.makedirs(args.out_dir, exist_ok=True)
    summary_rows = build_summary_rows(cells, targets)
    detail_rows = build_detail_rows(cells, targets)
    factor_rows = build_factor_rows(cells, targets)
    summary_path = os.path.join(args.out_dir, "ablation_summary.csv")
    detail_path = os.path.join(args.out_dir, "ablation_detail.csv")
    factor_path = os.path.join(args.out_dir, "factor_summary.csv")
    _write_csv(summary_path, summary_rows)
    _write_csv(detail_path, detail_rows)
    _write_csv(factor_path, factor_rows)

    figures = []
    dimensions = sorted({dim for cell in cells for dim in cell.stats_by_dim})
    for dimension in dimensions:
        figures.append(plot_ecdf_overlay(plt, cells, dimension, args.out_dir))
        figures.append(plot_factor_marginals(plt, cells, dimension, args.out_dir))

    total_runs = sum(row["n_runs"] for row in summary_rows)
    print(
        f"Loaded {len(cells)} configuration(s) across {len(dimensions)} "
        f"dimension(s), {total_runs} runs."
    )
    print_factor_summary(factor_rows)
    for path in [summary_path, detail_path, factor_path, *figures]:
        print(f"wrote {path}")
    if warnings:
        print(f"{len(warnings)} warning(s):")
        for warning in warnings:
            print(f"  - {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
