"""Cartridge — Pure-C11 visual continual Atari RL evaluation harness."""

from __future__ import annotations

from cartridge.agent import Agent, EnvSpec, LoadedSubmission, list_submissions, load_submission
from cartridge.env import NUM_ACTIONS, AtariCEnv
from cartridge.games import GAME_BY_NAME, GAME_LIST, GAME_SPECS, GameSpec, normalize_score, resolve_game_id
from cartridge.metrics import (
    EvalPoint,
    PhaseRecord,
    RunTrace,
    bootstrap_iqm_ci,
    hpo_objective,
    iqm,
    paired_bootstrap_ci,
    probability_of_improvement,
    summarize_trace,
)
from cartridge.report import (
    format_canaries,
    format_diagnostics,
    format_suite_summary,
    format_summary,
    load_results,
    load_suite,
    plot_canaries,
    plot_continuous_curves,
    plot_diagnostics,
    plot_suite_forest,
    render_table,
)
from cartridge.runner import RunConfig, run_benchmark, run_once
from cartridge.schedule import Phase, Schedule, list_benchmarks
from cartridge.visual import save_gallery_figure, save_rollout_gif, save_transfer_gif

__version__ = "1.0.0"

__all__ = [
    "GAME_BY_NAME",
    "GAME_LIST",
    "GAME_SPECS",
    "NUM_ACTIONS",
    "Agent",
    "AtariCEnv",
    "EnvSpec",
    "EvalPoint",
    "GameSpec",
    "LoadedSubmission",
    "Phase",
    "PhaseRecord",
    "RunConfig",
    "RunTrace",
    "Schedule",
    "__version__",
    "bootstrap_iqm_ci",
    "format_canaries",
    "format_diagnostics",
    "format_suite_summary",
    "format_summary",
    "hpo_objective",
    "iqm",
    "list_benchmarks",
    "list_submissions",
    "load_results",
    "load_submission",
    "load_suite",
    "normalize_score",
    "paired_bootstrap_ci",
    "plot_canaries",
    "plot_continuous_curves",
    "plot_diagnostics",
    "plot_suite_forest",
    "probability_of_improvement",
    "render_table",
    "resolve_game_id",
    "run_benchmark",
    "run_once",
    "save_gallery_figure",
    "save_rollout_gif",
    "save_transfer_gif",
    "summarize_trace",
]
