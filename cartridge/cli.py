"""Crisp 6-verb CLI for Cartridge: run, tune, report, render, bench, doctor."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from typing import Any

import numpy as np

from cartridge.agent import list_submissions
from cartridge.env import NUM_ACTIONS, AtariCEnv, load_c_module
from cartridge.games import GAME_LIST
from cartridge.hpo import tune_submission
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
)
from cartridge.runner import RunConfig, run_benchmark
from cartridge.schedule import Schedule, list_benchmarks
from cartridge.visual import save_gallery_figure, save_rollout_gif


def _resolve_schedule(args: argparse.Namespace, *, apply_step_scale: bool = True) -> Schedule:
    if args.benchmark:
        sched = Schedule.load(args.benchmark)
    elif args.games:
        games = [g.strip() for g in args.games.split(",") if g.strip()]
        ev = [g.strip() for g in args.eval_games.split(",") if g.strip()] if args.eval_games else None
        sched = Schedule.from_games(
            games,
            rounds=args.rounds,
            steps=args.steps or 2_500_000,
            eval_games=ev,
            eval_every=args.eval_every if args.eval_every is not None else 250_000,
            eval_episodes=args.eval_episodes if args.eval_episodes is not None else 32,
            num_envs=args.num_envs or 256,
        )
    else:
        raise SystemExit("Provide either --benchmark <name_or_json> or --games <g1,g2,...>")

    if args.benchmark and args.steps is not None:
        sched = sched.with_steps(args.steps, eval_every=args.eval_every)
    if apply_step_scale and args.step_scale is not None and abs(args.step_scale - 1.0) > 1e-9:
        sched = sched.scale_steps(args.step_scale)
    if args.benchmark:
        updates: dict[str, Any] = {}
        if args.eval_every is not None:
            updates["eval_every"] = int(args.eval_every)
        if args.eval_episodes is not None:
            updates["eval_episodes"] = int(args.eval_episodes)
        if args.num_envs is not None:
            updates["num_envs"] = int(args.num_envs)
        if updates:
            sched = replace(sched, **updates)
    return sched


def _cmd_run(args: argparse.Namespace) -> int:
    sched = _resolve_schedule(args)
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip()) if args.seeds else sched.seeds
    cfg = RunConfig(
        device=args.device,
        workers=args.workers,
        num_threads=args.num_threads,
        eval_episodes=args.eval_episodes,
        eval_every=args.eval_every,
        num_envs=args.num_envs,
        save_checkpoints=args.checkpoints,
        resume=not args.no_resume,
    )
    out_dir = args.out_dir or f"results/{sched.name}"
    hp_map: dict[str, dict[str, Any]] = {}
    if args.hparams_dir:
        from pathlib import Path

        from cartridge.agent import load_submission

        hroot = Path(args.hparams_dir)
        for raw_spec in args.submissions:
            loaded = load_submission(raw_spec)
            stem = raw_spec.split(":", 1)[0].split("/")[-1].removesuffix(".py")
            opt_slug = str(loaded.hparams.get("opt", "")).split(":")[-1].lower()
            cands = []
            if opt_slug and opt_slug != "adamw":
                cands.extend([hroot / f"{stem}_{opt_slug}" / "best_hparams.json", hroot / f"{stem}_{opt_slug}.json"])
            cands.extend([hroot / stem / "best_hparams.json", hroot / f"{stem}.json"])
            for cand in cands:
                if cand.is_file():
                    data = json.loads(cand.read_text(encoding="utf-8"))
                    hp_map[loaded.name] = dict(data["best_hparams"]) if "best_hparams" in data else dict(data)
                    break
    runs = run_benchmark(
        args.submissions,
        sched,
        seeds=seeds,
        config=cfg,
        out_dir=out_dir,
        hparams_map=hp_map or None,
        hparams_file=args.hparams,
    )
    print("\n" + format_summary(runs))
    print("\n" + format_canaries(runs))
    return 0


def _cmd_tune(args: argparse.Namespace) -> int:
    sched = _resolve_schedule(args, apply_step_scale=False)
    cfg = RunConfig(
        device=args.device,
        workers=args.workers,
        num_threads=args.num_threads,
        eval_episodes=args.eval_episodes,
        eval_every=args.eval_every,
        num_envs=args.num_envs,
        save_checkpoints=False,
        resume=True,
    )
    out_dir = args.out_dir or f"results/hpo_{sched.name}_{args.submission.split('/')[-1].removesuffix('.py')}"
    res = tune_submission(
        args.submission,
        sched,
        trials=args.trials,
        batch_size=args.batch_size,
        tune_seed=args.tune_seed,
        step_scale=args.step_scale if args.step_scale is not None else 1.0,
        config=cfg,
        out_dir=out_dir,
        prismbo_seed=args.prismbo_seed,
        resume=not args.no_resume,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    if args.suite:
        benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()] if args.benchmarks else None
        suite = load_suite(args.results_dir, benchmarks=benches)
        print(format_suite_summary(suite, compare=args.compare, fmt=args.format))
        if args.forest_plot:
            out = plot_suite_forest(suite, args.forest_plot, compare=args.compare or "ppo")
            print(f"\nSaved aggregate forest figure: {out}")
        return 0
    runs = load_results(args.results_dir)
    print(format_summary(runs, compare=args.compare, fmt=args.format))
    if args.canaries:
        print("\n" + format_canaries(runs, fmt=args.format))
    if args.diagnostics:
        print("\n" + format_diagnostics(runs, fmt=args.format))
    if args.plot:
        out = plot_continuous_curves(runs, args.plot)
        print(f"\nSaved continuous curve figure: {out}")
    if args.diag_plot:
        out = plot_diagnostics(runs, args.diag_plot)
        print(f"Saved representation diagnostics figure: {out}")
    if args.canary_plot:
        out = plot_canaries(runs, args.canary_plot)
        print(f"Saved canary figure: {out}")
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    if args.gallery:
        out = save_gallery_figure(args.gallery, scale=args.scale, seed=args.seed)
        print(f"Saved 17-game RGB gallery: {out}")
        return 0
    if not args.game or not args.out:
        raise SystemExit("Provide either --gallery <path.png> or --game <name> --out <path.gif>")
    out = save_rollout_gif(
        args.game,
        args.out,
        submission=args.submission,
        checkpoint=args.checkpoint,
        variant_id=args.variant,
        obs_mode=args.obs_mode,
        steps=args.steps,
        fps=args.fps,
        scale=args.scale,
        seed=args.seed,
        title=args.title,
    )
    print(f"Saved rollout GIF: {out}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    sizes = [int(x) for x in args.env_sizes.split(",") if x.strip()]
    rng = np.random.default_rng(0)
    print(f"| {'Envs':>6s} | {'Game':14s} | {'Obs Shape':14s} | {'Steps/s':>12s} | {'Frames/s':>12s} |")
    print("|---:|---|---|---:|---:|")
    for n in sizes:
        with AtariCEnv(game=args.game, num_envs=n, frameskip=4, frame_stack=4, num_threads=args.num_threads) as env:
            env.reset(seed=0)
            acts = rng.integers(0, NUM_ACTIONS, size=n, dtype=np.int32)
            for _ in range(10):
                env.step(acts)
            t0 = time.perf_counter()
            for _ in range(args.ticks):
                env.step(acts)
            dt = time.perf_counter() - t0
            sps = (args.ticks * n) / max(dt, 1e-6)
            fps = sps * 4.0
            print(f"| {n:6d} | {args.game:14s} | {env.obs_shape!s:14s} | {sps:12,.0f} | {fps:12,.0f} |")
    return 0


def _cmd_doctor(_: argparse.Namespace) -> int:
    c = load_c_module()
    n_games = int(c.num_games())
    rgb = tuple(int(x) for x in c.rgb_shape())
    nbytes = int(c.state_nbytes())
    with AtariCEnv(game="breakout", num_envs=8, frame_stack=4) as env:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (8, 12, 64, 64) and obs.dtype == np.uint8
        env.step(np.zeros(8, dtype=np.int32))
        env.switch_game("pong", seed=1)
        env.step(np.zeros(8, dtype=np.int32))
    print(f"cartridge C11 engine: OK ({n_games} games, RGB {rgb}, state={nbytes}B, 18 actions)")
    print(f"games ({len(GAME_LIST)}): {', '.join(GAME_LIST)}")
    print(f"benchmarks: {', '.join(list_benchmarks()) or '(none)'}")
    print(f"submissions: {', '.join(list_submissions()) or '(none)'}")
    return 0


def _add_schedule_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--benchmark", "-b", default=None, help="Canonical benchmark name or schedule JSON path")
    p.add_argument("--games", default=None, help="Comma-separated games to compose a schedule on the fly")
    p.add_argument("--rounds", type=int, default=1, help="Number of cycles when using --games")
    p.add_argument("--steps", type=int, default=None, help="Env steps per phase (frameskip=4 -> 4x Atari frames)")
    p.add_argument("--step-scale", type=float, default=None, help="Proportional scale factor for phase steps")
    p.add_argument("--eval-games", default=None, help="Explicit comma-separated eval games (or 'all')")
    p.add_argument("--eval-every", type=int, default=None, help="Env steps between continuous eval checkpoints")
    p.add_argument("--eval-episodes", type=int, default=None, help="Episodes per game at each eval checkpoint")
    p.add_argument("--num-envs", type=int, default=None, help="Vectorized env count")
    p.add_argument("--device", default="cpu", help="Device or comma-separated devices (e.g. cuda:0,cuda:1)")
    p.add_argument("--workers", type=int, default=1, help="Parallel worker processes")
    p.add_argument("--num-threads", type=int, default=1, help="OpenMP threads per worker")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cartridge", description="Cartridge — Pure-C11 continual visual Atari benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run standalone submission(s) on a schedule")
    p_run.add_argument("submissions", nargs="+", help="Submission file path(s), short name(s), or module:Class[:k=v]")
    _add_schedule_args(p_run)
    p_run.add_argument("--seeds", default=None, help="Comma-separated random seeds (default from schedule)")
    p_run.add_argument("--hparams", default=None, help="Optional JSON hparams file (or PrismBO best_hparams.json)")
    p_run.add_argument("--hparams-dir", default=None, help="Directory of per-submission PrismBO best_hparams.json files")
    p_run.add_argument("--checkpoints", action="store_true", help="Save checkpoints at the end of each phase")
    p_run.add_argument("--no-resume", action="store_true", help="Re-run even if seed JSON already exists")
    p_run.add_argument("--out-dir", default=None, help="Output directory (default: results/<schedule>)")

    p_tune = sub.add_parser("tune", help="Tune a submission's SEARCH_SPACE with PrismBO")
    p_tune.add_argument("submission", help="Submission file path or short name")
    _add_schedule_args(p_tune)
    p_tune.add_argument("--trials", type=int, default=16, help="Total PrismBO trials")
    p_tune.add_argument("--batch-size", type=int, default=4, help="Parallel trials per PrismBO suggestion batch")
    p_tune.add_argument("--tune-seed", type=int, default=0, help="Disjoint tuning seed (must not overlap schedule.seeds)")
    p_tune.add_argument("--prismbo-seed", type=int, default=0, help="Random seed for PrismBO")
    p_tune.add_argument("--no-resume", action="store_true", help="Ignore existing hpo_trials.jsonl")
    p_tune.add_argument("--out-dir", default=None, help="Output directory for hpo_trials.jsonl & best_hparams.json")

    p_rep = sub.add_parser("report", help="Print tables, diagnostics, exports, and editorial figures")
    p_rep.add_argument("results_dir", help="Directory containing <submission>/seed_*.json traces (or benchmark root with --suite)")
    p_rep.add_argument("--suite", action="store_true", help="Aggregate across multiple benchmark subdirectories")
    p_rep.add_argument("--benchmarks", default=None, help="Optional comma-separated benchmark subset when using --suite")
    p_rep.add_argument("--format", default="markdown", choices=["markdown", "latex", "csv", "json"], help="Table output format")
    p_rep.add_argument("--canaries", action="store_true", help="Include raw Forgetting & Plasticity canary tables")
    p_rep.add_argument("--diagnostics", action="store_true", help="Include dormant neuron & effective rank diagnostics table")
    p_rep.add_argument("--compare", default=None, help="Baseline submission name for paired bootstrap 95% CIs & P(>base)")
    p_rep.add_argument("--plot", default=None, help="Output path for continuous eval curves PNG")
    p_rep.add_argument("--diag-plot", default=None, help="Output path for dormant/eRank diagnostics PNG")
    p_rep.add_argument("--canary-plot", default=None, help="Output path for canary comparison PNG")
    p_rep.add_argument("--forest-plot", default=None, help="Output path for cross-benchmark IQM & P(>base) forest PNG")

    p_ren = sub.add_parser("render", help="Render 17-game RGB gallery or trained rollout GIF")
    p_ren.add_argument("--gallery", default=None, help="Output path for 17-game gallery PNG")
    p_ren.add_argument("--game", default=None, help="Game name for rollout GIF")
    p_ren.add_argument("--submission", default="random", help="Submission to roll out")
    p_ren.add_argument("--checkpoint", default=None, help="Optional checkpoint path to load before rollout")
    p_ren.add_argument("--variant", type=int, default=0, help="Visual theme variant ID")
    p_ren.add_argument("--obs-mode", default="full", choices=["full", "partial"])
    p_ren.add_argument("--steps", type=int, default=180)
    p_ren.add_argument("--fps", type=int, default=15)
    p_ren.add_argument("--scale", type=int, default=4)
    p_ren.add_argument("--seed", type=int, default=100)
    p_ren.add_argument("--title", default=None)
    p_ren.add_argument("--out", default=None, help="Output GIF path")

    p_ben = sub.add_parser("bench", help="Benchmark pure-C11 RGB throughput across vector sizes")
    p_ben.add_argument("--game", default="breakout")
    p_ben.add_argument("--env-sizes", default="1,64,256,1024")
    p_ben.add_argument("--ticks", type=int, default=200)
    p_ben.add_argument("--num-threads", type=int, default=1)

    sub.add_parser("doctor", help="Verify C11 RGB engine health and list games, benchmarks, submissions")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    dispatch: dict[str, Any] = {
        "run": _cmd_run,
        "tune": _cmd_tune,
        "report": _cmd_report,
        "render": _cmd_render,
        "bench": _cmd_bench,
        "doctor": _cmd_doctor,
    }
    return int(dispatch[args.cmd](args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
