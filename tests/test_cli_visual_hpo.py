"""Tests for CLI verbs, editorial plots, visual gallery/GIFs, and PrismBO HPO adapter."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import pytest
from PIL import Image

from cartridge import (
    Schedule,
    load_results,
    plot_canaries,
    plot_continuous_curves,
    save_gallery_figure,
    save_rollout_gif,
    save_transfer_gif,
)
from cartridge.cli import _resolve_schedule, build_parser
from cartridge.cli import main as cli_main
from cartridge.hpo import tune_submission


def test_cli_step_scale_not_double_applied() -> None:
    parser = build_parser()
    args = parser.parse_args(["tune", "ppo", "--benchmark", "breakout_pong", "--step-scale", "0.5"])
    raw = _resolve_schedule(args, apply_step_scale=False)
    scaled = _resolve_schedule(args, apply_step_scale=True)
    assert raw.phases[0].steps == 2_500_000
    assert scaled.phases[0].steps == 1_250_000
    assert raw.scale_steps(args.step_scale).phases[0].steps == 1_250_000


def test_cli_eval_every_preserves_heterogeneous_phase_steps(tmp_path: Path) -> None:
    from cartridge import Phase

    hetero = Schedule(
        phases=(Phase("breakout", steps=1000), Phase("pong", steps=5000)),
        eval_every=500,
        name="hetero",
    )
    jpath = hetero.save(tmp_path / "hetero.json")
    parser = build_parser()
    args = parser.parse_args(["run", "random", "--benchmark", jpath, "--eval-every", "250"])
    resolved = _resolve_schedule(args)
    assert [p.steps for p in resolved.phases] == [1000, 5000]
    assert resolved.eval_every == 250


def test_cli_hparams_dir_resolves_optimizer_tuned_file(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_soap"
    rc = cli_main(
        [
            "run",
            "ppo:opt=hb:SOAP,hidden_size=32,rollout_steps=4,update_epochs=1,num_minibatches=2",
            "--games",
            "breakout",
            "--steps",
            "16",
            "--eval-every",
            "16",
            "--eval-episodes",
            "1",
            "--num-envs",
            "2",
            "--seeds",
            "100",
            "--hparams-dir",
            "submissions/tuned/breakout_pong",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    runs = load_results(out_dir)
    trace = next(iter(runs.values()))[0]
    assert trace.hparams["opt"] == "hb:SOAP"
    assert abs(float(trace.hparams["lr"]) - 0.00034969657639114513) < 1e-8


def test_cli_doctor_bench_run_report_render(tmp_path: Path) -> None:
    assert cli_main(["doctor"]) == 0
    assert cli_main(["bench", "--env-sizes", "4", "--ticks", "10"]) == 0

    out_dir = tmp_path / "run_bp"
    rc = cli_main(
        [
            "run",
            "random",
            "ppo:hidden_size=32,rollout_steps=4,update_epochs=1,num_minibatches=2",
            "--games",
            "breakout,pong",
            "--rounds",
            "2",
            "--steps",
            "32",
            "--eval-every",
            "16",
            "--eval-episodes",
            "2",
            "--num-envs",
            "4",
            "--seeds",
            "100,101",
            "--checkpoints",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    runs = load_results(out_dir)
    assert len(runs) == 2
    for trs in runs.values():
        assert len(trs) == 2

    curves_png = tmp_path / "curves.png"
    canaries_png = tmp_path / "canaries.png"
    assert cli_main(["report", str(out_dir), "--canaries", "--plot", str(curves_png), "--canary-plot", str(canaries_png)]) == 0
    assert curves_png.is_file() and curves_png.stat().st_size > 10_000
    assert canaries_png.is_file() and canaries_png.stat().st_size > 5_000

    # Direct plot helpers also produce valid PNGs.
    assert Path(plot_continuous_curves(runs, tmp_path / "c2.png")).is_file()
    assert Path(plot_canaries(runs, tmp_path / "k2.png")).is_file()

    # Visual gallery + rollout GIF + transfer GIF.
    gal = tmp_path / "gallery.png"
    assert Path(save_gallery_figure(str(gal), scale=2, seed=1)).is_file()
    with Image.open(gal) as im:
        assert im.size[0] > 400 and im.size[1] > 300

    gif = tmp_path / "rollout.gif"
    assert cli_main(["render", "--game", "pong", "--submission", "random", "--steps", "12", "--scale", "2", "--out", str(gif)]) == 0
    with Image.open(gif) as im:
        assert getattr(im, "n_frames", 1) == 12

    tgif = tmp_path / "transfer.gif"
    save_transfer_gif(
        "breakout",
        [{"submission": "random", "label": "A"}, {"submission": "random", "label": "B"}],
        str(tgif),
        steps=10,
        scale=2,
        seed=5,
    )
    with Image.open(tgif) as im:
        assert getattr(im, "n_frames", 1) == 10

    r_gif = tmp_path / "direct.gif"
    save_rollout_gif("breakout", str(r_gif), submission="random", steps=8, scale=2, seed=0)
    assert r_gif.is_file()


def test_prismbo_disjoint_seed_guard_or_live_smoke(tmp_path: Path) -> None:
    sched = Schedule.from_games(["breakout", "pong"], steps=32, eval_every=32, eval_episodes=2, num_envs=4, seeds=(100,))
    has_prismbo = (
        importlib.util.find_spec("lightbench") is not None
        and importlib.util.find_spec("lightbench.hpo") is not None
        and hasattr(importlib.import_module("lightbench.hpo"), "PrismBO")
    )
    if not has_prismbo:
        with pytest.raises(ImportError, match="PrismBO"):
            tune_submission("ppo", sched, trials=2, batch_size=1, tune_seed=0, out_dir=tmp_path / "hpo")
        return

    with pytest.raises(ValueError, match="overlaps"):
        tune_submission("ppo", sched, trials=2, batch_size=1, tune_seed=100, out_dir=tmp_path / "hpo_bad")

    res = tune_submission(
        "ppo:hidden_size=32,rollout_steps=4,update_epochs=1,num_minibatches=2",
        sched,
        trials=5,
        batch_size=2,
        tune_seed=0,
        out_dir=tmp_path / "hpo_ok",
    )
    assert res["n_trials"] == 5
    assert (tmp_path / "hpo_ok" / "best_hparams.json").is_file()


def test_cli_flag_guards_resume_mismatch_and_random_checkpoint_error(tmp_path: Path) -> None:
    from cartridge import RunConfig, run_benchmark

    with pytest.raises(ValueError):
        RunConfig(workers=-1)
    with pytest.raises(ValueError):
        RunConfig(num_threads=0)

    bad_arg_sets = [
        ["run", "random", "--benchmark", "breakout_pong", "--games", "breakout"],
        ["run", "random", "--games", "breakout", "--steps", "0"],
        ["run", "random", "--games", "breakout", "--step-scale", "nan"],
        ["render", "--gallery", str(tmp_path / "g.png"), "--game", "pong"],
        ["report", str(tmp_path), "--suite", "--plot", str(tmp_path / "p.png")],
        ["report", str(tmp_path), "--forest-plot", str(tmp_path / "f.png")],
    ]
    for argv in bad_arg_sets:
        with pytest.raises(SystemExit):
            cli_main(argv)

    sched1 = Schedule.from_games(["breakout"], steps=16, eval_every=16, eval_episodes=1, num_envs=2)
    sched2 = Schedule.from_games(["pong"], steps=16, eval_every=16, eval_episodes=1, num_envs=2)
    run_benchmark(["random"], sched1, seeds=(1,), config=RunConfig(resume=True), out_dir=tmp_path / "res_chk")
    with pytest.raises(ValueError, match="mismatched"):
        run_benchmark(["random"], sched2, seeds=(1,), config=RunConfig(resume=True), out_dir=tmp_path / "res_chk")

    with pytest.raises(NotImplementedError):
        save_rollout_gif("breakout", str(tmp_path / "bad.gif"), submission="random", checkpoint="dummy.pt", steps=4)


def test_cli_run_json_preset_with_inline_override(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_preset"
    rc = cli_main(
        [
            "run",
            "submissions/tuned/presets/rainbow_recency.json:buffer_size=256,hidden_size=16,batch_size=16,learning_starts=16,rr_level=0",
            "--games",
            "breakout",
            "--steps",
            "48",
            "--eval-every",
            "24",
            "--eval-episodes",
            "1",
            "--num-envs",
            "4",
            "--seeds",
            "100",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    runs = load_results(out_dir)
    trace = next(iter(runs.values()))[0]
    assert trace.hparams["replay_mode"] == "recency"
    assert trace.hparams["width_mult"] == 2.0
    assert trace.hparams["buffer_size"] == 256
    assert trace.eval_points[-1].diagnostics["updates"] >= 1.0
