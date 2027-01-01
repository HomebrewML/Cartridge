"""Tests for composable `Phase`/`Schedule`, bundled benchmarks, and behavioral canaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from cartridge import (
    GAME_LIST,
    EvalPoint,
    Phase,
    PhaseRecord,
    RunTrace,
    Schedule,
    bootstrap_iqm_ci,
    format_diagnostics,
    format_suite_summary,
    hpo_objective,
    iqm,
    list_benchmarks,
    paired_bootstrap_ci,
    plot_diagnostics,
    plot_suite_forest,
    probability_of_improvement,
    summarize_trace,
)
from cartridge.report import format_canaries, format_summary


def test_schedule_algebra_and_reconfigure(tmp_path: Path) -> None:
    base = Schedule.from_games(["breakout", "pong"], steps=100_000, eval_every=25_000)
    abab = base * 2
    assert len(abab.phases) == 4
    assert [p.key for p in abab.phases] == ["breakout", "pong", "breakout", "pong"]
    assert [p.key for p in abab.eval_games] == ["breakout", "pong"]
    assert abab.total_steps == 400_000
    assert abab.total_frames == 1_600_000

    shifted = base + base.reconfigure(variant_id=1, speed_scale=1.25)
    assert [p.key for p in shifted.phases] == ["breakout", "pong", "breakout:v1:x1.25", "pong:v1:x1.25"]
    assert [p.key for p in shifted.eval_games] == ["breakout", "pong", "breakout:v1:x1.25", "pong:v1:x1.25"]

    all_ev = Schedule.from_games(["breakout"], steps=10_000, eval_games=["all"])
    assert len(all_ev.eval_games) == len(GAME_LIST)

    saved = shifted.save(tmp_path / "sched.json")
    loaded = Schedule.load(saved)
    assert loaded.to_dict() == shifted.to_dict()


def test_bundled_canonical_benchmarks_load_cleanly() -> None:
    names = list_benchmarks()
    assert set(names) == {
        "atari_4g",
        "atari_17g",
        "breakout_pong",
        "breakout_pong_loop",
        "delayed_breakout",
        "procedural_gen",
        "reconfig_breakout",
        "sticky_breakout",
    }
    for name in names:
        sched = Schedule.load(name)
        assert len(sched.phases) >= 4
        assert len(sched.eval_games) >= 1
        assert sched.frame_stack == 4
        assert sched.eval_every > 0

    g17 = Schedule.load("atari_17g")
    assert len(g17.phases) == len(GAME_LIST) == 17
    assert [p.key for p in g17.eval_games] == list(GAME_LIST)

    loop = Schedule.load("breakout_pong_loop")
    assert len(loop.phases) == 12
    assert [p.key for p in loop.eval_games] == ["breakout", "pong"]

    reconf = Schedule.load("reconfig_breakout")
    assert [p.key for p in reconf.phases] == ["breakout", "breakout:v1:x1.25", "breakout:partial", "breakout"]
    assert [p.key for p in reconf.eval_games] == ["breakout", "breakout:v1:x1.25", "breakout:partial"]

    sticky = Schedule.load("sticky_breakout")
    assert [p.key for p in sticky.phases] == ["breakout:s0", "breakout", "breakout:s0.5", "breakout:s0"]
    assert [p.key for p in sticky.eval_games] == ["breakout:s0", "breakout:s0.1", "breakout", "breakout:s0.5"]

    delayed = Schedule.load("delayed_breakout")
    assert [p.key for p in delayed.phases] == ["breakout:episodic", "breakout", "breakout:episodic", "breakout"]
    assert [p.key for p in delayed.eval_games] == ["breakout"]

    proc = Schedule.load("procedural_gen")
    assert [p.key for p in proc.phases] == ["berzerk:pool8", "kangaroo:pool8", "berzerk:pool8", "kangaroo:pool8"]
    assert [p.key for p in proc.eval_games] == ["berzerk:pool8", "berzerk", "kangaroo:pool8", "kangaroo"]


def test_behavioral_canaries_exact_math_and_formatting(tmp_path: Path) -> None:
    sched = Schedule.from_games(["breakout", "pong"], rounds=2, steps=100, eval_every=50)
    phases = [
        PhaseRecord(0, "breakout", "breakout", 0, 100, 100, 10, 50.0, 10.0, 90.0),
        PhaseRecord(1, "pong", "pong", 100, 200, 100, 10, 5.0, -15.0, 16.0),
        PhaseRecord(2, "breakout", "breakout", 200, 300, 100, 10, 40.0, 20.0, 70.0),
        PhaseRecord(3, "pong", "pong", 300, 400, 100, 10, 8.0, -5.0, 18.0),
    ]
    # Breakout: R0 end = 100, mid-Pong drops to 5, return at 200 = 10 -> Forgot Δ = -90, MinAway = 5.
    # Breakout R1 end = 70 -> Plasticity Δ = 70 - 100 = -30 (ended worse than R0!).
    # Pong: R0 end = 16, mid-Breakout drops to -18, return at 300 = -10 -> Forgot Δ = -26, MinAway = -18.
    # Pong R1 end = 18 -> Plasticity Δ = +2 (improved over R0!).
    eval_points = [
        EvalPoint(0, 0, 0, "breakout", {"breakout": 1.0, "pong": -19.0}),
        EvalPoint(50, 200, 0, "breakout", {"breakout": 50.0, "pong": -19.0}),
        EvalPoint(100, 400, 0, "breakout", {"breakout": 100.0, "pong": -19.0}),
        EvalPoint(150, 600, 1, "pong", {"breakout": 5.0, "pong": 4.0}),
        EvalPoint(200, 800, 1, "pong", {"breakout": 10.0, "pong": 16.0}),
        EvalPoint(250, 1000, 2, "breakout", {"breakout": 45.0, "pong": -18.0}),
        EvalPoint(300, 1200, 2, "breakout", {"breakout": 70.0, "pong": -10.0}),
        EvalPoint(350, 1400, 3, "pong", {"breakout": 30.0, "pong": 6.0}),
        EvalPoint(400, 1600, 3, "pong", {"breakout": 20.0, "pong": 18.0}),
    ]
    trace = RunTrace(
        submission="ppo",
        name="ppo",
        seed=100,
        hparams={"lr": 4e-4},
        schedule=sched.to_dict(),
        phases=phases,
        eval_points=eval_points,
        total_steps=400,
        total_frames=1600,
        total_wall_seconds=1.0,
        sps=400.0,
    )
    saved = trace.save(tmp_path / "seed_100.json")
    reloaded = RunTrace.load(saved)
    s = summarize_trace(reloaded)

    bo_r1 = s["per_game"]["breakout"]["rounds"][1]
    assert bo_r1["forgetting_canary"] == pytest.approx(-90.0)
    assert bo_r1["min_away"] == pytest.approx(5.0)
    assert bo_r1["plasticity_canary"] == pytest.approx(-30.0)

    pg_r1 = s["per_game"]["pong"]["rounds"][1]
    assert pg_r1["forgetting_canary"] == pytest.approx(-26.0)
    assert pg_r1["min_away"] == pytest.approx(-18.0)
    assert pg_r1["plasticity_canary"] == pytest.approx(+2.0)

    assert hpo_objective(reloaded) > 0.0
    assert iqm([1.0, 2.0, 3.0, 100.0]) == pytest.approx(2.5)
    m, lo, hi = paired_bootstrap_ci([5.0, 6.0, 7.0], [1.0, 2.0, 3.0])
    assert m == pytest.approx(4.0) and lo <= m <= hi

    tbl = format_summary({"ppo": [reloaded]})
    can = format_canaries({"ppo": [reloaded]})
    assert "breakout" in tbl and "pong" in tbl
    assert "Forgot Δ" in can and "-90.0" in can and "-30.0" in can


def test_phase_validation() -> None:
    with pytest.raises(ValueError):
        Phase(game="breakout", steps=0)
    with pytest.raises(ValueError):
        Phase(game="nonexistent", steps=100)
    with pytest.raises(ValueError):
        Phase(game="breakout", sticky=-0.1)
    with pytest.raises(ValueError):
        Phase(game="breakout", speed_scale=0.0)
    with pytest.raises(ValueError):
        Phase(game="breakout", frameskip=0)
    with pytest.raises(ValueError):
        Schedule(phases=(Phase("breakout"),), eval_every=-1)
    with pytest.raises(ValueError):
        Schedule(phases=(Phase("breakout"),), seeds=())
    with pytest.raises(ValueError):
        Schedule.from_games(["breakout"], rounds=0)


def test_evaluate_phase_eliminates_survivorship_bias() -> None:
    import numpy as np

    from cartridge.runner import _evaluate_all_batched

    class _DummyAgent:
        def act(self, obs, rewards, dones, *, eval_mode=False):
            return np.zeros(obs.shape[0], dtype=np.int32)

        def diagnostics(self, sample_obs=None):
            return {}

    class _BiasedDurationEnv:
        """Env 0 survives 10 ticks with score 100.0; envs 1..7 die on tick 1 with score 1.0."""

        def __init__(self, n: int = 8) -> None:
            self.num_envs_int = n
            self.observations = np.zeros((n, 12, 64, 64), dtype=np.uint8)
            self.rewards = np.zeros(n, dtype=np.float32)
            self.boundaries = np.full(n, 3, dtype=np.int32)
            self.ep_scores = np.zeros(n, dtype=np.float32)
            self._t = 0
            self._quotas = np.zeros(n, dtype=np.int32)
            self._counts = np.zeros(n, dtype=np.int32)
            self._sums = np.zeros(n, dtype=np.float64)
            self.eval_active = np.zeros(n, dtype=np.uint8)
            self._remaining = 0

        def configure_envs(self, **_kwargs):
            self._t = 0
            self.boundaries[:] = 3
            return self.observations

        def eval_init(self, quotas) -> None:
            self._quotas = np.asarray(quotas, dtype=np.int32)
            self._counts = np.zeros(self.num_envs_int, dtype=np.int32)
            self._sums = np.zeros(self.num_envs_int, dtype=np.float64)
            self.eval_active = (self._quotas > 0).astype(np.uint8)
            self._remaining = int(np.sum(self._quotas))

        def eval_step(self, _actions) -> None:
            self._t += 1
            self.boundaries[:] = 0
            self.ep_scores[:] = 0.0
            # Envs 1..7 die immediately on every tick with low score 1.0.
            self.boundaries[1:] = 2
            self.ep_scores[1:] = 1.0
            # Env 0 finishes only at tick 10 with high score 100.0.
            if self._t == 10:
                self.boundaries[0] = 2
                self.ep_scores[0] = 100.0
            for idx in np.nonzero((self.boundaries >= 2) & (self.eval_active > 0))[0]:
                self._sums[idx] += float(self.ep_scores[idx])
                self._counts[idx] += 1
                self._remaining -= 1
                if self._counts[idx] >= self._quotas[idx]:
                    self.eval_active[idx] = 0

        def eval_remaining(self) -> int:
            return int(self._remaining)

        def eval_results(self):
            return self._sums.astype(np.float32), self._counts.copy()

    # With eval_episodes=1 < n_envs=8, pre-assigned quota [1, 0, ..., 0] must wait for env 0 (100.0),
    # never cherry-picking the fastest-dying envs 1..7 (1.0).
    ph = Phase("breakout", steps=100)
    sched = Schedule(phases=(ph,), eval_games=(ph,), eval_episodes=1, num_envs=8)
    ep = _evaluate_all_batched(
        _DummyAgent(),
        _BiasedDurationEnv(8),
        sched,
        is_gpu=False,
        per_game_n=8,
        step=0,
        frames=0,
        phase_idx=0,
        active_key="breakout",
        eval_episodes=1,
        seed=0,
        sample_obs=None,
    )
    assert ep.scores["breakout"] == pytest.approx(100.0)


def test_nan_checkpoint_does_not_poison_summary() -> None:
    p0 = Phase("breakout", steps=100)
    sched = Schedule(phases=(p0,), eval_games=(p0,), eval_every=50, name="nan_test")
    phases = [PhaseRecord(0, "breakout", "breakout", 0, 100, 100, 4, 50.0, 20.0, 80.0)]
    eps = [
        EvalPoint(0, 0, 0, "breakout", {"breakout": float("nan")}),
        EvalPoint(50, 200, 0, "breakout", {"breakout": 40.0}),
        EvalPoint(100, 400, 0, "breakout", {"breakout": 80.0}),
    ]
    tr = RunTrace("ppo", "ppo", 100, {}, sched.to_dict(), phases, eps, 100, 400, 1.0, 100.0)
    s = summarize_trace(tr)
    assert s["per_game"]["breakout"]["eval_auc"] == pytest.approx(60.0)
    assert s["per_game"]["breakout"]["eval_peak"] == pytest.approx(80.0)
    assert s["per_game"]["breakout"]["eval_final"] == pytest.approx(80.0)


def test_bootstrap_compare_and_under_seeded_warning() -> None:
    p0 = Phase("breakout", steps=100)
    sched = Schedule(phases=(p0,), eval_games=(p0,), eval_every=50, name="cmp_test")

    def _make_trace(name: str, seed: int, score: float) -> RunTrace:
        phases = [PhaseRecord(0, "breakout", "breakout", 0, 100, 100, 4, score, score, score)]
        eps = [EvalPoint(0, 0, 0, "breakout", {"breakout": 1.0}), EvalPoint(100, 400, 0, "breakout", {"breakout": score})]
        return RunTrace(name, name, seed, {}, sched.to_dict(), phases, eps, 100, 400, 1.0, 100.0)

    a_traces = [_make_trace("method_a", sd, 300.0 + sd) for sd in (100, 101, 102)]
    b_traces = [_make_trace("ppo", sd, 150.0 + sd) for sd in (100, 101, 102)]

    tbl = format_summary({"method_a": a_traces, "ppo": b_traces}, compare="ppo")
    assert "Δ vs ppo (95% CI)" in tbl and "baseline" in tbl
    assert "<3 seeds" not in tbl

    warn_tbl = format_summary({"ppo": [b_traces[0]]})
    assert "<3 seeds" in warn_tbl


def test_rliable_stats_exports_diagnostics_and_suite_reporting(tmp_path: Path) -> None:
    assert probability_of_improvement([5.0, 6.0, 7.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert probability_of_improvement([1.0, 2.0], [1.0, 2.0]) == pytest.approx(0.5)
    m, lo, hi = bootstrap_iqm_ci([1.0, 2.0, 3.0, 4.0, 100.0])
    assert lo <= m <= hi

    p0 = Phase("breakout", steps=100)
    sched = Schedule(phases=(p0,), eval_games=(p0,), eval_every=50, name="suite_test")

    def _tr(name: str, seed: int, score: float, dorm: float, rank: float) -> RunTrace:
        phases = [PhaseRecord(0, "breakout", "breakout", 0, 100, 100, 4, score, score, score)]
        eps = [
            EvalPoint(0, 0, 0, "breakout", {"breakout": 1.0}, {"dormant_frac": dorm, "feature_rank": rank}),
            EvalPoint(100, 400, 0, "breakout", {"breakout": score}, {"dormant_frac": dorm, "feature_rank": rank}),
        ]
        return RunTrace(name, name, seed, {}, sched.to_dict(), phases, eps, 100, 400, 1.0, 100.0)

    runs = {
        "method_a": [_tr("method_a", s, 320.0 + s, 0.05, 42.0) for s in (100, 101, 102, 103)],
        "ppo": [_tr("ppo", s, 180.0 + s, 0.20, 24.0) for s in (100, 101, 102, 103)],
    }
    md = format_summary(runs, compare="ppo", fmt="markdown")
    assert "IQM" in md and "P(>ppo)" in md
    tex = format_summary(runs, compare="ppo", fmt="latex")
    assert "\\begin{tabular}" in tex and "\\toprule" in tex
    csv_txt = format_summary(runs, fmt="csv")
    assert "Submission,Seeds" in csv_txt
    js_txt = format_summary(runs, fmt="json")
    assert '"Submission": "method_a"' in js_txt

    diag_md = format_diagnostics(runs)
    assert "Dormant % (Mean)" in diag_md and "eRank (Final)" in diag_md
    diag_png = plot_diagnostics(runs, tmp_path / "diag.png")
    assert Path(diag_png).is_file()

    suite = {"b1": runs, "b2": runs}
    suite_md = format_suite_summary(suite, compare="ppo")
    assert "Suite IQM (95% CI)" in suite_md and "2/2" in suite_md
    forest_png = plot_suite_forest(suite, tmp_path / "forest.png", compare="ppo")
    assert Path(forest_png).is_file()


def test_schedule_metrics_and_report_edge_guards(tmp_path: Path) -> None:
    from cartridge.report import plot_continuous_curves, plot_diagnostics

    p_fs2 = Phase("breakout", steps=100, frameskip=2)
    assert p_fs2.key == "breakout:fs2"

    custom_ev = (Phase("pong", steps=100),)
    sched = Schedule(phases=(Phase("breakout", steps=100),), eval_games=custom_ev, eval_every=50)
    assert [p.key for p in sched.reconfigure(variant_id=1).eval_games] == ["pong"]

    shorthand = Schedule.from_dict(
        {"games": ["breakout"], "steps": 100, "max_episode_steps": 321, "max_steps_without_reward": 654, "label": "custom_b"}
    )
    assert shorthand.phases[0].max_episode_steps == 321
    assert shorthand.phases[0].max_steps_without_reward == 654
    assert shorthand.phases[0].label == "custom_b"

    with pytest.raises(ValueError, match="equal lengths"):
        paired_bootstrap_ci([1.0, 2.0], [1.0])

    tr = RunTrace(
        "ppo", "ppo", 100, {}, sched.to_dict(),
        [PhaseRecord(0, "breakout", "breakout", 0, 100, 100, 1, 1.0, 1.0, 1.0)],
        [EvalPoint(0, 0, 0, "breakout", {"breakout": 1.0}, {"dormant_frac": 0.1, "feature_rank": 10.0})],
        100, 400, 1.0, 100.0,
    )
    assert format_canaries({"ppo": [tr]}, fmt="json") == "[]"
    assert format_canaries({"ppo": [tr]}, fmt="csv") == ""
    assert format_canaries({"ppo": [tr]}, fmt="latex").startswith("%")

    with pytest.raises(ValueError, match="matched 0 submissions"):
        plot_continuous_curves({"ppo": [tr]}, tmp_path / "x.png", include=["nonexistent"])
    with pytest.raises(ValueError, match="matched 0 submissions"):
        plot_diagnostics({"ppo": [tr]}, tmp_path / "y.png", include=["nonexistent"])
