"""Tests for the 11 standalone Rainbow replay-buffer scaling submissions and schedules."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from cartridge import EnvSpec, RunConfig, Schedule, load_submission, run_once

ROOT = Path(__file__).resolve().parent.parent
SUB_DIR = ROOT / "submissions" / "replay_scaling"
SCHED_DIR = ROOT / "scripts" / "schedules"

EXPECTED_FILES: list[tuple[str, int]] = [
    ("rainbow_buf_2k.py", 2_048),
    ("rainbow_buf_10k.py", 10_000),
    ("rainbow_buf_50k.py", 50_000),
    ("rainbow_buf_250k.py", 250_000),
    ("rainbow_buf_1m.py", 1_000_000),
    ("rainbow_buf_2p5m.py", 2_500_000),
    ("rainbow_buf_3p5m.py", 3_500_000),
    ("rainbow_buf_5m.py", 5_000_000),
    ("rainbow_buf_10m.py", 10_000_000),
    ("rainbow_buf_20m.py", 20_000_000),
    ("rainbow_buf_40m.py", 40_000_000),
]

EXPECTED_DIAG_KEYS = {
    "updates",
    "buffer_size",
    "buffer_fill_frac",
    "effective_rr",
    "q_mean",
    "q_std",
    "q_max",
    "c51_loss",
    "td_abs_err",
    "action_agree",
    "q_dist_entropy",
    "q_target_gap",
    "grad_norm",
    "sample_age_steps",
    "buf_active_game_frac",
    "buf_game_entropy",
    "buf_num_games",
    "weight_norm",
    "conv_dormant_frac",
    "dormant_frac",
    "feature_rank",
}


def test_replay_scaling_standalone_and_defaults() -> None:
    for fname, cap in EXPECTED_FILES:
        path = SUB_DIR / fname
        assert path.is_file(), f"Missing {path}"
        src = path.read_text(encoding="utf-8")
        assert "except " not in src, f"{fname} must not contain except blocks"
        assert "from submissions" not in src and "import submissions" not in src
        loaded = load_submission(str(path))
        assert [p["name"] for p in loaded.search_space] == ["lr", "tau", "eps_end", "rr_level", "n_step"]
        spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=0, device="cpu")
        ag = loaded.cls(spec, hidden_size=16)
        assert ag.buffer_cap == cap
        assert ag.learning_starts <= ag.buffer_cap


def test_rr_level_mapping_and_estimate_cost() -> None:
    loaded = load_submission(str(SUB_DIR / "rainbow_buf_2k.py"))
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=0, device="cpu")
    expected = {-2: (4, 1, 0.25), -1: (2, 1, 0.5), 0: (1, 1, 1.0), 1: (1, 2, 2.0), 2: (1, 4, 4.0), 3: (1, 8, 8.0)}
    for lv, (tf, gs, rr) in expected.items():
        ag = loaded.cls(spec, hidden_size=16, rr_level=lv)
        assert ag.train_freq == tf
        assert ag.grad_steps == gs
        assert ag.effective_rr == pytest.approx(rr)
    assert loaded.cls.estimate_cost({"rr_level": 2}) > loaded.cls.estimate_cost({"rr_level": -2})
    # Default compatibility when rr_level is None
    ag_def = loaded.cls(spec, hidden_size=16, train_freq=3, grad_steps=5)
    assert ag_def.train_freq == 3 and ag_def.grad_steps == 5 and ag_def.effective_rr == pytest.approx(5.0 / 3.0)
    with pytest.raises(ValueError, match="rr_level"):
        loaded.cls(spec, hidden_size=16, rr_level=9)


def test_tiny_buffer_updates_and_cpu_diagnostics_and_ckpt(tmp_path: Path) -> None:
    sched = Schedule.from_games(["breakout", "pong"], rounds=1, steps=2560, eval_every=2560, eval_episodes=2, num_envs=256)
    sub_path = str(SUB_DIR / "rainbow_buf_2k.py")
    trace = run_once(
        sub_path,
        sched,
        seed=5,
        hparams={"hidden_size": 16, "batch_size": 32, "rr_level": 0, "n_step": 2},
        config=RunConfig(device="cpu", save_checkpoints=True),
        out_path=tmp_path / "b2k.json",
        checkpoint_dir=tmp_path / "ckpts",
    )
    last_diag = trace.eval_points[-1].diagnostics
    assert EXPECTED_DIAG_KEYS.issubset(last_diag.keys()), f"Missing keys: {EXPECTED_DIAG_KEYS - set(last_diag.keys())}"
    assert all(math.isfinite(last_diag[k]) for k in EXPECTED_DIAG_KEYS)
    assert last_diag["updates"] >= 1.0
    assert last_diag["buffer_size"] == pytest.approx(2048.0)
    assert last_diag["buffer_fill_frac"] == pytest.approx(1.0)
    assert 0.0 <= last_diag["action_agree"] <= 1.0
    assert 0.0 <= last_diag["conv_dormant_frac"] <= 1.0
    assert 0.0 <= last_diag["dormant_frac"] <= 1.0
    assert last_diag["weight_norm"] > 0.0

    ckpt = trace.phases[-1].checkpoint
    assert ckpt and Path(ckpt).is_file()
    loaded = load_submission(sub_path)
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=2, total_steps=64, seed=9, device="cpu")
    ag = loaded.cls(spec, hidden_size=16, batch_size=32, rr_level=0, n_step=2)
    ag.load(ckpt)
    acts = ag.act(np.zeros((2, 12, 64, 64), dtype=np.uint8), np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.int32), eval_mode=True)
    assert acts.shape == (2,) and acts.dtype == np.int32


def test_stationary_schedules_load() -> None:
    for name in ("stationary_breakout.json", "stationary_ms_pacman.json"):
        sched = Schedule.load(SCHED_DIR / name)
        assert len(sched.phases) == 1
        assert sched.total_steps == 10_000_000
        assert sched.total_frames == 40_000_000
        assert sched.eval_every == 250_000
        assert sched.eval_episodes == 32
        assert sched.num_envs == 256
        assert sched.seeds == (100, 101, 102)


def test_width_mult_and_recency_stratified_cpu(tmp_path: Path) -> None:
    sub_path = str(SUB_DIR / "rainbow_buf_2k.py")
    loaded = load_submission(sub_path)
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=0, device="cpu")
    ag_w2 = loaded.cls(spec, hidden_size=16, width_mult=2.0)
    assert ag_w2.q_net.conv[0].out_channels == 64
    assert ag_w2.q_net.conv[2].out_channels == 128
    assert ag_w2.q_net.conv[4].out_channels == 128
    assert ag_w2.q_net.fc.out_features == 32
    with pytest.raises(ValueError, match="width_mult"):
        loaded.cls(spec, hidden_size=16, width_mult=0.0)
    with pytest.raises(ValueError, match="recent_frac"):
        loaded.cls(spec, hidden_size=16, recent_frac=1.5)
    with pytest.raises(ValueError, match="recent_window"):
        loaded.cls(spec, hidden_size=16, recent_window=0)

    sched = Schedule.from_games(["ms_pacman"], rounds=1, steps=4096, eval_every=4096, eval_episodes=2, num_envs=256)
    tr_uni = run_once(
        sub_path,
        sched,
        seed=11,
        hparams={"hidden_size": 16, "batch_size": 32, "rr_level": 0, "n_step": 1, "recent_frac": 0.0},
        config=RunConfig(device="cpu", save_checkpoints=False),
        out_path=tmp_path / "uni.json",
    )
    tr_rec = run_once(
        sub_path,
        sched,
        seed=11,
        hparams={"hidden_size": 16, "batch_size": 32, "rr_level": 0, "n_step": 1, "recent_frac": 0.5, "recent_window": 512, "width_mult": 2.0},
        config=RunConfig(device="cpu", save_checkpoints=False),
        out_path=tmp_path / "rec.json",
    )
    d_uni = tr_uni.eval_points[-1].diagnostics
    d_rec = tr_rec.eval_points[-1].diagnostics
    assert all(math.isfinite(d_rec[k]) for k in EXPECTED_DIAG_KEYS)
    assert d_rec["sample_age_steps"] < d_uni["sample_age_steps"]


def test_megascale_nested_schedules_load() -> None:
    expected: dict[str, tuple[int, int, int]] = {
        "atari_4g_r4.json": (16, 40_000_000, 160_000_000),
        "atari_8g_r2.json": (16, 40_000_000, 160_000_000),
        "atari_16g_r2.json": (32, 40_000_000, 160_000_000),
        "atari_16g_r1_10m.json": (16, 40_000_000, 160_000_000),
        "atari_4g_hard_r2.json": (8, 20_000_000, 80_000_000),
        "atari_8g_r1.json": (8, 20_000_000, 80_000_000),
        "atari_16g_r1_5m.json": (16, 20_000_000, 80_000_000),
    }
    loaded: dict[str, Schedule] = {}
    for fname, (n_phases, tot_steps, tot_frames) in expected.items():
        sched = Schedule.load(SCHED_DIR / fname)
        assert len(sched.phases) == n_phases, fname
        assert sched.total_steps == tot_steps, fname
        assert sched.total_frames == tot_frames, fname
        assert all(p.game != "breakout" for p in sched.phases), f"breakout found in {fname}"
        loaded[fname] = sched
    g4 = [p.game for p in loaded["atari_4g_hard_r2.json"].eval_games]
    g8 = [p.game for p in loaded["atari_8g_r1.json"].eval_games]
    g16 = [p.game for p in loaded["atari_16g_r1_5m.json"].eval_games]
    assert len(g4) == 4 and len(g8) == 8 and len(g16) == 16
    assert g8[:4] == g4
    assert g16[:8] == g8
    assert "pong" not in g4 and "pong" not in g8


def test_rainbow_recency_flagship_submission_defaults() -> None:
    loaded = load_submission("rainbow_recency")
    assert [p["name"] for p in loaded.search_space] == ["lr", "tau", "eps_end", "rr_level", "n_step", "recent_frac"]
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=0, device="cpu")
    ag = loaded.cls(spec, hidden_size=16)
    assert ag.buffer_cap == 10_000_000
    assert ag.width_mult == pytest.approx(2.0)
    assert ag.recent_frac == pytest.approx(0.5)
    assert ag.recent_window == 250_000
    assert ag.n_step == 2
    assert ag.q_net.conv[0].out_channels == 64
    assert ag.q_net.fc.out_features == 32
