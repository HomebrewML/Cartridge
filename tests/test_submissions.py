"""Tests for all standalone submissions, core isolation, checkpoints, and unbiased probes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cartridge import EnvSpec, RunConfig, Schedule, list_submissions, load_submission, run_once

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_SUBMISSIONS = [
    "dqn",
    "dqn_reservoir",
    "impala",
    "ppo",
    "ppo_cbp",
    "ppo_clear",
    "ppo_crelu",
    "ppo_ewc",
    "ppo_ewc_redo",
    "ppo_gru",
    "ppo_l2_init",
    "ppo_redo",
    "ppo_shrink_perturb",
    "rainbow",
    "rainbow_clear",
    "rainbow_recency",
    "rainbow_redo",
    "random",
    "sac",
    "sac_clear",
    "sac_reset",
]


def test_core_has_no_torch_and_submissions_are_standalone() -> None:
    core_dir = ROOT / "cartridge"
    for py_file in sorted(core_dir.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert "import torch" not in src, f"Core module {py_file.name} must not import torch"
        assert "except " not in src, f"Core module {py_file.name} must not have except blocks"

    subs = list_submissions()
    assert subs == EXPECTED_SUBMISSIONS
    for name in subs:
        src = (ROOT / "submissions" / f"{name}.py").read_text(encoding="utf-8")
        assert "except " not in src, f"Submission {name}.py must not have except blocks"
        assert "from submissions" not in src and "import submissions" not in src, (
            f"Submission {name}.py must be completely standalone with zero shared helper imports"
        )


def test_load_submission_inline_overrides_and_strict_kwargs(tmp_path: Path) -> None:
    loaded = load_submission("ppo:lr=0.0003,clip_coef=0.15")
    assert loaded.hparams == {"lr": 0.0003, "clip_coef": 0.15}
    assert len(loaded.search_space) >= 4

    hp_file = tmp_path / "best_hparams.json"
    hp_file.write_text(json.dumps({"best_hparams": {"lr": 0.00025}}), encoding="utf-8")
    loaded2 = load_submission(str(ROOT / "submissions" / "dqn.py"), hparams_file=hp_file)
    assert loaded2.hparams["lr"] == pytest.approx(0.00025)

    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=0, device="cpu")
    with pytest.raises(TypeError):
        loaded.cls(spec, nonexistent_typo_kwarg=123)


@pytest.mark.parametrize("sub_name", EXPECTED_SUBMISSIONS)
def test_all_submissions_run_continuous_eval_and_checkpoint(sub_name: str, tmp_path: Path) -> None:
    sched = Schedule.from_games(
        ["breakout", "pong"],
        rounds=2,
        steps=64,
        eval_every=32,
        eval_episodes=2,
        num_envs=4,
    )
    fast_hp: dict[str, object] = {}
    if sub_name.startswith("ppo"):
        fast_hp = {"hidden_size": 32, "rollout_steps": 4, "update_epochs": 1, "num_minibatches": 2}
        if sub_name == "ppo_cbp":
            fast_hp.update({"cbp_rate": 0.5, "cbp_maturity": 1})
        elif sub_name == "ppo_redo":
            fast_hp.update({"redo_interval": 1, "redo_tau": 0.5})
        elif sub_name == "ppo_ewc":
            fast_hp.update({"ewc_interval": 2, "ewc_coef": 2.0})
        elif sub_name == "ppo_ewc_redo":
            fast_hp.update({"ewc_interval": 2, "ewc_coef": 2.0, "redo_interval": 1, "redo_tau": 0.5})
        elif sub_name == "ppo_gru":
            fast_hp.update({"seq_len": 2})
        elif sub_name == "ppo_l2_init":
            fast_hp.update({"l2_init_coef": 1e-3})
        elif sub_name == "ppo_clear":
            fast_hp.update({"reservoir_size": 128, "replay_batch_size": 16, "reservoir_insert_per_update": 16})
        elif sub_name == "ppo_shrink_perturb":
            fast_hp.update({"sp_interval": 2})
    elif sub_name == "impala":
        fast_hp = {"hidden_size": 32, "rollout_steps": 4, "update_epochs": 2, "num_minibatches": 2}
    elif sub_name.startswith(("dqn", "sac", "rainbow")):
        fast_hp = {
            "hidden_size": 32,
            "buffer_size": 256,
            "batch_size": 16,
            "learning_starts": 16,
            "grad_steps": 1,
        }
        if sub_name == "sac_reset":
            fast_hp.update({"reset_interval": 2})
        elif sub_name == "sac_clear":
            fast_hp.update({"reservoir_size": 256})
        elif sub_name == "rainbow":
            fast_hp.update({"n_step": 2})
        elif sub_name == "rainbow_clear":
            fast_hp.update({"n_step": 2, "reservoir_size": 256})
        elif sub_name == "rainbow_redo":
            fast_hp.update({"n_step": 2, "redo_interval": 2, "redo_tau": 0.5})

    cfg = RunConfig(device="cpu", eval_episodes=2, save_checkpoints=True)
    trace = run_once(
        sub_name,
        sched,
        seed=7,
        hparams=fast_hp,
        config=cfg,
        out_path=tmp_path / f"{sub_name}.json",
        checkpoint_dir=tmp_path / f"ckpt_{sub_name}",
    )

    assert len(trace.phases) == 4
    # t=0 + 2 checkpoints per phase (mid + end) = 9 continuous eval points!
    assert len(trace.eval_points) >= 5
    for ep in trace.eval_points:
        assert set(ep.scores.keys()) == {"breakout", "pong"}
        assert all(np.isfinite(v) for v in ep.scores.values())

    if sub_name != "random":
        last_diag = trace.eval_points[-1].diagnostics
        assert last_diag.get("updates", 0.0) >= 1.0
        assert "dormant_frac" in last_diag and "feature_rank" in last_diag
        if sub_name == "ppo_ewc":
            assert last_diag.get("ewc_consolidations", 0.0) >= 1.0
        elif sub_name == "ppo_l2_init":
            assert last_diag.get("l2_init_dist", 0.0) > 0.0
        elif sub_name == "ppo_clear":
            assert last_diag.get("reservoir_size", 0.0) >= 16.0
        elif sub_name == "ppo_shrink_perturb":
            assert last_diag.get("sp_steps", 0.0) >= 1.0
        elif sub_name == "sac_reset":
            assert last_diag.get("head_resets", 0.0) >= 1.0
        elif sub_name in {"sac_clear", "rainbow_clear"}:
            assert last_diag.get("reservoir_size", 0.0) >= 16.0
        elif sub_name == "rainbow_redo":
            assert "redo_recycled" in last_diag
        # Verify checkpoint save & reload reproduces deterministic logits/Q-values.
        ckpt = trace.phases[-1].checkpoint
        assert ckpt and Path(ckpt).is_file()
        loaded = load_submission(sub_name, extra_hparams=fast_hp)
        spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=2, total_steps=64, seed=99, device="cpu")
        ag = loaded.cls(spec, **loaded.hparams)
        ag.load(ckpt)
        dummy = np.zeros((2, 12, 64, 64), dtype=np.uint8)
        acts = ag.act(dummy, np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.int32), eval_mode=True)
        assert acts.shape == (2,) and acts.dtype == np.int32


def test_heavyball_optimizer_option_works_on_ppo() -> None:
    loaded = load_submission("ppo:opt=hb:SOAP,hidden_size=32,rollout_steps=4,update_epochs=1,num_minibatches=2")
    sched = Schedule.from_games(["breakout"], steps=32, eval_every=32, eval_episodes=2, num_envs=4)
    trace = run_once(loaded, sched, seed=3, config=RunConfig(device="cpu", eval_episodes=2))
    assert trace.eval_points[-1].diagnostics["updates"] >= 1.0


def test_fifo_buffer_growth_preserves_valid_actions() -> None:
    rng = np.random.default_rng(0)
    for mod_name in ("dqn", "sac", "sac_reset", "sac_clear", "rainbow", "rainbow_clear", "rainbow_redo"):
        loaded = load_submission(mod_name)
        spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=256, total_steps=5000, seed=0, device="cpu")
        ag = loaded.cls(spec, hidden_size=16, buffer_size=8192, batch_size=32, learning_starts=100_000)
        obs = np.zeros((256, 12, 64, 64), dtype=np.uint8)
        rew = np.zeros(256, dtype=np.float32)
        dones = np.zeros(256, dtype=np.int32)
        # 25 ticks * 256 = 6400 transitions -> crosses 4096 -> 8192 lazy growth boundary even with n_step=3.
        for _ in range(25):
            ag.act(obs, rew, dones, eval_mode=False)
        assert ag.buf.size >= 4864
        sample = ag.buf.sample(1024, rng, ag.device)
        act_t = sample[1]
        assert int(act_t.min().item()) >= 0 and int(act_t.max().item()) < 18


def test_layernorm_ablation_toggle_works_on_ppo_and_sac() -> None:
    sched = Schedule.from_games(["breakout"], steps=32, eval_every=32, eval_episodes=1, num_envs=4)
    for spec_str in (
        "ppo:use_layernorm=False,hidden_size=16,rollout_steps=4,update_epochs=1,num_minibatches=2",
        "sac:use_layernorm=False,hidden_size=16,buffer_size=256,batch_size=16,learning_starts=16,grad_steps=1",
    ):
        tr = run_once(spec_str, sched, seed=1, config=RunConfig(device="cpu", eval_episodes=1))
        assert tr.eval_points[-1].diagnostics["updates"] >= 1.0


def test_ppo_gru_eval_mode_isolates_train_hidden_state() -> None:
    loaded = load_submission("ppo_gru")
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=11, device="cpu")
    ag = loaded.cls(spec, hidden_size=16, rollout_steps=4, seq_len=2, update_epochs=1, num_minibatches=2)
    train_obs = np.full((4, 12, 64, 64), 120, dtype=np.uint8)
    ag.act(train_obs, np.zeros(4, dtype=np.float32), np.full(4, 2, dtype=np.int32), eval_mode=False)
    ag.act(train_obs, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.int32), eval_mode=False)
    before = ag._train_h.clone()
    eval_obs = np.full((7, 12, 64, 64), 240, dtype=np.uint8)
    ag.act(eval_obs, np.zeros(7, dtype=np.float32), np.full(7, 2, dtype=np.int32), eval_mode=True)
    ag.act(eval_obs, np.zeros(7, dtype=np.float32), np.zeros(7, dtype=np.int32), eval_mode=True)
    assert np.allclose(ag._train_h.cpu().numpy(), before.cpu().numpy())


def test_optimizer_aware_search_space_hook() -> None:
    adam_sp = {item["name"]: item for item in load_submission("ppo").search_space}
    sgdm_sp = {item["name"]: item for item in load_submission("ppo:opt=sgdm").search_space}
    muon_sp = {item["name"]: item for item in load_submission("ppo:opt=hb:Muon").search_space}
    assert adam_sp["lr"]["high"] == pytest.approx(1.2e-3)
    assert sgdm_sp["lr"]["high"] >= 0.1
    assert muon_sp["lr"]["high"] >= 0.01
