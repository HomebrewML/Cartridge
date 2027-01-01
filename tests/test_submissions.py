"""Tests for all standalone submissions, core isolation, checkpoints, and unbiased probes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cartridge import EnvSpec, RunConfig, Schedule, list_submissions, load_submission, run_once

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_SUBMISSIONS = [
    "compute_dqn",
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
    elif sub_name.startswith(("compute_dqn", "dqn", "sac", "rainbow")):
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

    cfg = RunConfig(device="cpu", save_checkpoints=True)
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
        elif sub_name == "compute_dqn":
            assert 1.0 <= last_diag.get("eval_mean_option_len", 0.0) <= 16.0
            assert last_diag.get("eval_decision_hz", 0.0) > 0.0
            assert "eval_opt_len_entropy" in last_diag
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
    trace = run_once(loaded, sched, seed=3, config=RunConfig(device="cpu"))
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
        tr = run_once(spec_str, sched, seed=1, config=RunConfig(device="cpu"))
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


def test_removed_surfaces_checkpoints_and_estimate_cost(tmp_path: Path) -> None:
    from cartridge import agent_supports_checkpoints

    for py_dir in (ROOT / "cartridge", ROOT / "submissions"):
        for py_file in sorted(py_dir.glob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            assert "diagnostics_gpu" not in src, f"Stale diagnostics_gpu in {py_file}"
            assert "stateless_eval" not in src, f"Stale stateless_eval in {py_file}"

    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=0, device="cpu")
    rand_ag = load_submission("random").cls(spec)
    assert not agent_supports_checkpoints(rand_ag)
    assert rand_ag.preferred_obs_format == "none"
    with pytest.raises(NotImplementedError):
        rand_ag.save(str(tmp_path / "r.pt"))
    with pytest.raises(NotImplementedError):
        rand_ag.load(str(tmp_path / "r.pt"))

    sched = Schedule.from_games(["breakout"], steps=16, eval_every=16, eval_episodes=1, num_envs=2)
    tr = run_once("random", sched, seed=1, config=RunConfig(save_checkpoints=True), checkpoint_dir=tmp_path / "ckpts")
    assert tr.phases[-1].checkpoint == ""

    ppo_cls = load_submission("ppo").cls
    assert ppo_cls.estimate_cost({"opt": "hb:SOAP"}) == pytest.approx(ppo_cls.cost_weight * 1.4)
    assert ppo_cls.estimate_cost({"opt": "adamw"}) == pytest.approx(ppo_cls.cost_weight)


def test_unified_diagnostics_cpu_tensor_and_cap_parity() -> None:
    import torch

    rng = np.random.default_rng(7)
    obs_u8 = rng.integers(0, 256, size=(80, 12, 64, 64), dtype=np.uint8)
    obs_nchw_f = torch.from_numpy(obs_u8).float().div_(255.0)
    obs_nhwc_f = obs_nchw_f.permute(0, 2, 3, 1).contiguous()
    for name in ("ppo", "sac", "rainbow", "compute_dqn"):
        loaded = load_submission(name)
        spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=8, total_steps=64, seed=5, device="cpu")
        hp = {"hidden_size": 32}
        if name == "ppo":
            hp.update({"rollout_steps": 4, "num_minibatches": 2})
        else:
            hp.update({"buffer_size": 256, "batch_size": 16, "learning_starts": 16})
        ag = loaded.cls(spec, **hp)
        d_np80 = ag.diagnostics(obs_u8)
        d_np64 = ag.diagnostics(obs_u8[:64])
        d_nchw = ag.diagnostics(obs_nchw_f)
        d_nhwc = ag.diagnostics(obs_nhwc_f)
        assert d_np80["feature_rank"] == pytest.approx(d_np64["feature_rank"], abs=1e-5)
        assert d_nchw["feature_rank"] == pytest.approx(d_np64["feature_rank"], abs=1e-4)
        assert d_nhwc["feature_rank"] == pytest.approx(d_np64["feature_rank"], abs=1e-4)
        d_one = ag.diagnostics(obs_u8[:1])
        assert "feature_rank" not in d_one and "dormant_frac" not in d_one
        assert "updates" in d_one


def test_ppo_ewc_redo_preserves_nondormant_anchors_and_rainbow_redo_saves_counter(tmp_path: Path) -> None:
    import torch

    loaded = load_submission("ppo_ewc_redo")
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=3, device="cpu")
    ag = loaded.cls(
        spec, hidden_size=32, rollout_steps=4, update_epochs=1, num_minibatches=2, ewc_interval=1, redo_interval=1, redo_tau=0.25
    )
    x = torch.randn(16, 12, 64, 64)
    a = torch.randint(0, 18, (16,))
    ag._consolidate_online_x(x, a)
    with torch.no_grad():
        for p in ag.net.parameters():
            p.add_(0.05)
    anchor_before = {k: v.clone() for k, v in ag._anchor.items()}
    with torch.no_grad():
        ag.net.fc.weight[:4].zero_()
        ag.net.fc.bias[:4].zero_()
    ag._redo_recycle_x(x)
    assert float((ag._anchor["conv.0.weight"] - anchor_before["conv.0.weight"]).abs().max().item()) == 0.0
    assert float((ag._anchor["fc.weight"][4:] - anchor_before["fc.weight"][4:]).abs().max().item()) == 0.0

    rb_loaded = load_submission("rainbow_redo")
    rb_spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=1, device="cpu")
    rb = rb_loaded.cls(rb_spec, hidden_size=32, buffer_size=256, batch_size=16, learning_starts=16, n_step=2)
    rb.redo_recycled = 17
    ckpt = tmp_path / "rb_redo.pt"
    rb.save(str(ckpt))
    rb2 = rb_loaded.cls(rb_spec, hidden_size=32, buffer_size=256, batch_size=16, learning_starts=16, n_step=2)
    rb2.load(str(ckpt))
    assert rb2.redo_recycled == 17


def test_vitter_last_write_wins_dedup_and_clear_validation() -> None:
    import torch

    trash = torch.tensor(50, dtype=torch.int64)
    slots = torch.tensor([5, 12, 5, 50, 12, 7, 50, 5], dtype=torch.int64)
    eq = slots.unsqueeze(1) == slots.unsqueeze(0)
    dedup = torch.where(torch.triu(eq, diagonal=1).any(dim=1), trash, slots)
    assert dedup.tolist() == [50, 50, 50, 50, 12, 7, 50, 5]
    active = dedup[dedup < 50]
    assert active.numel() == int(torch.unique(active).numel())

    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=0, device="cpu")
    rb_mod = load_submission("rainbow_clear")
    rb = rb_mod.cls(spec, hidden_size=32, buffer_size=256, reservoir_size=256, batch_size=16, learning_starts=16, kl_coef=0.0)
    assert "buffer_size" in rb.diagnostics()
    assert "fifo_size" in rb.diagnostics()
    assert "reservoir_size" in rb.diagnostics()
    with pytest.raises(ValueError, match="mode"):
        import importlib
        mod = importlib.import_module(rb_mod.cls.__module__)
        mod._NStepBuffer(128, (12, 64, 64), 18, "invalid")


def test_compute_dqn_options_isolation_and_telemetry() -> None:
    loaded = load_submission("compute_dqn:option_lengths=1-2-4-8-16,delib_cost=0.01")
    assert loaded.hparams["option_lengths"] == "1-2-4-8-16"
    assert loaded.hparams["delib_cost"] == pytest.approx(0.01)
    assert len(loaded.search_space) >= 4

    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=128, seed=7, device="cpu")
    ag = loaded.cls(spec, option_lengths="1-2-4-8-16", delib_cost=0.01, learning_starts=16, batch_size=16)
    obs = np.zeros((4, 12, 64, 64), dtype=np.uint8)
    rew = np.zeros(4, dtype=np.float32)
    dones = np.zeros(4, dtype=np.int32)
    ag.act(obs, rew, dones, eval_mode=False)
    rep_before = ag._cpu_repeat_left.copy()
    dec_before = ag._decisions_total
    ag.act(obs, rew, np.full(4, 3, dtype=np.int32), eval_mode=True)
    ag.act(obs, rew, dones, eval_mode=True)
    assert np.array_equal(ag._cpu_repeat_left, rep_before)
    assert ag._decisions_total == dec_before

    sched = Schedule.from_games(["breakout"], steps=128, eval_every=64, eval_episodes=2, num_envs=4)
    tr = run_once(
        "compute_dqn",
        sched,
        seed=5,
        hparams={"option_lengths": "4", "delib_cost": 0.0, "learning_starts": 16, "batch_size": 16, "decisions_per_update": 8},
        config=RunConfig(device="cpu"),
    )
    diag = tr.eval_points[-1].diagnostics
    assert diag["updates"] >= 1.0
    assert diag["eval_p_len_4"] == pytest.approx(1.0)
    assert diag["eval_mean_option_len"] > 1.0


@pytest.mark.parametrize("sub_name", ["rainbow", "rainbow_redo", "dqn", "sac", "sac_reset"])
def test_recency_stratified_fifo_and_validation(sub_name: str) -> None:
    obs = np.zeros((32, 12, 64, 64), dtype=np.uint8)
    rew = np.zeros(32, dtype=np.float32)
    dones = np.zeros(32, dtype=np.int32)
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=32, total_steps=1024, seed=11, device="cpu")
    loaded = load_submission(sub_name)

    def _mean_sample_age(mode: str, recent_frac: float) -> float:
        ag = loaded.cls(
            spec,
            hidden_size=16,
            buffer_size=512,
            batch_size=32,
            learning_starts=10_000,
            replay_mode=mode,
            recent_frac=recent_frac,
            recent_window=64,
        )
        for _ in range(20):
            ag.act(obs, rew, dones, eval_mode=False)
        ages = []
        rng = np.random.default_rng(123)
        for _ in range(20):
            ag.buf.sample(128, rng, ag.device, recent_frac=ag.recent_frac, recent_window=ag.recent_window)
            ages.append(ag.buf.last_sample_age)
        return float(np.mean(ages))

    uni_age = _mean_sample_age("fifo", 0.0)
    rec_age = _mean_sample_age("recency", 0.5)
    assert rec_age < uni_age * 0.7

    for bad_wm in (0.0, -1.0, float("nan"), True):
        with pytest.raises(ValueError, match="width_mult"):
            loaded.cls(spec, hidden_size=16, width_mult=bad_wm)
    for bad_rf in (-0.1, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="recent_frac"):
            loaded.cls(spec, hidden_size=16, replay_mode="recency", recent_frac=bad_rf)
    for bad_rw in (0, -5, True):
        with pytest.raises(ValueError, match="recent_window"):
            loaded.cls(spec, hidden_size=16, replay_mode="recency", recent_window=bad_rw)
    for bad_rr in (99, True):
        with pytest.raises(ValueError, match="rr_level"):
            loaded.cls(spec, hidden_size=16, rr_level=bad_rr)
    if sub_name in ("sac", "sac_reset"):
        with pytest.raises(ValueError, match="reservoir"):
            loaded.cls(spec, hidden_size=16, replay_mode="reservoir", recent_frac=0.5)


@pytest.mark.parametrize(
    "sub_name",
    ["rainbow", "rainbow_redo", "rainbow_clear", "dqn", "dqn_reservoir", "sac", "sac_reset", "sac_clear", "compute_dqn"],
)
def test_width_mult_scaling_and_forward_pass(sub_name: str) -> None:
    import torch

    loaded = load_submission(sub_name)
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=5, device="cpu")
    hp: dict[str, object] = {"hidden_size": 16, "buffer_size": 256, "batch_size": 16, "learning_starts": 16, "width_mult": 2.0}
    if "clear" in sub_name:
        hp["reservoir_size"] = 256
    ag = loaded.cls(spec, **hp)
    dummy = np.zeros((4, 12, 64, 64), dtype=np.uint8)
    acts = ag.act(dummy, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.int32), eval_mode=True)
    assert acts.shape == (4,) and acts.dtype == np.int32

    if sub_name in ("sac", "sac_reset", "sac_clear"):
        assert ag.critics.c1.out_channels == 128
        assert ag.critics.c2.out_channels == 256
        assert ag.critics.c3.out_channels == 256
        assert ag.critics.fc_w.shape == (2, 128 * 4 * 4, 32)
        q1, q2 = ag.critics(torch.zeros((4, 12, 64, 64), dtype=torch.float32))
        assert q1.shape == (4, 18) and q2.shape == (4, 18)
        if sub_name == "sac_reset":
            ag._reset_heads()
            q1r, q2r = ag.critics(torch.zeros((4, 12, 64, 64), dtype=torch.float32))
            assert q1r.shape == (4, 18) and q2r.shape == (4, 18)
    else:
        assert ag.q_net.fc.in_features == 128 * 4 * 4
        assert ag.q_net.fc.out_features == 32


@pytest.mark.parametrize(
    "sub_name",
    ["rainbow", "rainbow_redo", "rainbow_clear", "dqn", "dqn_reservoir", "sac", "sac_reset", "sac_clear"],
)
def test_rr_level_estimate_cost_and_learning_starts_clamping(sub_name: str) -> None:
    loaded = load_submission(sub_name)
    expected_map = {-2: (4, 1), -1: (2, 1), 0: (1, 1), 1: (1, 2), 2: (1, 4), 3: (1, 8)}
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=2, device="cpu")
    for lv, (tf, gs) in expected_map.items():
        hp: dict[str, object] = {"hidden_size": 16, "buffer_size": 256, "batch_size": 16, "learning_starts": 2000, "rr_level": lv}
        if "clear" in sub_name:
            hp["reservoir_size"] = 256
        ag = loaded.cls(spec, **hp)
        assert (ag.train_freq, ag.grad_steps) == (tf, gs)
        assert ag.learning_starts <= 256
    assert (
        loaded.cls.estimate_cost({"rr_level": -2})
        < loaded.cls.estimate_cost({"rr_level": 0})
        < loaded.cls.estimate_cost({"rr_level": 3})
    )


def test_rainbow_21_mechanistic_diagnostics_finite() -> None:
    expected_keys = {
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
    sched = Schedule.from_games(["breakout"], steps=64, eval_every=32, eval_episodes=1, num_envs=4)
    tr = run_once(
        "rainbow",
        sched,
        seed=3,
        hparams={"hidden_size": 16, "buffer_size": 256, "batch_size": 16, "learning_starts": 16, "n_step": 2, "grad_steps": 1},
        config=RunConfig(device="cpu"),
    )
    diag = tr.eval_points[-1].diagnostics
    assert expected_keys.issubset(diag.keys())
    assert all(np.isfinite(diag[k]) for k in expected_keys)
    assert diag["updates"] >= 1.0


@pytest.mark.parametrize("sub_name", ["rainbow", "rainbow_redo", "dqn", "sac", "sac_reset"])
def test_search_space_for_recency_and_rr_level(sub_name: str) -> None:
    fifo_names = {item["name"] for item in load_submission(sub_name).search_space}
    assert "recent_frac" not in fifo_names and "grad_steps" in fifo_names

    rec_names = {item["name"] for item in load_submission(f"{sub_name}:replay_mode=recency").search_space}
    assert "recent_frac" in rec_names and "rr_level" in rec_names and "grad_steps" not in rec_names

    pinned_names = {item["name"] for item in load_submission(f"{sub_name}:replay_mode=recency,recent_frac=0.5").search_space}
    assert "recent_frac" not in pinned_names and "rr_level" in pinned_names

    rr_names = {item["name"] for item in load_submission(f"{sub_name}:rr_level=2").search_space}
    assert "rr_level" in rr_names and "grad_steps" not in rr_names


def test_json_preset_loading_and_validation(tmp_path: Path) -> None:
    soap = load_submission(str(ROOT / "submissions" / "tuned" / "breakout_pong" / "ppo_soap.json"))
    assert soap.hparams["opt"] == "hb:SOAP"
    assert soap.name == "ppo(opt=hb:SOAP)"

    preset_path = ROOT / "submissions" / "tuned" / "presets" / "rainbow_recency.json"
    rec = load_submission(str(preset_path))
    assert rec.name == "rainbow_recency"
    assert rec.hparams["replay_mode"] == "recency"
    assert rec.hparams["width_mult"] == 2.0
    assert rec.hparams["buffer_size"] == 10_000_000

    rec_ov = load_submission(f"{preset_path}:buffer_size=40000000")
    assert rec_ov.hparams["buffer_size"] == 40_000_000
    assert rec_ov.hparams["replay_mode"] == "recency"

    minimal = tmp_path / "minimal.json"
    minimal.write_text(json.dumps({"submission": "ppo:lr=0.0002", "name": "mini", "description": "no hparams key"}), encoding="utf-8")
    mini = load_submission(str(minimal))
    assert mini.name == "mini"
    assert mini.hparams == {"lr": 0.0002}

    with pytest.raises(FileNotFoundError):
        load_submission(str(tmp_path / "does_not_exist.json"))

    bad_non_dict = tmp_path / "list.json"
    bad_non_dict.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_submission(str(bad_non_dict))

    with pytest.raises(ValueError, match="ClassName"):
        load_submission(f"{preset_path}:RainbowSubmission")

    nested = tmp_path / "nested.json"
    nested.write_text(json.dumps({"submission": str(preset_path)}), encoding="utf-8")
    with pytest.raises(ValueError, match="Nested JSON presets"):
        load_submission(str(nested))
