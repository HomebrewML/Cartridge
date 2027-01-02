"""Comprehensive CPU & CUDA bit-exact parity, compressed replay, unified batched eval, and multi-worker pool tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cartridge import (
    GAME_LIST,
    STATE_GAME_ID_OFFSET,
    AtariCEnv,
    AtariCUDAEnv,
    EnvSpec,
    Phase,
    RunConfig,
    Schedule,
    agent_supports_gpu,
    compute_gae_cpu,
    compute_gae_cuda,
    compute_vtrace_cpu,
    compute_vtrace_cuda,
    cuda_device_total_memory_gb,
    has_cuda_engine,
    load_submission,
    render_fifo_pairs_gpu,
    render_fifo_single_gpu,
    render_states_chw,
    render_states_gpu,
    replay_states_chw,
    replay_states_gpu,
    run_benchmark,
    run_once,
)
from cartridge.agent import Agent
from cartridge.runner import (
    _evaluate_all_batched,
    estimate_job_cost,
    resolve_workers,
    run_jobs_parallel,
)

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


class _CpuOnlyAgent(Agent):
    """Minimal CPU-only agent that does not override act_gpu."""

    def __init__(self, spec: EnvSpec) -> None:
        self.spec = spec

    def act(
        self,
        obs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        *,
        eval_mode: bool = False,
    ) -> np.ndarray:
        return np.zeros(obs.shape[0], dtype=np.int32)


class _DeterministicHashAgent(Agent):
    """Stateless deterministic policy driven purely by observation bytes (for exact eval parity tests)."""

    preferred_obs_format = "nchw_u8"

    def __init__(self, spec: EnvSpec) -> None:
        self.spec = spec

    def act(
        self,
        obs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        *,
        eval_mode: bool = False,
    ) -> np.ndarray:
        h = obs[:, 0, ::8, ::8].astype(np.int64).sum(axis=(1, 2))
        return (h % self.spec.num_actions).astype(np.int32)

    def act_gpu(
        self,
        obs_gpu: object,
        states_gpu: object,
        rewards_gpu: object,
        dones_gpu: object,
        *,
        eval_mode: bool = False,
        stream: int = 0,
    ) -> torch.Tensor:
        obs_t = torch.from_dlpack(obs_gpu)
        h = obs_t[:, 0, ::8, ::8].to(torch.int64).sum(dim=(1, 2))
        return (h % self.spec.num_actions).to(torch.int32)


def _sequential_eval_reference(agent: Agent, phase: Phase, *, num_envs: int, eval_episodes: int, seed: int) -> float:
    """Reference single-game sequential evaluator with exact pre-assigned per-env quotas."""
    quotas = np.zeros(num_envs, dtype=np.int32)
    base, rem = divmod(eval_episodes, num_envs)
    quotas[:] = base
    quotas[:rem] += 1
    with AtariCEnv(
        phase.game,
        num_envs=num_envs,
        frame_stack=4,
        frameskip=phase.frameskip,
        max_episode_steps=phase.max_episode_steps,
        max_steps_without_reward=phase.max_steps_without_reward,
        obs_mode=phase.obs_mode,
        reward_mode=phase.reward_mode,
        sticky=phase.sticky,
        variant_id=phase.variant_id,
        speed_scale=phase.speed_scale,
        seed_pool_size=phase.seed_pool_size,
        seed=seed,
    ) as env:
        env.eval_init(quotas)
        obs = env.observations
        rewards = env.rewards
        dones = np.full(num_envs, 3, dtype=np.int32)
        for _ in range(max(phase.max_episode_steps + 200, 3000) * (int(quotas.max()) + 2)):
            if env.eval_remaining() <= 0:
                break
            acts = agent.act(obs, rewards, dones, eval_mode=True)
            env.eval_step(acts)
            obs = env.observations
            rewards = env.rewards
            dones = env.boundaries
        sums, counts = env.eval_results()
        tot = int(np.sum(counts))
        return float(np.sum(sums) / tot) if tot > 0 else float("nan")


def test_agent_supports_gpu_structural_and_state_offset() -> None:
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=0, device="cpu")
    assert not agent_supports_gpu(_CpuOnlyAgent(spec))
    assert agent_supports_gpu(_DeterministicHashAgent(spec))
    assert STATE_GAME_ID_OFFSET == 32
    assert resolve_workers(0, "cpu", 10) == 1
    assert resolve_workers(0, "cuda:0", 10) >= 1
    assert resolve_workers(0, "cuda:0", 2) == 2
    assert resolve_workers(3, "cuda:0", 2) == 2


def test_render_modes_state_and_rgb_single_parity() -> None:
    rng = np.random.default_rng(123)
    n, fs = 8, 4
    with (
        AtariCEnv("breakout", num_envs=n, frame_stack=fs, render_mode="rgb_stack", seed=42) as e_full,
        AtariCEnv("breakout", num_envs=n, frame_stack=fs, render_mode="rgb_single", seed=42) as e_single,
        AtariCEnv("breakout", num_envs=n, frame_stack=fs, render_mode="state", seed=42) as e_state,
    ):
        assert e_full.observations.shape == (n, fs * 3, 64, 64)
        assert e_single.observations.shape == (n, 3, 64, 64)
        sn = e_state.state_nbytes
        assert e_state.states.shape == (n, sn)
        assert np.array_equal(e_full.states, e_single.states)
        assert np.array_equal(e_full.states, e_state.states)
        assert np.array_equal(e_full.observations[:, -3:], e_single.observations)

        ring = np.repeat(e_state.states[:, None, :], fs, axis=1)
        for _ in range(25):
            acts = rng.integers(0, 18, size=n, dtype=np.int32)
            o_full, r_full, t_full, tr_full, _ = e_full.step(acts)
            o_single, r_single, _, _, _ = e_single.step(acts)
            _, r_state, t_state, tr_state, _ = e_state.step(acts)
            assert np.array_equal(r_full, r_single)
            assert np.array_equal(r_full, r_state)
            assert np.array_equal(t_full, t_state)
            assert np.array_equal(tr_full, tr_state)
            assert np.array_equal(e_full.states, e_state.states)
            assert np.array_equal(o_full[:, -3:], o_single)
            for i in range(n):
                if e_state.boundaries[i] >= 2:
                    ring[i] = e_state.states[i]
                else:
                    ring[i, :-1] = ring[i, 1:]
                    ring[i, -1] = e_state.states[i]
            rendered = render_states_chw(ring.reshape(-1, sn), num_threads=2).reshape(n, fs * 3, 64, 64)
            assert np.array_equal(rendered, o_full)


def test_configure_envs_local_n_heterogeneous_frameskip_and_step_masked_parity() -> None:
    games = ["breakout", "pong", "space_invaders"]
    fskips = [2, 4, 6]
    max_eps = [40, 80, 120]
    per_n = 4
    total = len(games) * per_n
    rng = np.random.default_rng(7)
    with AtariCEnv("breakout", num_envs=total, frame_stack=4, seed=0) as env_het:
        gids = np.repeat(np.array([5, 11, 15], dtype=np.int32), per_n)
        oms = np.zeros(total, dtype=np.int32)
        rms = np.zeros(total, dtype=np.int32)
        stk = np.full(total, 0.25, dtype=np.float32)
        vids = np.zeros(total, dtype=np.int32)
        sps = np.ones(total, dtype=np.float32)
        pools = np.zeros(total, dtype=np.int32)
        seeds = np.repeat(np.array([101, 202, 303], dtype=np.uint64), per_n)
        fsk_arr = np.repeat(np.array(fskips, dtype=np.int32), per_n)
        mep_arr = np.repeat(np.array(max_eps, dtype=np.int32), per_n)
        mnr_arr = np.full(total, 400, dtype=np.int32)
        env_het.configure_envs(
            game_ids=gids,
            obs_modes=oms,
            reward_modes=rms,
            sticky_probs=stk,
            variant_ids=vids,
            speed_scales=sps,
            seed_pool_sizes=pools,
            seeds=seeds,
            local_n=per_n,
            frameskips=fsk_arr,
            max_episode_steps=mep_arr,
            max_steps_without_reward=mnr_arr,
        )

        singles = [
            AtariCEnv(
                g,
                num_envs=per_n,
                frame_stack=4,
                frameskip=fsk,
                max_episode_steps=mep,
                max_steps_without_reward=400,
                seed=int(sd),
            )
            for g, fsk, mep, sd in zip(games, fskips, max_eps, (101, 202, 303), strict=True)
        ]
        for gi, s_env in enumerate(singles):
            lo, hi = gi * per_n, (gi + 1) * per_n
            assert np.array_equal(env_het.states[lo:hi], s_env.states)
            assert np.array_equal(env_het.observations[lo:hi], s_env.observations)

        # Freeze the middle game (pong) via active_mask and confirm bit-exact match on active & frozen slices
        mask = np.ones(total, dtype=np.uint8)
        mask[per_n : 2 * per_n] = 0
        frozen_states = env_het.states[per_n : 2 * per_n].copy()
        frozen_obs = env_het.observations[per_n : 2 * per_n].copy()

        for _ in range(50):
            acts = rng.integers(0, 18, size=total, dtype=np.int32)
            env_het.step_masked(acts, mask)
            for gi, s_env in enumerate(singles):
                lo, hi = gi * per_n, (gi + 1) * per_n
                if gi == 1:
                    assert np.array_equal(env_het.states[lo:hi], frozen_states)
                    assert np.array_equal(env_het.observations[lo:hi], frozen_obs)
                else:
                    s_env.step(acts[lo:hi])
                    assert np.array_equal(env_het.states[lo:hi], s_env.states)
                    assert np.array_equal(env_het.observations[lo:hi], s_env.observations)
        for s_env in singles:
            s_env.close()


@pytest.mark.parametrize("game", GAME_LIST)
def test_replay_states_chw_bit_exact_all_17_games(game: str) -> None:
    """1-state + k-action deterministic replay must match live AtariCEnv obs & next_obs bit-for-bit."""
    rng = np.random.default_rng(hash(game) & 0xFFFFFFFF)
    fs = 4
    n_step = 3
    obs_mode = "partial" if game in ("breakout", "ms_pacman", "seaquest") else "full"
    variant_id = 1 if game in ("pong", "yars_revenge") else 0

    with AtariCEnv(game, num_envs=4, frame_stack=fs, obs_mode=obs_mode, variant_id=variant_id, sticky=0.25, seed=19) as env:
        t_len = 16
        states_hist = np.empty((t_len + 1, 4, env.state_nbytes), dtype=np.uint8)
        obs_hist = np.empty((t_len + 1, 4, fs * 3, 64, 64), dtype=np.uint8)
        resets_hist = np.zeros((t_len + 1, 4), dtype=np.uint8)
        acts_hist = np.empty((t_len, 4), dtype=np.int32)

        states_hist[0] = env.states
        obs_hist[0] = env.observations
        resets_hist[0] = 1
        for t in range(t_len):
            a = rng.integers(0, 18, size=4, dtype=np.int32)
            acts_hist[t] = a
            env.step(a)
            states_hist[t + 1] = env.states
            obs_hist[t + 1] = env.observations
            resets_hist[t + 1] = (env.boundaries >= 2).astype(np.uint8)

        start_states: list[np.ndarray] = []
        act_seqs: list[np.ndarray] = []
        pre_pads: list[int] = []
        ref_obs: list[np.ndarray] = []
        ref_next: list[np.ndarray] = []

        for t in (0, 1, 3, 6, 10):
            for e in range(4):
                back = 0
                t_start = t
                while back < fs - 1 and resets_hist[t_start, e] == 0:
                    t_start -= 1
                    back += 1
                pad = (fs - 1) - back
                steps_to_obs = back
                seq = np.zeros(fs - 1 + n_step, dtype=np.int32)
                for k in range(steps_to_obs):
                    seq[k] = acts_hist[t_start + k, e]
                for k in range(n_step):
                    seq[steps_to_obs + k] = acts_hist[t + k, e]
                start_states.append(states_hist[t_start, e])
                act_seqs.append(seq)
                pre_pads.append(pad)
                ref_obs.append(obs_hist[t, e])
                ref_next.append(obs_hist[t + n_step, e])

        replayed_obs, replayed_next = replay_states_chw(
            np.stack(start_states, axis=0),
            np.stack(act_seqs, axis=0),
            frame_stack=fs,
            n_step=n_step,
            pre_pads=np.array(pre_pads, dtype=np.uint8),
            num_threads=2,
        )
        assert np.array_equal(replayed_obs, np.stack(ref_obs, axis=0))
        assert np.array_equal(replayed_next, np.stack(ref_next, axis=0))


def test_compute_gae_and_vtrace_cpu_parity() -> None:
    rng = np.random.default_rng(77)
    t_len, n_envs = 32, 16
    rew = rng.normal(size=(t_len, n_envs)).astype(np.float32)
    val = rng.normal(size=(t_len, n_envs)).astype(np.float32)
    dones = (rng.random((t_len, n_envs)) < 0.1).astype(np.float32)
    next_val = rng.normal(size=(n_envs,)).astype(np.float32)
    next_done = (rng.random((n_envs,)) < 0.1).astype(np.float32)
    gamma, lam = 0.99, 0.95

    adv_c, ret_c = compute_gae_cpu(rew, val, dones, next_val, next_done, gamma=gamma, gae_lambda=lam)
    adv_ref = np.zeros_like(rew)
    last = np.zeros(n_envs, dtype=np.float32)
    for t in range(t_len - 1, -1, -1):
        nnt = (1.0 - next_done) if t == t_len - 1 else (1.0 - dones[t])
        nv = next_val if t == t_len - 1 else val[t + 1]
        delta = rew[t] + gamma * nv * nnt - val[t]
        last = delta + gamma * lam * nnt * last
        adv_ref[t] = last
    assert np.allclose(adv_c, adv_ref, atol=1e-5)
    assert np.allclose(ret_c, adv_ref + val, atol=1e-5)

    log_rhos = rng.normal(scale=0.5, size=(t_len, n_envs)).astype(np.float32)
    discounts = gamma * (1.0 - dones)
    vs_c, pg_c = compute_vtrace_cpu(log_rhos, discounts, rew, val, next_val, rho_bar=1.0, c_bar=1.0)
    rhos = np.exp(np.clip(log_rhos, -20.0, 20.0))
    c_rhos = np.minimum(rhos, 1.0)
    cs = np.minimum(rhos, 1.0)
    vs_ref = np.zeros_like(val)
    acc = np.zeros(n_envs, dtype=np.float32)
    for t in range(t_len - 1, -1, -1):
        vn = next_val if t == t_len - 1 else val[t + 1]
        delta = c_rhos[t] * (rew[t] + discounts[t] * vn - val[t])
        acc = delta + discounts[t] * cs[t] * acc
        vs_ref[t] = val[t] + acc
    vs_next = np.concatenate([vs_ref[1:], next_val[None, :]], axis=0)
    pg_ref = c_rhos * (rew + discounts * vs_next - val)
    assert np.allclose(vs_c, vs_ref, atol=1e-5)
    assert np.allclose(pg_c, pg_ref, atol=1e-5)


def test_batched_cpu_eval_matches_sequential_eval_exact_including_heterogeneous_frameskip() -> None:
    phases = (
        Phase("breakout", steps=64, frameskip=2, max_episode_steps=200),
        Phase("pong", steps=64, frameskip=4, max_episode_steps=400),
        Phase("space_invaders", steps=64, frameskip=6, max_episode_steps=300),
    )
    sched = Schedule(phases=phases, eval_games=phases, eval_episodes=4, num_envs=4, name="het_eval")
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=5, device="cpu")
    agent = _DeterministicHashAgent(spec)

    seq_scores: dict[str, float] = {}
    for gi, ph in enumerate(sched.eval_games):
        ev_seed = (10_005 * 1_000_003 + gi * 9_973 + 17) & 0x7FFFFFFF
        seq_scores[ph.key] = _sequential_eval_reference(agent, ph, num_envs=4, eval_episodes=4, seed=ev_seed)

    with AtariCEnv("breakout", num_envs=12, frame_stack=4, seed=0) as batch_env:
        ep = _evaluate_all_batched(
            agent,
            batch_env,
            sched,
            is_gpu=False,
            per_game_n=4,
            step=0,
            frames=0,
            phase_idx=0,
            active_key="breakout",
            eval_episodes=4,
            seed=10_005,
            sample_obs=np.zeros((2, 12, 64, 64), dtype=np.uint8),
        )
    assert ep.scores == pytest.approx(seq_scores, abs=1e-6)


def test_lpt_job_cost_ordering_via_class_cost_weight() -> None:
    def _cost(name: str, hparams: dict[str, object] | None = None) -> float:
        loaded = load_submission(name)
        hp = hparams or {}
        return estimate_job_cost(
            {
                "name": name,
                "submission": name,
                "cost_weight": float(loaded.cls.estimate_cost(hp)),
                "hparams": hp,
            }
        )

    c_rand = _cost("random")
    c_ppo = _cost("ppo")
    c_soap = _cost("ppo", {"opt": "hb:SOAP"})
    c_sac = _cost("sac_clear")
    c_rb = _cost("rainbow_clear")
    assert c_rand < c_ppo < c_soap
    assert c_ppo < c_sac
    assert c_ppo < c_rb


def test_vram_estimation_and_job_pool_packing() -> None:
    import math

    from cartridge.runner import JobPool, estimate_job_vram_gb

    rb_cls = load_submission("rainbow").cls
    v_small = rb_cls.estimate_vram_gb({"buffer_size": 50_000, "width_mult": 1.0})
    v_big = rb_cls.estimate_vram_gb({"buffer_size": 40_000_000, "width_mult": 2.0})
    assert v_big > v_small
    assert estimate_job_vram_gb({"submission": "rainbow", "vram_gb": 12.5, "hparams": {}}) == pytest.approx(12.5)
    assert estimate_job_vram_gb({"submission": "rainbow", "hparams": {"buffer_size": 50_000}}) == pytest.approx(v_small)
    assert Agent.estimate_vram_gb() == pytest.approx(1.5)

    gpu_pool = JobPool(max_workers=4, device="cuda:0", max_vram_gb=20.0)
    assert gpu_pool.available_slots(8.0) == 2
    assert gpu_pool.can_fit(26.0)
    assert gpu_pool.available_slots(26.0) == 1

    gpu_pool._dev_busy["cuda:0"] = 2
    gpu_pool._dev_vram_used["cuda:0"] = 16.0
    assert not gpu_pool.can_fit(8.0)
    assert gpu_pool.can_fit(4.0)
    assert gpu_pool.available_slots(8.0) == 0
    assert gpu_pool.available_slots(4.0) == 1

    cpu_pool = JobPool(max_workers=4, device="cpu")
    assert not math.isfinite(cpu_pool._dev_vram_budget["cpu"])
    assert cpu_pool.can_fit(100.0)
    assert cpu_pool.available_slots(100.0) == 4


def test_procedural_gen_eval_matches_training_pool_seeds() -> None:
    from cartridge.games import resolve_game_id
    from cartridge.runner import _build_eval_layout, _pool_seed

    sched = Schedule.load("procedural_gen")
    root_seed = 100
    train_pool_seeds = {
        ph.key: _pool_seed(root_seed, resolve_game_id(ph.game)) for ph in sched.phases if ph.seed_pool_size > 0
    }
    ood_seen: set[int] = set()
    for ckpt_idx in range(3):
        ev_seed = root_seed * 10_000 + ckpt_idx
        cfg_arrays, _, slices = _build_eval_layout(
            sched.eval_games, eval_episodes=8, per_game_n=8, seed=ev_seed, pool_seed_root=root_seed
        )
        for key, lo, _ in slices:
            if key in train_pool_seeds:
                assert int(cfg_arrays["seeds"][lo]) == train_pool_seeds[key]
            else:
                ood_seen.add(int(cfg_arrays["seeds"][lo]))
    assert len(ood_seen) == 6


def test_job_pool_inprocess_and_multiworker_parity(tmp_path: Path) -> None:
    sched = Schedule.from_games(["breakout"], rounds=1, steps=64, eval_every=64, eval_episodes=2, num_envs=4)
    cfg = RunConfig(device="cpu", resume=False)

    def _make_jobs(tag: str) -> list[dict[str, object]]:
        return [
            {
                "submission": "random",
                "name": "random",
                "seed": sd,
                "hparams": {},
                "cost_weight": 0.2,
                "schedule": sched.to_dict(),
                "config": {"device": "cpu", "resume": False, "workers": 1, "save_checkpoints": False},
                "out_path": str(tmp_path / f"{tag}_s{sd}.json"),
                "checkpoint_dir": None,
            }
            for sd in (1, 2)
        ]

    run_jobs_parallel(_make_jobs("inproc"), workers=1, device=cfg.device)
    run_jobs_parallel(_make_jobs("subproc"), workers=2, device=cfg.device)
    for sd in (1, 2):
        p1 = tmp_path / f"inproc_s{sd}.json"
        p2 = tmp_path / f"subproc_s{sd}.json"
        assert p1.is_file() and p2.is_file()
        assert p1.read_text().split('"wall_seconds"')[0] == p2.read_text().split('"wall_seconds"')[0]


@pytest.mark.parametrize("sub_name", ["dqn", "dqn_reservoir", "sac", "sac_clear", "sac_reset", "rainbow", "rainbow_clear", "rainbow_redo", "ppo_clear"])
def test_lazy_cpu_replay_buffers_unallocated_until_cpu_act(sub_name: str) -> None:
    loaded = load_submission(sub_name)
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=0, device="cpu")
    hp = {"hidden_size": 32}
    if sub_name == "ppo_clear":
        hp.update({"rollout_steps": 4, "num_minibatches": 2, "reservoir_size": 64})
    else:
        hp.update({"buffer_size": 128, "batch_size": 16, "learning_starts": 64})
        if "clear" in sub_name:
            hp["reservoir_size"] = 64
    ag = loaded.cls(spec, **hp)
    # Before any CPU act(), CPU pixel buffer must remain lazy (None).
    assert getattr(ag, "buf", None) is None
    obs = np.zeros((4, 12, 64, 64), dtype=np.uint8)
    rew = np.zeros(4, dtype=np.float32)
    dones = np.zeros(4, dtype=np.int32)
    ag.act(obs, rew, dones)
    assert getattr(ag, "buf", None) is not None


# =============================================================================
# CUDA Engine & End-to-End GPU Tests (automatically run on GPU hosts)
# =============================================================================


@pytest.mark.skipif(not has_cuda_engine(), reason="CUDA engine unavailable")
@pytest.mark.parametrize("game", GAME_LIST)
def test_cuda_cpu_bit_exact_all_17_games(game: str) -> None:
    """Single-source CUDA physics & shared-memory renderer must match pure-C11 CPU bit-for-bit on ALL 17 games."""
    rng = np.random.default_rng((hash(game) ^ 0x5A5A5A) & 0xFFFFFFFF)
    n, fs = 8, 4
    obs_mode = "partial" if game in ("breakout", "ms_pacman", "seaquest", "qbert") else "full"
    variant_id = 1 if game in ("pong", "yars_revenge", "centipede") else 0

    with (
        AtariCEnv(game, num_envs=n, frame_stack=fs, obs_mode=obs_mode, variant_id=variant_id, sticky=0.25, seed=31) as c_env,
        AtariCUDAEnv(
            game,
            num_envs=n,
            frame_stack=fs,
            obs_format="nchw_u8",
            obs_mode=obs_mode,
            variant_id=variant_id,
            sticky=0.25,
            seed=31,
            device="cuda:0",
        ) as g_env,
        AtariCUDAEnv(
            game,
            num_envs=n,
            frame_stack=fs,
            obs_format="nhwc_bf16",
            obs_mode=obs_mode,
            variant_id=variant_id,
            sticky=0.25,
            seed=31,
            device="cuda:0",
        ) as g_bf16,
    ):
        torch.cuda.synchronize()
        assert np.array_equal(c_env.states, torch.from_dlpack(g_env.states_gpu).cpu().numpy())
        assert np.array_equal(c_env.observations, torch.from_dlpack(g_env.observations_gpu).cpu().numpy())

        for _ in range(35):
            acts_np = rng.integers(0, 18, size=n, dtype=np.int32)
            acts_gpu = torch.from_numpy(acts_np).to("cuda:0")
            c_env.step(acts_np)
            g_env.step(acts_gpu)
            g_bf16.step(acts_gpu)
            torch.cuda.synchronize()

            g_states = torch.from_dlpack(g_env.states_gpu).cpu().numpy()
            g_obs = torch.from_dlpack(g_env.observations_gpu).cpu().numpy()
            g_rew = torch.from_dlpack(g_env.rewards_gpu).cpu().numpy()
            g_bnd = torch.from_dlpack(g_env.boundaries_gpu).cpu().numpy()
            assert np.array_equal(c_env.states, g_states), f"state bytes diverged on {game}"
            assert np.array_equal(c_env.rewards, g_rew), f"rewards diverged on {game}"
            assert np.array_equal(c_env.boundaries, g_bnd), f"boundaries diverged on {game}"
            assert np.array_equal(c_env.observations, g_obs), f"RGB pixels diverged on {game}"

        bf16_nchw = torch.from_dlpack(g_bf16.observations_gpu).permute(0, 3, 1, 2).float().cpu().numpy()
        ref_f32 = c_env.observations.astype(np.float32) * (1.0 / 255.0)
        assert np.max(np.abs(bf16_nchw - ref_f32)) < 5e-3


@pytest.mark.skipif(not has_cuda_engine(), reason="CUDA engine unavailable")
def test_cuda_restore_states_validation_and_heterogeneous_frameskip() -> None:
    with AtariCUDAEnv("breakout", num_envs=4, frame_stack=4, obs_format="nchw_u8", device="cuda:0") as env:
        snap = env.clone_states()
        # Corrupt game_id in slot 0 -> must raise ValueError cleanly (matching CPU)
        bad = bytearray(snap)
        bad[STATE_GAME_ID_OFFSET : STATE_GAME_ID_OFFSET + 4] = (999).to_bytes(4, "little", signed=True)
        with pytest.raises(ValueError):
            env.restore_states(bytes(bad))
        # Valid snapshot restores cleanly
        env.restore_states(snap)

    # Heterogeneous frameskip/max_episode_steps CPU vs CUDA bit-exactness
    per_n = 4
    total = 12
    gids = np.repeat(np.array([5, 11, 15], dtype=np.int32), per_n)
    oms = np.zeros(total, dtype=np.int32)
    rms = np.zeros(total, dtype=np.int32)
    stk = np.full(total, 0.25, dtype=np.float32)
    vids = np.zeros(total, dtype=np.int32)
    sps = np.ones(total, dtype=np.float32)
    pools = np.zeros(total, dtype=np.int32)
    seeds = np.repeat(np.array([11, 22, 33], dtype=np.uint64), per_n)
    fsk = np.repeat(np.array([2, 4, 6], dtype=np.int32), per_n)
    mep = np.repeat(np.array([30, 60, 90], dtype=np.int32), per_n)
    mnr = np.full(total, 400, dtype=np.int32)
    rng = np.random.default_rng(55)
    with (
        AtariCEnv("breakout", num_envs=total, frame_stack=4, seed=0) as c_env,
        AtariCUDAEnv("breakout", num_envs=total, frame_stack=4, obs_format="nchw_u8", device="cuda:0") as g_env,
    ):
        c_env.configure_envs(
            game_ids=gids, obs_modes=oms, reward_modes=rms, sticky_probs=stk, variant_ids=vids,
            speed_scales=sps, seed_pool_sizes=pools, seeds=seeds, local_n=per_n,
            frameskips=fsk, max_episode_steps=mep, max_steps_without_reward=mnr,
        )
        g_env.configure_envs(
            game_ids=gids, obs_modes=oms, reward_modes=rms, sticky_probs=stk, variant_ids=vids,
            speed_scales=sps, seed_pool_sizes=pools, seeds=seeds, local_n=per_n,
            frameskips=fsk, max_episode_steps=mep, max_steps_without_reward=mnr,
        )
        torch.cuda.synchronize()
        assert np.array_equal(c_env.states, torch.from_dlpack(g_env.states_gpu).cpu().numpy())
        for _ in range(40):
            acts = rng.integers(0, 18, size=total, dtype=np.int32)
            c_env.step(acts)
            g_env.step(torch.from_numpy(acts).to("cuda:0"))
            torch.cuda.synchronize()
            assert np.array_equal(c_env.states, torch.from_dlpack(g_env.states_gpu).cpu().numpy())
            assert np.array_equal(c_env.observations, torch.from_dlpack(g_env.observations_gpu).cpu().numpy())


@pytest.mark.skipif(not has_cuda_engine(), reason="CUDA engine unavailable")
def test_cuda_fifo_render_and_replay_parity() -> None:
    """Verify render_states_gpu, render_fifo_single_gpu, render_fifo_pairs_gpu, and replay_states_gpu bit-exactness."""
    rng = np.random.default_rng(999)
    n, fs, t_cap = 8, 4, 24
    ring_resets = torch.zeros((t_cap, n), dtype=torch.uint8, device="cuda:0")
    obs_ref = np.empty((t_cap, n, fs * 3, 64, 64), dtype=np.uint8)
    acts_hist = np.empty((t_cap, n), dtype=np.int32)

    with AtariCUDAEnv("breakout", num_envs=n, frame_stack=fs, obs_format="nchw_u8", sticky=0.25, seed=7) as env:
        ring_states = torch.empty((t_cap, n, env.state_nbytes), dtype=torch.uint8, device="cuda:0")
        torch.cuda.synchronize()
        ring_states[0].copy_(torch.from_dlpack(env.states_gpu))
        ring_resets[0].fill_(1)
        obs_ref[0] = torch.from_dlpack(env.observations_gpu).cpu().numpy()
        for t in range(1, t_cap):
            a_np = rng.integers(0, 18, size=n, dtype=np.int32)
            acts_hist[t - 1] = a_np
            env.step(torch.from_numpy(a_np).to("cuda:0"))
            torch.cuda.synchronize()
            ring_states[t].copy_(torch.from_dlpack(env.states_gpu))
            ring_resets[t].copy_((torch.from_dlpack(env.boundaries_gpu) >= 2).to(torch.uint8))
            obs_ref[t] = torch.from_dlpack(env.observations_gpu).cpu().numpy()

    t_idx = torch.tensor([0, 1, 2, 5, 10, 15, 20, 22], dtype=torch.int64, device="cuda:0")
    e_idx = torch.arange(n, dtype=torch.int64, device="cuda:0")
    out_single = torch.empty((n, fs * 3, 64, 64), dtype=torch.uint8, device="cuda:0")
    render_fifo_single_gpu(ring_states, ring_resets, t_idx, e_idx, out_single, frame_stack=fs, obs_format="nchw_u8")
    torch.cuda.synchronize()
    for b in range(n):
        assert np.array_equal(out_single[b].cpu().numpy(), obs_ref[int(t_idx[b]), b])

    steps_ahead = torch.tensor([1, 2, 3, 1, 3, 2, 1, 1], dtype=torch.int32, device="cuda:0")
    out_o = torch.empty((n, fs * 3, 64, 64), dtype=torch.uint8, device="cuda:0")
    out_no = torch.empty((n, fs * 3, 64, 64), dtype=torch.uint8, device="cuda:0")
    render_fifo_pairs_gpu(
        ring_states,
        ring_resets,
        t_idx,
        e_idx,
        out_o,
        out_no,
        steps_ahead_gpu=steps_ahead,
        frame_stack=fs,
        obs_format="nchw_u8",
    )
    torch.cuda.synchronize()
    for b in range(n):
        ti = int(t_idx[b])
        adv = int(steps_ahead[b])
        assert np.array_equal(out_o[b].cpu().numpy(), obs_ref[ti, b])
        assert np.array_equal(out_no[b].cpu().numpy(), obs_ref[(ti + adv) % t_cap, b])

    out_1f = torch.empty((n, 3, 64, 64), dtype=torch.uint8, device="cuda:0")
    render_states_gpu(ring_states[10], out_1f, obs_format="nchw_u8")
    torch.cuda.synchronize()
    assert np.array_equal(out_1f.cpu().numpy(), obs_ref[10, :, -3:])

    n_step = 3
    resets_cpu = ring_resets.cpu().numpy()
    starts, seqs, pads, ref_o, ref_no = [], [], [], [], []
    for t in (0, 2, 6, 12):
        for e in range(n):
            back, ts = 0, t
            while back < fs - 1 and resets_cpu[ts, e] == 0:
                ts -= 1
                back += 1
            seq = np.zeros(fs - 1 + n_step, dtype=np.int32)
            for k in range(back):
                seq[k] = acts_hist[ts + k, e]
            for k in range(n_step):
                seq[back + k] = acts_hist[t + k, e]
            starts.append(ring_states[ts, e])
            seqs.append(seq)
            pads.append((fs - 1) - back)
            ref_o.append(obs_ref[t, e])
            ref_no.append(obs_ref[t + n_step, e])

    st_t = torch.stack(starts, dim=0).contiguous()
    act_t = torch.from_numpy(np.stack(seqs, axis=0)).to("cuda:0")
    pad_t = torch.tensor(pads, dtype=torch.uint8, device="cuda:0")
    sort_perm = torch.argsort(st_t[:, STATE_GAME_ID_OFFSET])
    b_tot = st_t.shape[0]
    scratch = torch.empty((b_tot, 2 * fs, int(st_t.shape[1])), dtype=torch.uint8, device="cuda:0")
    ro = torch.empty((b_tot, fs * 3, 64, 64), dtype=torch.uint8, device="cuda:0")
    rno = torch.empty((b_tot, fs * 3, 64, 64), dtype=torch.uint8, device="cuda:0")
    replay_states_gpu(
        st_t,
        act_t,
        scratch,
        ro,
        rno,
        pre_pads_gpu=pad_t,
        sort_perm_gpu=sort_perm,
        frame_stack=fs,
        n_step=n_step,
        obs_format="nchw_u8",
    )
    torch.cuda.synchronize()
    assert np.array_equal(ro.cpu().numpy(), np.stack(ref_o, axis=0))
    assert np.array_equal(rno.cpu().numpy(), np.stack(ref_no, axis=0))


@pytest.mark.skipif(not has_cuda_engine(), reason="CUDA engine unavailable")
def test_cuda_gae_and_vtrace_parity() -> None:
    rng = np.random.default_rng(1234)
    t_len, n_envs = 64, 32
    rew = rng.normal(size=(t_len, n_envs)).astype(np.float32)
    val = rng.normal(size=(t_len, n_envs)).astype(np.float32)
    dones = (rng.random((t_len, n_envs)) < 0.08).astype(np.float32)
    nv = rng.normal(size=(n_envs,)).astype(np.float32)
    nd = (rng.random((n_envs,)) < 0.08).astype(np.float32)

    adv_cpu, ret_cpu = compute_gae_cpu(rew, val, dones, nv, nd, gamma=0.99, gae_lambda=0.95)
    adv_gpu = torch.empty((t_len, n_envs), dtype=torch.float32, device="cuda:0")
    ret_gpu = torch.empty((t_len, n_envs), dtype=torch.float32, device="cuda:0")
    compute_gae_cuda(
        torch.from_numpy(rew).to("cuda:0"),
        torch.from_numpy(val).to("cuda:0"),
        torch.from_numpy(dones).to("cuda:0"),
        torch.from_numpy(nv).to("cuda:0"),
        torch.from_numpy(nd).to("cuda:0"),
        adv_gpu,
        ret_gpu,
        gamma=0.99,
        gae_lambda=0.95,
    )
    torch.cuda.synchronize()
    assert np.allclose(adv_gpu.cpu().numpy(), adv_cpu, atol=1e-5)
    assert np.allclose(ret_gpu.cpu().numpy(), ret_cpu, atol=1e-5)

    log_rhos = rng.normal(scale=0.5, size=(t_len, n_envs)).astype(np.float32)
    discounts = 0.99 * (1.0 - dones)
    vs_cpu, pg_cpu = compute_vtrace_cpu(log_rhos, discounts, rew, val, nv, rho_bar=1.0, c_bar=1.0)
    vs_gpu = torch.empty((t_len, n_envs), dtype=torch.float32, device="cuda:0")
    pg_gpu = torch.empty((t_len, n_envs), dtype=torch.float32, device="cuda:0")
    compute_vtrace_cuda(
        torch.from_numpy(log_rhos).to("cuda:0"),
        torch.from_numpy(discounts).to("cuda:0"),
        torch.from_numpy(rew).to("cuda:0"),
        torch.from_numpy(val).to("cuda:0"),
        torch.from_numpy(nv).to("cuda:0"),
        vs_gpu,
        pg_gpu,
        rho_bar=1.0,
        c_bar=1.0,
    )
    torch.cuda.synchronize()
    assert np.allclose(vs_gpu.cpu().numpy(), vs_cpu, atol=1e-5)
    assert np.allclose(pg_gpu.cpu().numpy(), pg_cpu, atol=1e-5)


@pytest.mark.skipif(not has_cuda_engine(), reason="CUDA engine unavailable")
def test_cuda_batched_eval_matches_cpu_exact() -> None:
    phases = (
        Phase("breakout", steps=64, frameskip=2, max_episode_steps=200),
        Phase("pong", steps=64, frameskip=4, max_episode_steps=400),
        Phase("space_invaders", steps=64, frameskip=6, max_episode_steps=300),
    )
    sched = Schedule(phases=phases, eval_games=phases, eval_episodes=4, num_envs=4, name="het_cuda_eval")
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=4, total_steps=64, seed=5, device="cuda:0")
    agent = _DeterministicHashAgent(spec)

    with AtariCEnv("breakout", num_envs=12, frame_stack=4, seed=0) as eval_cpu:
        ep_cpu = _evaluate_all_batched(
            agent,
            eval_cpu,
            sched,
            is_gpu=False,
            per_game_n=4,
            step=0,
            frames=0,
            phase_idx=0,
            active_key="breakout",
            eval_episodes=4,
            seed=10_005,
            sample_obs=np.zeros((2, 12, 64, 64), dtype=np.uint8),
        )

    with AtariCUDAEnv("breakout", num_envs=12, frame_stack=4, obs_format="nchw_u8", device="cuda:0") as eval_gpu:
        sample = torch.zeros((2, 12, 64, 64), dtype=torch.uint8, device="cuda:0")
        ep_gpu = _evaluate_all_batched(
            agent,
            eval_gpu,
            sched,
            is_gpu=True,
            per_game_n=4,
            step=0,
            frames=0,
            phase_idx=0,
            active_key="breakout",
            eval_episodes=4,
            seed=10_005,
            sample_obs=sample,
            stream=0,
        )
    assert ep_gpu.scores == pytest.approx(ep_cpu.scores, abs=1e-6)


@pytest.mark.skipif(not has_cuda_engine(), reason="CUDA engine unavailable")
@pytest.mark.parametrize("sub_name", EXPECTED_SUBMISSIONS)
def test_all_submissions_run_gpu_fast_path(sub_name: str, tmp_path: Path) -> None:
    sched = Schedule.from_games(["breakout", "pong"], rounds=2, steps=128, eval_every=64, eval_episodes=2, num_envs=8)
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
        elif sub_name == "ppo_clear":
            fast_hp.update({"reservoir_size": 128, "replay_batch_size": 16, "reservoir_insert_per_update": 16})
        elif sub_name == "ppo_shrink_perturb":
            fast_hp.update({"sp_interval": 2})
    elif sub_name == "impala":
        fast_hp = {"hidden_size": 32, "rollout_steps": 4, "update_epochs": 2, "num_minibatches": 2}
    elif sub_name.startswith(("compute_dqn", "dqn", "sac", "rainbow")):
        fast_hp = {"hidden_size": 32, "buffer_size": 256, "batch_size": 16, "learning_starts": 16, "grad_steps": 1}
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

    cfg = RunConfig(device="cuda:0")
    trace = run_once(sub_name, sched, seed=3, hparams=fast_hp, config=cfg, out_path=tmp_path / f"{sub_name}.json")
    assert len(trace.phases) == 4
    assert len(trace.eval_points) >= 5
    for ep in trace.eval_points:
        assert set(ep.scores.keys()) == {"breakout", "pong"}
        assert all(np.isfinite(v) for v in ep.scores.values())
    if sub_name != "random":
        last_diag = trace.eval_points[-1].diagnostics
        assert last_diag.get("updates", 0.0) >= 1.0
        assert "dormant_frac" in last_diag and "feature_rank" in last_diag


@pytest.mark.skipif(not has_cuda_engine(), reason="CUDA engine unavailable")
def test_multi_worker_gpu_run_benchmark(tmp_path: Path) -> None:
    sched = Schedule.from_games(["breakout", "pong"], rounds=1, steps=128, eval_every=64, eval_episodes=2, num_envs=8)
    hp = {"hidden_size": 32, "rollout_steps": 4, "update_epochs": 1, "num_minibatches": 2}
    cfg = RunConfig(device="cuda:0", workers=2, resume=False)
    results = run_benchmark(["ppo"], sched, seeds=(1, 2), config=cfg, out_dir=tmp_path, hparams_map={"ppo": hp})
    assert "ppo" in results and len(results["ppo"]) == 2
    for tr in results["ppo"]:
        assert len(tr.phases) == 2
        assert tr.eval_points[-1].diagnostics.get("updates", 0.0) >= 1.0
        for ep in tr.eval_points:
            assert all(np.isfinite(v) for v in ep.scores.values())


@pytest.mark.skipif(not has_cuda_engine(), reason="CUDA engine unavailable")
def test_cuda_device_total_memory_gb() -> None:
    tot = cuda_device_total_memory_gb(0)
    assert tot > 1.0
    expected = float(torch.cuda.get_device_properties(0).total_memory) / float(1024**3)
    assert tot == pytest.approx(expected, rel=1e-2)
    assert cuda_device_total_memory_gb(-1) == 0.0
    assert cuda_device_total_memory_gb(999) == 0.0


@pytest.mark.skipif(not has_cuda_engine(), reason="CUDA engine unavailable")
def test_cuda_recency_stratified_fifo_and_21_diagnostics(tmp_path: Path) -> None:
    rb_loaded = load_submission("rainbow")
    spec = EnvSpec(obs_shape=(12, 64, 64), num_actions=18, num_envs=8, total_steps=560, seed=11, device="cuda:0")
    ag_uni = rb_loaded.cls(
        spec,
        buffer_size=512,
        batch_size=32,
        learning_starts=10_000,
        n_step=2,
        hidden_size=16,
        replay_mode="fifo",
        recent_frac=0.0,
    )
    ag_rec = rb_loaded.cls(
        spec,
        buffer_size=512,
        batch_size=32,
        learning_starts=10_000,
        n_step=2,
        hidden_size=16,
        replay_mode="recency",
        recent_frac=0.5,
        recent_window=64,
    )
    with AtariCUDAEnv("breakout", num_envs=8, frame_stack=4, obs_format=ag_uni.preferred_obs_format, device="cuda:0", seed=7) as env:
        for _ in range(70):
            acts_u = ag_uni.act_gpu(env.observations_gpu, env.states_gpu, env.rewards_gpu, env.boundaries_gpu)
            ag_rec.act_gpu(env.observations_gpu, env.states_gpu, env.rewards_gpu, env.boundaries_gpu)
            env.step(acts_u)
    assert ag_uni._gpu_buf is not None and ag_rec._gpu_buf is not None
    c_in, h_px, w_px = (int(v) for v in spec.obs_shape)
    obs_b = torch.empty((32, h_px, w_px, c_in), dtype=ag_uni._amp_dtype, device=ag_uni.device)
    nobs_b = torch.empty((32, h_px, w_px, c_in), dtype=ag_uni._amp_dtype, device=ag_uni.device)
    uni_ages: list[float] = []
    rec_ages: list[float] = []
    for _ in range(30):
        ag_uni._gpu_buf.sample_render(
            32,
            obs_b,
            nobs_b,
            obs_format=ag_uni.preferred_obs_format,
            stream=0,
            recent_frac=ag_uni.recent_frac,
            recent_window=ag_uni.recent_window,
        )
        assert ag_uni._gpu_buf.last_sample_age_t is not None
        uni_ages.append(float(ag_uni._gpu_buf.last_sample_age_t.item()))
        ag_rec._gpu_buf.sample_render(
            32,
            obs_b,
            nobs_b,
            obs_format=ag_rec.preferred_obs_format,
            stream=0,
            recent_frac=ag_rec.recent_frac,
            recent_window=ag_rec.recent_window,
        )
        assert ag_rec._gpu_buf.last_sample_age_t is not None
        rec_ages.append(float(ag_rec._gpu_buf.last_sample_age_t.item()))
    assert float(np.mean(rec_ages)) < float(np.mean(uni_ages)) * 0.75

    sched = Schedule.from_games(["breakout", "pong"], rounds=1, steps=128, eval_every=64, eval_episodes=2, num_envs=8)
    expected_21 = {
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
    cfg = RunConfig(device="cuda:0")
    for sub_name in ("rainbow", "rainbow_redo", "dqn", "sac", "sac_reset"):
        hp: dict[str, object] = {
            "replay_mode": "recency",
            "recent_frac": 0.5,
            "recent_window": 64,
            "buffer_size": 512,
            "batch_size": 32,
            "learning_starts": 32,
            "hidden_size": 32,
            "grad_steps": 1,
        }
        if sub_name in ("rainbow", "rainbow_redo"):
            hp["n_step"] = 2
        if sub_name == "rainbow_redo":
            hp["redo_interval"] = 2
        if sub_name == "sac_reset":
            hp["reset_interval"] = 2
        tr = run_once(sub_name, sched, seed=3, hparams=hp, config=cfg, out_path=tmp_path / f"rec_{sub_name}.json")
        diag = tr.eval_points[-1].diagnostics
        assert diag["updates"] >= 1.0
        assert np.isfinite(diag["sample_age_steps"]) and diag["sample_age_steps"] >= 0.0
        assert diag["buffer_fill_frac"] > 0.0
        if sub_name == "rainbow":
            assert expected_21.issubset(diag.keys())
            assert all(np.isfinite(diag[k]) for k in expected_21)
            assert diag["buf_num_games"] >= 2.0
            assert 0.0 < diag["buf_active_game_frac"] < 1.0
            assert diag["buf_game_entropy"] > 0.0


@pytest.mark.skipif(not has_cuda_engine(), reason="CUDA engine unavailable")
def test_cuda_width_mult_and_preset_end_to_end(tmp_path: Path) -> None:
    sched = Schedule.from_games(["breakout"], rounds=1, steps=96, eval_every=48, eval_episodes=2, num_envs=8)
    cfg = RunConfig(device="cuda:0")
    for sub_name in ("rainbow", "rainbow_clear", "sac", "sac_reset", "sac_clear", "dqn", "dqn_reservoir", "compute_dqn"):
        hp: dict[str, object] = {
            "width_mult": 2.0,
            "hidden_size": 16,
            "buffer_size": 256,
            "batch_size": 16,
            "learning_starts": 16,
        }
        if sub_name == "compute_dqn":
            hp["decisions_per_update"] = 8
        else:
            hp["rr_level"] = 0
        if "clear" in sub_name:
            hp["reservoir_size"] = 256
        if sub_name.startswith("rainbow"):
            hp["n_step"] = 2
        if sub_name == "sac_reset":
            hp["reset_interval"] = 2
        tr = run_once(sub_name, sched, seed=5, hparams=hp, config=cfg, out_path=tmp_path / f"wm_{sub_name}.json")
        assert tr.eval_points[-1].diagnostics["updates"] >= 1.0
        for ep in tr.eval_points:
            assert all(np.isfinite(v) for v in ep.scores.values())

    preset_spec = "submissions/tuned/presets/rainbow_recency.json:buffer_size=512,hidden_size=32,batch_size=32,learning_starts=32,rr_level=0"
    tr_p = run_once(preset_spec, sched, seed=5, config=cfg, out_path=tmp_path / "preset_gpu.json")
    assert tr_p.eval_points[-1].diagnostics["updates"] >= 1.0
    assert tr_p.hparams["replay_mode"] == "recency"
    assert tr_p.hparams["width_mult"] == 2.0
    for ep in tr_p.eval_points:
        assert all(np.isfinite(v) for v in ep.scores.values())
