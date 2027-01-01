"""Tests for the pure-C11 RGB Cartridge engine across all 17 games."""

from __future__ import annotations

import numpy as np
import pytest

from cartridge import GAME_LIST, NUM_ACTIONS, AtariCEnv
from cartridge.env import load_c_module


def test_all_17_games_step_and_render_rgb() -> None:
    rng = np.random.default_rng(0)
    for game in GAME_LIST:
        with AtariCEnv(game=game, num_envs=4, frame_stack=4, seed=42) as env:
            obs, _ = env.reset(seed=42)
            assert obs.shape == (4, 12, 64, 64)
            assert obs.dtype == np.uint8
            assert int(env.single_action_space.n) == NUM_ACTIONS
            for _ in range(15):
                acts = rng.integers(0, NUM_ACTIONS, size=4, dtype=np.int32)
                obs, rew, _term, _trunc, _ = env.step(acts)
                assert obs.shape == (4, 12, 64, 64)
                assert np.all(np.isfinite(rew))
            frame = env.render_rgb(0)
            assert frame.shape == (64, 64, 3)
            assert frame.dtype == np.uint8
            assert int(frame.max()) > 0


def test_determinism_and_state_clone_restore() -> None:
    rng = np.random.default_rng(7)
    actions = [rng.integers(0, NUM_ACTIONS, size=8, dtype=np.int32) for _ in range(30)]
    with AtariCEnv(game="breakout", num_envs=8, frame_stack=4, seed=123) as e1, AtariCEnv(
        game="breakout", num_envs=8, frame_stack=4, seed=123
    ) as e2:
        o1, _ = e1.reset(seed=123)
        o2, _ = e2.reset(seed=123)
        assert np.array_equal(o1, o2)
        for a in actions[:10]:
            e1.step(a)
            e2.step(a)
        snap = e1.clone_states()
        for a in actions[10:]:
            e1.step(a)
            e2.step(a)
        assert np.array_equal(e1.observations, e2.observations)
        assert np.array_equal(e1.ep_scores, e2.ep_scores)

        e1.restore_states(snap)
        e2.restore_states(snap)
        for a in actions[10:20]:
            e1.step(a)
            e2.step(a)
        assert np.array_equal(e1.observations, e2.observations)


def test_in_place_game_switch_and_reconfigure() -> None:
    with AtariCEnv(game="breakout", num_envs=8, frame_stack=4, seed=5) as env:
        o_bo, _ = env.reset(seed=5)
        f_bo = env.render_rgb(0).copy()
        assert o_bo.shape == (8, 12, 64, 64)

        # Visual theme shift alters pixels cleanly.
        env.configure(variant_id=1, speed_scale=1.25)
        env.reset(seed=5)
        f_v1 = env.render_rgb(0).copy()
        assert not np.array_equal(f_bo, f_v1)

        # POMDP circular fog alters rendered pixels cleanly.
        env.configure(variant_id=0, speed_scale=1.0, obs_mode="partial")
        env.reset(seed=5)
        f_pomdp = env.render_rgb(0).copy()
        assert not np.array_equal(f_bo, f_pomdp)

        # Hot-swap game to Pong without reallocating buffers.
        env.configure(obs_mode="full", variant_id=0)
        o_pong = env.switch_game("pong", seed=9)
        assert env.game_name == "pong"
        assert o_pong.shape == (8, 12, 64, 64)
        assert not np.array_equal(f_bo, env.render_rgb(0))


def test_pong_breakout_mspacman_episodes_finish_without_truncation() -> None:
    rng = np.random.default_rng(11)
    for game in ("breakout", "pong", "ms_pacman", "space_invaders"):
        with AtariCEnv(game=game, num_envs=16, frame_stack=4, seed=100) as env:
            env.reset(seed=100)
            finished = 0
            truncated = 0
            for _ in range(1800):
                env.step(rng.integers(0, NUM_ACTIONS, size=16, dtype=np.int32))
                finished += int(np.sum(env.boundaries == 2))
                truncated += int(np.sum(env.boundaries == 3))
                if finished >= 16:
                    break
            assert finished >= 8, f"{game} finished only {finished} episodes"
            assert truncated == 0, f"{game} had {truncated} unexpected truncations"


def test_zero_copy_external_buffer_protocol() -> None:
    n = 4
    buf = {
        "observations": np.zeros((n, 12, 64, 64), dtype=np.uint8),
        "actions": np.zeros(n, dtype=np.int32),
        "rewards": np.zeros(n, dtype=np.float32),
        "terminals": np.zeros(n, dtype=bool),
        "truncations": np.zeros(n, dtype=bool),
    }
    with AtariCEnv(game="breakout", num_envs=n, buf=buf, seed=0) as env:
        env.async_reset(seed=0)
        assert np.shares_memory(env.observations, buf["observations"])
        env.send(np.zeros(n, dtype=np.int32))
        obs, rew, term, trunc, infos, ids, masks = env.recv()
        assert obs.shape == (n, 12, 64, 64) and rew.shape == (n,) and term.shape == (n,) and trunc.shape == (n,)
        assert isinstance(infos, list) and ids.shape == (n,) and masks.shape == (n,)


def test_c11_gae_and_vtrace_kernels_match_reference() -> None:
    c = load_c_module()
    rng = np.random.default_rng(99)
    T, N = 12, 6
    rew = rng.standard_normal((T, N)).astype(np.float32)
    val = rng.standard_normal((T, N)).astype(np.float32)
    dones = (rng.random((T, N)) < 0.15).astype(np.float32)
    nval = rng.standard_normal(N).astype(np.float32)
    ndone = (rng.random(N) < 0.2).astype(np.float32)

    adv_c, ret_c = c.compute_gae(rew, val, dones, nval, ndone, 0.99, 0.95)
    adv_ref = np.zeros((T, N), dtype=np.float32)
    last = np.zeros(N, dtype=np.float32)
    for t in range(T - 1, -1, -1):
        nt = 1.0 - (ndone if t == T - 1 else dones[t])
        nv = nval if t == T - 1 else val[t + 1]
        delta = rew[t] + 0.99 * nv * nt - val[t]
        last = delta + 0.99 * 0.95 * nt * last
        adv_ref[t] = last
    assert np.allclose(adv_c, adv_ref, atol=1e-5)
    assert np.allclose(ret_c, adv_ref + val, atol=1e-5)

    lrho = rng.uniform(-1.0, 1.0, size=(T, N)).astype(np.float32)
    disc = (0.99 * (1.0 - dones)).astype(np.float32)
    vs_c, pg_c = c.compute_vtrace(lrho, disc, rew, val, nval, 1.0, 1.0)
    assert vs_c.shape == (T, N) and pg_c.shape == (T, N)
    assert np.all(np.isfinite(vs_c)) and np.all(np.isfinite(pg_c))


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        AtariCEnv(game="not_a_real_game", num_envs=2)
    with pytest.raises(ValueError):
        AtariCEnv(game="breakout", num_envs=2, frame_stack=0)
    with pytest.raises(ValueError):
        AtariCEnv(game="breakout", num_envs=2, obs_mode="unknown")
    with pytest.raises(ValueError):
        AtariCEnv(game="breakout", num_envs=2, sticky=-0.1)
    with pytest.raises(ValueError):
        AtariCEnv(game="breakout", num_envs=2, sticky=1.5)
    with pytest.raises(ValueError):
        AtariCEnv(game="breakout", num_envs=2, speed_scale=0.0)
    with pytest.raises(ValueError):
        AtariCEnv(game="breakout", num_envs=2, frameskip=0)
    with pytest.raises(ValueError):
        AtariCEnv(game="breakout", num_envs=2, seed_pool_size=-1)
    with AtariCEnv(game="breakout", num_envs=2) as env:
        with pytest.raises(ValueError):
            env.configure(sticky=2.0)
        with pytest.raises(ValueError):
            env.configure(speed_scale=-1.0)


def test_restore_states_syncs_metadata_and_rejects_corrupt_buffer() -> None:
    with AtariCEnv(game="breakout", num_envs=4, obs_mode="partial", variant_id=1, sticky=0.5, seed=7) as env:
        env.reset(seed=7)
        snap = env.clone_states()

        env.configure(obs_mode="full", variant_id=0, sticky=0.0)
        env.switch_game("pong", seed=11)
        assert env.game_name == "pong" and env.obs_mode == "full" and env.variant_id == 0

        env.restore_states(snap)
        assert env.game_name == "breakout"
        assert env.obs_mode == "partial"
        assert env.variant_id == 1
        assert env.sticky == pytest.approx(0.5)

        bad = bytes([0xFF]) * len(snap)
        with pytest.raises(ValueError, match="corrupt state buffer"):
            env.restore_states(bad)


def test_zero_copy_external_buffer_rejects_silent_copy() -> None:
    n = 4
    base = {
        "observations": np.zeros((n, 12, 64, 64), dtype=np.uint8),
        "actions": np.zeros(n, dtype=np.int32),
        "rewards": np.zeros(n, dtype=np.float32),
        "terminals": np.zeros(n, dtype=bool),
        "truncations": np.zeros(n, dtype=bool),
    }
    wrong_dtype = {**base, "rewards": np.zeros(n, dtype=np.float64)}
    with pytest.raises(ValueError, match="dtype"):
        AtariCEnv(game="breakout", num_envs=n, buf=wrong_dtype)

    non_contig = {**base, "actions": np.zeros(n * 2, dtype=np.int32)[::2]}
    with pytest.raises(ValueError, match="C-contiguous"):
        AtariCEnv(game="breakout", num_envs=n, buf=non_contig)

    wrong_shape = {**base, "rewards": np.zeros(n + 1, dtype=np.float32)}
    with pytest.raises(ValueError, match="shape"):
        AtariCEnv(game="breakout", num_envs=n, buf=wrong_shape)


def test_non_sticky_speed_scale_drain_episodes_and_validation() -> None:
    from cartridge.games import resolve_game_id

    with pytest.raises(TypeError):
        resolve_game_id(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AtariCEnv(game="breakout", num_envs=2, variant_id=2)
    with pytest.raises(ValueError):
        AtariCEnv(game="breakout", num_envs=2, speed_scale=10.0)

    # variant_id=1 must never make speed_scale=1.25 sticky across clone/restore/configure(variant_id=0).
    with (
        AtariCEnv(game="breakout", num_envs=4, variant_id=1, speed_scale=1.0, sticky=0.0, seed=17) as e_v1,
        AtariCEnv(game="breakout", num_envs=4, variant_id=0, speed_scale=1.0, sticky=0.0, seed=17) as e_ref,
    ):
        assert e_v1.speed_scale == pytest.approx(1.0)
        snap = e_v1.clone_states()
        e_v1.restore_states(snap)
        assert e_v1.speed_scale == pytest.approx(1.0)
        e_v1.configure(variant_id=0)
        e_v1.reset(seed=17)
        e_ref.reset(seed=17)
        acts = np.full(4, 2, dtype=np.int32)
        for _ in range(15):
            e_v1.step(acts)
            e_ref.step(acts)
            assert np.array_equal(e_v1.states, e_ref.states)

    # Unified step(active_mask=...) + drain_episodes() parity.
    with AtariCEnv(game="breakout", num_envs=4, max_episode_steps=5, seed=3) as env:
        env.reset(seed=3)
        mask = np.array([1, 1, 0, 0], dtype=np.uint8)
        for _ in range(6):
            env.step(np.zeros(4, dtype=np.int32), active_mask=mask)
        scores, envs = env.drain_episodes()
        assert scores.dtype == np.float32 and envs.dtype == np.int32
        assert scores.size == 2 and set(envs.tolist()) == {0, 1}
        scores2, envs2 = env.drain_episodes()
        assert scores2.size == 0 and envs2.size == 0

        # configure() updates frameskip/horizon in-place for multi-phase continual schedules.
        env.configure(frameskip=2, max_episode_steps=3)
        assert env.frameskip == 2 and env.max_episode_steps == 3
        env.switch_game("pong", seed=9)
        for _ in range(3):
            env.step(np.zeros(4, dtype=np.int32))
        s3, e3 = env.drain_episodes()
        assert s3.size == 4 and set(e3.tolist()) == {0, 1, 2, 3}
