"""Zero-copy vectorized pure-C11 visual Atari environment with PufferLib-compatible buffer protocol."""

from __future__ import annotations

import importlib
import math
from typing import Any, Self

import gymnasium
import numpy as np

from cartridge.games import GAME_SPECS, resolve_game_id

OBS_MODE_MAP: dict[str, int] = {"full": 0, "partial": 1}
OBS_MODE_REV: dict[int, str] = {v: k for k, v in OBS_MODE_MAP.items()}
REWARD_MODE_MAP: dict[str, int] = {"dense": 0, "episodic": 1}
REWARD_MODE_REV: dict[int, str] = {v: k for k, v in REWARD_MODE_MAP.items()}
RENDER_MODE_MAP: dict[str, int] = {"rgb_stack": 0, "rgb_single": 1, "state": 2}
NUM_ACTIONS: int = 18

_C_MOD: Any = None


def _require_int_not_bool(val: object, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an int (not bool), got {type(val).__name__}: {val!r}")
    return int(val)


def _validate_configure_args(
    *,
    obs_mode: str | None = None,
    reward_mode: str | None = None,
    sticky: float | None = None,
    variant_id: int | None = None,
    speed_scale: float | None = None,
    seed_pool_size: int | None = None,
) -> None:
    if obs_mode is not None and obs_mode not in OBS_MODE_MAP:
        raise ValueError(f"Unknown obs_mode={obs_mode!r}; expected {sorted(OBS_MODE_MAP)}")
    if reward_mode is not None and reward_mode not in REWARD_MODE_MAP:
        raise ValueError(f"Unknown reward_mode={reward_mode!r}; expected {sorted(REWARD_MODE_MAP)}")
    if sticky is not None:
        if isinstance(sticky, bool):
            raise TypeError(f"sticky must be finite in [0.0, 1.0], got bool {sticky!r}")
        sv = float(sticky)
        if not (math.isfinite(sv) and 0.0 <= sv <= 1.0):
            raise ValueError(f"sticky must be finite in [0.0, 1.0], got {sticky}")
    if variant_id is not None:
        vid = _require_int_not_bool(variant_id, "variant_id")
        if vid not in (0, 1):
            raise ValueError(f"variant_id must be 0 or 1, got {variant_id}")
    if speed_scale is not None:
        if isinstance(speed_scale, bool):
            raise TypeError(f"speed_scale must be finite in [0.25, 4.0], got bool {speed_scale!r}")
        sp = float(speed_scale)
        if not (math.isfinite(sp) and 0.25 <= sp <= 4.0):
            raise ValueError(f"speed_scale must be finite in [0.25, 4.0], got {speed_scale}")
    if seed_pool_size is not None and _require_int_not_bool(seed_pool_size, "seed_pool_size") < 0:
        raise ValueError(f"seed_pool_size must be >= 0, got {seed_pool_size}")


def _validate_env_args(
    *,
    obs_mode: str,
    reward_mode: str,
    num_envs: int,
    frameskip: int,
    frame_stack: int,
    sticky: float,
    variant_id: int,
    speed_scale: float,
    seed_pool_size: int,
    max_episode_steps: int,
    max_steps_without_reward: int,
) -> None:
    _validate_configure_args(
        obs_mode=obs_mode,
        reward_mode=reward_mode,
        sticky=sticky,
        variant_id=variant_id,
        speed_scale=speed_scale,
        seed_pool_size=seed_pool_size,
    )
    if _require_int_not_bool(num_envs, "num_envs") < 1:
        raise ValueError("num_envs must be >= 1")
    if _require_int_not_bool(frameskip, "frameskip") < 1:
        raise ValueError(f"frameskip must be >= 1, got {frameskip}")
    fs = _require_int_not_bool(frame_stack, "frame_stack")
    if fs < 1 or fs > 16:
        raise ValueError(f"frame_stack must be in [1, 16], got {frame_stack}")
    if _require_int_not_bool(max_episode_steps, "max_episode_steps") < 1:
        raise ValueError(f"max_episode_steps must be >= 1, got {max_episode_steps}")
    if _require_int_not_bool(max_steps_without_reward, "max_steps_without_reward") < 1:
        raise ValueError(f"max_steps_without_reward must be >= 1, got {max_steps_without_reward}")


def _require_shared_buffer(
    buf: dict[str, np.ndarray],
    key: str,
    expected_shape: tuple[int, ...],
    allowed_dtypes: tuple[np.dtype[Any], ...],
) -> np.ndarray:
    """Validate an external PufferLib-style buffer strictly without silently copying it."""
    if key not in buf:
        raise ValueError(f"External buffer dict missing required key {key!r}")
    arr = buf[key]
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"External buffer {key!r} must be a NumPy ndarray, got {type(arr).__name__}")
    if arr.shape != expected_shape:
        raise ValueError(f"External buffer {key!r} has shape {arr.shape}, expected {expected_shape}")
    if arr.dtype not in allowed_dtypes:
        names = "/".join(str(d) for d in allowed_dtypes)
        raise ValueError(f"External buffer {key!r} has dtype {arr.dtype}, expected {names}")
    if not arr.flags.c_contiguous:
        raise ValueError(f"External buffer {key!r} must be C-contiguous for zero-copy sharing")
    return arr


def load_c_module() -> Any:
    """Import the compiled pure-C11 `cartridge._atari_c` extension."""
    global _C_MOD
    if _C_MOD is None:
        _C_MOD = importlib.import_module("cartridge._atari_c")
    return _C_MOD


STATE_GAME_ID_OFFSET: int = int(load_c_module().state_game_id_offset())


def render_states_chw(states: np.ndarray, *, num_threads: int = 1) -> np.ndarray:
    """Render `(B, state_nbytes)` uint8 `AtariEnvState` bytes to `(B, 3, 64, 64)` uint8 CHW."""
    c = load_c_module()
    st = np.ascontiguousarray(states, dtype=np.uint8)
    return np.asarray(c.render_states_chw(st, int(num_threads)), dtype=np.uint8)


def replay_states_chw(
    start_states: np.ndarray,
    actions: np.ndarray,
    *,
    pre_pads: np.ndarray | None = None,
    frame_stack: int = 4,
    n_step: int = 1,
    num_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically replay `(B, state_nbytes)` + `(B, fs-1+n_step)` actions to `(obs, next_obs)` CHW."""
    c = load_c_module()
    st = np.ascontiguousarray(start_states, dtype=np.uint8)
    acts = np.ascontiguousarray(actions, dtype=np.int32)
    pads = None if pre_pads is None else np.ascontiguousarray(pre_pads, dtype=np.uint8)
    obs, next_obs = c.replay_states_chw(st, acts, pads, int(frame_stack), int(n_step), int(num_threads))
    return np.asarray(obs, dtype=np.uint8), np.asarray(next_obs, dtype=np.uint8)


def compute_gae_cpu(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_value: np.ndarray,
    next_done: np.ndarray,
    *,
    gamma: float,
    gae_lambda: float,
    num_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact GAE advantages and returns in pure C11 (GIL released)."""
    c = load_c_module()
    adv, ret = c.compute_gae(
        np.ascontiguousarray(rewards, dtype=np.float32),
        np.ascontiguousarray(values, dtype=np.float32),
        np.ascontiguousarray(dones, dtype=np.float32),
        np.ascontiguousarray(next_value, dtype=np.float32),
        np.ascontiguousarray(next_done, dtype=np.float32),
        float(gamma),
        float(gae_lambda),
        int(num_threads),
    )
    return np.asarray(adv, dtype=np.float32), np.asarray(ret, dtype=np.float32)


def compute_vtrace_cpu(
    log_rhos: np.ndarray,
    discounts: np.ndarray,
    rewards: np.ndarray,
    values: np.ndarray,
    bootstrap_value: np.ndarray,
    *,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
    num_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact IMPALA V-trace targets and advantages in pure C11 (GIL released)."""
    c = load_c_module()
    vs, pg = c.compute_vtrace(
        np.ascontiguousarray(log_rhos, dtype=np.float32),
        np.ascontiguousarray(discounts, dtype=np.float32),
        np.ascontiguousarray(rewards, dtype=np.float32),
        np.ascontiguousarray(values, dtype=np.float32),
        np.ascontiguousarray(bootstrap_value, dtype=np.float32),
        float(rho_bar),
        float(c_bar),
        int(num_threads),
    )
    return np.asarray(vs, dtype=np.float32), np.asarray(pg, dtype=np.float32)


class AtariCEnv:
    """Zero-copy vectorized RGB Atari-in-C environment supporting in-place game and dynamics shifts."""

    emulated: bool = False
    done: bool = False

    def __init__(
        self,
        game: str | int = "breakout",
        num_envs: int = 64,
        frameskip: int = 4,
        frame_stack: int = 4,
        obs_mode: str = "full",
        reward_mode: str = "dense",
        sticky: float = 0.25,
        seed_pool_size: int = 0,
        variant_id: int = 0,
        speed_scale: float = 1.0,
        max_steps_without_reward: int = 4500,
        max_episode_steps: int = 2500,
        num_threads: int = 1,
        buf: dict[str, np.ndarray] | None = None,
        seed: int = 0,
        render_mode: str = "rgb_stack",
    ) -> None:
        self._handle: Any = None
        if render_mode not in RENDER_MODE_MAP:
            raise ValueError(f"Unknown render_mode={render_mode!r}; expected {sorted(RENDER_MODE_MAP)}")
        _validate_env_args(
            obs_mode=obs_mode,
            reward_mode=reward_mode,
            num_envs=num_envs,
            frameskip=frameskip,
            frame_stack=frame_stack,
            sticky=sticky,
            variant_id=variant_id,
            speed_scale=speed_scale,
            seed_pool_size=seed_pool_size,
            max_episode_steps=max_episode_steps,
            max_steps_without_reward=max_steps_without_reward,
        )
        if _require_int_not_bool(num_threads, "num_threads") < 1:
            raise ValueError(f"num_threads must be >= 1, got {num_threads}")

        self._c = load_c_module()
        self.rgb_shape = tuple(int(x) for x in self._c.rgb_shape())
        self.frame_stack = int(frame_stack)
        self.game_id = resolve_game_id(game)
        self.game_name = GAME_SPECS[self.game_id].name
        self.num_envs_int = int(num_envs)
        self.frameskip = int(frameskip)
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.sticky = float(sticky)
        self.seed_pool_size = int(seed_pool_size)
        self.variant_id = int(variant_id)
        self.speed_scale = float(speed_scale)
        self.max_steps_without_reward = int(max_steps_without_reward)
        self.max_episode_steps = int(max_episode_steps)
        self.num_threads = int(num_threads)
        self.render_mode = render_mode
        self.state_nbytes = int(self._c.state_nbytes())

        if render_mode == "rgb_stack":
            self.obs_shape: tuple[int, ...] = (
                self.frame_stack * self.rgb_shape[2],
                self.rgb_shape[0],
                self.rgb_shape[1],
            )
        elif render_mode == "rgb_single":
            self.obs_shape = (self.rgb_shape[2], self.rgb_shape[0], self.rgb_shape[1])
        else:
            self.obs_shape = (self.state_nbytes,)
        obs_buf_shape = (self.num_envs_int, 1) if render_mode == "state" else (self.num_envs_int, *self.obs_shape)
        self.single_observation_space = gymnasium.spaces.Box(
            low=0, high=255, shape=self.obs_shape, dtype=np.uint8
        )
        self.single_action_space = gymnasium.spaces.Discrete(NUM_ACTIONS)
        self.num_agents = self.num_envs_int
        self.observation_space = gymnasium.vector.utils.batch_space(self.single_observation_space, self.num_agents)
        self.action_space = gymnasium.vector.utils.batch_space(self.single_action_space, self.num_agents)
        self.agent_ids = np.arange(self.num_agents, dtype=np.int32)
        self.infos: list[dict[str, Any]] = []

        if buf is None:
            self.observations = np.zeros(obs_buf_shape, dtype=np.uint8)
            self.actions = np.zeros(self.num_agents, dtype=np.int32)
            self.rewards = np.zeros(self.num_agents, dtype=np.float32)
            self.terminals = np.zeros(self.num_agents, dtype=bool)
            self.truncations = np.zeros(self.num_agents, dtype=bool)
            self.masks = np.ones(self.num_agents, dtype=bool)
        else:
            bool_u8 = (np.dtype(bool), np.dtype(np.uint8))
            self.observations = _require_shared_buffer(buf, "observations", obs_buf_shape, (np.dtype(np.uint8),))
            self.actions = _require_shared_buffer(buf, "actions", (self.num_agents,), (np.dtype(np.int32),))
            self.rewards = _require_shared_buffer(buf, "rewards", (self.num_agents,), (np.dtype(np.float32),))
            self.terminals = _require_shared_buffer(buf, "terminals", (self.num_agents,), bool_u8)
            self.truncations = _require_shared_buffer(buf, "truncations", (self.num_agents,), bool_u8)
            self.masks = (
                _require_shared_buffer(buf, "masks", (self.num_agents,), bool_u8)
                if "masks" in buf
                else np.ones(self.num_agents, dtype=bool)
            )

        self.raw_rewards = np.zeros(self.num_agents, dtype=np.float32)
        self.boundaries = np.zeros(self.num_agents, dtype=np.int32)
        self.ep_scores = np.zeros(self.num_agents, dtype=np.float32)
        self.ep_lengths = np.zeros(self.num_agents, dtype=np.int32)
        self.ep_nums = np.zeros(self.num_agents, dtype=np.int32)

        self._handle = self._c.vec_init(
            self.observations,
            self.actions,
            self.rewards,
            self.raw_rewards,
            self.terminals,
            self.truncations,
            self.boundaries,
            self.ep_scores,
            self.ep_lengths,
            self.ep_nums,
            self.num_agents,
            self.game_id,
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            frameskip=self.frameskip,
            obs_mode=OBS_MODE_MAP[self.obs_mode],
            reward_mode=REWARD_MODE_MAP[self.reward_mode],
            sticky_prob=self.sticky,
            max_steps_without_reward=self.max_steps_without_reward,
            max_episode_steps=self.max_episode_steps,
            num_threads=self.num_threads,
            seed_pool_size=self.seed_pool_size,
            variant_id=self.variant_id,
            speed_scale=self.speed_scale,
            frame_stack=self.frame_stack,
            render_mode=RENDER_MODE_MAP[self.render_mode],
        )
        self.states: np.ndarray = np.asarray(self._c.vec_states_view(self._handle), dtype=np.uint8)
        self.tick = 0

    def configure(
        self,
        *,
        obs_mode: str | None = None,
        reward_mode: str | None = None,
        sticky: float | None = None,
        variant_id: int | None = None,
        speed_scale: float | None = None,
        seed_pool_size: int | None = None,
        frameskip: int | None = None,
        max_episode_steps: int | None = None,
        max_steps_without_reward: int | None = None,
    ) -> None:
        """Update environment dynamics, palette, POMDP fog, seed pool, or timing in-place."""
        _validate_configure_args(
            obs_mode=obs_mode,
            reward_mode=reward_mode,
            sticky=sticky,
            variant_id=variant_id,
            speed_scale=speed_scale,
            seed_pool_size=seed_pool_size,
        )
        new_obs_mode = self.obs_mode if obs_mode is None else obs_mode
        new_rew_mode = self.reward_mode if reward_mode is None else reward_mode
        new_sticky = self.sticky if sticky is None else float(sticky)
        new_var = self.variant_id if variant_id is None else int(variant_id)
        new_speed = self.speed_scale if speed_scale is None else float(speed_scale)
        new_pool = self.seed_pool_size if seed_pool_size is None else int(seed_pool_size)
        new_fsk = -1 if frameskip is None else _require_int_not_bool(frameskip, "frameskip")
        new_mep = -1 if max_episode_steps is None else _require_int_not_bool(max_episode_steps, "max_episode_steps")
        new_mnr = (
            -1
            if max_steps_without_reward is None
            else _require_int_not_bool(max_steps_without_reward, "max_steps_without_reward")
        )
        if frameskip is not None and new_fsk < 1:
            raise ValueError(f"frameskip must be >= 1, got {frameskip}")
        if max_episode_steps is not None and new_mep < 1:
            raise ValueError(f"max_episode_steps must be >= 1, got {max_episode_steps}")
        if max_steps_without_reward is not None and new_mnr < 1:
            raise ValueError(f"max_steps_without_reward must be >= 1, got {max_steps_without_reward}")

        self._c.vec_configure(
            self._handle,
            obs_mode=OBS_MODE_MAP[new_obs_mode],
            reward_mode=REWARD_MODE_MAP[new_rew_mode],
            sticky_prob=new_sticky,
            variant_id=new_var,
            speed_scale=new_speed,
            seed_pool_size=new_pool,
            frameskip=new_fsk,
            max_episode_steps=new_mep,
            max_steps_without_reward=new_mnr,
        )
        self.obs_mode = new_obs_mode
        self.reward_mode = new_rew_mode
        self.sticky = new_sticky
        self.variant_id = new_var
        self.speed_scale = new_speed
        self.seed_pool_size = new_pool
        if frameskip is not None:
            self.frameskip = new_fsk
        if max_episode_steps is not None:
            self.max_episode_steps = new_mep
        if max_steps_without_reward is not None:
            self.max_steps_without_reward = new_mnr

    def drain_episodes(self) -> tuple[np.ndarray, np.ndarray]:
        """Drain completed `(scores, env_ids)` from the C episode log without per-tick Python scans."""
        scores_b, envs_b = self._c.vec_drain_episodes(self._handle)
        return (
            np.frombuffer(scores_b, dtype=np.float32).copy(),
            np.frombuffer(envs_b, dtype=np.int32).copy(),
        )

    def reset(self, seed: int = 0) -> tuple[np.ndarray, list[dict[str, Any]]]:
        self._c.vec_reset(self._handle, int(seed) & 0xFFFFFFFFFFFFFFFF)
        self.tick = 0
        return self.observations, []

    def step(
        self,
        actions: np.ndarray | list[int],
        *,
        active_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        act_arr = np.asarray(actions, dtype=np.int32)
        if act_arr.shape != (self.num_agents,):
            raise ValueError(f"Expected actions of shape ({self.num_agents},), got {act_arr.shape}")
        np.copyto(self.actions, act_arr)
        if active_mask is None:
            self._c.vec_step(self._handle)
        else:
            mask_arr = np.ascontiguousarray(active_mask, dtype=np.uint8)
            if mask_arr.shape != (self.num_agents,):
                raise ValueError(f"Expected active_mask of shape ({self.num_agents},), got {mask_arr.shape}")
            self._c.vec_step_masked(self._handle, mask_arr)
        self.tick += 1
        return self.observations, self.rewards, self.terminals, self.truncations, []

    def step_masked(
        self, actions: np.ndarray | list[int], active_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Step only environments where `active_mask[i]` is truthy (skips physics & rendering for finished envs)."""
        return self.step(actions, active_mask=active_mask)

    def configure_envs(
        self,
        *,
        game_ids: np.ndarray,
        obs_modes: np.ndarray,
        reward_modes: np.ndarray,
        sticky_probs: np.ndarray,
        variant_ids: np.ndarray,
        speed_scales: np.ndarray,
        seed_pool_sizes: np.ndarray,
        seeds: np.ndarray,
        frameskips: np.ndarray | None = None,
        max_episode_steps: np.ndarray | None = None,
        max_steps_without_reward: np.ndarray | None = None,
        local_n: int = 0,
    ) -> np.ndarray:
        """Configure and reset heterogeneous per-env games/dynamics/themes/seeds in one C call."""
        gids = np.ascontiguousarray(game_ids, dtype=np.int32)
        self._c.vec_configure_envs(
            self._handle,
            gids,
            np.ascontiguousarray(obs_modes, dtype=np.int32),
            np.ascontiguousarray(reward_modes, dtype=np.int32),
            np.ascontiguousarray(sticky_probs, dtype=np.float32),
            np.ascontiguousarray(variant_ids, dtype=np.int32),
            np.ascontiguousarray(speed_scales, dtype=np.float32),
            np.ascontiguousarray(seed_pool_sizes, dtype=np.int32),
            np.ascontiguousarray(seeds, dtype=np.uint64),
            int(local_n),
            None if frameskips is None else np.ascontiguousarray(frameskips, dtype=np.int32),
            None if max_episode_steps is None else np.ascontiguousarray(max_episode_steps, dtype=np.int32),
            None if max_steps_without_reward is None else np.ascontiguousarray(max_steps_without_reward, dtype=np.int32),
        )
        if gids.size > 0:
            self.game_id = int(gids[0])
            self.game_name = GAME_SPECS[self.game_id].name
        return self.observations

    def eval_init(self, quotas: np.ndarray) -> None:
        """Initialize masked per-env episode quota tracking (symmetric with AtariCUDAEnv)."""
        q = np.ascontiguousarray(quotas, dtype=np.int32)
        self._eval_quotas = q
        self._eval_counts = np.zeros(self.num_agents, dtype=np.int32)
        self._eval_sums = np.zeros(self.num_agents, dtype=np.float64)
        self._eval_active = (q > 0).astype(np.uint8)
        self._eval_remaining = int(np.sum(q))

    def eval_step(self, actions: np.ndarray) -> None:
        """Step active eval environments and update episode quota counters."""
        self.step_masked(actions, self._eval_active)
        finished = np.nonzero((self.boundaries >= 2) & (self._eval_active > 0))[0]
        if finished.size > 0:
            for idx in finished:
                self._eval_sums[idx] += float(self.ep_scores[idx])
                self._eval_counts[idx] += 1
                self._eval_remaining -= 1
                if self._eval_counts[idx] >= self._eval_quotas[idx]:
                    self._eval_active[idx] = 0

    @property
    def eval_active(self) -> np.ndarray:
        return self._eval_active

    def eval_remaining(self) -> int:
        return int(self._eval_remaining)

    def eval_results(self) -> tuple[np.ndarray, np.ndarray]:
        return self._eval_sums.astype(np.float32), self._eval_counts.copy()

    def switch_game(self, game: str | int, seed: int = 0) -> np.ndarray:
        """Hot-swap the active game in-place with zero buffer reallocations."""
        gid = resolve_game_id(game)
        self._c.vec_switch_game(self._handle, gid, int(seed) & 0xFFFFFFFFFFFFFFFF)
        self.game_id = gid
        self.game_name = GAME_SPECS[gid].name
        return self.observations

    def clone_states(self) -> bytes:
        return bytes(self._c.vec_clone_states(self._handle))

    def restore_states(self, state_bytes: bytes) -> None:
        self._c.vec_restore_states(self._handle, state_bytes)
        gid, obs_m, rew_m, sticky, var_id, sp, pool = self._c.vec_get_config(self._handle)
        self.game_id = int(gid)
        self.game_name = GAME_SPECS[self.game_id].name
        self.obs_mode = OBS_MODE_REV[int(obs_m)]
        self.reward_mode = REWARD_MODE_REV[int(rew_m)]
        self.sticky = float(sticky)
        self.variant_id = int(var_id)
        self.speed_scale = float(sp)
        self.seed_pool_size = int(pool)

    def render_rgb(self, env_idx: int = 0) -> np.ndarray:
        return np.asarray(self._c.vec_render_rgb(self._handle, int(env_idx)), dtype=np.uint8)

    @property
    def agent_per_batch(self) -> int:
        return self.num_agents

    @property
    def driver_env(self) -> Self:
        return self

    def async_reset(self, seed: int = 0) -> None:
        _, self.infos = self.reset(seed)

    def send(self, actions: np.ndarray | list[int]) -> None:
        _, _, _, _, self.infos = self.step(actions)

    def recv(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], np.ndarray, np.ndarray]:
        return (self.observations, self.rewards, self.terminals, self.truncations, self.infos, self.agent_ids, self.masks)

    def close(self) -> None:
        if getattr(self, "_handle", None) is not None:
            self._c.vec_close(self._handle)
            self._handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", None) is not None:
            self._c.vec_close(self._handle)
            self._handle = None
