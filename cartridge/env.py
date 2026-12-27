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
ACTION_SET_MAP: dict[str, int] = {"minimal": 0, "full": 1}
NUM_ACTIONS: int = 18

_C_MOD: Any = None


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
        action_set: str = "full",
        sticky: float = 0.25,
        seed_pool_size: int = 0,
        variant_id: int = 0,
        speed_scale: float = 1.0,
        max_steps_without_reward: int = 4500,
        max_episode_steps: int = 2500,
        num_threads: int = 1,
        buf: dict[str, np.ndarray] | None = None,
        seed: int = 0,
        log_episodes_in_info: bool = False,
    ) -> None:
        self._handle: Any = None
        if obs_mode not in OBS_MODE_MAP:
            raise ValueError(f"Unknown obs_mode={obs_mode!r}; expected {sorted(OBS_MODE_MAP)}")
        if reward_mode not in REWARD_MODE_MAP:
            raise ValueError(f"Unknown reward_mode={reward_mode!r}; expected {sorted(REWARD_MODE_MAP)}")
        if action_set not in ACTION_SET_MAP:
            raise ValueError(f"Unknown action_set={action_set!r}; expected {sorted(ACTION_SET_MAP)}")
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        if frame_stack < 1 or frame_stack > 16:
            raise ValueError(f"frame_stack must be in [1, 16], got {frame_stack}")
        if frameskip < 1:
            raise ValueError(f"frameskip must be >= 1, got {frameskip}")
        if not (math.isfinite(float(sticky)) and 0.0 <= float(sticky) <= 1.0):
            raise ValueError(f"sticky must be finite in [0.0, 1.0], got {sticky}")
        if not (math.isfinite(float(speed_scale)) and float(speed_scale) > 0.0):
            raise ValueError(f"speed_scale must be finite and > 0.0, got {speed_scale}")
        if seed_pool_size < 0:
            raise ValueError(f"seed_pool_size must be >= 0, got {seed_pool_size}")
        if max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be >= 1, got {max_episode_steps}")
        if max_steps_without_reward < 1:
            raise ValueError(f"max_steps_without_reward must be >= 1, got {max_steps_without_reward}")
        if num_threads < 1:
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
        self.action_set = action_set
        self.sticky = float(sticky)
        self.seed_pool_size = int(seed_pool_size)
        self.variant_id = int(variant_id)
        self.speed_scale = float(speed_scale)
        self.max_steps_without_reward = int(max_steps_without_reward)
        self.max_episode_steps = int(max_episode_steps)
        self.num_threads = int(num_threads)
        self.log_episodes_in_info = bool(log_episodes_in_info)

        num_actions = NUM_ACTIONS if action_set == "full" else len(GAME_SPECS[self.game_id].minimal_actions)
        self.obs_shape: tuple[int, int, int] = (
            self.frame_stack * self.rgb_shape[2],
            self.rgb_shape[0],
            self.rgb_shape[1],
        )
        self.single_observation_space = gymnasium.spaces.Box(
            low=0, high=255, shape=self.obs_shape, dtype=np.uint8
        )
        self.single_action_space = gymnasium.spaces.Discrete(num_actions)
        self.num_agents = self.num_envs_int
        self.observation_space = gymnasium.vector.utils.batch_space(self.single_observation_space, self.num_agents)
        self.action_space = gymnasium.vector.utils.batch_space(self.single_action_space, self.num_agents)
        self.agent_ids = np.arange(self.num_agents, dtype=np.int32)
        self.infos: list[dict[str, Any]] = []

        if buf is None:
            self.observations = np.zeros((self.num_agents, *self.obs_shape), dtype=np.uint8)
            self.actions = np.zeros(self.num_agents, dtype=np.int32)
            self.rewards = np.zeros(self.num_agents, dtype=np.float32)
            self.terminals = np.zeros(self.num_agents, dtype=bool)
            self.truncations = np.zeros(self.num_agents, dtype=bool)
            self.masks = np.ones(self.num_agents, dtype=bool)
        else:
            bool_u8 = (np.dtype(bool), np.dtype(np.uint8))
            self.observations = _require_shared_buffer(buf, "observations", (self.num_agents, *self.obs_shape), (np.dtype(np.uint8),))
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
            group_size=1,
            frameskip=self.frameskip,
            obs_mode=OBS_MODE_MAP[self.obs_mode],
            reward_mode=REWARD_MODE_MAP[self.reward_mode],
            action_set_mode=ACTION_SET_MAP[self.action_set],
            sticky_prob=self.sticky,
            max_steps_without_reward=self.max_steps_without_reward,
            max_episode_steps=self.max_episode_steps,
            num_threads=self.num_threads,
            seed_pool_size=self.seed_pool_size,
            variant_id=self.variant_id,
            speed_scale=self.speed_scale,
            frame_stack=self.frame_stack,
        )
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
    ) -> None:
        """Update environment dynamics, palette, POMDP fog, or seed pool in-place."""
        if obs_mode is not None:
            if obs_mode not in OBS_MODE_MAP:
                raise ValueError(f"Unknown obs_mode={obs_mode!r}")
            self.obs_mode = obs_mode
        if reward_mode is not None:
            if reward_mode not in REWARD_MODE_MAP:
                raise ValueError(f"Unknown reward_mode={reward_mode!r}")
            self.reward_mode = reward_mode
        if sticky is not None:
            sv = float(sticky)
            if not (math.isfinite(sv) and 0.0 <= sv <= 1.0):
                raise ValueError(f"sticky must be finite in [0.0, 1.0], got {sticky}")
            self.sticky = sv
        if variant_id is not None:
            self.variant_id = int(variant_id)
        if speed_scale is not None:
            sp = float(speed_scale)
            if not (math.isfinite(sp) and sp > 0.0):
                raise ValueError(f"speed_scale must be finite and > 0.0, got {speed_scale}")
            self.speed_scale = sp
        if seed_pool_size is not None:
            if int(seed_pool_size) < 0:
                raise ValueError(f"seed_pool_size must be >= 0, got {seed_pool_size}")
            self.seed_pool_size = int(seed_pool_size)

        self._c.vec_configure(
            self._handle,
            obs_mode=OBS_MODE_MAP[self.obs_mode],
            reward_mode=REWARD_MODE_MAP[self.reward_mode],
            sticky_prob=self.sticky,
            variant_id=self.variant_id,
            speed_scale=self.speed_scale,
            seed_pool_size=self.seed_pool_size,
        )

    def reset(self, seed: int = 0) -> tuple[np.ndarray, list[dict[str, Any]]]:
        self._c.vec_reset(self._handle, int(seed) & 0xFFFFFFFFFFFFFFFF)
        self.tick = 0
        return self.observations, []

    def step(
        self, actions: np.ndarray | list[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        act_arr = np.asarray(actions, dtype=np.int32)
        if act_arr.shape != (self.num_agents,):
            raise ValueError(f"Expected actions of shape ({self.num_agents},), got {act_arr.shape}")
        np.copyto(self.actions, act_arr)
        self._c.vec_step(self._handle)
        self.tick += 1
        infos: list[dict[str, Any]] = []
        if self.log_episodes_in_info:
            done_mask = self.boundaries >= 2
            if np.any(done_mask):
                infos.append(
                    {
                        "episode_return": float(np.mean(self.ep_scores[done_mask])),
                        "episode_length": float(np.mean(self.ep_lengths[done_mask])),
                        "episodes_finished": int(np.sum(done_mask)),
                    }
                )
        return self.observations, self.rewards, self.terminals, self.truncations, infos

    def switch_game(self, game: str | int, seed: int = 0) -> np.ndarray:
        """Hot-swap the active game in-place with zero buffer reallocations."""
        gid = resolve_game_id(game)
        self.game_id = gid
        self.game_name = GAME_SPECS[gid].name
        self._c.vec_switch_game(self._handle, gid, int(seed) & 0xFFFFFFFFFFFFFFFF)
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
