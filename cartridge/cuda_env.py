"""Zero-PyTorch GPU-resident CUDA arcade environment and DLPack renderer interface."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any, Self

import numpy as np

from cartridge.env import (
    NUM_ACTIONS,
    OBS_MODE_MAP,
    OBS_MODE_REV,
    REWARD_MODE_MAP,
    REWARD_MODE_REV,
    _validate_configure_args,
    _validate_env_args,
)
from cartridge.games import GAME_SPECS, resolve_game_id

OBS_FORMAT_MAP: dict[str, int] = {
    "nchw_u8": 0,
    "nhwc_u8": 1,
    "nchw_f32": 2,
    "nhwc_f32": 3,
    "nhwc_bf16": 4,
    "nchw_bf16": 5,
    "none": 6,
}

_CUDA_MOD: Any = None
_CUDA_PROBED: bool = False


def load_cuda_module() -> Any | None:
    """Import the optional compiled single-source CUDA extension `cartridge._atari_cuda`."""
    global _CUDA_MOD, _CUDA_PROBED
    if not _CUDA_PROBED:
        _CUDA_PROBED = True
        if importlib.util.find_spec("cartridge._atari_cuda") is not None:
            _CUDA_MOD = importlib.import_module("cartridge._atari_cuda")
    return _CUDA_MOD


def has_cuda_engine() -> bool:
    """Return True when the compiled CUDA engine is installed and at least one CUDA GPU is visible."""
    mod = load_cuda_module()
    if mod is None:
        return False
    return int(mod.cuda_device_count()) > 0


def cuda_device_total_memory_gb(device_id: int = 0) -> float:
    """Return total global memory in GiB for `device_id` without creating a CUDA context (0.0 if unavailable)."""
    mod = load_cuda_module()
    if mod is None:
        return 0.0
    idx = int(device_id)
    if idx < 0 or idx >= int(mod.cuda_device_count()):
        return 0.0
    return float(mod.cuda_device_total_memory(idx)) / float(1024**3)


def parse_cuda_device_id(device: str | int) -> int:
    """Parse `'cuda'`, `'cuda:0'`, or non-negative `int` into a CUDA device index."""
    if isinstance(device, bool):
        raise TypeError(f"Expected CUDA device string or non-negative int, got bool {device!r}")
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"CUDA device id must be >= 0, got {device}")
        return device
    s = str(device).strip().lower()
    if s == "cuda":
        return 0
    if s.startswith("cuda:"):
        idx_s = s.split(":", 1)[1]
        if not idx_s.isascii() or not idx_s.isdigit():
            raise ValueError(f"Invalid CUDA device index in {device!r}")
        return int(idx_s)
    raise ValueError(f"Expected CUDA device string ('cuda' or 'cuda:<id>'), got {device!r}")


def resolve_obs_format(obs_format: str, device_id: int) -> str:
    """Validate `obs_format` and fall back `bf16 -> f32` if `device_id` lacks BF16 support."""
    if obs_format not in OBS_FORMAT_MAP:
        raise ValueError(f"Unknown obs_format={obs_format!r}; expected {sorted(OBS_FORMAT_MAP)}")
    if obs_format == "none":
        return "none"
    if obs_format in ("nhwc_bf16", "nchw_bf16"):
        mod = load_cuda_module()
        if mod is not None and not bool(mod.device_supports_bf16(device_id)):
            return "nhwc_f32" if obs_format == "nhwc_bf16" else "nchw_f32"
    return obs_format


def _require_render_format(obs_format: str) -> int:
    if obs_format not in OBS_FORMAT_MAP or obs_format == "none":
        valid = sorted(k for k in OBS_FORMAT_MAP if k != "none")
        raise ValueError(f"Invalid render obs_format={obs_format!r}; expected {valid}")
    return OBS_FORMAT_MAP[obs_format]


class CudaBufferView:
    """Zero-copy DLPack view of a GPU buffer owned by `AtariCUDAEnv` (PyTorch & JAX compatible)."""

    def __init__(self, mod: Any, handle: Any, buf_id: int, device_id: int, shape: tuple[int, ...]) -> None:
        self._mod = mod
        self._handle = handle
        self._buf_id = int(buf_id)
        self.device_id = int(device_id)
        self.shape = tuple(int(d) for d in shape)

    def __dlpack__(self, stream: int | None = None) -> Any:
        return self._mod.vec_buffer_dlpack(self._handle, self._buf_id)

    def __dlpack_device__(self) -> tuple[int, int]:
        return (2, self.device_id)


def render_states_gpu(
    states_gpu: Any,
    out_gpu: Any,
    *,
    obs_format: str = "nhwc_bf16",
    stream: int = 0,
) -> None:
    """Render `(B, [fs,] 592)` CUDA `AtariEnvState` bytes directly into `out_gpu` via shared memory."""
    mod = load_cuda_module()
    if mod is None:
        raise RuntimeError("cartridge._atari_cuda is not built on this machine")
    fmt = _require_render_format(obs_format)
    mod.render_states_gpu(states_gpu, out_gpu, fmt, int(stream))


def render_fifo_single_gpu(
    ring_states_gpu: Any,
    ring_resets_gpu: Any,
    t_indices_gpu: Any,
    env_indices_gpu: Any,
    out_obs_gpu: Any,
    *,
    frame_stack: int = 4,
    obs_format: str = "nhwc_bf16",
    stream: int = 0,
) -> None:
    """Render stacked `obs` directly from a `(T_cap, N, 592)` GPU 1-state FIFO ring."""
    mod = load_cuda_module()
    if mod is None:
        raise RuntimeError("cartridge._atari_cuda is not built on this machine")
    fmt = _require_render_format(obs_format)
    mod.render_fifo_single_gpu(
        ring_states_gpu,
        ring_resets_gpu,
        t_indices_gpu,
        env_indices_gpu,
        out_obs_gpu,
        int(frame_stack),
        fmt,
        int(stream),
    )


def render_fifo_pairs_gpu(
    ring_states_gpu: Any,
    ring_resets_gpu: Any,
    t_indices_gpu: Any,
    env_indices_gpu: Any,
    out_obs_gpu: Any,
    out_next_obs_gpu: Any,
    *,
    steps_ahead_gpu: Any | None = None,
    frame_stack: int = 4,
    obs_format: str = "nhwc_bf16",
    stream: int = 0,
) -> None:
    """Render `(obs, next_obs)` directly from a `(T_cap, N, 592)` GPU 1-state FIFO ring."""
    mod = load_cuda_module()
    if mod is None:
        raise RuntimeError("cartridge._atari_cuda is not built on this machine")
    fmt = _require_render_format(obs_format)
    mod.render_fifo_pairs_gpu(
        ring_states_gpu,
        ring_resets_gpu,
        t_indices_gpu,
        env_indices_gpu,
        steps_ahead_gpu,
        out_obs_gpu,
        out_next_obs_gpu,
        int(frame_stack),
        fmt,
        int(stream),
    )


def replay_states_gpu(
    start_states_gpu: Any,
    actions_gpu: Any,
    scratch_states_gpu: Any,
    out_obs_gpu: Any,
    out_next_obs_gpu: Any,
    *,
    pre_pads_gpu: Any | None = None,
    sort_perm_gpu: Any | None = None,
    frame_stack: int = 4,
    n_step: int = 1,
    obs_format: str = "nhwc_bf16",
    stream: int = 0,
) -> None:
    """Deterministically replay `(B, 592)` starting states + actions on GPU and render `(obs, next_obs)`."""
    mod = load_cuda_module()
    if mod is None:
        raise RuntimeError("cartridge._atari_cuda is not built on this machine")
    fmt = _require_render_format(obs_format)
    mod.replay_states_gpu(
        start_states_gpu,
        actions_gpu,
        pre_pads_gpu,
        sort_perm_gpu,
        scratch_states_gpu,
        out_obs_gpu,
        out_next_obs_gpu,
        int(frame_stack),
        int(n_step),
        fmt,
        int(stream),
    )


def compute_gae_cuda(
    rewards_gpu: Any,
    values_gpu: Any,
    dones_gpu: Any,
    next_value_gpu: Any,
    next_done_gpu: Any,
    out_adv_gpu: Any,
    out_ret_gpu: Any,
    *,
    gamma: float,
    gae_lambda: float,
    stream: int = 0,
) -> None:
    """Fused single-launch CUDA GAE(lambda) kernel operating in-place on GPU tensors."""
    mod = load_cuda_module()
    if mod is None:
        raise RuntimeError("cartridge._atari_cuda is not built on this machine")
    mod.compute_gae_cuda(
        rewards_gpu,
        values_gpu,
        dones_gpu,
        next_value_gpu,
        next_done_gpu,
        out_adv_gpu,
        out_ret_gpu,
        float(gamma),
        float(gae_lambda),
        int(stream),
    )


def compute_vtrace_cuda(
    log_rhos_gpu: Any,
    discounts_gpu: Any,
    rewards_gpu: Any,
    values_gpu: Any,
    bootstrap_value_gpu: Any,
    out_vs_gpu: Any,
    out_pg_adv_gpu: Any,
    *,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
    stream: int = 0,
) -> None:
    """Fused single-launch CUDA V-trace kernel operating in-place on GPU tensors."""
    mod = load_cuda_module()
    if mod is None:
        raise RuntimeError("cartridge._atari_cuda is not built on this machine")
    mod.compute_vtrace_cuda(
        log_rhos_gpu,
        discounts_gpu,
        rewards_gpu,
        values_gpu,
        bootstrap_value_gpu,
        out_vs_gpu,
        out_pg_adv_gpu,
        float(rho_bar),
        float(c_bar),
        int(stream),
    )


class AtariCUDAEnv:
    """GPU-resident vectorized single-source CUDA arcade environment with zero-copy DLPack buffers."""

    def __init__(
        self,
        game: str | int = "breakout",
        num_envs: int = 256,
        frameskip: int = 4,
        frame_stack: int = 4,
        obs_format: str = "nhwc_bf16",
        obs_mode: str = "full",
        reward_mode: str = "dense",
        sticky: float = 0.25,
        seed_pool_size: int = 0,
        variant_id: int = 0,
        speed_scale: float = 1.0,
        max_steps_without_reward: int = 4500,
        max_episode_steps: int = 2500,
        device: str | int = "cuda:0",
        seed: int = 0,
        stream: int = 0,
    ) -> None:
        self._handle: Any = None
        mod = load_cuda_module()
        if mod is None or int(mod.cuda_device_count()) < 1:
            raise RuntimeError("AtariCUDAEnv requires cartridge._atari_cuda and a visible CUDA GPU")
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

        self._cu = mod
        self.device_id = parse_cuda_device_id(device)
        obs_format = resolve_obs_format(obs_format, self.device_id)
        self.device = f"cuda:{self.device_id}"
        self.game_id = resolve_game_id(game)
        self.game_name = GAME_SPECS[self.game_id].name
        self.num_envs_int = int(num_envs)
        self.num_agents = self.num_envs_int
        self.frameskip = int(frameskip)
        self.frame_stack = int(frame_stack)
        self.obs_format = obs_format
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.sticky = float(sticky)
        self.seed_pool_size = int(seed_pool_size)
        self.variant_id = int(variant_id)
        self.speed_scale = float(speed_scale)
        self.max_steps_without_reward = int(max_steps_without_reward)
        self.max_episode_steps = int(max_episode_steps)
        self.state_nbytes = int(self._cu.state_nbytes())
        self.num_actions = NUM_ACTIONS
        c_tot = self.frame_stack * 3
        self.obs_shape = (c_tot, 64, 64)
        if obs_format == "none":
            self.raw_obs_shape: tuple[int, ...] = (0,)
        else:
            self.raw_obs_shape = (64, 64, c_tot) if "nhwc" in obs_format else (c_tot, 64, 64)

        self._handle = self._cu.vec_init(
            self.num_envs_int,
            self.game_id,
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            device_id=self.device_id,
            frameskip=self.frameskip,
            frame_stack=self.frame_stack,
            obs_format=OBS_FORMAT_MAP[self.obs_format],
            obs_mode=OBS_MODE_MAP[self.obs_mode],
            reward_mode=REWARD_MODE_MAP[self.reward_mode],
            sticky_prob=self.sticky,
            max_steps_without_reward=self.max_steps_without_reward,
            max_episode_steps=self.max_episode_steps,
            seed_pool_size=self.seed_pool_size,
            variant_id=self.variant_id,
            speed_scale=self.speed_scale,
            stream=int(stream),
        )

        n = self.num_envs_int
        self.observations_gpu: CudaBufferView | None = (
            None
            if obs_format == "none"
            else CudaBufferView(self._cu, self._handle, 0, self.device_id, (n, *self.raw_obs_shape))
        )
        self.states_gpu = CudaBufferView(self._cu, self._handle, 1, self.device_id, (n, self.state_nbytes))
        self.rewards_gpu = CudaBufferView(self._cu, self._handle, 2, self.device_id, (n,))
        self.raw_rewards_gpu = CudaBufferView(self._cu, self._handle, 3, self.device_id, (n,))
        self.terminals_gpu = CudaBufferView(self._cu, self._handle, 4, self.device_id, (n,))
        self.truncations_gpu = CudaBufferView(self._cu, self._handle, 5, self.device_id, (n,))
        self.boundaries_gpu = CudaBufferView(self._cu, self._handle, 6, self.device_id, (n,))
        self.ep_scores_gpu = CudaBufferView(self._cu, self._handle, 7, self.device_id, (n,))
        self.ep_lengths_gpu = CudaBufferView(self._cu, self._handle, 8, self.device_id, (n,))
        self.ep_nums_gpu = CudaBufferView(self._cu, self._handle, 9, self.device_id, (n,))

    def reset(self, seed: int = 0, *, render: bool = True, stream: int = 0) -> CudaBufferView | None:
        do_render = render and self.obs_format != "none"
        self._cu.vec_reset(self._handle, int(seed) & 0xFFFFFFFFFFFFFFFF, 1 if do_render else 0, int(stream))
        return self.observations_gpu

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
        stream: int = 0,
    ) -> None:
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
        new_fsk = -1 if frameskip is None else int(frameskip)
        new_mep = -1 if max_episode_steps is None else int(max_episode_steps)
        new_mnr = -1 if max_steps_without_reward is None else int(max_steps_without_reward)
        if frameskip is not None and (isinstance(frameskip, bool) or new_fsk < 1):
            raise ValueError(f"frameskip must be >= 1, got {frameskip}")
        if max_episode_steps is not None and (isinstance(max_episode_steps, bool) or new_mep < 1):
            raise ValueError(f"max_episode_steps must be >= 1, got {max_episode_steps}")
        if max_steps_without_reward is not None and (isinstance(max_steps_without_reward, bool) or new_mnr < 1):
            raise ValueError(f"max_steps_without_reward must be >= 1, got {max_steps_without_reward}")
        self._cu.vec_configure(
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
            stream=int(stream),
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
        render: bool = True,
        stream: int = 0,
        local_n: int = 0,
    ) -> CudaBufferView | None:
        do_render = render and self.obs_format != "none"
        gids = np.ascontiguousarray(game_ids, dtype=np.int32)
        self._cu.vec_configure_envs(
            self._handle,
            gids,
            np.ascontiguousarray(obs_modes, dtype=np.int32),
            np.ascontiguousarray(reward_modes, dtype=np.int32),
            np.ascontiguousarray(sticky_probs, dtype=np.float32),
            np.ascontiguousarray(variant_ids, dtype=np.int32),
            np.ascontiguousarray(speed_scales, dtype=np.float32),
            np.ascontiguousarray(seed_pool_sizes, dtype=np.int32),
            np.ascontiguousarray(seeds, dtype=np.uint64),
            1 if do_render else 0,
            int(stream),
            int(local_n),
            None if frameskips is None else np.ascontiguousarray(frameskips, dtype=np.int32),
            None if max_episode_steps is None else np.ascontiguousarray(max_episode_steps, dtype=np.int32),
            None if max_steps_without_reward is None else np.ascontiguousarray(max_steps_without_reward, dtype=np.int32),
        )
        if gids.size > 0:
            self.game_id = int(gids[0])
            self.game_name = GAME_SPECS[self.game_id].name
        return self.observations_gpu

    def switch_game(
        self, game: str | int, seed: int = 0, *, render: bool = True, stream: int = 0
    ) -> CudaBufferView | None:
        gid = resolve_game_id(game)
        do_render = render and self.obs_format != "none"
        self._cu.vec_switch_game(
            self._handle, gid, int(seed) & 0xFFFFFFFFFFFFFFFF, 1 if do_render else 0, int(stream)
        )
        self.game_id = gid
        self.game_name = GAME_SPECS[gid].name
        return self.observations_gpu

    def step(
        self,
        actions_gpu: Any,
        *,
        active_mask_gpu: Any | None = None,
        render: bool = True,
        stream: int = 0,
    ) -> None:
        do_render = render and self.obs_format != "none"
        self._cu.vec_step(self._handle, actions_gpu, active_mask_gpu, 1 if do_render else 0, int(stream))

    def drain_episodes(self, *, stream: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Drain completed `(scores, env_ids)` from the GPU episode log without per-tick syncs."""
        scores_b, envs_b = self._cu.vec_drain_episodes(self._handle, int(stream))
        return (
            np.frombuffer(scores_b, dtype=np.float32).copy(),
            np.frombuffer(envs_b, dtype=np.int32).copy(),
        )

    def eval_init(self, quotas: np.ndarray, *, stream: int = 0) -> None:
        self._cu.vec_eval_init(self._handle, np.ascontiguousarray(quotas, dtype=np.int32), int(stream))

    def eval_step(self, actions_gpu: Any, *, stream: int = 0) -> None:
        self._cu.vec_eval_step(self._handle, actions_gpu, int(stream))

    def eval_remaining(self, *, stream: int = 0) -> int:
        return int(self._cu.vec_eval_remaining(self._handle, int(stream)))

    def eval_results(self, *, stream: int = 0) -> tuple[np.ndarray, np.ndarray]:
        sums_b, cnts_b = self._cu.vec_eval_results(self._handle, int(stream))
        return (
            np.frombuffer(sums_b, dtype=np.float32).copy(),
            np.frombuffer(cnts_b, dtype=np.int32).copy(),
        )

    def bench_run(self, ticks: int = 200, *, render: bool = True) -> float:
        """Return CUDA-event elapsed seconds for `ticks` vectorized steps."""
        do_render = render and self.obs_format != "none"
        return float(self._cu.vec_bench_run(self._handle, int(ticks), 1 if do_render else 0))

    def clone_states(self, *, stream: int = 0) -> bytes:
        return bytes(self._cu.vec_clone_states(self._handle, int(stream)))

    def restore_states(self, state_bytes: bytes, *, render: bool = True, stream: int = 0) -> None:
        do_render = render and self.obs_format != "none"
        self._cu.vec_restore_states(self._handle, state_bytes, 1 if do_render else 0, int(stream))
        gid, obs_m, rew_m, sticky, var_id, sp, pool = self._cu.vec_get_config(self._handle)
        self.game_id = int(gid)
        self.game_name = GAME_SPECS[self.game_id].name
        self.obs_mode = OBS_MODE_REV[int(obs_m)]
        self.reward_mode = REWARD_MODE_REV[int(rew_m)]
        self.sticky = float(sticky)
        self.variant_id = int(var_id)
        self.speed_scale = float(sp)
        self.seed_pool_size = int(pool)

    def close(self) -> None:
        if getattr(self, "_handle", None) is not None:
            self._cu.vec_close(self._handle)
            self._handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", None) is not None:
            self._cu.vec_close(self._handle)
            self._handle = None
