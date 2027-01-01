"""Standalone Compute-DQN submission: variable action-repeat options (A x {1,2,4,8,16}) with sparse GPU rendering.

Inspired by Orenstein et al. (2026), "Toward Agents That Reason About Their Computation" (RLJ/RLC).
Runs 100% natively on Cartridge with zero harness edits:
- Uses `preferred_obs_format = "none"` on CUDA so `AtariCUDAEnv.step()` skips per-tick RGB rendering (>300M SPS physics).
- Renders and runs the CNN ONLY on envs currently making a decision (`repeat_left == 0` or `dones > 0`),
  converting logical option skipping into real physical GPU rendering, FLOP, and wall-clock savings.
- Uses Cartridge's per-sample `render_fifo_pairs_gpu(..., steps_ahead_gpu=...)` for exact SMDP gamma^k Double-DQN updates.
- Logs compute telemetry (decisions, effective Hz, option entropy, option histogram, wall seconds, and Q-gap criticality
  correlation) into every `EvalPoint.diagnostics`.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cartridge import Agent, EnvSpec, render_fifo_pairs_gpu, render_fifo_single_gpu

SEARCH_SPACE: list[dict[str, object]] = [
    {"name": "lr", "low": 5e-5, "high": 8e-4, "log": True, "role": "lr"},
    {"name": "delib_cost", "low": 1e-4, "high": 5e-2, "log": True, "role": "generic"},
    {"name": "tau", "low": 0.002, "high": 0.05, "log": True, "role": "generic"},
    {"name": "eps_end", "low": 0.01, "high": 0.10, "log": True, "role": "generic"},
    {"name": "grad_steps", "low": 1, "high": 4, "log": False, "is_int": True, "role": "generic"},
]


def _parse_option_lengths(raw: str | int) -> tuple[int, ...]:
    s = str(raw).strip()
    parts = [p.strip() for p in s.replace(",", "-").replace("_", "-").split("-") if p.strip()]
    if not parts:
        raise ValueError(f"option_lengths must contain at least one positive integer, got {raw!r}")
    lengths = tuple(int(p) for p in parts)
    if any(k < 1 or k > 16 for k in lengths):
        raise ValueError(f"Each option length must be in [1, 16], got {lengths}")
    return lengths


def _ortho(layer: nn.Module, gain: float = 1.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain=gain)  # type: ignore[arg-type]
    if layer.bias is not None:  # type: ignore[union-attr]
        nn.init.zeros_(layer.bias)  # type: ignore[arg-type]
    return layer


def _make_opt(
    params: Iterable[nn.Parameter],
    opt: str,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.Optimizer:
    plist = list(params)
    key = opt.strip().lower()
    is_cuda = device.type == "cuda"
    if key == "adamw":
        return torch.optim.AdamW(plist, lr=lr, weight_decay=weight_decay, eps=1.5e-4, fused=is_cuda)
    if key == "sgdm":
        return torch.optim.SGD(plist, lr=lr, momentum=0.9, weight_decay=weight_decay, fused=is_cuda)
    if key.startswith("hb:"):
        import heavyball

        cls_name = opt.split(":", 1)[1]
        cls = heavyball.__dict__.get(cls_name)
        if not isinstance(cls, type):
            matches = [v for k, v in heavyball.__dict__.items() if k.lower() == cls_name.lower() and isinstance(v, type)]
            if not matches:
                raise ValueError(f"Unknown HeavyBall optimizer '{cls_name}'")
            cls = matches[0]
        return cls(plist, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown opt={opt!r}; expected adamw|sgdm|hb:<Name>")


def _effective_rank(feats: torch.Tensor) -> float:
    x = feats.detach().float()
    if x.ndim != 2 or x.shape[0] < 2:
        return 0.0
    hc = x - x.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(hc)
    p = (sv.pow(2) + 1e-12) / (sv.pow(2).sum() + 1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


class _DuelingOptionCNN(nn.Module):
    """Nature CNN + LayerNorm + Dueling head outputting Q(s, (a, k)) for all A*K options."""

    def __init__(self, in_channels: int, num_options: int, hidden_size: int = 256, width_mult: float = 1.0) -> None:
        super().__init__()
        if isinstance(width_mult, bool) or not math.isfinite(float(width_mult)) or float(width_mult) <= 0.0:
            raise ValueError(f"width_mult must be finite and > 0, got {width_mult!r}")
        wm = float(width_mult)
        c1 = max(8, round(32 * wm))
        c2 = max(8, round(64 * wm))
        c3 = max(8, round(64 * wm))
        h_dim = max(16, round(hidden_size * wm))
        self.conv = nn.Sequential(
            _ortho(nn.Conv2d(in_channels, c1, kernel_size=8, stride=4), math.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Conv2d(c1, c2, kernel_size=4, stride=2), math.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Conv2d(c2, c3, kernel_size=3, stride=1), math.sqrt(2.0)),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc = _ortho(nn.Linear(c3 * 4 * 4, h_dim), math.sqrt(2.0))
        self.norm = nn.LayerNorm(h_dim)
        self.val = _ortho(nn.Linear(h_dim, 1), 1.0)
        self.adv = _ortho(nn.Linear(h_dim, num_options), 1.0)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.fc(self.conv(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        v = self.val(h)
        a = self.adv(h)
        return v + (a - a.mean(dim=-1, keepdim=True))


class _CPUSMDPBuffer:
    """Lazily-growing uint8 SMDP FIFO replay buffer for CPU execution."""

    def __init__(self, capacity: int, obs_shape: tuple[int, int, int]) -> None:
        self.max_cap = max(256, int(capacity))
        self.obs_shape = obs_shape
        self.cap = min(self.max_cap, 2048)
        self.obs = np.empty((self.cap, *obs_shape), dtype=np.uint8)
        self.next_obs = np.empty((self.cap, *obs_shape), dtype=np.uint8)
        self.act = np.empty(self.cap, dtype=np.int64)
        self.rew = np.empty(self.cap, dtype=np.float32)
        self.done = np.empty(self.cap, dtype=np.float32)
        self.steps = np.empty(self.cap, dtype=np.int32)
        self.size = 0
        self.ptr = 0

    def _grow(self, target: int) -> None:
        new_cap = min(self.max_cap, max(self.cap * 2, target))
        if new_cap <= self.cap:
            return
        for name, shape, dtype in (
            ("obs", (new_cap, *self.obs_shape), np.uint8),
            ("next_obs", (new_cap, *self.obs_shape), np.uint8),
            ("act", (new_cap,), np.int64),
            ("rew", (new_cap,), np.float32),
            ("done", (new_cap,), np.float32),
            ("steps", (new_cap,), np.int32),
        ):
            old = getattr(self, name)
            arr = np.empty(shape, dtype=dtype)
            arr[: self.size] = old[: self.size]
            setattr(self, name, arr)
        self.cap = new_cap

    def add(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        done: np.ndarray,
        next_obs: np.ndarray,
        steps: np.ndarray,
    ) -> None:
        m = int(act.shape[0])
        if m == 0:
            return
        if self.size + m > self.cap and self.cap < self.max_cap:
            self._grow(self.size + m)
        idx = (np.arange(m) + self.ptr) % self.cap
        self.obs[idx] = obs
        self.next_obs[idx] = next_obs
        self.act[idx] = act
        self.rew[idx] = rew
        self.done[idx] = done
        self.steps[idx] = steps
        self.ptr = int((self.ptr + m) % self.cap)
        self.size = min(self.cap, self.size + m)

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.uint8, device=device),
            torch.as_tensor(self.act[idx], dtype=torch.long, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.uint8, device=device),
            torch.as_tensor(self.steps[idx], dtype=torch.int32, device=device),
        )


class _GPUSMDPRing:
    """Zero-pixel GPU state ring + flat SMDP transition queue with monotonic ring-age eviction (zero GPU syncs)."""

    def __init__(
        self,
        buffer_cap: int,
        ring_ticks: int,
        n_envs: int,
        frame_stack: int,
        max_opt_len: int,
        state_bytes: int,
        device: torch.device,
    ) -> None:
        self.n_envs = int(n_envs)
        self.fs = int(frame_stack)
        self.max_opt_len = int(max_opt_len)
        self.t_cap = max(int(ring_ticks), 2 * self.max_opt_len + self.fs + 32)
        self.max_age = self.t_cap - self.max_opt_len - self.fs - 4
        self.buf_cap = max(1024, int(buffer_cap))
        self.device = device

        # 592B per env per tick (e.g., 1024 * 256 * 592B = 155 MB VRAM for 262k live env steps)
        self.ring_states = torch.empty((self.t_cap, self.n_envs, state_bytes), dtype=torch.uint8, device=device)
        self.ring_resets = torch.ones((self.t_cap, self.n_envs), dtype=torch.uint8, device=device)
        self._ones_u8 = torch.ones(self.n_envs, dtype=torch.uint8, device=device)

        # Flat SMDP transition metadata (28 bytes/transition -> 5.6 MB for 200k transitions)
        self.buf_t0 = torch.empty(self.buf_cap, dtype=torch.int64, device=device)
        self.buf_env = torch.empty(self.buf_cap, dtype=torch.int64, device=device)
        self.buf_act = torch.empty(self.buf_cap, dtype=torch.int64, device=device)
        self.buf_rew = torch.empty(self.buf_cap, dtype=torch.float32, device=device)
        self.buf_done = torch.empty(self.buf_cap, dtype=torch.float32, device=device)
        self.buf_steps = torch.empty(self.buf_cap, dtype=torch.int32, device=device)

        self.cur_tick = 0
        self.w_cur = 0
        self.head = 0
        self.tail = 0
        self._evict_q: deque[tuple[int, int]] = deque()  # (head_after_batch, conservative_min_start_tick)

    @property
    def live_size(self) -> int:
        return self.head - self.tail

    def write_state(self, states_t: torch.Tensor, dones_t: torch.Tensor, *, has_prev: bool) -> int:
        slot = self.w_cur
        self.ring_states[slot].copy_(states_t)
        self.ring_resets[slot].copy_((dones_t >= 2).to(torch.uint8) if has_prev else self._ones_u8)
        # Evict any SMDP transitions whose ring slots are within safety margin of being overwritten
        while self._evict_q and (self.cur_tick - self._evict_q[0][1]) >= self.max_age:
            expired_head, _ = self._evict_q.popleft()
            self.tail = max(self.tail, expired_head)
        return slot

    def advance_tick(self) -> None:
        self.cur_tick += 1
        self.w_cur = self.cur_tick % self.t_cap

    def append_completed(
        self,
        t0: torch.Tensor,
        env_idx: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        done: torch.Tensor,
        steps: torch.Tensor,
    ) -> None:
        m = int(act.shape[0])
        if m == 0:
            return
        pos = (torch.arange(m, dtype=torch.int64, device=self.device) + self.head) % self.buf_cap
        self.buf_t0[pos] = t0
        self.buf_env[pos] = env_idx
        self.buf_act[pos] = act
        self.buf_rew[pos] = rew
        self.buf_done[pos] = done
        self.buf_steps[pos] = steps
        self.head += m
        if self.head - self.tail > self.buf_cap:
            self.tail = self.head - self.buf_cap
        min_start_tick = self.cur_tick - self.max_opt_len
        self._evict_q.append((self.head, min_start_tick))

    def sample(
        self,
        batch_size: int,
        obs_buf: torch.Tensor,
        next_buf: torch.Tensor,
        *,
        render_fmt: str,
        stream: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        live = self.live_size
        off = torch.randint(0, live, (batch_size,), dtype=torch.int64, device=self.device)
        idx = (self.tail + off) % self.buf_cap
        t_idx = self.buf_t0[idx].contiguous()
        e_idx = self.buf_env[idx].contiguous()
        steps = self.buf_steps[idx].contiguous()
        render_fifo_pairs_gpu(
            self.ring_states,
            self.ring_resets,
            t_idx,
            e_idx,
            obs_buf,
            next_buf,
            steps_ahead_gpu=steps,
            frame_stack=self.fs,
            obs_format=render_fmt,
            stream=stream,
        )
        return (
            obs_buf.permute(0, 3, 1, 2),
            self.buf_act[idx],
            self.buf_rew[idx],
            self.buf_done[idx],
            next_buf.permute(0, 3, 1, 2),
            steps,
        )

    def sample_obs_only(self, n_samples: int, out_buf: torch.Tensor, *, render_fmt: str, stream: int) -> torch.Tensor:
        live = self.live_size
        if live > 0:
            off = torch.randint(0, live, (n_samples,), dtype=torch.int64, device=self.device)
            idx = (self.tail + off) % self.buf_cap
            t_idx = self.buf_t0[idx].contiguous()
            e_idx = self.buf_env[idx].contiguous()
        else:
            t_idx = torch.full((n_samples,), (self.w_cur - 1) % self.t_cap, dtype=torch.int64, device=self.device)
            e_idx = torch.arange(n_samples, dtype=torch.int64, device=self.device) % self.n_envs
        render_fifo_single_gpu(
            self.ring_states,
            self.ring_resets,
            t_idx,
            e_idx,
            out_buf,
            frame_stack=self.fs,
            obs_format=render_fmt,
            stream=stream,
        )
        return out_buf.permute(0, 3, 1, 2)


class ComputeDQNSubmission(Agent):
    """Variable action-repeat Compute-DQN with sparse active-only GPU rendering and SMDP gamma^k Double-DQN."""

    cost_weight: float = 2.5

    @classmethod
    def estimate_vram_gb(cls, hparams: dict[str, Any] | None = None) -> float:
        hp = hparams or {}
        ticks = max(64, int(hp.get("state_ring_ticks", 1024)))
        buf = max(256, int(hp.get("buffer_size", 100_000)))
        wm = float(hp.get("width_mult", 1.0))
        return 1.6 + (0.6 if wm > 1.5 else 0.0) + (float(ticks) * 256.0 * 600.0 + float(buf) * 32.0) / float(1024**3)

    def __init__(
        self,
        spec: EnvSpec,
        *,
        option_lengths: str = "1-2-4-8-16",
        delib_cost: float = 0.01,
        hidden_size: int = 256,
        lr: float = 2.5e-4,
        gamma: float = 0.99,
        buffer_size: int = 100_000,
        state_ring_ticks: int = 1024,
        batch_size: int = 256,
        learning_starts: int = 2_000,
        train_freq: int = 1,
        grad_steps: int = 2,
        decisions_per_update: int = 0,
        tau: float = 0.005,
        eps_start: float = 1.0,
        eps_end: float = 0.03,
        eps_decay_steps: int = 250_000,
        eval_eps: float = 0.01,
        max_grad_norm: float = 10.0,
        weight_decay: float = 0.0,
        opt: str = "adamw",
        width_mult: float = 1.0,
    ) -> None:
        self.spec = spec
        self.device = torch.device(spec.device)
        self._is_cuda = self.device.type == "cuda"
        if self._is_cuda:
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
        else:
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self._use_bf16 = self._is_cuda and torch.cuda.is_bf16_supported()
        self._amp_dtype = torch.bfloat16 if self._use_bf16 else torch.float32
        self._render_fmt = "nhwc_bf16" if self._use_bf16 else "nhwc_f32"
        # Skip per-tick RGB rendering in AtariCUDAEnv.step(); render ONLY active deciding envs on GPU!
        self.preferred_obs_format = "none" if self._is_cuda else "nhwc_f32"
        torch.manual_seed(spec.seed)
        np.random.seed(spec.seed & 0xFFFFFFFF)
        self._rng = np.random.default_rng(spec.seed + 37)

        self.option_lengths = _parse_option_lengths(option_lengths)
        self.num_lengths = len(self.option_lengths)
        self.max_opt_len = max(self.option_lengths)
        self.num_options = int(spec.num_actions) * self.num_lengths
        self._len_table_gpu = torch.tensor(self.option_lengths, dtype=torch.int32, device=self.device)
        self._len_table_np = np.array(self.option_lengths, dtype=np.int32)

        self.delib_cost = float(delib_cost)
        self.gamma = float(gamma)
        self.buffer_cap = max(256, int(buffer_size))
        self.state_ring_ticks = max(64, int(state_ring_ticks))
        self.batch_size = max(16, int(batch_size))
        self.learning_starts = min(self.buffer_cap, max(self.batch_size, int(learning_starts)))
        self.train_freq = max(1, int(train_freq))
        self.grad_steps = max(1, int(grad_steps))
        self.decisions_per_update = max(0, int(decisions_per_update))
        self.tau = float(tau)
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_steps = max(1_000, int(eps_decay_steps))
        self.eval_eps = float(eval_eps)
        self.max_grad_norm = float(max_grad_norm)
        if isinstance(width_mult, bool) or not math.isfinite(float(width_mult)) or float(width_mult) <= 0.0:
            raise ValueError(f"width_mult must be finite and > 0, got {width_mult!r}")
        self.width_mult = float(width_mult)

        c_in = int(spec.obs_shape[0])
        self.q_net = _DuelingOptionCNN(c_in, self.num_options, int(hidden_size), width_mult=self.width_mult).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.target = _DuelingOptionCNN(c_in, self.num_options, int(hidden_size), width_mult=self.width_mult).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.target.load_state_dict(self.q_net.state_dict())
        self.target.eval()
        self._q_params = list(self.q_net.parameters())
        self._t_params = list(self.target.parameters())
        self._is_hb = opt.strip().lower().startswith("hb:")
        self.optimizer = _make_opt(self._q_params, opt, float(lr), float(weight_decay), self.device)

        self._fwd_bwd_fn: Any = self._fwd_bwd_step
        self._train_fn: Any = self._full_step
        if self._is_cuda:
            if self._is_hb:
                self._fwd_bwd_fn = torch.compile(self._fwd_bwd_step, mode="default")
            else:
                self._train_fn = torch.compile(self._full_step, mode="default")

        # Lazy CPU & GPU buffers
        self.buf: _CPUSMDPBuffer | None = None
        self._cpu_state_init = False
        self._gpu_ring: _GPUSMDPRing | None = None
        self._gpu_obs_act: torch.Tensor | None = None
        self._gpu_obs_b: torch.Tensor | None = None
        self._gpu_nobs_b: torch.Tensor | None = None
        self._gpu_diag_buf: torch.Tensor | None = None

        # Per-env GPU training option state (allocated on first act_gpu)
        self._has_prev_gpu = False
        self._tr_repeat_left: torch.Tensor | None = None
        self._tr_committed_base: torch.Tensor | None = None
        self._tr_committed_exp: torch.Tensor | None = None
        self._tr_start_t: torch.Tensor | None = None
        self._tr_steps_taken: torch.Tensor | None = None
        self._tr_accum_rew: torch.Tensor | None = None
        self._tr_disc: torch.Tensor | None = None
        self._tr_has_opt: torch.Tensor | None = None

        # Per-env GPU eval option state (strictly isolated from training!)
        self._ev_n = 0
        self._ev_ring_cap = max(8, int(spec.frame_stack) + 2)
        self._ev_ring_states: torch.Tensor | None = None
        self._ev_ring_resets: torch.Tensor | None = None
        self._ev_w_cur = 0
        self._ev_tick = 0
        self._ev_obs_act: torch.Tensor | None = None
        self._ev_repeat_left: torch.Tensor | None = None
        self._ev_committed_base: torch.Tensor | None = None
        self._ev_alive: torch.Tensor | None = None

        # CPU eval option state (strictly isolated from training!)
        self._cpu_ev_n = 0
        self._cpu_ev_repeat_left: np.ndarray | None = None
        self._cpu_ev_committed_base: np.ndarray | None = None

        # Counters & compute telemetry (kept on-device to avoid per-tick GPU->CPU syncs!)
        self._t0 = time.perf_counter()
        self._ticks = 0
        self._env_steps = 0
        self._decisions_total = 0
        self._decisions_since_update = 0
        self._train_len_counts = torch.zeros(self.num_lengths, dtype=torch.int64, device=self.device)
        # Windowed training telemetry (reset at each diagnostics() call for phase-local elasticity tracking)
        self._win_env_steps = 0
        self._win_decisions = 0
        self._win_len_counts = torch.zeros(self.num_lengths, dtype=torch.int64, device=self.device)
        self._eval_decisions = 0
        self._eval_steps_t = torch.zeros((), dtype=torch.int64, device=self.device)
        self._eval_episodes_t = torch.zeros((), dtype=torch.int64, device=self.device)
        self._eval_len_counts = torch.zeros(self.num_lengths, dtype=torch.int64, device=self.device)
        # Running Pearson stats on-device: [n, sx, sy, sxx, syy, sxy] for x = 1/k_t, y = Q_gap
        self._ev_corr = torch.zeros(6, dtype=torch.float64, device=self.device)
        self._inv_len_table_f64 = 1.0 / torch.tensor(self.option_lengths, dtype=torch.float64, device=self.device)
        self.updates = 0
        self._last_q_t = torch.zeros((), dtype=torch.float32, device=self.device)

    def _eps(self) -> float:
        frac = min(1.0, float(self._env_steps) / float(self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def _to_float(self, obs_u8: torch.Tensor) -> torch.Tensor:
        return (
            obs_u8.to(device=self.device, dtype=self._amp_dtype, memory_format=torch.channels_last, non_blocking=self._is_cuda)
            .mul_(1.0 / 255.0)
        )

    def _ensure_cpu_bufs(self) -> _CPUSMDPBuffer:
        if self.buf is None:
            self.buf = _CPUSMDPBuffer(self.buffer_cap, self.spec.obs_shape)
        if not self._cpu_state_init:
            n = self.spec.num_envs
            self._cpu_has_prev = False
            self._cpu_repeat_left = np.zeros(n, dtype=np.int32)
            self._cpu_committed_base = np.zeros(n, dtype=np.int32)
            self._cpu_committed_exp = np.zeros(n, dtype=np.int64)
            self._cpu_start_obs = np.zeros((n, *self.spec.obs_shape), dtype=np.uint8)
            self._cpu_steps_taken = np.zeros(n, dtype=np.int32)
            self._cpu_accum_rew = np.zeros(n, dtype=np.float32)
            self._cpu_disc = np.ones(n, dtype=np.float32)
            self._cpu_has_opt = np.zeros(n, dtype=bool)
            self._cpu_state_init = True
        return self.buf

    def _fwd_bwd_step(
        self,
        obs_f: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        done: torch.Tensor,
        next_f: torch.Tensor,
        opt_steps: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            next_a = self.q_net(next_f).float().argmax(dim=-1, keepdim=True)
            next_q = self.target(next_f).float().gather(1, next_a).squeeze(1)
            gamma_k = torch.pow(self.gamma, opt_steps.float())
            target = rew + gamma_k * (1.0 - done) * next_q

        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            q_all = self.q_net(obs_f)
        q_sa = q_all.float().gather(1, act.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self._q_params, self.max_grad_norm)
        return q_sa.detach().mean()

    def _full_step(
        self,
        obs_f: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        done: torch.Tensor,
        next_f: torch.Tensor,
        opt_steps: torch.Tensor,
    ) -> torch.Tensor:
        q_mean = self._fwd_bwd_step(obs_f, act, rew, done, next_f, opt_steps)
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(self._t_params, self._q_params, self.tau)
        return q_mean

    def _train_on_batch(
        self,
        obs_f: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        done: torch.Tensor,
        next_f: torch.Tensor,
        opt_steps: torch.Tensor,
    ) -> None:
        if self._is_hb:
            q_mean = self._fwd_bwd_fn(obs_f, act, rew, done, next_f, opt_steps)
            self.optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(self._t_params, self._q_params, self.tau)
        else:
            q_mean = self._train_fn(obs_f, act, rew, done, next_f, opt_steps)
        self._last_q_t = q_mean
        self.updates += 1

    def _record_eval_decisions(self, q_vals: torch.Tensor, chosen_len_idx: torch.Tensor) -> None:
        m = int(chosen_len_idx.numel())
        self._eval_decisions += m
        if m == 0:
            return
        self._eval_len_counts.add_(torch.bincount(chosen_len_idx, minlength=self.num_lengths))
        # Criticality correlation accumulated on-device: x = 1 / k_t (reactivity), y = Q_max - Q_mean
        x = self._inv_len_table_f64[chosen_len_idx]
        qf = q_vals.detach().to(torch.float64)
        y = qf.max(dim=-1).values - qf.mean(dim=-1)
        self._ev_corr[0] += float(m)
        self._ev_corr[1] += x.sum()
        self._ev_corr[2] += y.sum()
        self._ev_corr[3] += (x * x).sum()
        self._ev_corr[4] += (y * y).sum()
        self._ev_corr[5] += (x * y).sum()

    def _reset_eval_stats(self) -> None:
        self._eval_decisions = 0
        self._eval_steps_t.zero_()
        self._eval_episodes_t.zero_()
        self._eval_len_counts.zero_()
        self._ev_corr.zero_()

    @staticmethod
    def _bucket_size(n_act: int, max_n: int) -> int:
        if n_act <= 16:
            return min(max_n, 16)
        return min(max_n, 1 << (n_act - 1).bit_length())

    def _select_options_gpu(
        self, obs_nchw: torch.Tensor, eps: float, *, n_valid: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            q = self.q_net(obs_nchw).float()
        if n_valid is not None and n_valid < int(q.shape[0]):
            q = q[:n_valid]
        greedy = q.argmax(dim=-1)
        if eps > 0.0:
            m = int(greedy.shape[0])
            rand_mask = torch.rand(m, device=self.device) < eps
            rand_opt = torch.randint(0, self.num_options, (m,), dtype=torch.int64, device=self.device)
            chosen = torch.where(rand_mask, rand_opt, greedy)
        else:
            chosen = greedy
        return chosen, q

    def act(self, obs: np.ndarray, rewards: np.ndarray, dones: np.ndarray, *, eval_mode: bool = False) -> np.ndarray:
        n = int(obs.shape[0])
        if eval_mode:
            is_reset = self._cpu_ev_repeat_left is None or self._cpu_ev_n != n or bool(np.all(dones == 3))
            if is_reset:
                self._cpu_ev_n = n
                self._cpu_ev_repeat_left = np.zeros(n, dtype=np.int32)
                self._cpu_ev_committed_base = np.zeros(n, dtype=np.int32)
                self._reset_eval_stats()
            else:
                self._eval_episodes_t += int(np.sum(dones >= 2))
            assert self._cpu_ev_committed_base is not None and self._cpu_ev_repeat_left is not None
            self._eval_steps_t += n
            self._cpu_ev_repeat_left = np.where(dones > 0, 0, self._cpu_ev_repeat_left)
            active = np.nonzero(self._cpu_ev_repeat_left <= 0)[0]
            if active.size > 0:
                obs_t = self._to_float(torch.as_tensor(obs[active], dtype=torch.uint8, device=self.device))
                chosen_t, q_t = self._select_options_gpu(obs_t, self.eval_eps)
                chosen_np = chosen_t.cpu().numpy()
                base_np = (chosen_np // self.num_lengths).astype(np.int32)
                len_idx_t = chosen_t % self.num_lengths
                lens_np = self._len_table_np[chosen_np % self.num_lengths]
                self._cpu_ev_committed_base[active] = base_np
                self._cpu_ev_repeat_left[active] = lens_np
                self._record_eval_decisions(q_t, len_idx_t)
            self._cpu_ev_repeat_left -= 1
            return self._cpu_ev_committed_base.copy()

        buf = self._ensure_cpu_bufs()
        if self._cpu_has_prev:
            r_sym = (np.sign(rewards) * np.log1p(np.abs(rewards))).astype(np.float32)
            d_bin = (dones > 0).astype(np.float32)
            self._cpu_accum_rew += self._cpu_disc * r_sym
            self._cpu_disc *= self.gamma
            self._cpu_steps_taken += 1
            self._cpu_repeat_left -= 1
            ended = (self._cpu_repeat_left <= 0) | (dones > 0)
            self._cpu_repeat_left = np.where(dones > 0, 0, self._cpu_repeat_left)
            done_idx = np.nonzero(ended & self._cpu_has_opt)[0]
            if done_idx.size > 0:
                buf.add(
                    self._cpu_start_obs[done_idx],
                    self._cpu_committed_exp[done_idx],
                    self._cpu_accum_rew[done_idx] - self.delib_cost,
                    d_bin[done_idx],
                    obs[done_idx],
                    self._cpu_steps_taken[done_idx],
                )
                self._cpu_has_opt[done_idx] = False
            self._ticks += 1
            self._env_steps += n
            self._win_env_steps += n
            if buf.size >= self.learning_starts:
                n_up = self._scheduled_updates()
                for _ in range(n_up):
                    o_u8, a_b, r_b, d_b, no_u8, st_b = buf.sample(self.batch_size, self._rng, self.device)
                    self._train_on_batch(self._to_float(o_u8), a_b, r_b, d_b, self._to_float(no_u8), st_b)

        active = np.nonzero(self._cpu_repeat_left <= 0)[0]
        if active.size > 0:
            obs_t = self._to_float(torch.as_tensor(obs[active], dtype=torch.uint8, device=self.device))
            chosen_t, _ = self._select_options_gpu(obs_t, self._eps())
            chosen_np = chosen_t.cpu().numpy()
            len_idx_np = chosen_np % self.num_lengths
            self._cpu_committed_exp[active] = chosen_np
            self._cpu_committed_base[active] = (chosen_np // self.num_lengths).astype(np.int32)
            self._cpu_repeat_left[active] = self._len_table_np[len_idx_np]
            self._cpu_start_obs[active] = obs[active]
            self._cpu_steps_taken[active] = 0
            self._cpu_accum_rew[active] = 0.0
            self._cpu_disc[active] = 1.0
            self._cpu_has_opt[active] = True
            self._decisions_total += int(active.size)
            self._decisions_since_update += int(active.size)
            self._win_decisions += int(active.size)
            counts = torch.bincount(chosen_t % self.num_lengths, minlength=self.num_lengths)
            self._train_len_counts.add_(counts)
            self._win_len_counts.add_(counts)
        self._cpu_has_prev = True
        return self._cpu_committed_base.copy()

    def _scheduled_updates(self) -> int:
        if self.decisions_per_update > 0:
            n_up = self._decisions_since_update // self.decisions_per_update
            self._decisions_since_update -= n_up * self.decisions_per_update
            return int(n_up)
        return self.grad_steps if (self._ticks % self.train_freq == 0) else 0

    def _act_gpu_eval(self, states_t: torch.Tensor, dones_t: torch.Tensor, stream: int) -> torch.Tensor:
        m_tot = int(states_t.shape[0])
        st_b = int(states_t.shape[1])
        c_in, h_px, w_px = (int(v) for v in self.spec.obs_shape)
        is_reset_tick = self._ev_ring_states is None or self._ev_n != m_tot or bool((dones_t == 3).all().item())
        if self._ev_ring_states is None or self._ev_n != m_tot:
            self._ev_n = m_tot
            self._ev_ring_states = torch.empty((self._ev_ring_cap, m_tot, st_b), dtype=torch.uint8, device=self.device)
            self._ev_ring_resets = torch.ones((self._ev_ring_cap, m_tot), dtype=torch.uint8, device=self.device)
            self._ev_obs_act = torch.zeros((m_tot, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)
            self._ev_repeat_left = torch.zeros(m_tot, dtype=torch.int32, device=self.device)
            self._ev_committed_base = torch.zeros(m_tot, dtype=torch.int32, device=self.device)
            self._ev_alive = torch.ones(m_tot, dtype=torch.bool, device=self.device)
        assert (
            self._ev_ring_states is not None
            and self._ev_ring_resets is not None
            and self._ev_obs_act is not None
            and self._ev_repeat_left is not None
            and self._ev_committed_base is not None
            and self._ev_alive is not None
        )
        if is_reset_tick:
            self._ev_w_cur = 0
            self._ev_tick = 0
            self._ev_repeat_left.zero_()
            self._ev_committed_base.zero_()
            self._ev_alive.fill_(True)
            self._reset_eval_stats()
        elif self._ev_tick > 0:
            prev_slot = (self._ev_w_cur - 1) % self._ev_ring_cap
            # Completed eval slots are masked off in eval_step, leaving their AtariEnvState bytes frozen.
            changed = (states_t != self._ev_ring_states[prev_slot]).any(dim=1)
            self._ev_alive.logical_and_(changed)
            self._eval_episodes_t.add_(((dones_t >= 2) & self._ev_alive).sum())

        slot = self._ev_w_cur
        self._ev_ring_states[slot].copy_(states_t)
        if is_reset_tick:
            self._ev_ring_resets[slot].fill_(1)
        else:
            self._ev_ring_resets[slot].copy_((dones_t >= 2).to(torch.uint8))

        self._eval_steps_t.add_(self._ev_alive.sum())
        self._ev_repeat_left = torch.where(dones_t > 0, torch.zeros_like(self._ev_repeat_left), self._ev_repeat_left)
        active = torch.nonzero((self._ev_repeat_left <= 0) & self._ev_alive, as_tuple=False).squeeze(1)
        n_act = int(active.numel())
        if n_act > 0:
            t_idx = torch.full((n_act,), slot, dtype=torch.int64, device=self.device)
            out_slice = self._ev_obs_act[:n_act]
            render_fifo_single_gpu(
                self._ev_ring_states,
                self._ev_ring_resets,
                t_idx,
                active.contiguous(),
                out_slice,
                frame_stack=self.spec.frame_stack,
                obs_format=self._render_fmt,
                stream=stream,
            )
            b_pad = self._bucket_size(n_act, m_tot)
            chosen_t, q_t = self._select_options_gpu(
                self._ev_obs_act[:b_pad].permute(0, 3, 1, 2), self.eval_eps, n_valid=n_act
            )
            len_idx = chosen_t % self.num_lengths
            self._ev_committed_base[active] = (chosen_t // self.num_lengths).to(torch.int32)
            self._ev_repeat_left[active] = self._len_table_gpu[len_idx]
            self._record_eval_decisions(q_t, len_idx)

        self._ev_repeat_left.sub_(1)
        self._ev_w_cur = (slot + 1) % self._ev_ring_cap
        self._ev_tick += 1
        return self._ev_committed_base

    def act_gpu(
        self,
        obs_gpu: Any,
        states_gpu: Any,
        rewards_gpu: Any,
        dones_gpu: Any,
        *,
        eval_mode: bool = False,
        stream: int = 0,
    ) -> torch.Tensor:
        states_t = torch.from_dlpack(states_gpu)
        dones_t = torch.from_dlpack(dones_gpu)
        if eval_mode:
            return self._act_gpu_eval(states_t, dones_t, stream)

        rewards_t = torch.from_dlpack(rewards_gpu)
        n = int(states_t.shape[0])
        if self._gpu_ring is None:
            st_b = int(states_t.shape[1])
            c_in, h_px, w_px = (int(v) for v in self.spec.obs_shape)
            self._gpu_ring = _GPUSMDPRing(
                self.buffer_cap,
                self.state_ring_ticks,
                n,
                self.spec.frame_stack,
                self.max_opt_len,
                st_b,
                self.device,
            )
            self._gpu_obs_act = torch.zeros((n, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)
            self._gpu_obs_b = torch.empty((self.batch_size, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)
            self._gpu_nobs_b = torch.empty((self.batch_size, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)
            self._gpu_diag_buf = torch.empty((64, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)
            self._tr_repeat_left = torch.zeros(n, dtype=torch.int32, device=self.device)
            self._tr_committed_base = torch.zeros(n, dtype=torch.int32, device=self.device)
            self._tr_committed_exp = torch.zeros(n, dtype=torch.int64, device=self.device)
            self._tr_start_t = torch.zeros(n, dtype=torch.int64, device=self.device)
            self._tr_steps_taken = torch.zeros(n, dtype=torch.int32, device=self.device)
            self._tr_accum_rew = torch.zeros(n, dtype=torch.float32, device=self.device)
            self._tr_disc = torch.ones(n, dtype=torch.float32, device=self.device)
            self._tr_has_opt = torch.zeros(n, dtype=torch.bool, device=self.device)

        assert (
            self._gpu_ring is not None
            and self._gpu_obs_act is not None
            and self._gpu_obs_b is not None
            and self._gpu_nobs_b is not None
            and self._tr_repeat_left is not None
            and self._tr_committed_base is not None
            and self._tr_committed_exp is not None
            and self._tr_start_t is not None
            and self._tr_steps_taken is not None
            and self._tr_accum_rew is not None
            and self._tr_disc is not None
            and self._tr_has_opt is not None
        )

        slot = self._gpu_ring.write_state(states_t, dones_t, has_prev=self._has_prev_gpu)

        if self._has_prev_gpu:
            r_sym = torch.sign(rewards_t) * torch.log1p(rewards_t.abs())
            d_bin = (dones_t > 0).float()
            self._tr_accum_rew.add_(self._tr_disc * r_sym)
            self._tr_disc.mul_(self.gamma)
            self._tr_steps_taken.add_(1)
            self._tr_repeat_left.sub_(1)

            ended = (self._tr_repeat_left <= 0) | (dones_t > 0)
            self._tr_repeat_left = torch.where(dones_t > 0, torch.zeros_like(self._tr_repeat_left), self._tr_repeat_left)
            done_idx = torch.nonzero(ended & self._tr_has_opt, as_tuple=False).squeeze(1)
            if int(done_idx.numel()) > 0:
                self._gpu_ring.append_completed(
                    self._tr_start_t[done_idx],
                    done_idx,
                    self._tr_committed_exp[done_idx],
                    self._tr_accum_rew[done_idx] - self.delib_cost,
                    d_bin[done_idx],
                    self._tr_steps_taken[done_idx],
                )
                self._tr_has_opt[done_idx] = False

            self._ticks += 1
            self._env_steps += n
            self._win_env_steps += n
            if self._gpu_ring.live_size >= self.learning_starts:
                n_up = self._scheduled_updates()
                for _ in range(n_up):
                    o_f, a_b, r_b, d_b, no_f, st_b = self._gpu_ring.sample(
                        self.batch_size,
                        self._gpu_obs_b,
                        self._gpu_nobs_b,
                        render_fmt=self._render_fmt,
                        stream=stream,
                    )
                    self._train_on_batch(o_f, a_b, r_b, d_b, no_f, st_b)

        # Sparse active-only rendering & CNN forward pass!
        active = torch.nonzero(self._tr_repeat_left <= 0, as_tuple=False).squeeze(1)
        n_act = int(active.numel())
        if n_act > 0:
            t_idx = torch.full((n_act,), slot, dtype=torch.int64, device=self.device)
            out_slice = self._gpu_obs_act[:n_act]
            render_fifo_single_gpu(
                self._gpu_ring.ring_states,
                self._gpu_ring.ring_resets,
                t_idx,
                active.contiguous(),
                out_slice,
                frame_stack=self.spec.frame_stack,
                obs_format=self._render_fmt,
                stream=stream,
            )
            b_pad = self._bucket_size(n_act, n)
            chosen_t, _ = self._select_options_gpu(
                self._gpu_obs_act[:b_pad].permute(0, 3, 1, 2), self._eps(), n_valid=n_act
            )
            len_idx = chosen_t % self.num_lengths
            self._tr_committed_exp[active] = chosen_t
            self._tr_committed_base[active] = (chosen_t // self.num_lengths).to(torch.int32)
            self._tr_repeat_left[active] = self._len_table_gpu[len_idx]
            self._tr_start_t[active] = slot
            self._tr_steps_taken[active] = 0
            self._tr_accum_rew[active] = 0.0
            self._tr_disc[active] = 1.0
            self._tr_has_opt[active] = True
            self._decisions_total += n_act
            self._decisions_since_update += n_act
            self._win_decisions += n_act
            counts = torch.bincount(len_idx, minlength=self.num_lengths)
            self._train_len_counts.add_(counts)
            self._win_len_counts.add_(counts)

        self._gpu_ring.advance_tick()
        self._has_prev_gpu = True
        return self._tr_committed_base

    def diagnostics(self, sample_obs: Any | None = None) -> dict[str, float]:
        out: dict[str, float] = {
            "updates": float(self.updates),
            "wall_seconds": float(time.perf_counter() - self._t0),
            "q_mean": float(self._last_q_t.item()),
            "eps": float(self._eps()),
            "train_decisions_total": float(self._decisions_total),
            "train_env_steps_total": float(self._env_steps),
        }
        base_hz = 60.0 / float(max(1, self.spec.frameskip))
        if self._decisions_total > 0:
            tr_mean_k = float(self._env_steps) / float(self._decisions_total)
            out["train_mean_option_len"] = tr_mean_k
            out["train_decision_hz"] = base_hz / max(1e-6, tr_mean_k)

        if self._win_decisions > 0:
            win_k = float(self._win_env_steps) / float(self._win_decisions)
            win_probs = self._win_len_counts.detach().cpu().numpy().astype(np.float64) / float(self._win_decisions)
            out["train_win_mean_option_len"] = win_k
            out["train_win_decision_hz"] = base_hz / max(1e-6, win_k)
            for k, p in zip(self.option_lengths, win_probs, strict=True):
                out[f"train_win_p_len_{k}"] = float(p)
            self._win_env_steps = 0
            self._win_decisions = 0
            self._win_len_counts.zero_()

        if self._eval_decisions > 0:
            ev_steps = float(self._eval_steps_t.item())
            ev_eps = float(self._eval_episodes_t.item())
            ev_mean_k = ev_steps / float(self._eval_decisions)
            probs = self._eval_len_counts.detach().cpu().numpy().astype(np.float64) / float(self._eval_decisions)
            nz = probs[probs > 0.0]
            ent = float(-(nz * np.log(nz)).sum()) if nz.size > 0 else 0.0
            out["eval_mean_option_len"] = ev_mean_k
            out["eval_decision_hz"] = base_hz / max(1e-6, ev_mean_k)
            out["eval_decisions"] = float(self._eval_decisions)
            out["eval_steps"] = ev_steps
            if ev_eps >= 1.0:
                out["eval_decisions_per_ep"] = float(self._eval_decisions) / ev_eps
            out["eval_opt_len_entropy"] = ent
            for k, p in zip(self.option_lengths, probs, strict=True):
                out[f"eval_p_len_{k}"] = float(p)
            c_np = self._ev_corr.detach().cpu().numpy()
            if c_np[0] >= 8.0:
                n_f, sx, sy, sxx, syy, sxy = (float(v) for v in c_np)
                vx = sxx - (sx * sx) / n_f
                vy = syy - (sy * sy) / n_f
                if vx > 1e-12 and vy > 1e-12:
                    cov = sxy - (sx * sy) / n_f
                    out["eval_criticality_corr"] = float(cov / math.sqrt(vx * vy))

        # Feature rank & dormancy (eager, <= 64 samples)
        x: torch.Tensor | None = None
        if sample_obs is not None:
            if isinstance(sample_obs, np.ndarray):
                if sample_obs.ndim == 4 and int(sample_obs.shape[0]) >= 2:
                    x = self._to_float(torch.as_tensor(sample_obs[:64], dtype=torch.uint8, device=self.device))
            else:
                t = sample_obs if isinstance(sample_obs, torch.Tensor) else torch.from_dlpack(sample_obs)
                if t.ndim == 4 and int(t.shape[0]) >= 2:
                    t = t[:64]
                    if int(t.shape[1]) != int(self.spec.obs_shape[0]):
                        t = t.permute(0, 3, 1, 2)
                    x = (
                        self._to_float(t)
                        if t.dtype == torch.uint8
                        else t.to(device=self.device, dtype=self._amp_dtype, memory_format=torch.channels_last)
                    )
        elif self._gpu_ring is not None and self._gpu_diag_buf is not None:
            x = self._gpu_ring.sample_obs_only(64, self._gpu_diag_buf, render_fmt=self._render_fmt, stream=0)
        if x is not None and int(x.shape[0]) >= 2:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
                h = self.q_net.features(x).float()
            mean_act = h.abs().mean(dim=0)
            out["dormant_frac"] = float((mean_act <= 0.025 * (mean_act.mean() + 1e-8)).float().mean().item())
            out["feature_rank"] = _effective_rank(h)
        return out

    def save(self, path: str) -> None:
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target": self.target.state_dict(),
                "updates": self.updates,
                "option_lengths": self.option_lengths,
            },
            path,
        )

    def load(self, path: str) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=True)
        self.q_net.load_state_dict(ck["q_net"])
        self.target.load_state_dict(ck["target"])
        self.updates = int(ck.get("updates", 0))
