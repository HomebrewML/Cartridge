"""Standalone boundary-free visual Double Dueling DQN (1-state GPU FIFO ring + CPU FIFO replay)."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cartridge.agent import Agent, EnvSpec
from cartridge.cuda_env import render_fifo_pairs_gpu

_RR_MAP: dict[int, tuple[int, int]] = {
    -2: (4, 1),
    -1: (2, 1),
    0: (1, 1),
    1: (1, 2),
    2: (1, 4),
    3: (1, 8),
}

SEARCH_SPACE: list[dict[str, object]] = [
    {"name": "lr", "low": 5e-5, "high": 8e-4, "log": True, "role": "lr"},
    {"name": "tau", "low": 0.002, "high": 0.05, "log": True, "role": "generic"},
    {"name": "eps_end", "low": 0.01, "high": 0.12, "log": True, "role": "generic"},
    {"name": "grad_steps", "low": 1, "high": 4, "log": False, "is_int": True, "role": "generic"},
]


def search_space_for(hparams: dict[str, object]) -> list[dict[str, object]]:
    """Return replay-aware search bounds (classic for small uniform FIFO; wide RR-based for recency/large buffers)."""
    mode = str(hparams.get("replay_mode", "fifo")).strip().lower()
    buf_sz = int(hparams.get("buffer_size", 50_000))
    if mode == "recency" or buf_sz >= 500_000 or hparams.get("rr_level") is not None:
        space: list[dict[str, object]] = [
            {"name": "lr", "low": 3e-5, "high": 2.5e-3, "log": True, "role": "lr"},
            {"name": "tau", "low": 0.001, "high": 0.2, "log": True, "role": "generic"},
            {"name": "eps_end", "low": 0.005, "high": 0.15, "log": True, "role": "generic"},
            {"name": "rr_level", "low": -2, "high": 2, "log": False, "is_int": True, "role": "generic"},
        ]
        if mode == "recency" and "recent_frac" not in hparams:
            space.append({"name": "recent_frac", "low": 0.0, "high": 0.75, "log": False, "role": "generic"})
        return space
    return [dict(item) for item in SEARCH_SPACE]


def _ortho(layer: nn.Module, gain: float) -> nn.Module:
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
        return torch.optim.AdamW(plist, lr=lr, weight_decay=weight_decay, eps=1e-5, fused=is_cuda)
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


def _dlpack_obs(obs_gpu: Any) -> torch.Tensor:
    return torch.from_dlpack(obs_gpu).permute(0, 3, 1, 2)


class _DuelingCNN(nn.Module):
    def __init__(self, in_channels: int, num_actions: int, hidden_size: int, width_mult: float = 1.0) -> None:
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
        self.adv = _ortho(nn.Linear(h_dim, num_actions), 0.01)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.fc(self.conv(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        v = self.val(h)
        a = self.adv(h)
        return v + a - a.mean(dim=-1, keepdim=True)


class _FIFOBuffer:
    """Compact lazily-growing uint8 circular FIFO replay buffer (CPU fallback)."""

    def __init__(self, capacity: int, obs_shape: tuple[int, int, int]) -> None:
        self.max_cap = max(256, int(capacity))
        self.obs_shape = obs_shape
        self.cap = min(4096, self.max_cap)
        self.obs = np.empty((self.cap, *obs_shape), dtype=np.uint8)
        self.next_obs = np.empty((self.cap, *obs_shape), dtype=np.uint8)
        self.act = np.empty(self.cap, dtype=np.int64)
        self.rew = np.empty(self.cap, dtype=np.float32)
        self.done = np.empty(self.cap, dtype=np.float32)
        self.size = 0
        self.ptr = 0
        self.last_sample_age = 0.0

    def _grow(self, needed: int) -> None:
        if self.cap >= self.max_cap:
            return
        new_cap = self.cap
        while new_cap < needed and new_cap < self.max_cap:
            new_cap = min(self.max_cap, new_cap * 2)
        if new_cap == self.cap:
            return
        n_obs = np.empty((new_cap, *self.obs_shape), dtype=np.uint8)
        n_nobs = np.empty((new_cap, *self.obs_shape), dtype=np.uint8)
        n_act = np.empty(new_cap, dtype=np.int64)
        n_rew = np.empty(new_cap, dtype=np.float32)
        n_done = np.empty(new_cap, dtype=np.float32)
        n_obs[: self.size] = self.obs[: self.size]
        n_nobs[: self.size] = self.next_obs[: self.size]
        n_act[: self.size] = self.act[: self.size]
        n_rew[: self.size] = self.rew[: self.size]
        n_done[: self.size] = self.done[: self.size]
        self.obs, self.next_obs, self.act, self.rew, self.done = n_obs, n_nobs, n_act, n_rew, n_done
        self.cap = new_cap
        self.ptr = self.size

    def add_batch(self, obs: np.ndarray, act: np.ndarray, rew: np.ndarray, done: np.ndarray, next_obs: np.ndarray) -> None:
        n = int(obs.shape[0])
        if self.size + n > self.cap and self.cap < self.max_cap:
            self._grow(self.size + n)
        if n >= self.cap:
            self.obs[:] = obs[-self.cap :]
            self.next_obs[:] = next_obs[-self.cap :]
            self.act[:] = act[-self.cap :]
            self.rew[:] = rew[-self.cap :]
            self.done[:] = done[-self.cap :]
            self.size = self.cap
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.cap:
            self.obs[self.ptr : end] = obs
            self.next_obs[self.ptr : end] = next_obs
            self.act[self.ptr : end] = act
            self.rew[self.ptr : end] = rew
            self.done[self.ptr : end] = done
        else:
            k = self.cap - self.ptr
            self.obs[self.ptr :] = obs[:k]
            self.next_obs[self.ptr :] = next_obs[:k]
            self.act[self.ptr :] = act[:k]
            self.rew[self.ptr :] = rew[:k]
            self.done[self.ptr :] = done[:k]
            rem = n - k
            self.obs[:rem] = obs[k:]
            self.next_obs[:rem] = next_obs[k:]
            self.act[:rem] = act[k:]
            self.rew[:rem] = rew[k:]
            self.done[:rem] = done[k:]
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.cap, self.size + n)

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
        *,
        recent_frac: float = 0.0,
        recent_window: int = 250_000,
    ) -> tuple[torch.Tensor, ...]:
        if recent_frac > 0.0:
            n_rec = max(0, min(batch_size, round(batch_size * recent_frac)))
            rec_span = max(1, min(self.size, int(recent_window)))
            head = (self.size - 1) if self.size < self.cap else ((self.ptr - 1) % self.cap)
            if n_rec > 0:
                off_rec = rng.integers(0, rec_span, size=n_rec)
                idx_rec = (head - off_rec) % self.cap if self.size >= self.cap else (head - off_rec)
            else:
                idx_rec = np.empty(0, dtype=np.int64)
            n_uni = batch_size - n_rec
            if n_uni > 0:
                idx_uni = rng.integers(0, self.size, size=n_uni)
                idx = np.concatenate((idx_rec, idx_uni)) if n_rec > 0 else idx_uni
            else:
                idx = idx_rec
        else:
            idx = rng.integers(0, self.size, size=batch_size)
        ages = (self.size - 1) - idx if self.size < self.cap else (self.ptr - 1 - idx) % self.cap
        self.last_sample_age = float(np.mean(ages))
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.uint8, device=device),
            torch.as_tensor(self.act[idx], dtype=torch.long, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.uint8, device=device),
        )


class _GPUStateFIFOBuffer:
    """Zero-copy GPU 1-state circular FIFO ring (592 B/slot = 158x smaller than pixels!)."""

    def __init__(self, capacity: int, num_envs: int, frame_stack: int, state_nbytes: int, device: torch.device) -> None:
        self.n_envs = int(num_envs)
        self.fs = int(frame_stack)
        self.device = device
        self.t_cap = max(self.fs + 4, (int(capacity) + self.n_envs - 1) // self.n_envs + self.fs + 2)
        self.max_valid_ticks = self.t_cap - (self.fs + 2)
        self.ring_states = torch.empty((self.t_cap, self.n_envs, int(state_nbytes)), dtype=torch.uint8, device=device)
        self.ring_resets = torch.ones((self.t_cap, self.n_envs), dtype=torch.uint8, device=device)
        self.ring_act = torch.zeros((self.t_cap, self.n_envs), dtype=torch.long, device=device)
        self.ring_rew = torch.zeros((self.t_cap, self.n_envs), dtype=torch.float32, device=device)
        self.ring_done = torch.zeros((self.t_cap, self.n_envs), dtype=torch.float32, device=device)
        self._ones_u8 = torch.ones(self.n_envs, dtype=torch.uint8, device=device)
        self.w_cur = 0
        self.w_prev = -1
        self.valid_ticks = 0
        self.size = 0
        self.last_sample_age_t: torch.Tensor | None = None

    def push_state(self, states_t: torch.Tensor, dones_t: torch.Tensor, *, is_first: bool) -> None:
        self.ring_states[self.w_cur].copy_(states_t)
        self.ring_resets[self.w_cur].copy_(self._ones_u8 if is_first else (dones_t >= 2).to(torch.uint8))

    def finish_prev(self, rew_t: torch.Tensor, done_t: torch.Tensor) -> None:
        self.ring_rew[self.w_prev].copy_(rew_t)
        self.ring_done[self.w_prev].copy_(done_t)
        self.valid_ticks = min(self.max_valid_ticks, self.valid_ticks + 1)
        self.size = self.valid_ticks * self.n_envs

    def record_action_and_advance(self, act_t: torch.Tensor) -> None:
        self.ring_act[self.w_cur].copy_(act_t)
        self.w_prev = self.w_cur
        self.w_cur = (self.w_cur + 1) % self.t_cap

    def sample_render(
        self,
        batch_size: int,
        out_obs_buf: torch.Tensor,
        out_next_buf: torch.Tensor,
        *,
        obs_format: str,
        stream: int,
        recent_frac: float = 0.0,
        recent_window: int = 250_000,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if recent_frac > 0.0:
            n_rec = max(0, min(batch_size, round(batch_size * recent_frac)))
            rec_ticks = max(1, min(self.valid_ticks, (int(recent_window) + self.n_envs - 1) // self.n_envs))
            if n_rec >= batch_size:
                off = torch.randint(0, rec_ticks, (batch_size,), device=self.device)
            elif n_rec <= 0:
                off = torch.randint(0, self.valid_ticks, (batch_size,), device=self.device)
            else:
                off_rec = torch.randint(0, rec_ticks, (n_rec,), device=self.device)
                off_uni = torch.randint(0, self.valid_ticks, (batch_size - n_rec,), device=self.device)
                off = torch.cat((off_rec, off_uni), dim=0)
        else:
            off = torch.randint(0, self.valid_ticks, (batch_size,), device=self.device)
        self.last_sample_age_t = ((off.float().mean() + 0.5) * float(self.n_envs)).detach()
        t_idx = ((self.w_prev - off) % self.t_cap).contiguous()
        e_idx = torch.randint(0, self.n_envs, (batch_size,), device=self.device)
        render_fifo_pairs_gpu(
            self.ring_states,
            self.ring_resets,
            t_idx,
            e_idx,
            out_obs_buf,
            out_next_buf,
            frame_stack=self.fs,
            obs_format=obs_format,
            stream=stream,
        )
        return (
            out_obs_buf.permute(0, 3, 1, 2),
            self.ring_act[t_idx, e_idx],
            self.ring_rew[t_idx, e_idx],
            self.ring_done[t_idx, e_idx],
            out_next_buf.permute(0, 3, 1, 2),
        )


class DQNSubmission(Agent):
    """Standalone visual Double Dueling DQN with GPU 1-state FIFO ring and CPU FIFO fallback."""

    cost_weight: float = 3.0

    @classmethod
    def estimate_cost(cls, hparams: dict[str, Any] | None = None) -> float:
        hp = hparams or {}
        opt = str(hp.get("opt", "")).strip().lower()
        opt_mul = 1.4 if opt.startswith("hb:") else 1.0
        if hp.get("rr_level") is not None:
            tf, gs = _RR_MAP.get(int(hp["rr_level"]), (1, 2))
        else:
            tf = max(1, int(hp.get("train_freq", 1)))
            gs = max(1, int(hp.get("grad_steps", 2)))
        rr = float(gs) / float(tf)
        return (1.5 + 0.75 * rr) * opt_mul

    @classmethod
    def estimate_vram_gb(cls, hparams: dict[str, Any] | None = None) -> float:
        hp = hparams or {}
        buf = max(0, int(hp.get("buffer_size", 50_000)))
        wm = float(hp.get("width_mult", 1.0))
        bs = int(hp.get("batch_size", 256))
        return 1.6 + (0.6 if wm > 1.5 else 0.0) + (0.4 if bs >= 512 else 0.0) + float(buf) * 630.0 / float(1024**3)

    def __init__(
        self,
        spec: EnvSpec,
        *,
        hidden_size: int = 256,
        lr: float = 2.5e-4,
        gamma: float = 0.99,
        buffer_size: int = 50_000,
        batch_size: int = 256,
        learning_starts: int = 2_000,
        train_freq: int = 1,
        grad_steps: int = 2,
        rr_level: int | None = None,
        tau: float = 0.005,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 250_000,
        eval_eps: float = 0.05,
        max_grad_norm: float = 10.0,
        weight_decay: float = 0.0,
        opt: str = "adamw",
        width_mult: float = 1.0,
        replay_mode: str = "fifo",
        recent_frac: float | None = None,
        recent_window: int = 250_000,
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
        self.preferred_obs_format = "nhwc_bf16" if self._use_bf16 else "nhwc_f32"
        torch.manual_seed(spec.seed)
        self._rng = np.random.default_rng(spec.seed)

        self.gamma = float(gamma)
        self.buffer_cap = int(buffer_size)
        self.batch_size = max(16, int(batch_size))
        self.learning_starts = min(self.buffer_cap, max(self.batch_size, int(learning_starts)))
        if rr_level is not None:
            if isinstance(rr_level, bool) or int(rr_level) not in _RR_MAP:
                raise ValueError(f"Unknown rr_level={rr_level!r}; expected one of {sorted(_RR_MAP)}")
            lv = int(rr_level)
            self.train_freq, self.grad_steps = _RR_MAP[lv]
            self.rr_level: int | None = lv
        else:
            self.train_freq = max(1, int(train_freq))
            self.grad_steps = max(1, int(grad_steps))
            self.rr_level = None
        self.effective_rr = float(self.grad_steps) / float(self.train_freq)
        self.tau = float(tau)
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_steps = max(1, int(eps_decay_steps))
        self.eval_eps = float(eval_eps)
        self.max_grad_norm = float(max_grad_norm)
        if isinstance(width_mult, bool) or not math.isfinite(float(width_mult)) or float(width_mult) <= 0.0:
            raise ValueError(f"width_mult must be finite and > 0, got {width_mult!r}")
        self.width_mult = float(width_mult)
        mode = str(replay_mode).strip().lower()
        if mode not in ("fifo", "recency"):
            raise ValueError(f"Unknown replay_mode={replay_mode!r}; expected fifo|recency")
        self.replay_mode = mode
        if recent_frac is None:
            self.recent_frac = 0.5 if mode == "recency" else 0.0
        else:
            if isinstance(recent_frac, bool) or not math.isfinite(float(recent_frac)) or not (0.0 <= float(recent_frac) <= 1.0):
                raise ValueError(f"recent_frac must be finite in [0.0, 1.0], got {recent_frac!r}")
            self.recent_frac = float(recent_frac)
        if isinstance(recent_window, bool) or int(recent_window) < 1:
            raise ValueError(f"recent_window must be >= 1, got {recent_window!r}")
        self.recent_window = int(recent_window)

        c_in = int(spec.obs_shape[0])
        self.q_net = _DuelingCNN(c_in, spec.num_actions, int(hidden_size), width_mult=self.width_mult).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.target_net = _DuelingCNN(c_in, spec.num_actions, int(hidden_size), width_mult=self.width_mult).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.target_net.load_state_dict(self.q_net.state_dict())
        self._q_params = list(self.q_net.parameters())
        self._t_params = list(self.target_net.parameters())
        self._is_hb = opt.strip().lower().startswith("hb:")
        self.optimizer = _make_opt(self._q_params, opt, float(lr), float(weight_decay), self.device)
        self._fwd_bwd_fn: Any = self._fwd_bwd_step
        self._train_fn: Any = self._full_step
        if self._is_cuda:
            if self._is_hb:
                self._fwd_bwd_fn = torch.compile(self._fwd_bwd_step, mode="default")
            else:
                self._train_fn = torch.compile(self._full_step, mode="default")
        self.buf: _FIFOBuffer | None = None
        self._gpu_buf: _GPUStateFIFOBuffer | None = None
        self._gpu_obs_b: torch.Tensor | None = None
        self._gpu_nobs_b: torch.Tensor | None = None

        self._prev_obs: np.ndarray | None = None
        self._prev_act: np.ndarray | None = None
        self._has_prev_gpu = False
        self._env_steps = 0
        self._ticks = 0
        self.updates = 0

    def _to_float(self, obs_u8: torch.Tensor) -> torch.Tensor:
        return (
            obs_u8.to(device=self.device, dtype=self._amp_dtype, memory_format=torch.channels_last, non_blocking=self._is_cuda)
            .mul_(1.0 / 255.0)
        )

    def _epsilon(self) -> float:
        frac = min(1.0, self._env_steps / float(self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def _ensure_cpu_bufs(self) -> _FIFOBuffer:
        if self.buf is None:
            self.buf = _FIFOBuffer(self.buffer_cap, self.spec.obs_shape)
        return self.buf

    def _fwd_bwd_step(
        self, obs_f: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, done: torch.Tensor, next_f: torch.Tensor
    ) -> None:
        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            q_all = self.q_net(obs_f)
        q_val = q_all.float().gather(1, act.unsqueeze(1)).squeeze(1)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            next_act = self.q_net(next_f).argmax(dim=-1, keepdim=True)
            next_q = self.target_net(next_f).float().gather(1, next_act).squeeze(1)
            target = rew + self.gamma * (1.0 - done) * next_q

        loss = F.smooth_l1_loss(q_val, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self._q_params, self.max_grad_norm)

    def _full_step(
        self, obs_f: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, done: torch.Tensor, next_f: torch.Tensor
    ) -> None:
        self._fwd_bwd_step(obs_f, act, rew, done, next_f)
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(self._t_params, self._q_params, self.tau)

    def _train_on_batch(self, obs_f: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, done: torch.Tensor, next_f: torch.Tensor) -> None:
        if self._is_hb:
            self._fwd_bwd_fn(obs_f, act, rew, done, next_f)
            self.optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(self._t_params, self._q_params, self.tau)
        else:
            self._train_fn(obs_f, act, rew, done, next_f)
        self.updates += 1

    def _train_step(self) -> None:
        assert self.buf is not None
        obs_u8, act, rew, done, next_u8 = self.buf.sample(
            self.batch_size,
            self._rng,
            self.device,
            recent_frac=self.recent_frac,
            recent_window=self.recent_window,
        )
        self._train_on_batch(self._to_float(obs_u8), act, rew, done, self._to_float(next_u8))

    def act(self, obs: np.ndarray, rewards: np.ndarray, dones: np.ndarray, *, eval_mode: bool = False) -> np.ndarray:
        n = int(obs.shape[0])
        if eval_mode:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
                q = self.q_net(self._to_float(torch.as_tensor(obs, dtype=torch.uint8, device=self.device)))
                greedy = q.argmax(dim=-1).cpu().numpy().astype(np.int32)
            rand_mask = self._rng.random(n) < self.eval_eps
            if np.any(rand_mask):
                greedy[rand_mask] = self._rng.integers(0, self.spec.num_actions, size=int(rand_mask.sum()), dtype=np.int32)
            return greedy

        buf = self._ensure_cpu_bufs()
        if self._prev_obs is not None and self._prev_act is not None:
            r_sym = np.sign(rewards) * np.log1p(np.abs(rewards))
            d_bin = (dones > 0).astype(np.float32)
            buf.add_batch(self._prev_obs, self._prev_act, r_sym.astype(np.float32), d_bin, obs)
            self._env_steps += n
            self._ticks += 1
            if buf.size >= self.learning_starts and self._ticks % self.train_freq == 0:
                for _ in range(self.grad_steps):
                    self._train_step()

        eps = self._epsilon()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            q = self.q_net(self._to_float(torch.as_tensor(obs, dtype=torch.uint8, device=self.device)))
            acts = q.argmax(dim=-1).cpu().numpy().astype(np.int32)
        rand_mask = self._rng.random(n) < eps
        if np.any(rand_mask):
            acts[rand_mask] = self._rng.integers(0, self.spec.num_actions, size=int(rand_mask.sum()), dtype=np.int32)

        self._prev_obs = obs.copy()
        self._prev_act = acts.copy()
        return acts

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
        obs_t = _dlpack_obs(obs_gpu)
        n = int(obs_t.shape[0])
        if eval_mode:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
                greedy = self.q_net(obs_t).argmax(dim=-1).to(torch.int32)
            if self.eval_eps > 0.0:
                rmask = torch.rand(n, device=self.device) < self.eval_eps
                rands = torch.randint(0, self.spec.num_actions, (n,), dtype=torch.int32, device=self.device)
                greedy = torch.where(rmask, rands, greedy)
            return greedy

        states_t = torch.from_dlpack(states_gpu)
        rewards_t = torch.from_dlpack(rewards_gpu)
        dones_t = torch.from_dlpack(dones_gpu)
        if self._gpu_buf is None:
            c_in, h_px, w_px = (int(v) for v in self.spec.obs_shape)
            self._gpu_buf = _GPUStateFIFOBuffer(
                self.buffer_cap, self.spec.num_envs, self.spec.frame_stack, int(states_t.shape[1]), self.device
            )
            self._gpu_obs_b = torch.empty((self.batch_size, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)
            self._gpu_nobs_b = torch.empty((self.batch_size, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)

        self._gpu_buf.push_state(states_t, dones_t, is_first=not self._has_prev_gpu)
        if self._has_prev_gpu:
            r_sym = torch.sign(rewards_t) * torch.log1p(rewards_t.abs())
            d_bin = (dones_t > 0).float()
            self._gpu_buf.finish_prev(r_sym, d_bin)
            self._env_steps += n
            self._ticks += 1
            if self._gpu_buf.size >= self.learning_starts and self._ticks % self.train_freq == 0:
                assert self._gpu_obs_b is not None and self._gpu_nobs_b is not None
                for _ in range(self.grad_steps):
                    o_f, act_b, rew_b, done_b, no_f = self._gpu_buf.sample_render(
                        self.batch_size,
                        self._gpu_obs_b,
                        self._gpu_nobs_b,
                        obs_format=self.preferred_obs_format,
                        stream=stream,
                        recent_frac=self.recent_frac,
                        recent_window=self.recent_window,
                    )
                    self._train_on_batch(o_f, act_b, rew_b, done_b, no_f)

        eps = self._epsilon()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            acts = self.q_net(obs_t).argmax(dim=-1)
        if eps > 0.0:
            rmask = torch.rand(n, device=self.device) < eps
            rands = torch.randint(0, self.spec.num_actions, (n,), dtype=torch.long, device=self.device)
            acts = torch.where(rmask, rands, acts)
        self._gpu_buf.record_action_and_advance(acts)
        self._has_prev_gpu = True
        return acts.to(torch.int32)

    def diagnostics(self, sample_obs: Any | None = None) -> dict[str, float]:
        bsize = float(self._gpu_buf.size) if self._gpu_buf is not None else (float(self.buf.size) if self.buf is not None else 0.0)
        out: dict[str, float] = {
            "updates": float(self.updates),
            "buffer_size": bsize,
            "buffer_fill_frac": float(min(1.0, bsize / max(1.0, float(self.buffer_cap)))),
            "effective_rr": float(self.effective_rr),
        }
        if self._gpu_buf is not None and self._gpu_buf.valid_ticks > 0:
            age_t = self._gpu_buf.last_sample_age_t
            out["sample_age_steps"] = float(age_t.item()) if age_t is not None else 0.0
        elif self.buf is not None:
            out["sample_age_steps"] = float(self.buf.last_sample_age)
        else:
            out["sample_age_steps"] = 0.0
        if sample_obs is None:
            return out
        if isinstance(sample_obs, np.ndarray):
            if sample_obs.ndim != 4 or int(sample_obs.shape[0]) < 2:
                return out
            arr = sample_obs[: min(64, int(sample_obs.shape[0]))]
            x = self._to_float(torch.as_tensor(arr, dtype=torch.uint8, device=self.device))
        else:
            t = sample_obs if isinstance(sample_obs, torch.Tensor) else torch.from_dlpack(sample_obs)
            if t.ndim != 4 or int(t.shape[0]) < 2:
                return out
            t = t[: min(64, int(t.shape[0]))]
            if int(t.shape[1]) != int(self.spec.obs_shape[0]):
                t = t.permute(0, 3, 1, 2)
            x = self._to_float(t) if t.dtype == torch.uint8 else t.to(device=self.device, dtype=self._amp_dtype, memory_format=torch.channels_last)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            h = self.q_net.features(x).float()
        mean_act = h.abs().mean(dim=0)
        out["dormant_frac"] = float((mean_act <= 0.025 * (mean_act.mean() + 1e-8)).float().mean().item())
        hc = h - h.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(hc)
        p = (sv.pow(2) + 1e-12) / (sv.pow(2).sum() + 1e-12)
        out["feature_rank"] = float(torch.exp(-(p * p.log()).sum()).item())
        return out

    def save(self, path: str) -> None:
        torch.save({"q_net": self.q_net.state_dict(), "target_net": self.target_net.state_dict(), "updates": self.updates}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.updates = int(ckpt.get("updates", 0))
