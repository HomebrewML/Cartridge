"""Standalone boundary-free visual Discrete SAC + Primacy-Bias Head Reset submission for Cartridge."""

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
from cartridge.cuda_env import render_fifo_pairs_gpu, replay_states_gpu
from cartridge.env import STATE_GAME_ID_OFFSET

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
    {"name": "target_entropy_ratio", "low": 0.15, "high": 0.75, "log": False, "role": "generic"},
    {"name": "grad_steps", "low": 1, "high": 4, "log": False, "is_int": True, "role": "generic"},
    {"name": "reset_interval", "low": 2500, "high": 40000, "log": True, "is_int": True, "role": "generic"},
]


def search_space_for(hparams: dict[str, object]) -> list[dict[str, object]]:
    """Return replay-aware search bounds (classic for small uniform FIFO; wide RR-based for recency/large buffers)."""
    mode = str(hparams.get("replay_mode", "fifo")).strip().lower()
    buf_sz = int(hparams.get("buffer_size", 50_000))
    if mode == "recency" or buf_sz >= 500_000 or hparams.get("rr_level") is not None:
        space: list[dict[str, object]] = [
            {"name": "lr", "low": 3e-5, "high": 2.5e-3, "log": True, "role": "lr"},
            {"name": "tau", "low": 0.001, "high": 0.2, "log": True, "role": "generic"},
            {"name": "target_entropy_ratio", "low": 0.15, "high": 0.75, "log": False, "role": "generic"},
            {"name": "rr_level", "low": -2, "high": 2, "log": False, "is_int": True, "role": "generic"},
            {"name": "reset_interval", "low": 2500, "high": 40000, "log": True, "is_int": True, "role": "generic"},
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


def _sample_gumbel(logits: torch.Tensor) -> torch.Tensor:
    u = torch.empty_like(logits, dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6)
    return (logits.float() - (-u.log()).log()).argmax(dim=-1)


def _dlpack_obs(obs_gpu: Any) -> torch.Tensor:
    return torch.from_dlpack(obs_gpu).permute(0, 3, 1, 2)


class _CNNHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_actions: int,
        hidden_size: int,
        head_gain: float,
        *,
        use_layernorm: bool = True,
        width_mult: float = 1.0,
    ) -> None:
        super().__init__()
        if isinstance(width_mult, bool) or not math.isfinite(float(width_mult)) or float(width_mult) <= 0.0:
            raise ValueError(f"width_mult must be finite and > 0, got {width_mult!r}")
        wm = float(width_mult)
        c1 = max(8, round(32 * wm))
        c2 = max(8, round(64 * wm))
        c3 = max(8, round(64 * wm))
        h_dim = max(16, round(hidden_size * wm))
        self.head_gain = float(head_gain)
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
        self.norm: nn.Module = nn.LayerNorm(h_dim) if use_layernorm else nn.Identity()
        self.out = _ortho(nn.Linear(h_dim, num_actions), self.head_gain)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.fc(self.conv(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.features(x))

    def reset_head(self) -> list[nn.Parameter]:
        _ortho(self.fc, math.sqrt(2.0))
        params: list[nn.Parameter] = [*self.fc.parameters()]
        if isinstance(self.norm, nn.LayerNorm):
            nn.init.ones_(self.norm.weight)
            nn.init.zeros_(self.norm.bias)
            params.extend(self.norm.parameters())
        _ortho(self.out, self.head_gain)
        params.extend(self.out.parameters())
        return params


class _TwinCNNHead(nn.Module):
    """Fused groups=2 Twin Q-Critics with head-reset support."""

    def __init__(
        self,
        in_channels: int,
        num_actions: int,
        hidden_size: int,
        head_gain: float = 1.0,
        *,
        use_layernorm: bool = True,
        width_mult: float = 1.0,
    ) -> None:
        super().__init__()
        if isinstance(width_mult, bool) or not math.isfinite(float(width_mult)) or float(width_mult) <= 0.0:
            raise ValueError(f"width_mult must be finite and > 0, got {width_mult!r}")
        wm = float(width_mult)
        c1 = max(8, round(32 * wm))
        c2 = max(8, round(64 * wm))
        c3 = max(8, round(64 * wm))
        h_dim = max(16, round(hidden_size * wm))
        self._flat_dim = c3 * 4 * 4
        self.h_dim = h_dim
        self.head_gain = float(head_gain)
        self.use_layernorm = bool(use_layernorm)
        self.c1 = nn.Conv2d(2 * in_channels, 2 * c1, kernel_size=8, stride=4, groups=2)
        self.c2 = nn.Conv2d(2 * c1, 2 * c2, kernel_size=4, stride=2, groups=2)
        self.c3 = nn.Conv2d(2 * c2, 2 * c3, kernel_size=3, stride=1, groups=2)
        self.fc_w = nn.Parameter(torch.empty(2, self._flat_dim, h_dim))
        self.fc_b = nn.Parameter(torch.zeros(2, 1, h_dim))
        self.ln_w = nn.Parameter(torch.ones(2, 1, h_dim)) if self.use_layernorm else None
        self.ln_b = nn.Parameter(torch.zeros(2, 1, h_dim)) if self.use_layernorm else None
        self.out_w = nn.Parameter(torch.empty(2, h_dim, num_actions))
        self.out_b = nn.Parameter(torch.zeros(2, 1, num_actions))
        with torch.no_grad():
            for i in range(2):
                ref = _CNNHead(in_channels, num_actions, hidden_size, head_gain, use_layernorm=use_layernorm, width_mult=wm)
                self.c1.weight[i * c1 : (i + 1) * c1].copy_(ref.conv[0].weight)  # type: ignore[arg-type]
                self.c1.bias[i * c1 : (i + 1) * c1].copy_(ref.conv[0].bias)  # type: ignore[union-attr]
                self.c2.weight[i * c2 : (i + 1) * c2].copy_(ref.conv[2].weight)  # type: ignore[arg-type]
                self.c2.bias[i * c2 : (i + 1) * c2].copy_(ref.conv[2].bias)  # type: ignore[union-attr]
                self.c3.weight[i * c3 : (i + 1) * c3].copy_(ref.conv[4].weight)  # type: ignore[arg-type]
                self.c3.bias[i * c3 : (i + 1) * c3].copy_(ref.conv[4].bias)  # type: ignore[union-attr]
                self.fc_w[i].copy_(ref.fc.weight.t())
                self.fc_b[i, 0].copy_(ref.fc.bias)
                self.out_w[i].copy_(ref.out.weight.t())
                self.out_b[i, 0].copy_(ref.out.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = int(x.shape[0])
        x2 = torch.cat((x, x), dim=1)
        y = F.relu(self.c3(F.relu(self.c2(F.relu(self.c1(x2))))))
        flat = y.contiguous().reshape(b, 2, self._flat_dim).permute(1, 0, 2).contiguous()
        z = torch.bmm(flat, self.fc_w) + self.fc_b
        if self.use_layernorm and self.ln_w is not None and self.ln_b is not None:
            zf = z.float()
            mean = zf.mean(dim=-1, keepdim=True)
            var = zf.var(dim=-1, unbiased=False, keepdim=True)
            z = ((zf - mean) * torch.rsqrt(var + 1e-5) * self.ln_w.float() + self.ln_b.float()).to(z.dtype)
        q = torch.bmm(F.relu(z), self.out_w) + self.out_b
        return q[0], q[1]

    def reset_head(self) -> list[nn.Parameter]:
        for i in range(2):
            w_fc = torch.empty((self.fc_w.shape[2], self.fc_w.shape[1]), device=self.fc_w.device)
            nn.init.orthogonal_(w_fc, gain=math.sqrt(2.0))
            self.fc_w[i].copy_(w_fc.t())
            w_out = torch.empty((self.out_w.shape[2], self.out_w.shape[1]), device=self.out_w.device)
            nn.init.orthogonal_(w_out, gain=self.head_gain)
            self.out_w[i].copy_(w_out.t())
        self.fc_b.zero_()
        self.out_b.zero_()
        params: list[nn.Parameter] = [self.fc_w, self.fc_b, self.out_w, self.out_b]
        if self.ln_w is not None and self.ln_b is not None:
            self.ln_w.fill_(1.0)
            self.ln_b.zero_()
            params.extend((self.ln_w, self.ln_b))
        return params


class _ReplayBuffer:
    """Compact lazily-growing uint8 replay buffer supporting FIFO or Reservoir sampling (CPU fallback)."""

    def __init__(self, capacity: int, obs_shape: tuple[int, int, int], mode: str = "fifo") -> None:
        if mode not in ("fifo", "reservoir"):
            raise ValueError(f"Unknown replay_mode={mode!r}; expected fifo|reservoir")
        self.mode = mode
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
        self.seen = 0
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

    def add_batch(self, obs: np.ndarray, act: np.ndarray, rew: np.ndarray, done: np.ndarray, next_obs: np.ndarray, rng: np.random.Generator) -> None:
        n = int(obs.shape[0])
        if self.mode == "reservoir":
            if self.size < self.max_cap:
                fill = min(n, self.max_cap - self.size)
                if self.size + fill > self.cap:
                    self._grow(self.size + fill)
                s0, s1 = self.size, self.size + fill
                self.obs[s0:s1] = obs[:fill]
                self.next_obs[s0:s1] = next_obs[:fill]
                self.act[s0:s1] = act[:fill]
                self.rew[s0:s1] = rew[:fill]
                self.done[s0:s1] = done[:fill]
                self.size = s1
                self.seen += fill
                if fill == n:
                    return
                obs, act, rew, done, next_obs = obs[fill:], act[fill:], rew[fill:], done[fill:], next_obs[fill:]
                n = int(obs.shape[0])
            idx_stream = np.arange(self.seen + 1, self.seen + n + 1, dtype=np.int64)
            draws = (rng.random(n) * idx_stream).astype(np.int64)
            keep = np.nonzero(draws < self.max_cap)[0]
            if keep.size > 0:
                slots = draws[keep]
                self.obs[slots] = obs[keep]
                self.next_obs[slots] = next_obs[keep]
                self.act[slots] = act[keep]
                self.rew[slots] = rew[keep]
                self.done[slots] = done[keep]
            self.seen += n
            return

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
        if self.mode == "fifo" and recent_frac > 0.0:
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
        if self.mode == "fifo":
            ages = (self.size - 1) - idx if self.size < self.cap else (self.ptr - 1 - idx) % self.cap
            self.last_sample_age = float(np.mean(ages))
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.uint8, device=device),
            torch.as_tensor(self.act[idx], dtype=torch.long, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.uint8, device=device),
        )


class _GPUStateReplay:
    """Unified 158x-compressed GPU 1-state replay supporting both circular FIFO ring and Vitter Reservoir."""

    def __init__(self, capacity: int, num_envs: int, frame_stack: int, state_nbytes: int, mode: str, device: torch.device) -> None:
        if mode not in ("fifo", "reservoir"):
            raise ValueError(f"Unknown replay mode={mode!r}; expected fifo|reservoir")
        self.mode = mode
        self.n_envs = int(num_envs)
        self.fs = int(frame_stack)
        self.st_bytes = int(state_nbytes)
        self.device = device
        self.size = 0
        self.seen = 0
        self.last_sample_age_t: torch.Tensor | None = None
        if mode == "fifo":
            self.t_cap = max(self.fs + 4, (int(capacity) + self.n_envs - 1) // self.n_envs + self.fs + 2)
            self.max_valid_ticks = self.t_cap - (self.fs + 2)
            self.ring_states = torch.empty((self.t_cap, self.n_envs, self.st_bytes), dtype=torch.uint8, device=device)
            self.ring_resets = torch.ones((self.t_cap, self.n_envs), dtype=torch.uint8, device=device)
            self.ring_act = torch.zeros((self.t_cap, self.n_envs), dtype=torch.long, device=device)
            self.ring_rew = torch.zeros((self.t_cap, self.n_envs), dtype=torch.float32, device=device)
            self.ring_done = torch.zeros((self.t_cap, self.n_envs), dtype=torch.float32, device=device)
            self._ones_u8 = torch.ones(self.n_envs, dtype=torch.uint8, device=device)
            self.w_cur = 0
            self.w_prev = -1
            self.valid_ticks = 0
        else:
            self.max_cap = max(256, int(capacity))
            self.start_states = torch.empty((self.max_cap + 1, self.st_bytes), dtype=torch.uint8, device=device)
            self.seq_acts = torch.zeros((self.max_cap + 1, self.fs), dtype=torch.int32, device=device)
            self.pre_pads = torch.zeros(self.max_cap + 1, dtype=torch.uint8, device=device)
            self.gids = torch.zeros(self.max_cap + 1, dtype=torch.uint8, device=device)
            self.act = torch.zeros(self.max_cap + 1, dtype=torch.long, device=device)
            self.rew = torch.zeros(self.max_cap + 1, dtype=torch.float32, device=device)
            self.done = torch.zeros(self.max_cap + 1, dtype=torch.float32, device=device)
            self._trash = torch.tensor(self.max_cap, dtype=torch.int64, device=device)
            self.hist_states = torch.empty((self.fs, self.n_envs, self.st_bytes), dtype=torch.uint8, device=device)
            self.hist_acts = torch.zeros((self.fs, self.n_envs), dtype=torch.int32, device=device)
            self.steps_since_reset = torch.zeros(self.n_envs, dtype=torch.int64, device=device)
            self._env_arange = torch.arange(self.n_envs, dtype=torch.int64, device=device)
            self._fs_arange = torch.arange(self.fs, dtype=torch.int64, device=device).unsqueeze(0)
            self._zeros_i64 = torch.zeros(self.n_envs, dtype=torch.int64, device=device)
            self.hist_pos = 0

    def finish_prev(
        self,
        states_t: torch.Tensor,
        rew_t: torch.Tensor,
        done_t: torch.Tensor,
        dones_code_t: torch.Tensor,
        *,
        has_prev: bool,
    ) -> None:
        if self.mode == "fifo":
            self.ring_states[self.w_cur].copy_(states_t)
            self.ring_resets[self.w_cur].copy_((dones_code_t >= 2).to(torch.uint8) if has_prev else self._ones_u8)
            if has_prev:
                self.ring_rew[self.w_prev].copy_(rew_t)
                self.ring_done[self.w_prev].copy_(done_t)
                self.valid_ticks = min(self.max_valid_ticks, self.valid_ticks + 1)
                self.size = self.valid_ticks * self.n_envs
            return
        if not has_prev:
            return
        back = self.steps_since_reset
        anchor_slot = (self.hist_pos - back) % self.fs
        st_start = self.hist_states[anchor_slot, self._env_arange]
        pad = (self.fs - 1 - back).to(torch.uint8)
        slots_j = (anchor_slot.unsqueeze(1) + self._fs_arange) % self.fs
        seq_a = self.hist_acts[slots_j, self._env_arange.unsqueeze(1)]
        prev_a = self.hist_acts[self.hist_pos].to(torch.long)
        gid_b = st_start[:, STATE_GAME_ID_OFFSET]
        n = self.n_envs
        if self.size < self.max_cap:
            fill = min(n, self.max_cap - self.size)
            s0, s1 = self.size, self.size + fill
            self.start_states[s0:s1].copy_(st_start[:fill])
            self.seq_acts[s0:s1].copy_(seq_a[:fill])
            self.pre_pads[s0:s1].copy_(pad[:fill])
            self.gids[s0:s1].copy_(gid_b[:fill])
            self.act[s0:s1].copy_(prev_a[:fill])
            self.rew[s0:s1].copy_(rew_t[:fill])
            self.done[s0:s1].copy_(done_t[:fill])
            self.size = s1
            self.seen += fill
            if fill < n:
                st_start, seq_a, pad, gid_b = st_start[fill:], seq_a[fill:], pad[fill:], gid_b[fill:]
                prev_a, rew_t, done_t = prev_a[fill:], rew_t[fill:], done_t[fill:]
                n -= fill
            else:
                n = 0
        if n > 0:
            idx_stream = torch.arange(self.seen + 1, self.seen + n + 1, dtype=torch.float64, device=self.device)
            draws = (torch.rand(n, dtype=torch.float64, device=self.device) * idx_stream).to(torch.int64)
            slots = torch.where(draws < self.max_cap, draws, self._trash)
            eq = slots.unsqueeze(1) == slots.unsqueeze(0)
            slots = torch.where(torch.triu(eq, diagonal=1).any(dim=1), self._trash, slots)
            self.start_states[slots] = st_start
            self.seq_acts[slots] = seq_a
            self.pre_pads[slots] = pad
            self.gids[slots] = gid_b
            self.act[slots] = prev_a
            self.rew[slots] = rew_t
            self.done[slots] = done_t
            self.seen += n

    def record_step(
        self,
        states_t: torch.Tensor,
        dones_code_t: torch.Tensor,
        acts_t: torch.Tensor,
        *,
        has_prev: bool,
    ) -> None:
        if self.mode == "fifo":
            self.ring_act[self.w_cur].copy_(acts_t)
            self.w_prev = self.w_cur
            self.w_cur = (self.w_cur + 1) % self.t_cap
            return
        if not has_prev:
            self.hist_states[0].copy_(states_t)
            self.hist_acts[0].copy_(acts_t.to(torch.int32))
            self.steps_since_reset.zero_()
            self.hist_pos = 0
            return
        self.steps_since_reset = torch.where(
            dones_code_t >= 2, self._zeros_i64, (self.steps_since_reset + 1).clamp_max(self.fs - 1)
        )
        self.hist_pos = (self.hist_pos + 1) % self.fs
        self.hist_states[self.hist_pos].copy_(states_t)
        self.hist_acts[self.hist_pos].copy_(acts_t.to(torch.int32))

    def sample_render(
        self,
        batch_size: int,
        out_obs_buf: torch.Tensor,
        out_next_buf: torch.Tensor,
        scratch_states: torch.Tensor | None,
        *,
        obs_format: str,
        stream: int,
        recent_frac: float = 0.0,
        recent_window: int = 250_000,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mode == "fifo":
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
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        assert scratch_states is not None
        replay_states_gpu(
            self.start_states[idx].contiguous(),
            self.seq_acts[idx].contiguous(),
            scratch_states,
            out_obs_buf,
            out_next_buf,
            pre_pads_gpu=self.pre_pads[idx].contiguous(),
            sort_perm_gpu=torch.argsort(self.gids[idx]).contiguous(),
            frame_stack=self.fs,
            n_step=1,
            obs_format=obs_format,
            stream=stream,
        )
        return (
            out_obs_buf.permute(0, 3, 1, 2),
            self.act[idx],
            self.rew[idx],
            self.done[idx],
            out_next_buf.permute(0, 3, 1, 2),
        )


class SACResetSubmission(Agent):
    """Boundary-free visual Discrete SAC with periodic Primacy-Bias Head Reset (Nikishin et al., ICML 2022)."""

    cost_weight: float = 3.5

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
        return (2.0 + 0.75 * rr) * opt_mul

    @classmethod
    def estimate_vram_gb(cls, hparams: dict[str, Any] | None = None) -> float:
        hp = hparams or {}
        buf = max(0, int(hp.get("buffer_size", 50_000)))
        wm = float(hp.get("width_mult", 1.0))
        bs = int(hp.get("batch_size", 256))
        mode = str(hp.get("replay_mode", "fifo")).strip().lower()
        per_entry = 750.0 if mode == "reservoir" else 630.0
        return 1.8 + (0.8 if wm > 1.5 else 0.0) + (0.4 if bs >= 512 else 0.0) + float(buf) * per_entry / float(1024**3)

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
        target_entropy_ratio: float = 0.45,
        reset_interval: int = 10_000,
        replay_mode: str = "fifo",
        max_grad_norm: float = 10.0,
        weight_decay: float = 0.0,
        use_layernorm: bool = True,
        opt: str = "adamw",
        width_mult: float = 1.0,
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
        mode = str(replay_mode).strip().lower()
        if mode not in ("fifo", "recency", "reservoir"):
            raise ValueError(f"Unknown replay_mode={replay_mode!r}; expected fifo|recency|reservoir")
        self.replay_mode = mode
        self._buf_mode = "reservoir" if mode == "reservoir" else "fifo"
        if recent_frac is None:
            self.recent_frac = 0.5 if mode == "recency" else 0.0
        else:
            if isinstance(recent_frac, bool) or not math.isfinite(float(recent_frac)) or not (0.0 <= float(recent_frac) <= 1.0):
                raise ValueError(f"recent_frac must be finite in [0.0, 1.0], got {recent_frac!r}")
            rf = float(recent_frac)
            if mode == "reservoir" and rf > 0.0:
                raise ValueError("recent_frac > 0 is only supported for fifo|recency replay modes, not 'reservoir'")
            self.recent_frac = rf
        if isinstance(recent_window, bool) or int(recent_window) < 1:
            raise ValueError(f"recent_window must be >= 1, got {recent_window!r}")
        self.recent_window = int(recent_window)
        if isinstance(width_mult, bool) or not math.isfinite(float(width_mult)) or float(width_mult) <= 0.0:
            raise ValueError(f"width_mult must be finite and > 0, got {width_mult!r}")
        self.width_mult = float(width_mult)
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
        self.reset_interval = max(1, int(reset_interval))
        self.max_grad_norm = float(max_grad_norm)

        c_in = int(spec.obs_shape[0])
        h = int(hidden_size)
        ln = bool(use_layernorm)
        self.actor = _CNNHead(c_in, spec.num_actions, h, 0.01, use_layernorm=ln, width_mult=self.width_mult).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.critics = _TwinCNNHead(c_in, spec.num_actions, h, 1.0, use_layernorm=ln, width_mult=self.width_mult).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.targets = _TwinCNNHead(c_in, spec.num_actions, h, 1.0, use_layernorm=ln, width_mult=self.width_mult).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.targets.load_state_dict(self.critics.state_dict())
        self._a_params = list(self.actor.parameters())
        self._c_params = list(self.critics.parameters())
        self._t_params = list(self.targets.parameters())
        self._is_hb = opt.strip().lower().startswith("hb:")

        self.actor_opt = _make_opt(self._a_params, opt, float(lr), float(weight_decay), self.device)
        self.critic_opt = _make_opt(self._c_params, opt, float(lr), float(weight_decay), self.device)
        self.log_alpha = torch.zeros(1, dtype=torch.float32, device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=float(lr), fused=self._is_cuda)
        self.target_entropy = float(target_entropy_ratio) * math.log(float(spec.num_actions))

        self._critic_fn: Any = self._critic_fwd_bwd
        self._actor_fn: Any = self._actor_fwd_bwd
        self._train_fn: Any = self._full_step
        if self._is_cuda:
            if self._is_hb:
                self._critic_fn = torch.compile(self._critic_fwd_bwd, mode="default")
                self._actor_fn = torch.compile(self._actor_fwd_bwd, mode="default")
            else:
                self._train_fn = torch.compile(self._full_step, mode="default")

        self.buf: _ReplayBuffer | None = None
        self._gpu_buf: _GPUStateReplay | None = None
        self._gpu_scratch: torch.Tensor | None = None
        self._gpu_obs_b: torch.Tensor | None = None
        self._gpu_nobs_b: torch.Tensor | None = None
        self._prev_obs: np.ndarray | None = None
        self._prev_act: np.ndarray | None = None
        self._has_prev_gpu = False
        self._ticks = 0
        self.updates = 0
        self.head_resets = 0

    def _to_float(self, obs_u8: torch.Tensor) -> torch.Tensor:
        return (
            obs_u8.to(device=self.device, dtype=self._amp_dtype, memory_format=torch.channels_last, non_blocking=self._is_cuda)
            .mul_(1.0 / 255.0)
        )

    def _reset_heads(self) -> None:
        with torch.no_grad():
            a_params = self.actor.reset_head()
            c_params = self.critics.reset_head()
            self.targets.load_state_dict(self.critics.state_dict())
            for p in a_params:
                self.actor_opt.state.pop(p, None)
            for p in c_params:
                self.critic_opt.state.pop(p, None)
        self.head_resets += 1

    def _ensure_cpu_bufs(self) -> _ReplayBuffer:
        if self.buf is None:
            self.buf = _ReplayBuffer(self.buffer_cap, self.spec.obs_shape, mode=self._buf_mode)
        return self.buf

    def _critic_fwd_bwd(
        self, obs_f: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, done: torch.Tensor, next_f: torch.Tensor
    ) -> torch.Tensor:
        alpha = self.log_alpha.exp().detach().clamp(1e-4, 2.0)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            n_logits = self.actor(next_f).float()
            n_logp = F.log_softmax(n_logits, dim=-1)
            n_probs = n_logp.exp()
            tq1, tq2 = self.targets(next_f)
            min_tq = torch.minimum(tq1.float(), tq2.float())
            next_v = (n_probs * (min_tq - alpha * n_logp)).sum(dim=-1)
            target = rew + self.gamma * (1.0 - done) * next_v

        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            q1_all, q2_all = self.critics(obs_f)
        act_u = act.unsqueeze(1)
        q1_a = q1_all.float().gather(1, act_u).squeeze(1)
        q2_a = q2_all.float().gather(1, act_u).squeeze(1)
        c_loss = F.smooth_l1_loss(q1_a, target) + F.smooth_l1_loss(q2_a, target)
        self.critic_opt.zero_grad(set_to_none=True)
        c_loss.backward()
        nn.utils.clip_grad_norm_(self._c_params, self.max_grad_norm)
        return alpha

    def _actor_fwd_bwd(self, obs_f: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            logits = self.actor(obs_f).float()
            with torch.no_grad():
                q1_cur, q2_cur = self.critics(obs_f)
                min_q = torch.minimum(q1_cur.float(), q2_cur.float())
        logp = F.log_softmax(logits, dim=-1)
        probs = logp.exp()
        a_loss = (probs * (alpha * logp - min_q)).sum(dim=-1).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        a_loss.backward()
        nn.utils.clip_grad_norm_(self._a_params, self.max_grad_norm)
        return -(probs.detach() * logp.detach()).sum(dim=-1).mean()

    def _alpha_and_target(self, entropy: torch.Tensor) -> None:
        alpha_loss = self.log_alpha * (entropy - self.target_entropy)
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(self._t_params, self._c_params, self.tau)

    def _full_step(
        self, obs_f: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, done: torch.Tensor, next_f: torch.Tensor
    ) -> None:
        alpha = self._critic_fwd_bwd(obs_f, act, rew, done, next_f)
        self.critic_opt.step()
        entropy = self._actor_fwd_bwd(obs_f, alpha)
        self.actor_opt.step()
        self._alpha_and_target(entropy)

    def _train_on_batch(self, obs_f: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, done: torch.Tensor, next_f: torch.Tensor) -> None:
        if self._is_hb:
            alpha = self._critic_fn(obs_f, act, rew, done, next_f)
            self.critic_opt.step()
            entropy = self._actor_fn(obs_f, alpha)
            self.actor_opt.step()
            self._alpha_and_target(entropy)
        else:
            self._train_fn(obs_f, act, rew, done, next_f)
        self.updates += 1
        if self.updates % self.reset_interval == 0:
            self._reset_heads()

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
        obs_u8 = torch.as_tensor(obs, dtype=torch.uint8, device=self.device)
        if eval_mode:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
                logits = self.actor(self._to_float(obs_u8))
            return _sample_gumbel(logits).cpu().numpy().astype(np.int32)

        buf = self._ensure_cpu_bufs()
        if self._prev_obs is not None and self._prev_act is not None:
            r_sym = np.sign(rewards) * np.log1p(np.abs(rewards))
            d_bin = (dones > 0).astype(np.float32)
            buf.add_batch(self._prev_obs, self._prev_act, r_sym.astype(np.float32), d_bin, obs, self._rng)
            self._ticks += 1
            if buf.size >= self.learning_starts and self._ticks % self.train_freq == 0:
                for _ in range(self.grad_steps):
                    self._train_step()

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            logits = self.actor(self._to_float(obs_u8))
        acts = _sample_gumbel(logits).cpu().numpy().astype(np.int32)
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
        if eval_mode:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
                logits = self.actor(obs_t)
            return _sample_gumbel(logits).to(torch.int32)

        states_t = torch.from_dlpack(states_gpu)
        rewards_t = torch.from_dlpack(rewards_gpu)
        dones_t = torch.from_dlpack(dones_gpu)
        if self._gpu_buf is None:
            st_b = int(states_t.shape[1])
            c_in, h_px, w_px = (int(v) for v in self.spec.obs_shape)
            self._gpu_buf = _GPUStateReplay(
                self.buffer_cap, self.spec.num_envs, self.spec.frame_stack, st_b, self._buf_mode, self.device
            )
            if self._buf_mode == "reservoir":
                self._gpu_scratch = torch.empty((self.batch_size, 2 * self.spec.frame_stack, st_b), dtype=torch.uint8, device=self.device)
            self._gpu_obs_b = torch.empty((self.batch_size, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)
            self._gpu_nobs_b = torch.empty((self.batch_size, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)

        r_sym = torch.sign(rewards_t) * torch.log1p(rewards_t.abs())
        d_bin = (dones_t > 0).float()
        self._gpu_buf.finish_prev(states_t, r_sym, d_bin, dones_t, has_prev=self._has_prev_gpu)
        if self._has_prev_gpu:
            self._ticks += 1
            if self._gpu_buf.size >= self.learning_starts and self._ticks % self.train_freq == 0:
                assert self._gpu_obs_b is not None and self._gpu_nobs_b is not None
                for _ in range(self.grad_steps):
                    o_f, act_b, rew_b, done_b, no_f = self._gpu_buf.sample_render(
                        self.batch_size,
                        self._gpu_obs_b,
                        self._gpu_nobs_b,
                        self._gpu_scratch,
                        obs_format=self.preferred_obs_format,
                        stream=stream,
                        recent_frac=self.recent_frac,
                        recent_window=self.recent_window,
                    )
                    self._train_on_batch(o_f, act_b, rew_b, done_b, no_f)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            acts = _sample_gumbel(self.actor(obs_t))
        self._gpu_buf.record_step(states_t, dones_t, acts, has_prev=self._has_prev_gpu)
        self._has_prev_gpu = True
        return acts.to(torch.int32)

    def diagnostics(self, sample_obs: Any | None = None) -> dict[str, float]:
        bsize = float(self._gpu_buf.size) if self._gpu_buf is not None else (float(self.buf.size) if self.buf is not None else 0.0)
        out: dict[str, float] = {
            "updates": float(self.updates),
            "head_resets": float(self.head_resets),
            "alpha": float(self.log_alpha.exp().item()),
            "buffer_size": bsize,
            "buffer_fill_frac": float(min(1.0, bsize / max(1.0, float(self.buffer_cap)))),
            "effective_rr": float(self.effective_rr),
        }
        if self._gpu_buf is not None and self._buf_mode == "fifo" and self._gpu_buf.valid_ticks > 0:
            age_t = self._gpu_buf.last_sample_age_t
            out["sample_age_steps"] = float(age_t.item()) if age_t is not None else 0.0
        elif self.buf is not None and self._buf_mode == "fifo":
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
            h = self.actor.features(x).float()
        mean_act = h.abs().mean(dim=0)
        out["dormant_frac"] = float((mean_act <= 0.025 * (mean_act.mean() + 1e-8)).float().mean().item())
        hc = h - h.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(hc)
        p = (sv.pow(2) + 1e-12) / (sv.pow(2).sum() + 1e-12)
        out["feature_rank"] = float(torch.exp(-(p * p.log()).sum()).item())
        return out

    def save(self, path: str) -> None:
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critics": self.critics.state_dict(),
                "log_alpha": self.log_alpha.detach(),
                "updates": self.updates,
                "head_resets": self.head_resets,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critics.load_state_dict(ckpt["critics"])
        self.targets.load_state_dict(self.critics.state_dict())
        if "log_alpha" in ckpt:
            self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))
        self.updates = int(ckpt.get("updates", 0))
        self.head_resets = int(ckpt.get("head_resets", 0))
