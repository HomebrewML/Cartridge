"""Standalone boundary-free visual Distributional Rainbow + 50/50 Hybrid GPU State FIFO/Reservoir & Q/KL Distillation."""

from __future__ import annotations

import math
import os
from collections import deque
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
    {"name": "lr", "low": 5e-5, "high": 1e-3, "log": True, "role": "lr"},
    {"name": "tau", "low": 0.002, "high": 0.05, "log": True, "role": "generic"},
    {"name": "eps_end", "low": 0.01, "high": 0.12, "log": True, "role": "generic"},
    {"name": "grad_steps", "low": 1, "high": 3, "log": False, "is_int": True, "role": "generic"},
    {"name": "n_step", "low": 1, "high": 5, "log": False, "is_int": True, "role": "generic"},
    {"name": "kl_coef", "low": 0.02, "high": 2.0, "log": True, "role": "generic"},
]


def search_space_for(hparams: dict[str, object]) -> list[dict[str, object]]:
    """Return SEARCH_SPACE, swapping `grad_steps` for `rr_level` when `rr_level` is explicitly set."""
    space = [dict(item) for item in SEARCH_SPACE]
    if hparams.get("rr_level") is not None:
        return [
            {"name": "rr_level", "low": -2, "high": 2, "log": False, "is_int": True, "role": "generic"}
            if item.get("name") == "grad_steps"
            else item
            for item in space
        ]
    return space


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


class _DistributionalDuelingCNN(nn.Module):
    def __init__(self, in_channels: int, num_actions: int, hidden_size: int, n_atoms: int, width_mult: float = 1.0) -> None:
        super().__init__()
        if isinstance(width_mult, bool) or not math.isfinite(float(width_mult)) or float(width_mult) <= 0.0:
            raise ValueError(f"width_mult must be finite and > 0, got {width_mult!r}")
        wm = float(width_mult)
        c1 = max(8, round(32 * wm))
        c2 = max(8, round(64 * wm))
        c3 = max(8, round(64 * wm))
        h_dim = max(16, round(hidden_size * wm))
        self.num_actions = int(num_actions)
        self.n_atoms = int(n_atoms)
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
        self.val = _ortho(nn.Linear(h_dim, self.n_atoms), 1.0)
        self.adv = _ortho(nn.Linear(h_dim, self.num_actions * self.n_atoms), 0.01)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.fc(self.conv(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        v = self.val(h).unsqueeze(1)
        a = self.adv(h).reshape(-1, self.num_actions, self.n_atoms)
        return v + a - a.mean(dim=1, keepdim=True)


class _NStepBuffer:
    """Lazily-growing uint8 n-step buffer supporting circular FIFO or Vitter reservoir with Q snapshots (CPU fallback)."""

    def __init__(self, capacity: int, obs_shape: tuple[int, int, int], num_actions: int, mode: str) -> None:
        if mode not in ("fifo", "reservoir"):
            raise ValueError(f"Unknown replay mode={mode!r}; expected fifo|reservoir")
        self.mode = mode
        self.max_cap = max(256, int(capacity))
        self.obs_shape = obs_shape
        self.num_actions = int(num_actions)
        self.cap = min(4096, self.max_cap)
        self.obs = np.empty((self.cap, *obs_shape), dtype=np.uint8)
        self.next_obs = np.empty((self.cap, *obs_shape), dtype=np.uint8)
        self.act = np.empty(self.cap, dtype=np.int64)
        self.rew = np.empty(self.cap, dtype=np.float32)
        self.done = np.empty(self.cap, dtype=np.float32)
        self.disc = np.empty(self.cap, dtype=np.float32)
        self.q_snap = np.empty((self.cap, self.num_actions), dtype=np.float32) if mode == "reservoir" else None
        self.size = 0
        self.ptr = 0
        self.seen = 0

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
        n_disc = np.empty(new_cap, dtype=np.float32)
        n_obs[: self.size] = self.obs[: self.size]
        n_nobs[: self.size] = self.next_obs[: self.size]
        n_act[: self.size] = self.act[: self.size]
        n_rew[: self.size] = self.rew[: self.size]
        n_done[: self.size] = self.done[: self.size]
        n_disc[: self.size] = self.disc[: self.size]
        self.obs, self.next_obs, self.act, self.rew, self.done, self.disc = n_obs, n_nobs, n_act, n_rew, n_done, n_disc
        if self.q_snap is not None:
            n_q = np.empty((new_cap, self.num_actions), dtype=np.float32)
            n_q[: self.size] = self.q_snap[: self.size]
            self.q_snap = n_q
        self.cap = new_cap
        self.ptr = self.size

    def add_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        done: np.ndarray,
        next_obs: np.ndarray,
        disc: np.ndarray,
        rng: np.random.Generator,
        q_snap: np.ndarray | None = None,
    ) -> None:
        n = int(obs.shape[0])
        if self.mode == "reservoir":
            if self.size < self.max_cap:
                if self.size + n > self.cap and self.cap < self.max_cap:
                    self._grow(self.size + n)
                take = min(n, self.max_cap - self.size)
                end = self.size + take
                self.obs[self.size : end] = obs[:take]
                self.next_obs[self.size : end] = next_obs[:take]
                self.act[self.size : end] = act[:take]
                self.rew[self.size : end] = rew[:take]
                self.done[self.size : end] = done[:take]
                self.disc[self.size : end] = disc[:take]
                if self.q_snap is not None and q_snap is not None:
                    self.q_snap[self.size : end] = q_snap[:take]
                self.size = end
                self.seen += take
                if take == n:
                    return
                obs, act, rew, done, next_obs, disc = obs[take:], act[take:], rew[take:], done[take:], next_obs[take:], disc[take:]
                if q_snap is not None:
                    q_snap = q_snap[take:]
                n = int(obs.shape[0])
            idxs = np.arange(self.seen + 1, self.seen + n + 1, dtype=np.int64)
            draws = (rng.random(n) * idxs).astype(np.int64)
            keep = draws < self.max_cap
            if np.any(keep):
                slots = draws[keep]
                self.obs[slots] = obs[keep]
                self.next_obs[slots] = next_obs[keep]
                self.act[slots] = act[keep]
                self.rew[slots] = rew[keep]
                self.done[slots] = done[keep]
                self.disc[slots] = disc[keep]
                if self.q_snap is not None and q_snap is not None:
                    self.q_snap[slots] = q_snap[keep]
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
            self.disc[:] = disc[-self.cap :]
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
            self.disc[self.ptr : end] = disc
        else:
            k = self.cap - self.ptr
            self.obs[self.ptr :] = obs[:k]
            self.next_obs[self.ptr :] = next_obs[:k]
            self.act[self.ptr :] = act[:k]
            self.rew[self.ptr :] = rew[:k]
            self.done[self.ptr :] = done[:k]
            self.disc[self.ptr :] = disc[:k]
            rem = n - k
            self.obs[:rem] = obs[k:]
            self.next_obs[:rem] = next_obs[k:]
            self.act[:rem] = act[k:]
            self.rew[:rem] = rew[k:]
            self.done[:rem] = done[k:]
            self.disc[:rem] = disc[k:]
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.cap, self.size + n)

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        base = (
            torch.as_tensor(self.obs[idx], dtype=torch.uint8, device=device),
            torch.as_tensor(self.act[idx], dtype=torch.long, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.uint8, device=device),
            torch.as_tensor(self.disc[idx], dtype=torch.float32, device=device),
        )
        if self.q_snap is not None:
            return (*base, torch.as_tensor(self.q_snap[idx], dtype=torch.float32, device=device))
        return base


class _GPUNStepHybridStateBuffers:
    """158x-compressed GPU 1-state n-step FIFO ring + 160x-compressed GPU n-step Vitter Reservoir."""

    def __init__(
        self,
        fifo_cap: int,
        res_cap: int,
        num_envs: int,
        frame_stack: int,
        n_step: int,
        gamma: float,
        state_nbytes: int,
        num_actions: int,
        device: torch.device,
    ) -> None:
        self.n_envs = int(num_envs)
        self.fs = int(frame_stack)
        self.n_step = max(1, int(n_step))
        self.gamma = float(gamma)
        self.st_bytes = int(state_nbytes)
        self.num_actions = int(num_actions)
        self.device = device
        self.total_acts = (self.fs - 1) + self.n_step

        self.t_cap = max(self.fs + self.n_step + 4, (int(fifo_cap) + self.n_envs - 1) // self.n_envs + self.fs + self.n_step + 2)
        self.max_valid_ticks = self.t_cap - (self.fs + self.n_step + 2)
        self.ring_states = torch.empty((self.t_cap, self.n_envs, self.st_bytes), dtype=torch.uint8, device=device)
        self.ring_resets = torch.ones((self.t_cap, self.n_envs), dtype=torch.uint8, device=device)
        self.ring_act = torch.zeros((self.t_cap, self.n_envs), dtype=torch.long, device=device)
        self.ring_rew = torch.zeros((self.t_cap, self.n_envs), dtype=torch.float32, device=device)
        self.ring_done = torch.zeros((self.t_cap, self.n_envs), dtype=torch.float32, device=device)
        self.ring_disc = torch.full((self.t_cap, self.n_envs), self.gamma, dtype=torch.float32, device=device)
        self.ring_adv = torch.ones((self.t_cap, self.n_envs), dtype=torch.int32, device=device)
        self.ring_q = torch.zeros((self.t_cap, self.n_envs, self.num_actions), dtype=torch.float32, device=device)
        self._ones_u8 = torch.ones(self.n_envs, dtype=torch.uint8, device=device)
        self._env_arange = torch.arange(self.n_envs, dtype=torch.int64, device=device)
        self._act_arange = torch.arange(self.total_acts, dtype=torch.int64, device=device).unsqueeze(0)
        self._pending: deque[tuple[int, torch.Tensor, torch.Tensor]] = deque()
        self.w_cur = 0
        self.w_prev = -1
        self.newest_valid_t = 0
        self.valid_ticks = 0
        self.fifo_size = 0

        self.res_max = max(256, int(res_cap))
        self.res_states = torch.empty((self.res_max + 1, self.st_bytes), dtype=torch.uint8, device=device)
        self.res_seq_acts = torch.zeros((self.res_max + 1, self.total_acts), dtype=torch.int32, device=device)
        self.res_pads = torch.zeros(self.res_max + 1, dtype=torch.uint8, device=device)
        self.res_gids = torch.zeros(self.res_max + 1, dtype=torch.uint8, device=device)
        self.res_act = torch.zeros(self.res_max + 1, dtype=torch.long, device=device)
        self.res_rew = torch.zeros(self.res_max + 1, dtype=torch.float32, device=device)
        self.res_done = torch.zeros(self.res_max + 1, dtype=torch.float32, device=device)
        self.res_disc = torch.full((self.res_max + 1,), self.gamma, dtype=torch.float32, device=device)
        self.res_q = torch.zeros((self.res_max + 1, self.num_actions), dtype=torch.float32, device=device)
        self._trash = torch.tensor(self.res_max, dtype=torch.int64, device=device)
        self.res_size = 0
        self.res_seen = 0

    def finish_prev(
        self,
        states_t: torch.Tensor,
        rew_t: torch.Tensor,
        done_t: torch.Tensor,
        dones_code_t: torch.Tensor,
        *,
        has_prev: bool,
    ) -> None:
        self.ring_states[self.w_cur].copy_(states_t)
        self.ring_resets[self.w_cur].copy_((dones_code_t >= 2).to(torch.uint8) if has_prev else self._ones_u8)

        if has_prev:
            self._pending.append((self.w_prev, rew_t.clone(), done_t.clone()))
            if len(self._pending) >= self.n_step:
                t0, r0, d0 = self._pending.popleft()
                cum_r, cum_d = r0, d0
                disc = torch.full_like(r0, self.gamma)
                adv = torch.ones(self.n_envs, dtype=torch.int32, device=self.device)
                alive = cum_d < 0.5
                g = self.gamma
                step_k = 1
                for _, rk, dk in self._pending:
                    step_k += 1
                    cum_r = torch.where(alive, cum_r + g * rk, cum_r)
                    cum_d = torch.where(alive, torch.maximum(cum_d, dk), cum_d)
                    g *= self.gamma
                    disc = torch.where(alive, torch.full_like(disc, g), disc)
                    adv = torch.where(alive, torch.full_like(adv, step_k), adv)
                    alive = cum_d < 0.5
                self.ring_rew[t0].copy_(cum_r)
                self.ring_done[t0].copy_(cum_d)
                self.ring_disc[t0].copy_(disc)
                self.ring_adv[t0].copy_(adv)
                self.newest_valid_t = t0
                self.valid_ticks = min(self.max_valid_ticks, self.valid_ticks + 1)
                self.fifo_size = self.valid_ticks * self.n_envs

                # Extract anchor state & ((fs-1)+n_step)-action sequence directly from FIFO ring!
                t_cur = torch.full((self.n_envs,), t0, dtype=torch.int64, device=self.device)
                back = torch.zeros(self.n_envs, dtype=torch.int64, device=self.device)
                stopped = self.ring_resets[t0].bool()
                for _ in range(self.fs - 1):
                    t_prev = (t_cur - 1) % self.t_cap
                    t_cur = torch.where(stopped, t_cur, t_prev)
                    back = torch.where(stopped, back, back + 1)
                    stopped = stopped | self.ring_resets[t_cur, self._env_arange].bool()
                st_start = self.ring_states[t_cur, self._env_arange]
                pad = (self.fs - 1 - back).to(torch.uint8)
                slots_j = (t_cur.unsqueeze(1) + self._act_arange) % self.t_cap
                seq_a = self.ring_act[slots_j, self._env_arange.unsqueeze(1)].to(torch.int32)
                prev_a = self.ring_act[t0]
                prev_q = self.ring_q[t0]
                gid_b = st_start[:, STATE_GAME_ID_OFFSET]

                n = self.n_envs
                r_in, d_in, dc_in = cum_r, cum_d, disc
                if self.res_size < self.res_max:
                    fill = min(n, self.res_max - self.res_size)
                    s0, s1 = self.res_size, self.res_size + fill
                    self.res_states[s0:s1].copy_(st_start[:fill])
                    self.res_seq_acts[s0:s1].copy_(seq_a[:fill])
                    self.res_pads[s0:s1].copy_(pad[:fill])
                    self.res_gids[s0:s1].copy_(gid_b[:fill])
                    self.res_act[s0:s1].copy_(prev_a[:fill])
                    self.res_rew[s0:s1].copy_(r_in[:fill])
                    self.res_done[s0:s1].copy_(d_in[:fill])
                    self.res_disc[s0:s1].copy_(dc_in[:fill])
                    self.res_q[s0:s1].copy_(prev_q[:fill])
                    self.res_size = s1
                    self.res_seen += fill
                    if fill < n:
                        st_start, seq_a, pad, gid_b = st_start[fill:], seq_a[fill:], pad[fill:], gid_b[fill:]
                        prev_a, r_in, d_in, dc_in, prev_q = prev_a[fill:], r_in[fill:], d_in[fill:], dc_in[fill:], prev_q[fill:]
                        n -= fill
                    else:
                        n = 0
                if n > 0:
                    idx_stream = torch.arange(self.res_seen + 1, self.res_seen + n + 1, dtype=torch.float64, device=self.device)
                    draws = (torch.rand(n, dtype=torch.float64, device=self.device) * idx_stream).to(torch.int64)
                    slots = torch.where(draws < self.res_max, draws, self._trash)
                    eq = slots.unsqueeze(1) == slots.unsqueeze(0)
                    slots = torch.where(torch.triu(eq, diagonal=1).any(dim=1), self._trash, slots)
                    self.res_states[slots] = st_start
                    self.res_seq_acts[slots] = seq_a
                    self.res_pads[slots] = pad
                    self.res_gids[slots] = gid_b
                    self.res_act[slots] = prev_a
                    self.res_rew[slots] = r_in
                    self.res_done[slots] = d_in
                    self.res_disc[slots] = dc_in
                    self.res_q[slots] = prev_q
                    self.res_seen += n

    def record_step(self, acts_t: torch.Tensor, q_t: torch.Tensor) -> None:
        self.ring_act[self.w_cur].copy_(acts_t)
        self.ring_q[self.w_cur].copy_(q_t.float())
        self.w_prev = self.w_cur
        self.w_cur = (self.w_cur + 1) % self.t_cap

    def sample_hybrid(
        self,
        half: int,
        obs_buf: torch.Tensor,
        next_buf: torch.Tensor,
        scratch_states: torch.Tensor,
        *,
        obs_format: str,
        stream: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        off = torch.randint(0, self.valid_ticks, (half,), device=self.device)
        t_idx = ((self.newest_valid_t - off) % self.t_cap).contiguous()
        e_idx = torch.randint(0, self.n_envs, (half,), device=self.device)
        adv_b = self.ring_adv[t_idx, e_idx].contiguous()
        render_fifo_pairs_gpu(
            self.ring_states,
            self.ring_resets,
            t_idx,
            e_idx,
            obs_buf[:half],
            next_buf[:half],
            steps_ahead_gpu=adv_b,
            frame_stack=self.fs,
            obs_format=obs_format,
            stream=stream,
        )
        r_idx = torch.randint(0, self.res_size, (half,), device=self.device)
        replay_states_gpu(
            self.res_states[r_idx].contiguous(),
            self.res_seq_acts[r_idx].contiguous(),
            scratch_states,
            obs_buf[half : 2 * half],
            next_buf[half : 2 * half],
            pre_pads_gpu=self.res_pads[r_idx].contiguous(),
            sort_perm_gpu=torch.argsort(self.res_gids[r_idx]).contiguous(),
            frame_stack=self.fs,
            n_step=self.n_step,
            obs_format=obs_format,
            stream=stream,
        )
        act = torch.cat((self.ring_act[t_idx, e_idx], self.res_act[r_idx]), dim=0)
        rew = torch.cat((self.ring_rew[t_idx, e_idx], self.res_rew[r_idx]), dim=0)
        done = torch.cat((self.ring_done[t_idx, e_idx], self.res_done[r_idx]), dim=0)
        disc = torch.cat((self.ring_disc[t_idx, e_idx], self.res_disc[r_idx]), dim=0)
        return (
            obs_buf[: 2 * half].permute(0, 3, 1, 2),
            act,
            rew,
            done,
            next_buf[: 2 * half].permute(0, 3, 1, 2),
            disc,
            self.res_q[r_idx],
        )


class RainbowCLEARSubmission(Agent):
    """Boundary-free Distributional Rainbow with 50/50 FIFO+Reservoir replay and Q/policy KL distillation."""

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
        res = max(0, int(hp.get("reservoir_size", 50_000)))
        wm = float(hp.get("width_mult", 1.0))
        bs = int(hp.get("batch_size", 256))
        return 1.6 + (0.6 if wm > 1.5 else 0.0) + (0.4 if bs >= 512 else 0.0) + float(buf + res) * 750.0 / float(1024**3)

    def __init__(
        self,
        spec: EnvSpec,
        *,
        hidden_size: int = 256,
        lr: float = 2.5e-4,
        gamma: float = 0.99,
        n_step: int = 3,
        n_atoms: int = 51,
        v_min: float = -15.0,
        v_max: float = 45.0,
        buffer_size: int = 50_000,
        reservoir_size: int = 50_000,
        batch_size: int = 256,
        learning_starts: int = 2_000,
        train_freq: int = 1,
        grad_steps: int = 2,
        rr_level: int | None = None,
        tau: float = 0.005,
        eps_start: float = 1.0,
        eps_end: float = 0.03,
        eps_decay_steps: int = 250_000,
        eval_eps: float = 0.03,
        kl_coef: float = 0.25,
        kl_temp: float = 1.0,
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
        self.preferred_obs_format = "nhwc_bf16" if self._use_bf16 else "nhwc_f32"
        torch.manual_seed(spec.seed)
        self._rng = np.random.default_rng(spec.seed)

        self.gamma = float(gamma)
        self.n_step = max(1, int(n_step))
        self.n_atoms = max(5, int(n_atoms))
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.delta_z = (self.v_max - self.v_min) / float(self.n_atoms - 1)
        self.support = torch.linspace(self.v_min, self.v_max, self.n_atoms, device=self.device)

        self.buffer_cap = int(buffer_size)
        self.reservoir_cap = int(reservoir_size)
        self.batch_size = max(16, int(batch_size))
        self.half = max(8, self.batch_size // 2)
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
        self.kl_coef = float(kl_coef)
        self.kl_temp = max(0.05, float(kl_temp))
        self.max_grad_norm = float(max_grad_norm)
        if isinstance(width_mult, bool) or not math.isfinite(float(width_mult)) or float(width_mult) <= 0.0:
            raise ValueError(f"width_mult must be finite and > 0, got {width_mult!r}")
        self.width_mult = float(width_mult)

        c_in = int(spec.obs_shape[0])
        self.q_net = _DistributionalDuelingCNN(c_in, spec.num_actions, int(hidden_size), self.n_atoms, width_mult=self.width_mult).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.target_net = _DistributionalDuelingCNN(c_in, spec.num_actions, int(hidden_size), self.n_atoms, width_mult=self.width_mult).to(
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
        self.buf: _NStepBuffer | None = None
        self.res: _NStepBuffer | None = None
        self._gpu_hybrid: _GPUNStepHybridStateBuffers | None = None
        self._gpu_obs_b: torch.Tensor | None = None
        self._gpu_nobs_b: torch.Tensor | None = None
        self._gpu_scratch: torch.Tensor | None = None

        self._n_queue: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque()
        self._prev_obs: np.ndarray | None = None
        self._prev_act: np.ndarray | None = None
        self._prev_q: np.ndarray | None = None
        self._has_prev_gpu = False
        self._env_steps = 0
        self._ticks = 0
        self.updates = 0
        self._last_q_mean_t: torch.Tensor | None = None
        self._last_kl_t: torch.Tensor | None = None

    def _to_float(self, obs_u8: torch.Tensor) -> torch.Tensor:
        return (
            obs_u8.to(device=self.device, dtype=self._amp_dtype, memory_format=torch.channels_last, non_blocking=self._is_cuda)
            .mul_(1.0 / 255.0)
        )

    def _q_values(self, fwd: Any, obs_f: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            logits = fwd(obs_f).float()
        probs = F.softmax(logits, dim=-1)
        return (probs * self.support.view(1, 1, -1)).sum(dim=-1)

    def _epsilon(self) -> float:
        frac = min(1.0, self._env_steps / float(self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def _ensure_cpu_bufs(self) -> tuple[_NStepBuffer, _NStepBuffer]:
        if self.buf is None:
            self.buf = _NStepBuffer(self.buffer_cap, self.spec.obs_shape, self.spec.num_actions, "fifo")
        if self.res is None:
            self.res = _NStepBuffer(self.reservoir_cap, self.spec.obs_shape, self.spec.num_actions, "reservoir")
        return self.buf, self.res

    def _push_nstep(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        done: np.ndarray,
        next_obs: np.ndarray,
        q_snap: np.ndarray,
    ) -> None:
        buf, res = self._ensure_cpu_bufs()
        if self.n_step == 1:
            disc = np.full(obs.shape[0], self.gamma, dtype=np.float32)
            buf.add_batch(obs, act, rew, done, next_obs, disc, self._rng)
            res.add_batch(obs, act, rew, done, next_obs, disc, self._rng, q_snap)
            return
        self._n_queue.append((obs, act, rew, done, next_obs, q_snap))
        if len(self._n_queue) < self.n_step:
            return
        o0, a0, r0, d0, no0, q0 = self._n_queue.popleft()
        cum_r = r0.copy()
        cum_d = d0.copy()
        final_no = no0.copy()
        disc = np.full(o0.shape[0], self.gamma, dtype=np.float32)
        alive = cum_d < 0.5
        g = self.gamma
        for _, _, rk, dk, nok, _ in self._n_queue:
            if not np.any(alive):
                break
            cum_r[alive] += g * rk[alive]
            final_no[alive] = nok[alive]
            cum_d[alive] = np.maximum(cum_d[alive], dk[alive])
            g *= self.gamma
            disc[alive] = g
            alive = cum_d < 0.5
        buf.add_batch(o0, a0, cum_r, cum_d, final_no, disc, self._rng)
        res.add_batch(o0, a0, cum_r, cum_d, final_no, disc, self._rng, q0)

    def _fwd_bwd_step(
        self,
        obs_f: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        done: torch.Tensor,
        next_f: torch.Tensor,
        disc: torch.Tensor,
        r_qold: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = int(obs_f.shape[0])
        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            logits = self.q_net(obs_f).float()
        log_probs = F.log_softmax(logits, dim=-1)
        act_idx = act.view(B, 1, 1).expand(B, 1, self.n_atoms)
        chosen_logp = log_probs.gather(1, act_idx).squeeze(1)

        with torch.no_grad():
            next_q = self._q_values(self.q_net, next_f)
            q_mean = next_q.max(dim=-1).values.mean().detach()
            next_act = next_q.argmax(dim=-1)
            with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
                t_logits = self.target_net(next_f).float()
            t_probs = F.softmax(t_logits, dim=-1)
            next_dist = t_probs.gather(1, next_act.view(B, 1, 1).expand(B, 1, self.n_atoms)).squeeze(1)

            tz = rew.unsqueeze(1) + (1.0 - done).unsqueeze(1) * disc.unsqueeze(1) * self.support.unsqueeze(0)
            tz = tz.clamp(self.v_min, self.v_max)
            b = (tz - self.v_min) / self.delta_z
            lo = b.floor().long()
            hi = b.ceil().long()
            lo = torch.where((hi > 0) & (lo == hi), lo - 1, lo)
            hi = torch.where((lo < self.n_atoms - 1) & (lo == hi), hi + 1, hi)

            proj = torch.zeros((B, self.n_atoms), dtype=torch.float32, device=self.device)
            offset = (torch.arange(B, device=self.device) * self.n_atoms).unsqueeze(1)
            proj.view(-1).index_add_(0, (lo + offset).view(-1), (next_dist * (hi.float() - b)).view(-1))
            proj.view(-1).index_add_(0, (hi + offset).view(-1), (next_dist * (b - lo.float())).view(-1))

        c51_loss = -(proj * chosen_logp).sum(dim=-1).mean()
        if self.kl_coef > 0.0:
            probs = log_probs.exp()
            q_res = (probs[self.half :] * self.support.view(1, 1, -1)).sum(dim=-1)
            old_p = F.softmax(r_qold / self.kl_temp, dim=-1)
            old_lp = F.log_softmax(r_qold / self.kl_temp, dim=-1)
            new_lp = F.log_softmax(q_res / self.kl_temp, dim=-1)
            kl_loss = (old_p * (old_lp - new_lp)).sum(dim=-1).mean()
            q_distill = F.smooth_l1_loss(q_res, r_qold)
            kl_t = kl_loss.detach()
            loss = c51_loss + self.kl_coef * (kl_loss + 0.1 * q_distill)
        else:
            kl_t = obs_f.new_zeros((), dtype=torch.float32)
            loss = c51_loss

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self._q_params, self.max_grad_norm)
        return q_mean, kl_t

    def _full_step(
        self,
        obs_f: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        done: torch.Tensor,
        next_f: torch.Tensor,
        disc: torch.Tensor,
        r_qold: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_mean, kl_t = self._fwd_bwd_step(obs_f, act, rew, done, next_f, disc, r_qold)
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(self._t_params, self._q_params, self.tau)
        return q_mean, kl_t

    def _train_on_batch(
        self,
        obs_f: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        done: torch.Tensor,
        next_f: torch.Tensor,
        disc: torch.Tensor,
        r_qold: torch.Tensor,
    ) -> None:
        if self._is_hb:
            q_mean, kl_t = self._fwd_bwd_fn(obs_f, act, rew, done, next_f, disc, r_qold)
            self.optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(self._t_params, self._q_params, self.tau)
        else:
            q_mean, kl_t = self._train_fn(obs_f, act, rew, done, next_f, disc, r_qold)
        self._last_q_mean_t = q_mean
        if self.kl_coef > 0.0:
            self._last_kl_t = kl_t
        self.updates += 1

    def _train_step(self) -> None:
        assert self.buf is not None and self.res is not None
        f_obs, f_act, f_rew, f_done, f_next, f_disc = self.buf.sample(self.half, self._rng, self.device)
        r_obs, r_act, r_rew, r_done, r_next, r_disc, r_qold = self.res.sample(self.half, self._rng, self.device)
        obs_f = self._to_float(torch.cat([f_obs, r_obs], dim=0))
        next_f = self._to_float(torch.cat([f_next, r_next], dim=0))
        act = torch.cat([f_act, r_act], dim=0)
        rew = torch.cat([f_rew, r_rew], dim=0)
        done = torch.cat([f_done, r_done], dim=0)
        disc = torch.cat([f_disc, r_disc], dim=0)
        self._train_on_batch(obs_f, act, rew, done, next_f, disc, r_qold)

    def act(self, obs: np.ndarray, rewards: np.ndarray, dones: np.ndarray, *, eval_mode: bool = False) -> np.ndarray:
        n = int(obs.shape[0])
        if eval_mode:
            with torch.no_grad():
                q = self._q_values(self.q_net, self._to_float(torch.as_tensor(obs, dtype=torch.uint8, device=self.device)))
                greedy = q.argmax(dim=-1).cpu().numpy().astype(np.int32)
            rand_mask = self._rng.random(n) < self.eval_eps
            if np.any(rand_mask):
                greedy[rand_mask] = self._rng.integers(0, self.spec.num_actions, size=int(rand_mask.sum()), dtype=np.int32)
            return greedy

        buf, res = self._ensure_cpu_bufs()
        if self._prev_obs is not None and self._prev_act is not None and self._prev_q is not None:
            r_sym = (np.sign(rewards) * np.log1p(np.abs(rewards))).astype(np.float32)
            d_bin = (dones > 0).astype(np.float32)
            self._push_nstep(self._prev_obs, self._prev_act, r_sym, d_bin, obs.copy(), self._prev_q)
            self._env_steps += n
            self._ticks += 1
            if buf.size >= self.learning_starts and res.size >= self.half and self._ticks % self.train_freq == 0:
                for _ in range(self.grad_steps):
                    self._train_step()

        eps = self._epsilon()
        with torch.no_grad():
            q = self._q_values(self.q_net, self._to_float(torch.as_tensor(obs, dtype=torch.uint8, device=self.device)))
            q_np = q.cpu().numpy().astype(np.float32)
            acts = q_np.argmax(axis=-1).astype(np.int32)
        rand_mask = self._rng.random(n) < eps
        if np.any(rand_mask):
            acts[rand_mask] = self._rng.integers(0, self.spec.num_actions, size=int(rand_mask.sum()), dtype=np.int32)
        self._prev_obs = obs.copy()
        self._prev_act = acts.copy()
        self._prev_q = q_np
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
            with torch.no_grad():
                greedy = self._q_values(self.q_net, obs_t).argmax(dim=-1).to(torch.int32)
            if self.eval_eps > 0.0:
                rmask = torch.rand(n, device=self.device) < self.eval_eps
                rands = torch.randint(0, self.spec.num_actions, (n,), dtype=torch.int32, device=self.device)
                greedy = torch.where(rmask, rands, greedy)
            return greedy

        states_t = torch.from_dlpack(states_gpu)
        rewards_t = torch.from_dlpack(rewards_gpu)
        dones_t = torch.from_dlpack(dones_gpu)
        half = self.half
        if self._gpu_hybrid is None:
            st_b = int(states_t.shape[1])
            c_in, h_px, w_px = (int(v) for v in self.spec.obs_shape)
            self._gpu_hybrid = _GPUNStepHybridStateBuffers(
                self.buffer_cap, self.reservoir_cap, self.spec.num_envs, self.spec.frame_stack, self.n_step, self.gamma, st_b, self.spec.num_actions, self.device
            )
            self._gpu_obs_b = torch.empty((2 * half, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)
            self._gpu_nobs_b = torch.empty((2 * half, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)
            self._gpu_scratch = torch.empty((half, 2 * self.spec.frame_stack, st_b), dtype=torch.uint8, device=self.device)

        r_sym = torch.sign(rewards_t) * torch.log1p(rewards_t.abs())
        d_bin = (dones_t > 0).float()
        self._gpu_hybrid.finish_prev(states_t, r_sym, d_bin, dones_t, has_prev=self._has_prev_gpu)
        if self._has_prev_gpu:
            self._env_steps += n
            self._ticks += 1
            if self._gpu_hybrid.fifo_size >= self.learning_starts and self._gpu_hybrid.res_size >= half and self._ticks % self.train_freq == 0:
                assert self._gpu_obs_b is not None and self._gpu_nobs_b is not None and self._gpu_scratch is not None
                for _ in range(self.grad_steps):
                    o_f, a_b, r_b, d_b, no_f, dc_b, r_qo = self._gpu_hybrid.sample_hybrid(
                        half,
                        self._gpu_obs_b,
                        self._gpu_nobs_b,
                        self._gpu_scratch,
                        obs_format=self.preferred_obs_format,
                        stream=stream,
                    )
                    self._train_on_batch(o_f, a_b, r_b, d_b, no_f, dc_b, r_qo)

        eps = self._epsilon()
        with torch.no_grad():
            q_val = self._q_values(self.q_net, obs_t)
        acts = q_val.argmax(dim=-1)
        if eps > 0.0:
            rmask = torch.rand(n, device=self.device) < eps
            rands = torch.randint(0, self.spec.num_actions, (n,), dtype=torch.long, device=self.device)
            acts = torch.where(rmask, rands, acts)
        self._gpu_hybrid.record_step(acts, q_val)
        self._has_prev_gpu = True
        return acts.to(torch.int32)

    def diagnostics(self, sample_obs: Any | None = None) -> dict[str, float]:
        f_sz = float(self._gpu_hybrid.fifo_size) if self._gpu_hybrid is not None else (float(self.buf.size) if self.buf is not None else 0.0)
        r_sz = float(self._gpu_hybrid.res_size) if self._gpu_hybrid is not None else (float(self.res.size) if self.res is not None else 0.0)
        out: dict[str, float] = {
            "updates": float(self.updates),
            "q_mean": float(self._last_q_mean_t.item()) if self._last_q_mean_t is not None else 0.0,
            "clear_kl": float(self._last_kl_t.item()) if self._last_kl_t is not None else 0.0,
            "buffer_size": f_sz,
            "fifo_size": f_sz,
            "reservoir_size": r_sz,
        }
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
