"""Standalone boundary-free visual Discrete SAC + Hybrid FIFO/Reservoir Replay & KL Distillation (SAC-CLEAR)."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cartridge.agent import Agent, EnvSpec

SEARCH_SPACE: list[dict[str, object]] = [
    {"name": "lr", "low": 5e-5, "high": 8e-4, "log": True, "role": "lr"},
    {"name": "tau", "low": 0.002, "high": 0.05, "log": True, "role": "generic"},
    {"name": "target_entropy_ratio", "low": 0.15, "high": 0.75, "log": False, "role": "generic"},
    {"name": "grad_steps", "low": 1, "high": 3, "log": False, "is_int": True, "role": "generic"},
    {"name": "kl_coef", "low": 0.05, "high": 4.0, "log": True, "role": "generic"},
]


def _ortho(layer: nn.Module, gain: float) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain=gain)  # type: ignore[arg-type]
    if layer.bias is not None:  # type: ignore[union-attr]
        nn.init.zeros_(layer.bias)  # type: ignore[arg-type]
    return layer


def _make_opt(params: Iterable[nn.Parameter], opt: str, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    plist = list(params)
    key = opt.strip().lower()
    if key == "adamw":
        return torch.optim.AdamW(plist, lr=lr, weight_decay=weight_decay, eps=1e-5)
    if key == "sgdm":
        return torch.optim.SGD(plist, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if key.startswith("hb:"):
        os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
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


class _CNNHead(nn.Module):
    def __init__(self, in_channels: int, num_actions: int, hidden_size: int, head_gain: float) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            _ortho(nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), math.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Conv2d(32, 64, kernel_size=4, stride=2), math.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Conv2d(64, 64, kernel_size=3, stride=1), math.sqrt(2.0)),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc = _ortho(nn.Linear(64 * 4 * 4, hidden_size), math.sqrt(2.0))
        self.norm = nn.LayerNorm(hidden_size)
        self.out = _ortho(nn.Linear(hidden_size, num_actions), head_gain)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.fc(self.conv(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.features(x))


class _TransitionBuffer:
    """Lazily-growing uint8 buffer supporting circular FIFO or Vitter reservoir with optional logits."""

    def __init__(self, capacity: int, obs_shape: tuple[int, int, int], num_actions: int, mode: str) -> None:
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
        self.logits = np.empty((self.cap, self.num_actions), dtype=np.float32) if mode == "reservoir" else None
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
        n_obs[: self.size] = self.obs[: self.size]
        n_nobs[: self.size] = self.next_obs[: self.size]
        n_act[: self.size] = self.act[: self.size]
        n_rew[: self.size] = self.rew[: self.size]
        n_done[: self.size] = self.done[: self.size]
        self.obs, self.next_obs, self.act, self.rew, self.done = n_obs, n_nobs, n_act, n_rew, n_done
        if self.logits is not None:
            n_log = np.empty((new_cap, self.num_actions), dtype=np.float32)
            n_log[: self.size] = self.logits[: self.size]
            self.logits = n_log
        self.cap = new_cap
        self.ptr = self.size

    def add_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        done: np.ndarray,
        next_obs: np.ndarray,
        rng: np.random.Generator,
        logits: np.ndarray | None = None,
    ) -> None:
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
                if self.logits is not None and logits is not None:
                    self.logits[s0:s1] = logits[:fill]
                self.size = s1
                self.seen += fill
                if fill == n:
                    return
                obs, act, rew, done, next_obs = obs[fill:], act[fill:], rew[fill:], done[fill:], next_obs[fill:]
                logits = logits[fill:] if logits is not None else None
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
                if self.logits is not None and logits is not None:
                    self.logits[slots] = logits[keep]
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

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        base = (
            torch.as_tensor(self.obs[idx], dtype=torch.uint8, device=device),
            torch.as_tensor(self.act[idx], dtype=torch.long, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.uint8, device=device),
        )
        if self.logits is not None:
            return (*base, torch.as_tensor(self.logits[idx], dtype=torch.float32, device=device))
        return base


class SACCLEARSubmission(Agent):
    """Boundary-free visual Discrete SAC combining 50/50 FIFO + Reservoir replay and actor KL distillation."""

    def __init__(
        self,
        spec: EnvSpec,
        *,
        hidden_size: int = 256,
        lr: float = 2.5e-4,
        gamma: float = 0.99,
        buffer_size: int = 50_000,
        reservoir_size: int = 50_000,
        batch_size: int = 256,
        learning_starts: int = 2_000,
        train_freq: int = 1,
        grad_steps: int = 2,
        tau: float = 0.005,
        target_entropy_ratio: float = 0.45,
        kl_coef: float = 0.5,
        max_grad_norm: float = 10.0,
        weight_decay: float = 0.0,
        opt: str = "adamw",
    ) -> None:
        self.spec = spec
        self.device = torch.device(spec.device)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        torch.manual_seed(spec.seed)
        self._rng = np.random.default_rng(spec.seed)

        self.gamma = float(gamma)
        self.batch_size = max(16, int(batch_size))
        self.learning_starts = max(self.batch_size, int(learning_starts))
        self.train_freq = max(1, int(train_freq))
        self.grad_steps = max(1, int(grad_steps))
        self.tau = float(tau)
        self.kl_coef = float(kl_coef)
        self.max_grad_norm = float(max_grad_norm)

        c_in = int(spec.obs_shape[0])
        h = int(hidden_size)
        self.actor = _CNNHead(c_in, spec.num_actions, h, 0.01).to(self.device)
        self.q1 = _CNNHead(c_in, spec.num_actions, h, 1.0).to(self.device)
        self.q2 = _CNNHead(c_in, spec.num_actions, h, 1.0).to(self.device)
        self.t1 = _CNNHead(c_in, spec.num_actions, h, 1.0).to(self.device)
        self.t2 = _CNNHead(c_in, spec.num_actions, h, 1.0).to(self.device)
        self.t1.load_state_dict(self.q1.state_dict())
        self.t2.load_state_dict(self.q2.state_dict())

        self.actor_opt = _make_opt(self.actor.parameters(), opt, float(lr), float(weight_decay))
        self.critic_opt = _make_opt([*self.q1.parameters(), *self.q2.parameters()], opt, float(lr), float(weight_decay))
        self.log_alpha = torch.zeros(1, dtype=torch.float32, device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=float(lr))
        self.target_entropy = float(target_entropy_ratio) * math.log(float(spec.num_actions))

        self.buf = _TransitionBuffer(buffer_size, spec.obs_shape, spec.num_actions, mode="fifo")
        self.res_buf = _TransitionBuffer(reservoir_size, spec.obs_shape, spec.num_actions, mode="reservoir")
        self._prev_obs: np.ndarray | None = None
        self._prev_act: np.ndarray | None = None
        self._prev_logits: np.ndarray | None = None
        self._ticks = 0
        self.updates = 0
        self.last_kl = 0.0

    def _to_float(self, obs_u8: torch.Tensor) -> torch.Tensor:
        return obs_u8.to(dtype=torch.float32).mul_(1.0 / 255.0)

    def _train_step(self) -> None:
        half = max(8, self.batch_size // 2)
        f_obs, f_act, f_rew, f_done, f_next = self.buf.sample(half, self._rng, self.device)
        r_obs, r_act, r_rew, r_done, r_next, r_old_logits = self.res_buf.sample(half, self._rng, self.device)

        obs_f = self._to_float(torch.cat((f_obs, r_obs), dim=0))
        next_f = self._to_float(torch.cat((f_next, r_next), dim=0))
        act = torch.cat((f_act, r_act), dim=0)
        rew = torch.cat((f_rew, r_rew), dim=0)
        done = torch.cat((f_done, r_done), dim=0)
        alpha = self.log_alpha.exp().detach().clamp(1e-4, 2.0)

        with torch.no_grad():
            n_logits = self.actor(next_f)
            n_logp = F.log_softmax(n_logits, dim=-1)
            n_probs = n_logp.exp()
            min_tq = torch.minimum(self.t1(next_f), self.t2(next_f))
            next_v = (n_probs * (min_tq - alpha * n_logp)).sum(dim=-1)
            target = rew + self.gamma * (1.0 - done) * next_v

        q1_a = self.q1(obs_f).gather(1, act.unsqueeze(1)).squeeze(1)
        q2_a = self.q2(obs_f).gather(1, act.unsqueeze(1)).squeeze(1)
        c_loss = F.smooth_l1_loss(q1_a, target) + F.smooth_l1_loss(q2_a, target)
        self.critic_opt.zero_grad()
        c_loss.backward()
        nn.utils.clip_grad_norm_([*self.q1.parameters(), *self.q2.parameters()], self.max_grad_norm)
        self.critic_opt.step()

        logits = self.actor(obs_f)
        logp = F.log_softmax(logits, dim=-1)
        probs = logp.exp()
        with torch.no_grad():
            min_q = torch.minimum(self.q1(obs_f), self.q2(obs_f))
        a_loss = (probs * (alpha * logp - min_q)).sum(dim=-1).mean()
        if self.kl_coef > 0.0:
            old_lp = F.log_softmax(r_old_logits, dim=-1)
            new_lp_r = logp[half:]
            kl_loss = (old_lp.exp() * (old_lp - new_lp_r)).sum(dim=-1).mean()
            self.last_kl = float(kl_loss.detach().item())
            a_loss = a_loss + self.kl_coef * kl_loss

        self.actor_opt.zero_grad()
        a_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_opt.step()

        entropy = -(probs[:half].detach() * logp[:half].detach()).sum(dim=-1).mean()
        alpha_loss = self.log_alpha * (entropy - self.target_entropy)
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for tp, p in zip(self.t1.parameters(), self.q1.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
            for tp, p in zip(self.t2.parameters(), self.q2.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
        self.updates += 1

    def act(
        self,
        obs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        *,
        eval_mode: bool = False,
    ) -> np.ndarray:
        obs_u8 = torch.as_tensor(obs, dtype=torch.uint8, device=self.device)
        if eval_mode:
            with torch.no_grad():
                logits = self.actor(self._to_float(obs_u8))
                acts = torch.distributions.Categorical(logits=logits).sample()
            return acts.cpu().numpy().astype(np.int32)

        if self._prev_obs is not None and self._prev_act is not None and self._prev_logits is not None:
            r_sym = (np.sign(rewards) * np.log1p(np.abs(rewards))).astype(np.float32)
            d_bin = (dones > 0).astype(np.float32)
            self.buf.add_batch(self._prev_obs, self._prev_act, r_sym, d_bin, obs, self._rng)
            self.res_buf.add_batch(self._prev_obs, self._prev_act, r_sym, d_bin, obs, self._rng, logits=self._prev_logits)
            self._ticks += 1
            if self.buf.size >= self.learning_starts and self._ticks % self.train_freq == 0:
                for _ in range(self.grad_steps):
                    self._train_step()

        with torch.no_grad():
            logits = self.actor(self._to_float(obs_u8))
            acts = torch.distributions.Categorical(logits=logits).sample().cpu().numpy().astype(np.int32)
            logits_np = logits.cpu().numpy().astype(np.float32)

        self._prev_obs = obs.copy()
        self._prev_act = acts.copy()
        self._prev_logits = logits_np
        return acts

    def diagnostics(self, sample_obs: np.ndarray | None = None) -> dict[str, float]:
        out: dict[str, float] = {
            "updates": float(self.updates),
            "alpha": float(self.log_alpha.exp().item()),
            "clear_kl": self.last_kl,
            "buffer_size": float(self.buf.size),
            "reservoir_size": float(self.res_buf.size),
        }
        if sample_obs is not None and len(sample_obs) >= 2:
            with torch.no_grad():
                h = self.actor.features(self._to_float(torch.as_tensor(sample_obs, dtype=torch.uint8, device=self.device)))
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
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "log_alpha": self.log_alpha.detach(),
                "updates": self.updates,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        if "log_alpha" in ckpt:
            self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))
        self.updates = int(ckpt.get("updates", 0))
