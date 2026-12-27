"""Standalone boundary-free visual Double Dueling DQN with Reservoir Replay (Algorithm R)."""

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
    {"name": "eps_end", "low": 0.01, "high": 0.12, "log": True, "role": "generic"},
    {"name": "grad_steps", "low": 1, "high": 4, "log": False, "is_int": True, "role": "generic"},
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


class _DuelingCNN(nn.Module):
    def __init__(self, in_channels: int, num_actions: int, hidden_size: int) -> None:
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
        self.val = _ortho(nn.Linear(hidden_size, 1), 1.0)
        self.adv = _ortho(nn.Linear(hidden_size, num_actions), 0.01)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.fc(self.conv(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        v = self.val(h)
        a = self.adv(h)
        return v + a - a.mean(dim=-1, keepdim=True)


class _ReservoirBuffer:
    """Compact lazily-growing uint8 Vitter Algorithm-R Reservoir replay buffer (boundary-free)."""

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
        self.cap = new_cap

    def add_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        done: np.ndarray,
        next_obs: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        n = int(obs.shape[0])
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

        # Vectorized Vitter's Algorithm R over the remaining items.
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

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.uint8, device=device),
            torch.as_tensor(self.act[idx], dtype=torch.long, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.uint8, device=device),
        )


class DQNReservoirSubmission(Agent):
    """Standalone visual Double Dueling DQN with boundary-free Reservoir replay."""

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
        tau: float = 0.005,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 250_000,
        eval_eps: float = 0.05,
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
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_steps = max(1, int(eps_decay_steps))
        self.eval_eps = float(eval_eps)
        self.max_grad_norm = float(max_grad_norm)

        c_in = int(spec.obs_shape[0])
        self.q_net = _DuelingCNN(c_in, spec.num_actions, int(hidden_size)).to(self.device)
        self.target_net = _DuelingCNN(c_in, spec.num_actions, int(hidden_size)).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = _make_opt(self.q_net.parameters(), opt, float(lr), float(weight_decay))
        self.buf = _ReservoirBuffer(buffer_size, spec.obs_shape)

        self._prev_obs: np.ndarray | None = None
        self._prev_act: np.ndarray | None = None
        self._env_steps = 0
        self._ticks = 0
        self.updates = 0

    def _to_float(self, obs_u8: torch.Tensor) -> torch.Tensor:
        return obs_u8.to(dtype=torch.float32).mul_(1.0 / 255.0)

    def _epsilon(self) -> float:
        frac = min(1.0, self._env_steps / float(self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def _train_step(self) -> None:
        obs_u8, act, rew, done, next_u8 = self.buf.sample(self.batch_size, self._rng, self.device)
        q_all = self.q_net(self._to_float(obs_u8))
        q_val = q_all.gather(1, act.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_f = self._to_float(next_u8)
            next_act = self.q_net(next_f).argmax(dim=-1, keepdim=True)
            next_q = self.target_net(next_f).gather(1, next_act).squeeze(1)
            target = rew + self.gamma * (1.0 - done) * next_q

        loss = F.smooth_l1_loss(q_val, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.max_grad_norm)
        self.optimizer.step()

        with torch.no_grad():
            for tp, p in zip(self.target_net.parameters(), self.q_net.parameters()):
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
        n = int(obs.shape[0])
        if eval_mode:
            with torch.no_grad():
                q = self.q_net(self._to_float(torch.as_tensor(obs, dtype=torch.uint8, device=self.device)))
                greedy = q.argmax(dim=-1).cpu().numpy().astype(np.int32)
            rand_mask = self._rng.random(n) < self.eval_eps
            if np.any(rand_mask):
                greedy[rand_mask] = self._rng.integers(0, self.spec.num_actions, size=int(rand_mask.sum()), dtype=np.int32)
            return greedy

        if self._prev_obs is not None and self._prev_act is not None:
            r_sym = np.sign(rewards) * np.log1p(np.abs(rewards))
            d_bin = (dones > 0).astype(np.float32)
            self.buf.add_batch(self._prev_obs, self._prev_act, r_sym.astype(np.float32), d_bin, obs, self._rng)
            self._env_steps += n
            self._ticks += 1
            if self.buf.size >= self.learning_starts and self._ticks % self.train_freq == 0:
                for _ in range(self.grad_steps):
                    self._train_step()

        eps = self._epsilon()
        with torch.no_grad():
            q = self.q_net(self._to_float(torch.as_tensor(obs, dtype=torch.uint8, device=self.device)))
            acts = q.argmax(dim=-1).cpu().numpy().astype(np.int32)
        rand_mask = self._rng.random(n) < eps
        if np.any(rand_mask):
            acts[rand_mask] = self._rng.integers(0, self.spec.num_actions, size=int(rand_mask.sum()), dtype=np.int32)

        self._prev_obs = obs.copy()
        self._prev_act = acts.copy()
        return acts

    def diagnostics(self, sample_obs: np.ndarray | None = None) -> dict[str, float]:
        out: dict[str, float] = {
            "updates": float(self.updates),
            "buffer_size": float(self.buf.size),
            "stream_seen": float(self.buf.seen),
        }
        if sample_obs is not None and len(sample_obs) >= 2:
            with torch.no_grad():
                h = self.q_net.features(self._to_float(torch.as_tensor(sample_obs, dtype=torch.uint8, device=self.device)))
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
