"""Standalone boundary-free visual Distributional Rainbow + 50/50 Hybrid FIFO/Reservoir Replay & Q/KL Distillation."""

from __future__ import annotations

import math
import os
from collections import deque
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cartridge.agent import Agent, EnvSpec

SEARCH_SPACE: list[dict[str, object]] = [
    {"name": "lr", "low": 5e-5, "high": 1e-3, "log": True, "role": "lr"},
    {"name": "tau", "low": 0.002, "high": 0.05, "log": True, "role": "generic"},
    {"name": "eps_end", "low": 0.01, "high": 0.12, "log": True, "role": "generic"},
    {"name": "grad_steps", "low": 1, "high": 3, "log": False, "is_int": True, "role": "generic"},
    {"name": "n_step", "low": 1, "high": 5, "log": False, "is_int": True, "role": "generic"},
    {"name": "kl_coef", "low": 0.02, "high": 2.0, "log": True, "role": "generic"},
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


class _DistributionalDuelingCNN(nn.Module):
    def __init__(self, in_channels: int, num_actions: int, hidden_size: int, n_atoms: int) -> None:
        super().__init__()
        self.num_actions = int(num_actions)
        self.n_atoms = int(n_atoms)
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
        self.val = _ortho(nn.Linear(hidden_size, self.n_atoms), 1.0)
        self.adv = _ortho(nn.Linear(hidden_size, self.num_actions * self.n_atoms), 0.01)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.fc(self.conv(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        v = self.val(h).unsqueeze(1)
        a = self.adv(h).reshape(-1, self.num_actions, self.n_atoms)
        return v + a - a.mean(dim=1, keepdim=True)


class _NStepBuffer:
    """Lazily-growing uint8 n-step buffer supporting circular FIFO or Vitter reservoir with Q snapshots."""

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
        self.obs, self.next_obs, self.act, self.rew, self.done, self.disc = (
            n_obs,
            n_nobs,
            n_act,
            n_rew,
            n_done,
            n_disc,
        )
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
                space = self.max_cap - self.size
                take = min(n, space)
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
                obs, act, rew, done, next_obs, disc = (
                    obs[take:],
                    act[take:],
                    rew[take:],
                    done[take:],
                    next_obs[take:],
                    disc[take:],
                )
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


class RainbowCLEARSubmission(Agent):
    """Boundary-free Distributional Rainbow with 50/50 FIFO+Reservoir replay and Q/policy KL distillation."""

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
    ) -> None:
        self.spec = spec
        self.device = torch.device(spec.device)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        torch.manual_seed(spec.seed)
        self._rng = np.random.default_rng(spec.seed)

        self.gamma = float(gamma)
        self.n_step = max(1, int(n_step))
        self.n_atoms = max(5, int(n_atoms))
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.delta_z = (self.v_max - self.v_min) / float(self.n_atoms - 1)
        self.support = torch.linspace(self.v_min, self.v_max, self.n_atoms, device=self.device)

        self.batch_size = max(16, int(batch_size))
        self.learning_starts = max(self.batch_size, int(learning_starts))
        self.train_freq = max(1, int(train_freq))
        self.grad_steps = max(1, int(grad_steps))
        self.tau = float(tau)
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_steps = max(1, int(eps_decay_steps))
        self.eval_eps = float(eval_eps)
        self.kl_coef = float(kl_coef)
        self.kl_temp = max(0.05, float(kl_temp))
        self.max_grad_norm = float(max_grad_norm)

        c_in = int(spec.obs_shape[0])
        self.q_net = _DistributionalDuelingCNN(c_in, spec.num_actions, int(hidden_size), self.n_atoms).to(self.device)
        self.target_net = _DistributionalDuelingCNN(c_in, spec.num_actions, int(hidden_size), self.n_atoms).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = _make_opt(self.q_net.parameters(), opt, float(lr), float(weight_decay))
        self.buf = _NStepBuffer(buffer_size, spec.obs_shape, spec.num_actions, "fifo")
        self.res = _NStepBuffer(reservoir_size, spec.obs_shape, spec.num_actions, "reservoir")

        self._n_queue: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque()
        self._prev_obs: np.ndarray | None = None
        self._prev_act: np.ndarray | None = None
        self._prev_q: np.ndarray | None = None
        self._env_steps = 0
        self._ticks = 0
        self.updates = 0
        self.last_q_mean = 0.0

    def _to_float(self, obs_u8: torch.Tensor) -> torch.Tensor:
        return obs_u8.to(dtype=torch.float32).mul_(1.0 / 255.0)

    def _q_values(self, net: _DistributionalDuelingCNN, obs_f: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(net(obs_f), dim=-1)
        return (probs * self.support.view(1, 1, -1)).sum(dim=-1)

    def _epsilon(self) -> float:
        frac = min(1.0, self._env_steps / float(self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def _push_nstep(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        done: np.ndarray,
        next_obs: np.ndarray,
        q_snap: np.ndarray,
    ) -> None:
        if self.n_step == 1:
            disc = np.full(obs.shape[0], self.gamma, dtype=np.float32)
            self.buf.add_batch(obs, act, rew, done, next_obs, disc, self._rng)
            self.res.add_batch(obs, act, rew, done, next_obs, disc, self._rng, q_snap)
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
        self.buf.add_batch(o0, a0, cum_r, cum_d, final_no, disc, self._rng)
        self.res.add_batch(o0, a0, cum_r, cum_d, final_no, disc, self._rng, q0)

    def _train_step(self) -> None:
        half = max(8, self.batch_size // 2)
        f_obs, f_act, f_rew, f_done, f_next, f_disc = self.buf.sample(half, self._rng, self.device)
        r_obs, r_act, r_rew, r_done, r_next, r_disc, r_qold = self.res.sample(half, self._rng, self.device)

        obs_u8 = torch.cat([f_obs, r_obs], dim=0)
        act = torch.cat([f_act, r_act], dim=0)
        rew = torch.cat([f_rew, r_rew], dim=0)
        done = torch.cat([f_done, r_done], dim=0)
        next_u8 = torch.cat([f_next, r_next], dim=0)
        disc = torch.cat([f_disc, r_disc], dim=0)

        obs_f = self._to_float(obs_u8)
        next_f = self._to_float(next_u8)
        B = int(obs_u8.shape[0])

        logits = self.q_net(obs_f)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        act_idx = act.view(B, 1, 1).expand(B, 1, self.n_atoms)
        chosen_logp = log_probs.gather(1, act_idx).squeeze(1)

        with torch.no_grad():
            next_q = self._q_values(self.q_net, next_f)
            self.last_q_mean = float(next_q.max(dim=-1).values.mean().item())
            next_act = next_q.argmax(dim=-1)
            t_probs = F.softmax(self.target_net(next_f), dim=-1)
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

        # CLEAR behavior + value distillation on the reservoir half (softmax policy KL + Huber Q anchor).
        q_res = (probs[half:] * self.support.view(1, 1, -1)).sum(dim=-1)
        old_p = F.softmax(r_qold / self.kl_temp, dim=-1)
        old_lp = F.log_softmax(r_qold / self.kl_temp, dim=-1)
        new_lp = F.log_softmax(q_res / self.kl_temp, dim=-1)
        kl_loss = (old_p * (old_lp - new_lp)).sum(dim=-1).mean()
        q_distill = F.smooth_l1_loss(q_res, r_qold)
        loss = c51_loss + self.kl_coef * (kl_loss + 0.1 * q_distill)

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
                q = self._q_values(self.q_net, self._to_float(torch.as_tensor(obs, dtype=torch.uint8, device=self.device)))
                greedy = q.argmax(dim=-1).cpu().numpy().astype(np.int32)
            rand_mask = self._rng.random(n) < self.eval_eps
            if np.any(rand_mask):
                greedy[rand_mask] = self._rng.integers(0, self.spec.num_actions, size=int(rand_mask.sum()), dtype=np.int32)
            return greedy

        if self._prev_obs is not None and self._prev_act is not None and self._prev_q is not None:
            r_sym = (np.sign(rewards) * np.log1p(np.abs(rewards))).astype(np.float32)
            d_bin = (dones > 0).astype(np.float32)
            self._push_nstep(self._prev_obs, self._prev_act, r_sym, d_bin, obs.copy(), self._prev_q)
            self._env_steps += n
            self._ticks += 1
            if self.buf.size >= self.learning_starts and self.res.size >= self.batch_size and self._ticks % self.train_freq == 0:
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

    def diagnostics(self, sample_obs: np.ndarray | None = None) -> dict[str, float]:
        out: dict[str, float] = {
            "updates": float(self.updates),
            "q_mean": self.last_q_mean,
            "fifo_size": float(self.buf.size),
            "reservoir_size": float(self.res.size),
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
        torch.save(
            {"q_net": self.q_net.state_dict(), "target_net": self.target_net.state_dict(), "updates": self.updates},
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.updates = int(ckpt.get("updates", 0))
