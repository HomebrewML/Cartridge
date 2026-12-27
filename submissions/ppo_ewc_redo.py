"""Standalone boundary-free visual PPO + Periodic Online EWC + ReDo submission for Cartridge."""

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
    {"name": "lr", "low": 1e-4, "high": 1.2e-3, "log": True, "role": "lr"},
    {"name": "clip_coef", "low": 0.1, "high": 0.3, "log": False, "role": "clip"},
    {"name": "entropy_coef", "low": 0.002, "high": 0.05, "log": True, "role": "generic"},
    {"name": "ewc_coef", "low": 0.2, "high": 15.0, "log": True, "role": "generic"},
    {"name": "ewc_interval", "low": 25, "high": 100, "log": True, "is_int": True, "role": "generic"},
    {"name": "redo_tau", "low": 0.01, "high": 0.12, "log": True, "role": "generic"},
    {"name": "redo_interval", "low": 10, "high": 60, "log": True, "is_int": True, "role": "generic"},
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


def _reset_opt_rows(optimizer: torch.optim.Optimizer, param: nn.Parameter, idx: torch.Tensor, dim: int) -> None:
    st = optimizer.state.get(param)
    if not isinstance(st, dict):
        return
    for buf in st.values():
        if isinstance(buf, torch.Tensor) and buf.shape == param.shape:
            if dim == 0:
                buf[idx] = 0
            elif dim == 1:
                buf[:, idx] = 0


class _CNNActorCritic(nn.Module):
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
        self.actor = _ortho(nn.Linear(hidden_size, num_actions), 0.01)
        self.critic = _ortho(nn.Linear(hidden_size, 1), 1.0)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.fc(self.conv(x))))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.features(x)
        return self.actor(h), self.critic(h).squeeze(-1), h


class PPOEWCRedoSubmission(Agent):
    """Boundary-free PPO combining Periodic Online Fisher EWC with ReDo dormant-unit recycling.

    Active high-Fisher neurons are protected against forgetting, while dormant low-activity
    neurons are periodically recycled with their Fisher entries cleared so plasticity stays open.
    """

    def __init__(
        self,
        spec: EnvSpec,
        *,
        hidden_size: int = 256,
        lr: float = 4e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        vf_coef: float = 0.5,
        entropy_coef: float = 0.01,
        rollout_steps: int = 64,
        update_epochs: int = 4,
        num_minibatches: int = 8,
        max_grad_norm: float = 0.5,
        weight_decay: float = 0.0,
        ewc_coef: float = 2.0,
        ewc_gamma: float = 0.85,
        ewc_interval: int = 50,
        redo_tau: float = 0.03,
        redo_interval: int = 20,
        opt: str = "adamw",
    ) -> None:
        self.spec = spec
        self.device = torch.device(spec.device)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        torch.manual_seed(spec.seed)
        np.random.seed(spec.seed & 0xFFFFFFFF)

        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_coef = float(clip_coef)
        self.vf_coef = float(vf_coef)
        self.entropy_coef = float(entropy_coef)
        self.rollout_steps = max(4, int(rollout_steps))
        self.update_epochs = max(1, int(update_epochs))
        self.num_minibatches = max(1, int(num_minibatches))
        self.max_grad_norm = float(max_grad_norm)
        self.ewc_coef = float(ewc_coef)
        self.ewc_gamma = float(ewc_gamma)
        self.ewc_interval = max(1, int(ewc_interval))
        self.redo_tau = float(redo_tau)
        self.redo_interval = max(1, int(redo_interval))

        self.net = _CNNActorCritic(int(spec.obs_shape[0]), spec.num_actions, int(hidden_size)).to(self.device)
        self.optimizer = _make_opt(self.net.parameters(), opt, float(lr), float(weight_decay))

        self._fisher: dict[str, torch.Tensor] = {}
        self._anchor: dict[str, torch.Tensor] = {}
        self.consolidations = 0
        self.redo_recycled = 0
        self.last_ewc_penalty = 0.0

        T, N = self.rollout_steps, spec.num_envs
        self._buf_obs = torch.zeros((T, N, *spec.obs_shape), dtype=torch.uint8, device=self.device)
        self._buf_act = torch.zeros((T, N), dtype=torch.long, device=self.device)
        self._buf_logp = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_val = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_rew = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_done = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._ptr = 0
        self._has_prev = False
        self.updates = 0

    def _to_float(self, obs_u8: torch.Tensor) -> torch.Tensor:
        return obs_u8.to(dtype=torch.float32).mul_(1.0 / 255.0)

    def _consolidate_online(self, b_obs: torch.Tensor, b_act: torch.Tensor) -> None:
        n_samples = min(256, int(b_obs.shape[0]))
        perm = torch.randperm(b_obs.shape[0], device=self.device)[:n_samples]
        sub_obs, sub_act = b_obs[perm], b_act[perm]
        chunk = max(1, n_samples // 8)
        accum = {name: torch.zeros_like(p) for name, p in self.net.named_parameters() if p.requires_grad}
        steps = 0
        for s in range(0, n_samples, chunk):
            self.net.zero_grad()
            logits, _, _ = self.net(self._to_float(sub_obs[s : s + chunk]))
            dist = torch.distributions.Categorical(logits=logits)
            dist.log_prob(sub_act[s : s + chunk]).mean().backward()
            for name, p in self.net.named_parameters():
                if p.grad is not None and name in accum:
                    accum[name].add_(p.grad.detach().pow(2))
            steps += 1
        self.net.zero_grad()
        scale = 1.0 / max(1, steps)
        for name, p in self.net.named_parameters():
            if name not in accum:
                continue
            f_new = accum[name].mul_(scale).clamp_max_(10.0)
            if name in self._fisher:
                self._fisher[name].mul_(self.ewc_gamma).add_(f_new)
            else:
                self._fisher[name] = f_new
            self._anchor[name] = p.detach().clone()
        self.consolidations += 1

    def _redo_recycle(self, sample_u8: torch.Tensor) -> None:
        with torch.no_grad():
            h = self.net.features(self._to_float(sample_u8))
            unit_act = h.abs().mean(dim=0)
            layer_mean = float(unit_act.mean().item())
            if layer_mean <= 1e-12:
                return
            dormant = torch.nonzero(unit_act <= self.redo_tau * layer_mean, as_tuple=False).squeeze(-1)
            if dormant.numel() == 0:
                return
            bound = math.sqrt(6.0 / float(self.net.fc.in_features))
            self.net.fc.weight[dormant].uniform_(-bound, bound)
            if self.net.fc.bias is not None:
                self.net.fc.bias[dormant] = 0.0
            self.net.norm.weight[dormant] = 1.0
            self.net.norm.bias[dormant] = 0.0
            self.net.actor.weight[:, dormant] = 0.0
            self.net.critic.weight[:, dormant] = 0.0

            _reset_opt_rows(self.optimizer, self.net.fc.weight, dormant, 0)
            if self.net.fc.bias is not None:
                _reset_opt_rows(self.optimizer, self.net.fc.bias, dormant, 0)
            _reset_opt_rows(self.optimizer, self.net.norm.weight, dormant, 0)
            _reset_opt_rows(self.optimizer, self.net.norm.bias, dormant, 0)
            _reset_opt_rows(self.optimizer, self.net.actor.weight, dormant, 1)
            _reset_opt_rows(self.optimizer, self.net.critic.weight, dormant, 1)

            # Release EWC constraints on recycled slots so newly freed capacity stays plastic.
            for key, dim in (
                ("fc.weight", 0),
                ("fc.bias", 0),
                ("norm.weight", 0),
                ("norm.bias", 0),
                ("actor.weight", 1),
                ("critic.weight", 1),
            ):
                if key in self._fisher:
                    if dim == 0:
                        self._fisher[key][dormant] = 0.0
                    else:
                        self._fisher[key][:, dormant] = 0.0
            for name, p in self.net.named_parameters():
                if name in self._anchor:
                    self._anchor[name].copy_(p.detach())

            self.redo_recycled += int(dormant.numel())

    def _ewc_penalty(self) -> torch.Tensor:
        if not self._fisher or self.ewc_coef <= 0.0:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        pen = torch.zeros((), dtype=torch.float32, device=self.device)
        for name, p in self.net.named_parameters():
            if name in self._fisher:
                pen = pen + (self._fisher[name] * (p - self._anchor[name]).pow(2)).sum()
        return 0.5 * self.ewc_coef * pen

    def _update(self, next_obs_u8: torch.Tensor, next_done: torch.Tensor) -> None:
        T, N = self.rollout_steps, self.spec.num_envs
        with torch.no_grad():
            _, next_val, _ = self.net(self._to_float(next_obs_u8))
            adv = torch.zeros((T, N), dtype=torch.float32, device=self.device)
            last_gae = torch.zeros(N, dtype=torch.float32, device=self.device)
            for t in range(T - 1, -1, -1):
                nonterm = 1.0 - (next_done if t == T - 1 else self._buf_done[t])
                nv = next_val if t == T - 1 else self._buf_val[t + 1]
                delta = self._buf_rew[t] + self.gamma * nv * nonterm - self._buf_val[t]
                last_gae = delta + self.gamma * self.gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + self._buf_val

        B = T * N
        b_obs = self._buf_obs.reshape(B, *self.spec.obs_shape)
        b_act = self._buf_act.reshape(B)
        b_logp = self._buf_logp.reshape(B)
        b_val = self._buf_val.reshape(B)
        b_adv = adv.reshape(B)
        b_ret = ret.reshape(B)
        mb = max(1, B // self.num_minibatches)

        for _ in range(self.update_epochs):
            perm = torch.randperm(B, device=self.device)
            for start in range(0, B, mb):
                idx = perm[start : start + mb]
                logits, new_val, _ = self.net(self._to_float(b_obs[idx]))
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(b_act[idx])
                entropy = dist.entropy().mean()

                ratio = (new_logp - b_logp[idx]).exp()
                m_adv = b_adv[idx]
                m_adv = (m_adv - m_adv.mean()) / (m_adv.std() + 1e-8)
                pg_loss = torch.maximum(-m_adv * ratio, -m_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)).mean()
                v_clipped = b_val[idx] + torch.clamp(new_val - b_val[idx], -self.clip_coef, self.clip_coef)
                v_loss = 0.5 * torch.maximum((new_val - b_ret[idx]).pow(2), (v_clipped - b_ret[idx]).pow(2)).mean()
                ewc_pen = self._ewc_penalty()
                self.last_ewc_penalty = float(ewc_pen.detach().item())
                loss = pg_loss + self.vf_coef * v_loss - self.entropy_coef * entropy + ewc_pen

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

        self.updates += 1
        if self.updates % self.redo_interval == 0:
            sub = torch.randperm(B, device=self.device)[: min(256, B)]
            self._redo_recycle(b_obs[sub])
        if self.updates % self.ewc_interval == 0:
            self._consolidate_online(b_obs, b_act)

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
                logits, _, _ = self.net(self._to_float(obs_u8))
                acts = torch.distributions.Categorical(logits=logits).sample()
            return acts.cpu().numpy().astype(np.int32)

        if self._has_prev:
            r = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
            r = torch.sign(r) * torch.log1p(torch.abs(r))
            d = torch.as_tensor(dones > 0, dtype=torch.float32, device=self.device)
            self._buf_rew[self._ptr] = r
            self._buf_done[self._ptr] = d
            self._ptr += 1
            if self._ptr >= self.rollout_steps:
                self._update(obs_u8, d)
                self._ptr = 0

        with torch.no_grad():
            logits, val, _ = self.net(self._to_float(obs_u8))
            dist = torch.distributions.Categorical(logits=logits)
            act = dist.sample()
            logp = dist.log_prob(act)

        self._buf_obs[self._ptr].copy_(obs_u8)
        self._buf_act[self._ptr].copy_(act)
        self._buf_logp[self._ptr].copy_(logp)
        self._buf_val[self._ptr].copy_(val)
        self._has_prev = True
        return act.cpu().numpy().astype(np.int32)

    def diagnostics(self, sample_obs: np.ndarray | None = None) -> dict[str, float]:
        out: dict[str, float] = {
            "ewc_penalty": self.last_ewc_penalty,
            "ewc_consolidations": float(self.consolidations),
            "redo_recycled": float(self.redo_recycled),
            "updates": float(self.updates),
        }
        if sample_obs is not None and len(sample_obs) >= 2:
            with torch.no_grad():
                h = self.net.features(self._to_float(torch.as_tensor(sample_obs, dtype=torch.uint8, device=self.device)))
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
                "net": self.net.state_dict(),
                "updates": self.updates,
                "consolidations": self.consolidations,
                "redo_recycled": self.redo_recycled,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(ckpt["net"])
        self.updates = int(ckpt.get("updates", 0))
        self.consolidations = int(ckpt.get("consolidations", 0))
        self.redo_recycled = int(ckpt.get("redo_recycled", 0))
