"""Standalone boundary-free visual PPO + Continual Backprop (CBP) submission for Cartridge."""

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
    {"name": "cbp_rate", "low": 1e-4, "high": 2e-2, "log": True, "role": "generic"},
    {"name": "cbp_maturity", "low": 10, "high": 120, "log": True, "is_int": True, "role": "generic"},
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


class PPOCBPSubmission(Agent):
    """Visual PPO with Continual Backprop utility-based mature unit replacement."""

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
        cbp_rate: float = 0.002,
        cbp_decay: float = 0.99,
        cbp_maturity: int = 25,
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
        self.cbp_rate = float(cbp_rate)
        self.cbp_decay = float(cbp_decay)
        self.cbp_maturity = max(1, int(cbp_maturity))

        h_dim = int(hidden_size)
        self.net = _CNNActorCritic(int(spec.obs_shape[0]), spec.num_actions, h_dim).to(self.device)
        self.optimizer = _make_opt(self.net.parameters(), opt, float(lr), float(weight_decay))

        # Continual Backprop per-unit running statistics on the penultimate hidden layer.
        self._util = torch.zeros(h_dim, dtype=torch.float32, device=self.device)
        self._age = torch.zeros(h_dim, dtype=torch.long, device=self.device)
        self._mean_feat = torch.zeros(h_dim, dtype=torch.float32, device=self.device)
        self._frac_acc = 0.0
        self.cbp_replaced = 0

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

    def _cbp_step(self, h: torch.Tensor) -> None:
        with torch.no_grad():
            self._age += 1
            feat_mean = h.mean(dim=0)
            self._mean_feat.mul_(self.cbp_decay).add_(feat_mean, alpha=1.0 - self.cbp_decay)
            centered = (h - self._mean_feat).abs().mean(dim=0)
            out_w = self.net.actor.weight.abs().mean(dim=0) + self.net.critic.weight.abs().mean(dim=0)
            in_w = self.net.fc.weight.abs().mean(dim=1).clamp_min(1e-6)
            inst_util = centered * out_w / in_w
            self._util.mul_(self.cbp_decay).add_(inst_util, alpha=1.0 - self.cbp_decay)

            mature = torch.nonzero(self._age >= self.cbp_maturity, as_tuple=False).squeeze(-1)
            if mature.numel() == 0:
                return
            self._frac_acc += self.cbp_rate * float(mature.numel())
            n_rep = int(self._frac_acc)
            if n_rep <= 0:
                return
            self._frac_acc -= float(n_rep)
            n_rep = min(n_rep, int(mature.numel()))

            bias_corr = 1.0 - self.cbp_decay ** self._age[mature].float()
            scores = self._util[mature] / bias_corr.clamp_min(1e-6)
            worst = mature[torch.topk(scores, k=n_rep, largest=False).indices]

            bound = math.sqrt(6.0 / float(self.net.fc.in_features))
            self.net.fc.weight[worst].uniform_(-bound, bound)
            if self.net.fc.bias is not None:
                self.net.fc.bias[worst] = 0.0
            self.net.norm.weight[worst] = 1.0
            self.net.norm.bias[worst] = 0.0
            self.net.actor.weight[:, worst] = 0.0
            self.net.critic.weight[:, worst] = 0.0

            _reset_opt_rows(self.optimizer, self.net.fc.weight, worst, 0)
            if self.net.fc.bias is not None:
                _reset_opt_rows(self.optimizer, self.net.fc.bias, worst, 0)
            _reset_opt_rows(self.optimizer, self.net.norm.weight, worst, 0)
            _reset_opt_rows(self.optimizer, self.net.norm.bias, worst, 0)
            _reset_opt_rows(self.optimizer, self.net.actor.weight, worst, 1)
            _reset_opt_rows(self.optimizer, self.net.critic.weight, worst, 1)

            self._age[worst] = 0
            self._util[worst] = 0.0
            self._mean_feat[worst] = 0.0
            self.cbp_replaced += n_rep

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

        last_h: torch.Tensor | None = None
        for _ in range(self.update_epochs):
            perm = torch.randperm(B, device=self.device)
            for start in range(0, B, mb):
                idx = perm[start : start + mb]
                logits, new_val, h = self.net(self._to_float(b_obs[idx]))
                last_h = h.detach()
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(b_act[idx])
                entropy = dist.entropy().mean()

                ratio = (new_logp - b_logp[idx]).exp()
                m_adv = b_adv[idx]
                m_adv = (m_adv - m_adv.mean()) / (m_adv.std() + 1e-8)
                pg_loss = torch.maximum(-m_adv * ratio, -m_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)).mean()
                v_clipped = b_val[idx] + torch.clamp(new_val - b_val[idx], -self.clip_coef, self.clip_coef)
                v_loss = 0.5 * torch.maximum((new_val - b_ret[idx]).pow(2), (v_clipped - b_ret[idx]).pow(2)).mean()
                loss = pg_loss + self.vf_coef * v_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

        if last_h is not None:
            self._cbp_step(last_h)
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
        out: dict[str, float] = {"cbp_replaced": float(self.cbp_replaced), "updates": float(self.updates)}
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
        torch.save({"net": self.net.state_dict(), "updates": self.updates, "cbp_replaced": self.cbp_replaced}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(ckpt["net"])
        self.updates = int(ckpt.get("updates", 0))
        self.cbp_replaced = int(ckpt.get("cbp_replaced", 0))
