"""Standalone boundary-free recurrent visual CNN+GRU PPO submission for Cartridge."""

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
    {"name": "gae_lambda", "low": 0.90, "high": 0.98, "log": False, "role": "generic"},
    {"name": "vf_coef", "low": 0.25, "high": 1.0, "log": False, "role": "generic"},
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


class _CNNGRUActorCritic(nn.Module):
    def __init__(self, in_channels: int, num_actions: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.conv = nn.Sequential(
            _ortho(nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), math.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Conv2d(32, 64, kernel_size=4, stride=2), math.sqrt(2.0)),
            nn.ReLU(),
            _ortho(nn.Conv2d(64, 64, kernel_size=3, stride=1), math.sqrt(2.0)),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc = _ortho(nn.Linear(64 * 4 * 4, self.hidden_size), math.sqrt(2.0))
        self.in_norm = nn.LayerNorm(self.hidden_size)
        self.gru = nn.GRUCell(self.hidden_size, self.hidden_size)
        nn.init.orthogonal_(self.gru.weight_ih, gain=1.0)
        nn.init.orthogonal_(self.gru.weight_hh, gain=1.0)
        nn.init.zeros_(self.gru.bias_ih)
        nn.init.zeros_(self.gru.bias_hh)
        self.out_norm = nn.LayerNorm(self.hidden_size)
        self.actor = _ortho(nn.Linear(self.hidden_size, num_actions), 0.01)
        self.critic = _ortho(nn.Linear(self.hidden_size, 1), 1.0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.in_norm(self.fc(self.conv(x))))

    def step(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.encode(x)
        h_next = self.gru(feat, h)
        z = self.out_norm(h_next)
        return self.actor(z), self.critic(z).squeeze(-1), h_next

    def sequence(
        self,
        obs_seq: torch.Tensor,
        h_init: torch.Tensor,
        reset_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Truncated BPTT over `(L, B, C, H, W)` with exact episode-boundary hidden resets."""
        seq_len, batch = obs_seq.shape[0], obs_seq.shape[1]
        feats = self.encode(obs_seq.reshape(seq_len * batch, *obs_seq.shape[2:])).reshape(seq_len, batch, -1)
        h = h_init
        outs: list[torch.Tensor] = []
        for t in range(seq_len):
            h = h * (1.0 - reset_seq[t].unsqueeze(-1))
            h = self.gru(feats[t], h)
            outs.append(h)
        hs = torch.stack(outs, dim=0)
        zs = self.out_norm(hs)
        return self.actor(zs), self.critic(zs).squeeze(-1)


class PPOGRUSubmission(Agent):
    """Standalone boundary-free recurrent visual PPO (Nature CNN + GRUCell + Truncated BPTT).

    Maintains separate training and evaluation recurrent states so `eval_mode=True` probes never
    corrupt live training memory, resetting hidden states strictly on episode/phase boundaries (`dones >= 2`).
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
        seq_len: int = 16,
        update_epochs: int = 4,
        num_minibatches: int = 8,
        max_grad_norm: float = 0.5,
        weight_decay: float = 0.0,
        opt: str = "adamw",
    ) -> None:
        self.spec = spec
        self.device = torch.device(spec.device)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        torch.manual_seed(spec.seed)
        np.random.seed(spec.seed & 0xFFFFFFFF)

        self.hidden_size = int(hidden_size)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_coef = float(clip_coef)
        self.vf_coef = float(vf_coef)
        self.entropy_coef = float(entropy_coef)
        self.rollout_steps = max(4, int(rollout_steps))
        self.seq_len = max(1, min(int(seq_len), self.rollout_steps))
        if self.rollout_steps % self.seq_len != 0:
            self.seq_len = self.rollout_steps
        self.update_epochs = max(1, int(update_epochs))
        self.num_minibatches = max(1, int(num_minibatches))
        self.max_grad_norm = float(max_grad_norm)

        c_in = int(spec.obs_shape[0])
        self.net = _CNNGRUActorCritic(c_in, spec.num_actions, self.hidden_size).to(self.device)
        self.optimizer = _make_opt(self.net.parameters(), opt, float(lr), float(weight_decay))

        T, N, H = self.rollout_steps, spec.num_envs, self.hidden_size
        self._buf_obs = torch.zeros((T, N, *spec.obs_shape), dtype=torch.uint8, device=self.device)
        self._buf_act = torch.zeros((T, N), dtype=torch.long, device=self.device)
        self._buf_logp = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_val = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_rew = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_done = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_reset = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_h = torch.zeros((T, N, H), dtype=torch.float32, device=self.device)
        self._train_h = torch.zeros((N, H), dtype=torch.float32, device=self.device)
        self._eval_h: torch.Tensor | None = None
        self._ptr = 0
        self._has_prev = False
        self.updates = 0

    def _to_float(self, obs_u8: torch.Tensor) -> torch.Tensor:
        return obs_u8.to(dtype=torch.float32).mul_(1.0 / 255.0)

    def _update(self, next_obs_u8: torch.Tensor, next_done: torch.Tensor, next_reset: torch.Tensor) -> None:
        T, N = self.rollout_steps, self.spec.num_envs
        with torch.no_grad():
            boot_h = self._train_h * (1.0 - next_reset.unsqueeze(-1))
            _, next_val, _ = self.net.step(self._to_float(next_obs_u8), boot_h)
            adv = torch.zeros((T, N), dtype=torch.float32, device=self.device)
            last_gae = torch.zeros(N, dtype=torch.float32, device=self.device)
            for t in range(T - 1, -1, -1):
                nonterm = 1.0 - (next_done if t == T - 1 else self._buf_done[t])
                nv = next_val if t == T - 1 else self._buf_val[t + 1]
                delta = self._buf_rew[t] + self.gamma * nv * nonterm - self._buf_val[t]
                last_gae = delta + self.gamma * self.gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + self._buf_val

        L = self.seq_len
        n_chunks = T // L
        S = n_chunks * N
        # Reshape `(n_chunks, L, N, ...)` -> `(L, S, ...)` so each chunk carries exact `h_init` and reset masks.
        c_obs = self._buf_obs.reshape(n_chunks, L, N, *self.spec.obs_shape).permute(1, 0, 2, 3, 4, 5).reshape(L, S, *self.spec.obs_shape)
        c_act = self._buf_act.reshape(n_chunks, L, N).permute(1, 0, 2).reshape(L, S)
        c_logp = self._buf_logp.reshape(n_chunks, L, N).permute(1, 0, 2).reshape(L, S)
        c_val = self._buf_val.reshape(n_chunks, L, N).permute(1, 0, 2).reshape(L, S)
        c_adv = adv.reshape(n_chunks, L, N).permute(1, 0, 2).reshape(L, S)
        c_ret = ret.reshape(n_chunks, L, N).permute(1, 0, 2).reshape(L, S)
        c_reset = self._buf_reset.reshape(n_chunks, L, N).permute(1, 0, 2).reshape(L, S)
        c_h0 = self._buf_h.reshape(n_chunks, L, N, self.hidden_size)[:, 0, :, :].reshape(S, self.hidden_size)

        mb_seq = max(1, S // self.num_minibatches)
        for _ in range(self.update_epochs):
            perm = torch.randperm(S, device=self.device)
            for start in range(0, S, mb_seq):
                idx = perm[start : start + mb_seq]
                logits, new_val = self.net.sequence(self._to_float(c_obs[:, idx]), c_h0[idx], c_reset[:, idx])
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(c_act[:, idx])
                entropy = dist.entropy().mean()

                ratio = (new_logp - c_logp[:, idx]).exp()
                m_adv = c_adv[:, idx]
                m_adv = (m_adv - m_adv.mean()) / (m_adv.std() + 1e-8)
                pg1 = -m_adv * ratio
                pg2 = -m_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                pg_loss = torch.maximum(pg1, pg2).mean()

                old_v = c_val[:, idx]
                t_ret = c_ret[:, idx]
                v_clipped = old_v + torch.clamp(new_val - old_v, -self.clip_coef, self.clip_coef)
                v_loss = 0.5 * torch.maximum((new_val - t_ret).pow(2), (v_clipped - t_ret).pow(2)).mean()
                loss = pg_loss + self.vf_coef * v_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()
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
        reset_mask = torch.as_tensor(dones >= 2, dtype=torch.float32, device=self.device)
        if eval_mode:
            batch = int(obs_u8.shape[0])
            if self._eval_h is None or int(self._eval_h.shape[0]) != batch:
                self._eval_h = torch.zeros((batch, self.hidden_size), dtype=torch.float32, device=self.device)
            with torch.no_grad():
                h_in = self._eval_h * (1.0 - reset_mask.unsqueeze(-1))
                logits, _, self._eval_h = self.net.step(self._to_float(obs_u8), h_in)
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
                self._update(obs_u8, d, reset_mask)
                self._ptr = 0

        # Snapshot pre-reset recurrent state so sequence BPTT reproduces the exact step transition.
        self._buf_h[self._ptr].copy_(self._train_h)
        self._buf_reset[self._ptr].copy_(reset_mask)
        with torch.no_grad():
            h_in = self._train_h * (1.0 - reset_mask.unsqueeze(-1))
            logits, val, next_h = self.net.step(self._to_float(obs_u8), h_in)
            dist = torch.distributions.Categorical(logits=logits)
            act = dist.sample()
            logp = dist.log_prob(act)
            self._train_h.copy_(next_h)

        self._buf_obs[self._ptr].copy_(obs_u8)
        self._buf_act[self._ptr].copy_(act)
        self._buf_logp[self._ptr].copy_(logp)
        self._buf_val[self._ptr].copy_(val)
        self._has_prev = True
        return act.cpu().numpy().astype(np.int32)

    def diagnostics(self, sample_obs: np.ndarray | None = None) -> dict[str, float]:
        if sample_obs is None or len(sample_obs) < 2:
            return {"updates": float(self.updates)}
        with torch.no_grad():
            x = self._to_float(torch.as_tensor(sample_obs, dtype=torch.uint8, device=self.device))
            h0 = torch.zeros((x.shape[0], self.hidden_size), dtype=torch.float32, device=self.device)
            h = self.net.out_norm(self.net.gru(self.net.encode(x), h0))
            mean_act = h.abs().mean(dim=0)
            dormant = float((mean_act <= 0.025 * (mean_act.mean() + 1e-8)).float().mean().item())
            hc = h - h.mean(dim=0, keepdim=True)
            sv = torch.linalg.svdvals(hc)
            p = (sv.pow(2) + 1e-12) / (sv.pow(2).sum() + 1e-12)
            erank = float(torch.exp(-(p * p.log()).sum()).item())
        return {
            "dormant_frac": dormant,
            "feature_rank": erank,
            "gru_h_norm": float(self._train_h.norm(dim=-1).mean().item()),
            "updates": float(self.updates),
        }

    def save(self, path: str) -> None:
        torch.save({"net": self.net.state_dict(), "updates": self.updates}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(ckpt["net"])
        self.updates = int(ckpt.get("updates", 0))
        self._train_h.zero_()
        self._eval_h = None
