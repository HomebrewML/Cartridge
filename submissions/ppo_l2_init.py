"""Standalone boundary-free visual PPO + Regenerative L2-Init Regularization submission for Cartridge."""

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
from cartridge.cuda_env import compute_gae_cuda, render_fifo_single_gpu
from cartridge.env import compute_gae_cpu

SEARCH_SPACE: list[dict[str, object]] = [
    {"name": "lr", "low": 1e-4, "high": 1.2e-3, "log": True, "role": "lr"},
    {"name": "clip_coef", "low": 0.1, "high": 0.3, "log": False, "role": "clip"},
    {"name": "entropy_coef", "low": 0.002, "high": 0.05, "log": True, "role": "generic"},
    {"name": "vf_coef", "low": 0.25, "high": 1.0, "log": False, "role": "generic"},
    {"name": "l2_init_coef", "low": 1e-5, "high": 1e-2, "log": True, "role": "generic"},
]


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


def _logp_entropy(logits: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lp = F.log_softmax(logits.float(), dim=-1)
    act_lp = lp.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    ent = -(lp.exp() * lp).sum(dim=-1)
    return act_lp, ent


def _dlpack_obs(obs_gpu: Any) -> torch.Tensor:
    return torch.from_dlpack(obs_gpu).permute(0, 3, 1, 2)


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


class PPOL2InitSubmission(Agent):
    """Boundary-free visual PPO with Regenerative L2-Init Regularization (Kumar et al., ICLR 2024)."""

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
        l2_init_coef: float = 1e-3,
        opt: str = "adamw",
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
        self.l2_init_coef = float(l2_init_coef)

        c_in = int(spec.obs_shape[0])
        self.net = _CNNActorCritic(c_in, spec.num_actions, int(hidden_size)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self._init_params: dict[str, torch.Tensor] = {
            name: p.detach().clone() for name, p in self.net.named_parameters() if p.requires_grad
        }
        self._param_list = [p for name, p in self.net.named_parameters() if name in self._init_params]
        self._init_list = [self._init_params[name] for name, _ in self.net.named_parameters() if name in self._init_params]
        self.optimizer = _make_opt(self.net.parameters(), opt, float(lr), float(weight_decay), self.device)
        self._is_hb = opt.strip().lower().startswith("hb:")
        self._mb_step: Any = self._fwd_bwd_step if self._is_hb else self._full_mb_step
        if self._is_cuda:
            self._mb_step = torch.compile(self._mb_step, mode="default")
        self._last_l2_sq: torch.Tensor | None = None

        T, N = self.rollout_steps, spec.num_envs
        self._buf_obs: torch.Tensor | None = None
        self._buf_act = torch.zeros((T, N), dtype=torch.long, device=self.device)
        self._buf_logp = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_val = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_rew = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_done = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._adv_buf = torch.empty((T, N), dtype=torch.float32, device=self.device)
        self._ret_buf = torch.empty((T, N), dtype=torch.float32, device=self.device)
        self._ring_cap = T + spec.frame_stack + 2
        self._gpu_ring_states: torch.Tensor | None = None
        self._gpu_ring_resets: torch.Tensor | None = None
        self._ones_u8: torch.Tensor | None = None
        self._buf_t = torch.zeros(T, dtype=torch.int64, device=self.device)
        self._gpu_mb_obs: torch.Tensor | None = None
        self._w_ptr = 0
        self._ptr = 0
        self._has_prev = False
        self.updates = 0

    def _ensure_cpu_bufs(self) -> None:
        if self._buf_obs is None:
            self._buf_obs = torch.zeros(
                (self.rollout_steps, self.spec.num_envs, *self.spec.obs_shape), dtype=torch.uint8, device=self.device
            )

    def _to_float(self, obs_u8: torch.Tensor) -> torch.Tensor:
        return (
            obs_u8.to(device=self.device, dtype=self._amp_dtype, memory_format=torch.channels_last, non_blocking=self._is_cuda)
            .mul_(1.0 / 255.0)
        )

    def _l2_init_sq_dist(self) -> torch.Tensor:
        diffs = torch._foreach_sub(self._param_list, self._init_list)
        norms = torch._foreach_norm(diffs)
        return torch.stack([n.pow(2) for n in norms]).sum()

    def _compute_gae(self, next_val: torch.Tensor, next_done: torch.Tensor, stream: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        if self._is_cuda:
            compute_gae_cuda(
                self._buf_rew,
                self._buf_val,
                self._buf_done,
                next_val.float().contiguous(),
                next_done.float().contiguous(),
                self._adv_buf,
                self._ret_buf,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                stream=stream,
            )
            return self._adv_buf, self._ret_buf
        adv_np, ret_np = compute_gae_cpu(
            self._buf_rew.numpy(),
            self._buf_val.numpy(),
            self._buf_done.numpy(),
            next_val.float().numpy(),
            next_done.float().numpy(),
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )
        return torch.from_numpy(adv_np), torch.from_numpy(ret_np)

    def _fwd_bwd_step(
        self,
        x_mb: torch.Tensor,
        act_mb: torch.Tensor,
        old_logp: torch.Tensor,
        old_val: torch.Tensor,
        adv_mb: torch.Tensor,
        ret_mb: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            logits, new_val, _ = self.net(x_mb)
        new_val = new_val.float()
        new_logp, ent = _logp_entropy(logits, act_mb)
        ratio = (new_logp - old_logp).exp()
        m_adv = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)
        pg_loss = torch.maximum(-m_adv * ratio, -m_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)).mean()
        v_clipped = old_val + torch.clamp(new_val - old_val, -self.clip_coef, self.clip_coef)
        v_loss = 0.5 * torch.maximum((new_val - ret_mb).pow(2), (v_clipped - ret_mb).pow(2)).mean()
        sq_dist = self._l2_init_sq_dist()
        loss = pg_loss + self.vf_coef * v_loss - self.entropy_coef * ent.mean() + 0.5 * self.l2_init_coef * sq_dist

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
        return sq_dist.detach()

    def _full_mb_step(
        self,
        x_mb: torch.Tensor,
        act_mb: torch.Tensor,
        old_logp: torch.Tensor,
        old_val: torch.Tensor,
        adv_mb: torch.Tensor,
        ret_mb: torch.Tensor,
    ) -> torch.Tensor:
        sq_dist = self._fwd_bwd_step(x_mb, act_mb, old_logp, old_val, adv_mb, ret_mb)
        self.optimizer.step()
        return sq_dist

    def _update_rollout(
        self,
        next_obs_x: torch.Tensor,
        next_done: torch.Tensor,
        *,
        use_gpu_ring: bool = False,
        stream: int = 0,
    ) -> None:
        T, N = self.rollout_steps, self.spec.num_envs
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            _, next_val, _ = self.net(next_obs_x)
        adv, ret = self._compute_gae(next_val.float(), next_done, stream=stream)
        B = T * N
        b_act, b_logp, b_val = self._buf_act.reshape(B), self._buf_logp.reshape(B), self._buf_val.reshape(B)
        b_adv, b_ret = adv.reshape(B), ret.reshape(B)
        mb = max(1, B // self.num_minibatches)
        if use_gpu_ring:
            c_in, h_px, w_px = (int(v) for v in self.spec.obs_shape)
            if self._gpu_mb_obs is None or self._gpu_mb_obs.shape[0] < mb:
                self._gpu_mb_obs = torch.empty((mb, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)

            def get_obs(idx: torch.Tensor) -> torch.Tensor:
                assert self._gpu_mb_obs is not None
                mb_buf = self._gpu_mb_obs[: int(idx.shape[0])]
                render_fifo_single_gpu(
                    self._gpu_ring_states,
                    self._gpu_ring_resets,
                    self._buf_t[idx // N].contiguous(),
                    (idx % N).contiguous(),
                    mb_buf,
                    frame_stack=self.spec.frame_stack,
                    obs_format=self.preferred_obs_format,
                    stream=stream,
                )
                return mb_buf.permute(0, 3, 1, 2)
        else:
            assert self._buf_obs is not None
            b_obs = self._buf_obs.reshape(B, *self.spec.obs_shape)

            def get_obs(idx: torch.Tensor) -> torch.Tensor:
                return self._to_float(b_obs[idx])

        for _ in range(self.update_epochs):
            perm = torch.randperm(B, device=self.device)
            for start in range(0, B, mb):
                idx = perm[start : start + mb]
                self._last_l2_sq = self._mb_step(get_obs(idx), b_act[idx], b_logp[idx], b_val[idx], b_adv[idx], b_ret[idx])
                if self._is_hb:
                    self.optimizer.step()
        self.updates += 1

    def act(self, obs: np.ndarray, rewards: np.ndarray, dones: np.ndarray, *, eval_mode: bool = False) -> np.ndarray:
        obs_u8 = torch.as_tensor(obs, dtype=torch.uint8, device=self.device)
        if eval_mode:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
                logits, _, _ = self.net(self._to_float(obs_u8))
            return _sample_gumbel(logits).cpu().numpy().astype(np.int32)
        self._ensure_cpu_bufs()
        assert self._buf_obs is not None
        if self._has_prev:
            r = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
            r = torch.sign(r) * torch.log1p(torch.abs(r))
            d = torch.as_tensor(dones > 0, dtype=torch.float32, device=self.device)
            self._buf_rew[self._ptr] = r
            self._buf_done[self._ptr] = d
            self._ptr += 1
            if self._ptr >= self.rollout_steps:
                self._update_rollout(self._to_float(obs_u8), d)
                self._ptr = 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            logits, val, _ = self.net(self._to_float(obs_u8))
        act = _sample_gumbel(logits)
        logp, _ = _logp_entropy(logits, act)
        self._buf_obs[self._ptr].copy_(obs_u8)
        self._buf_act[self._ptr].copy_(act)
        self._buf_logp[self._ptr].copy_(logp)
        self._buf_val[self._ptr].copy_(val.float())
        self._has_prev = True
        return act.cpu().numpy().astype(np.int32)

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
                logits, _, _ = self.net(obs_t)
            return _sample_gumbel(logits).to(torch.int32)
        states_t = torch.from_dlpack(states_gpu)
        rewards_t = torch.from_dlpack(rewards_gpu)
        dones_t = torch.from_dlpack(dones_gpu)
        if self._gpu_ring_states is None:
            n = self.spec.num_envs
            self._gpu_ring_states = torch.empty((self._ring_cap, n, int(states_t.shape[1])), dtype=torch.uint8, device=self.device)
            self._gpu_ring_resets = torch.ones((self._ring_cap, n), dtype=torch.uint8, device=self.device)
            self._ones_u8 = torch.ones(n, dtype=torch.uint8, device=self.device)
        if self._has_prev:
            r = torch.sign(rewards_t) * torch.log1p(rewards_t.abs())
            d = (dones_t > 0).float()
            self._buf_rew[self._ptr].copy_(r)
            self._buf_done[self._ptr].copy_(d)
            self._ptr += 1
            if self._ptr >= self.rollout_steps:
                self._update_rollout(obs_t, d, use_gpu_ring=True, stream=stream)
                self._ptr = 0
        self._gpu_ring_states[self._w_ptr].copy_(states_t)
        assert self._gpu_ring_resets is not None and self._ones_u8 is not None
        self._gpu_ring_resets[self._w_ptr].copy_((dones_t >= 2).to(torch.uint8) if self._has_prev else self._ones_u8)
        self._buf_t[self._ptr] = self._w_ptr
        self._w_ptr = (self._w_ptr + 1) % self._ring_cap
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            logits, val, _ = self.net(obs_t)
        act = _sample_gumbel(logits)
        logp, _ = _logp_entropy(logits, act)
        self._buf_act[self._ptr].copy_(act)
        self._buf_logp[self._ptr].copy_(logp)
        self._buf_val[self._ptr].copy_(val.float())
        self._has_prev = True
        return act.to(torch.int32)

    def _obs_to_diag_tensor(self, sample_obs: Any | None) -> torch.Tensor | None:
        if sample_obs is None:
            return None
        if isinstance(sample_obs, np.ndarray):
            if sample_obs.ndim != 4 or sample_obs.shape[0] < 2:
                return None
            arr = sample_obs[: min(64, int(sample_obs.shape[0]))]
            return self._to_float(torch.as_tensor(arr, dtype=torch.uint8, device=self.device))
        t = sample_obs if isinstance(sample_obs, torch.Tensor) else torch.from_dlpack(sample_obs)
        if t.ndim != 4 or int(t.shape[0]) < 2:
            return None
        t = t[: min(64, int(t.shape[0]))]
        if int(t.shape[1]) != int(self.spec.obs_shape[0]):
            t = t.permute(0, 3, 1, 2)
        return (
            self._to_float(t)
            if t.dtype == torch.uint8
            else t.to(device=self.device, dtype=self._amp_dtype, memory_format=torch.channels_last)
        )

    def diagnostics(self, sample_obs: Any | None = None) -> dict[str, float]:
        with torch.no_grad():
            sq = self._l2_init_sq_dist() if self.updates > 0 else torch.zeros((), device=self.device)
            l2_dist = float(sq.sqrt().item())
            l2_pen = 0.5 * self.l2_init_coef * float(sq.item())
        out: dict[str, float] = {
            "l2_init_dist": l2_dist,
            "l2_init_penalty": l2_pen,
            "updates": float(self.updates),
        }
        x = self._obs_to_diag_tensor(sample_obs)
        if x is not None:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
                h = self.net.features(x).float()
            mean_act = h.abs().mean(dim=0)
            out["dormant_frac"] = float((mean_act <= 0.025 * (mean_act.mean() + 1e-8)).float().mean().item())
            hc = h - h.mean(dim=0, keepdim=True)
            sv = torch.linalg.svdvals(hc)
            p = (sv.pow(2) + 1e-12) / (sv.pow(2).sum() + 1e-12)
            out["feature_rank"] = float(torch.exp(-(p * p.log()).sum()).item())
        return out

    def save(self, path: str) -> None:
        torch.save({"net": self.net.state_dict(), "init_params": self._init_params, "updates": self.updates}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(ckpt["net"])
        if "init_params" in ckpt:
            self._init_params = {k: v.to(self.device) for k, v in ckpt["init_params"].items()}
            self._param_list = [p for name, p in self.net.named_parameters() if name in self._init_params]
            self._init_list = [self._init_params[name] for name, _ in self.net.named_parameters() if name in self._init_params]
        self.updates = int(ckpt.get("updates", 0))
