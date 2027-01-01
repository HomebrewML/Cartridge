"""Standalone boundary-free visual CLEAR (PPO + Reservoir Replay + Policy/Value Distillation) submission."""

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
from cartridge.cuda_env import compute_gae_cuda, render_fifo_single_gpu, render_states_gpu
from cartridge.env import compute_gae_cpu

SEARCH_SPACE: list[dict[str, object]] = [
    {"name": "lr", "low": 1e-4, "high": 1.2e-3, "log": True, "role": "lr"},
    {"name": "clip_coef", "low": 0.1, "high": 0.3, "log": False, "role": "clip"},
    {"name": "entropy_coef", "low": 0.002, "high": 0.05, "log": True, "role": "generic"},
    {"name": "kl_coef", "low": 0.05, "high": 4.0, "log": True, "role": "generic"},
    {"name": "val_distill_coef", "low": 0.05, "high": 2.0, "log": True, "role": "generic"},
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


class _DistillReservoir:
    """Lazily-growing uint8 Vitter Algorithm-R reservoir storing `(obs, logits, value)` for CPU path."""

    def __init__(self, capacity: int, obs_shape: tuple[int, int, int], num_actions: int) -> None:
        self.max_cap = max(128, int(capacity))
        self.obs_shape = obs_shape
        self.num_actions = int(num_actions)
        self.cap = min(2048, self.max_cap)
        self.obs = np.empty((self.cap, *obs_shape), dtype=np.uint8)
        self.logits = np.empty((self.cap, self.num_actions), dtype=np.float32)
        self.val = np.empty(self.cap, dtype=np.float32)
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
        n_logits = np.empty((new_cap, self.num_actions), dtype=np.float32)
        n_val = np.empty(new_cap, dtype=np.float32)
        n_obs[: self.size] = self.obs[: self.size]
        n_logits[: self.size] = self.logits[: self.size]
        n_val[: self.size] = self.val[: self.size]
        self.obs, self.logits, self.val = n_obs, n_logits, n_val
        self.cap = new_cap

    def add_batch(self, obs: np.ndarray, logits: np.ndarray, val: np.ndarray, rng: np.random.Generator) -> None:
        n = int(obs.shape[0])
        if self.size < self.max_cap:
            fill = min(n, self.max_cap - self.size)
            if self.size + fill > self.cap:
                self._grow(self.size + fill)
            s0, s1 = self.size, self.size + fill
            self.obs[s0:s1] = obs[:fill]
            self.logits[s0:s1] = logits[:fill]
            self.val[s0:s1] = val[:fill]
            self.size = s1
            self.seen += fill
            if fill == n:
                return
            obs, logits, val = obs[fill:], logits[fill:], val[fill:]
            n = int(obs.shape[0])
        idx_stream = np.arange(self.seen + 1, self.seen + n + 1, dtype=np.int64)
        draws = (rng.random(n) * idx_stream).astype(np.int64)
        keep = np.nonzero(draws < self.max_cap)[0]
        if keep.size > 0:
            slots = draws[keep]
            self.obs[slots] = obs[keep]
            self.logits[slots] = logits[keep]
            self.val[slots] = val[keep]
        self.seen += n

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.uint8, device=device),
            torch.as_tensor(self.logits[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.val[idx], dtype=torch.float32, device=device),
        )


class _GPUStateDistillReservoir:
    """Sync-free GPU Vitter Algorithm-R state reservoir storing `(fs, 592)` states + logits + value (~20x smaller)."""

    def __init__(self, capacity: int, frame_stack: int, state_nbytes: int, num_actions: int, device: torch.device) -> None:
        self.max_cap = max(128, int(capacity))
        self.fs = int(frame_stack)
        self.device = device
        # +1 trash slot at index max_cap enables zero-sync Vitter Algorithm R scatter.
        self.states = torch.empty((self.max_cap + 1, self.fs, int(state_nbytes)), dtype=torch.uint8, device=device)
        self.logits = torch.empty((self.max_cap + 1, int(num_actions)), dtype=torch.float32, device=device)
        self.val = torch.empty(self.max_cap + 1, dtype=torch.float32, device=device)
        self._trash = torch.tensor(self.max_cap, dtype=torch.int64, device=device)
        self.size = 0
        self.seen = 0

    def add_batch(self, st: torch.Tensor, logits: torch.Tensor, val: torch.Tensor) -> None:
        n = int(st.shape[0])
        if self.size < self.max_cap:
            fill = min(n, self.max_cap - self.size)
            s0, s1 = self.size, self.size + fill
            self.states[s0:s1].copy_(st[:fill])
            self.logits[s0:s1].copy_(logits[:fill])
            self.val[s0:s1].copy_(val[:fill])
            self.size = s1
            self.seen += fill
            if fill == n:
                return
            st, logits, val = st[fill:], logits[fill:], val[fill:]
            n = int(st.shape[0])
        idx_stream = torch.arange(self.seen + 1, self.seen + n + 1, dtype=torch.float64, device=self.device)
        draws = (torch.rand(n, dtype=torch.float64, device=self.device) * idx_stream).to(torch.int64)
        slots = torch.where(draws < self.max_cap, draws, self._trash)
        eq = slots.unsqueeze(1) == slots.unsqueeze(0)
        slots = torch.where(torch.triu(eq, diagonal=1).any(dim=1), self._trash, slots)
        self.states[slots] = st
        self.logits[slots] = logits
        self.val[slots] = val
        self.seen += n

    def sample_render(
        self,
        batch_size: int,
        out_obs_buf: torch.Tensor,
        *,
        obs_format: str,
        stream: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        st_b = self.states[idx].contiguous()
        render_states_gpu(st_b, out_obs_buf, obs_format=obs_format, stream=stream)
        return out_obs_buf.permute(0, 3, 1, 2), self.logits[idx], self.val[idx]


class PPOCLEARSubmission(Agent):
    """Boundary-free CLEAR (Rolnick et al., NeurIPS 2019): On-Policy PPO + Reservoir Policy/Value Distillation."""

    cost_weight: float = 1.6

    @classmethod
    def estimate_vram_gb(cls, hparams: dict[str, Any] | None = None) -> float:
        res = max(0, int((hparams or {}).get("reservoir_size", 50_000)))
        return 1.5 + float(res) * 2500.0 / float(1024**3)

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
        reservoir_size: int = 50_000,
        replay_batch_size: int = 256,
        reservoir_insert_per_update: int = 256,
        kl_coef: float = 0.5,
        val_distill_coef: float = 0.25,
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
        self._rng = np.random.default_rng(spec.seed)

        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_coef = float(clip_coef)
        self.vf_coef = float(vf_coef)
        self.entropy_coef = float(entropy_coef)
        self.rollout_steps = max(4, int(rollout_steps))
        self.update_epochs = max(1, int(update_epochs))
        self.num_minibatches = max(1, int(num_minibatches))
        self.max_grad_norm = float(max_grad_norm)
        self.reservoir_cap = int(reservoir_size)
        self.replay_batch_size = max(16, int(replay_batch_size))
        self.insert_per_update = max(16, int(reservoir_insert_per_update))
        self.kl_coef = float(kl_coef)
        self.val_distill_coef = float(val_distill_coef)

        c_in = int(spec.obs_shape[0])
        self.net = _CNNActorCritic(c_in, spec.num_actions, int(hidden_size)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.optimizer = _make_opt(self.net.parameters(), opt, float(lr), float(weight_decay), self.device)
        self._is_hb = opt.strip().lower().startswith("hb:")
        self._mb_step: Any = self._ppo_fwd_bwd if self._is_hb else self._ppo_full_step
        self._mb_distill_step: Any = self._distill_fwd_bwd if self._is_hb else self._distill_full_step
        if self._is_cuda:
            self._mb_step = torch.compile(self._mb_step, mode="default")
            self._mb_distill_step = torch.compile(self._mb_distill_step, mode="default")
        self.reservoir: _DistillReservoir | None = None
        self.buf: _DistillReservoir | None = None
        self._gpu_res: _GPUStateDistillReservoir | None = None
        self._gpu_res_obs_buf: torch.Tensor | None = None

        T, N = self.rollout_steps, spec.num_envs
        self._buf_obs: torch.Tensor | None = None
        self._buf_act = torch.zeros((T, N), dtype=torch.long, device=self.device)
        self._buf_logp = torch.zeros((T, N), dtype=torch.float32, device=self.device)
        self._buf_logits = torch.zeros((T, N, spec.num_actions), dtype=torch.float32, device=self.device)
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
        self._last_kl_t: torch.Tensor | None = None
        self._last_vd_t: torch.Tensor | None = None

    def _ensure_cpu_bufs(self) -> None:
        if self._buf_obs is None:
            self._buf_obs = torch.zeros(
                (self.rollout_steps, self.spec.num_envs, *self.spec.obs_shape), dtype=torch.uint8, device=self.device
            )
        if self.reservoir is None:
            self.reservoir = _DistillReservoir(self.reservoir_cap, self.spec.obs_shape, self.spec.num_actions)
            self.buf = self.reservoir

    def _to_float(self, obs_u8: torch.Tensor) -> torch.Tensor:
        return (
            obs_u8.to(device=self.device, dtype=self._amp_dtype, memory_format=torch.channels_last, non_blocking=self._is_cuda)
            .mul_(1.0 / 255.0)
        )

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

    def _ppo_loss(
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
        return pg_loss + self.vf_coef * v_loss - self.entropy_coef * ent.mean()

    def _finish_bwd(self, loss: torch.Tensor) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)

    def _ppo_fwd_bwd(
        self,
        x_mb: torch.Tensor,
        act_mb: torch.Tensor,
        old_logp: torch.Tensor,
        old_val: torch.Tensor,
        adv_mb: torch.Tensor,
        ret_mb: torch.Tensor,
    ) -> None:
        self._finish_bwd(self._ppo_loss(x_mb, act_mb, old_logp, old_val, adv_mb, ret_mb))

    def _ppo_full_step(
        self,
        x_mb: torch.Tensor,
        act_mb: torch.Tensor,
        old_logp: torch.Tensor,
        old_val: torch.Tensor,
        adv_mb: torch.Tensor,
        ret_mb: torch.Tensor,
    ) -> None:
        self._ppo_fwd_bwd(x_mb, act_mb, old_logp, old_val, adv_mb, ret_mb)
        self.optimizer.step()

    def _distill_fwd_bwd(
        self,
        x_mb: torch.Tensor,
        act_mb: torch.Tensor,
        old_logp: torch.Tensor,
        old_val: torch.Tensor,
        adv_mb: torch.Tensor,
        ret_mb: torch.Tensor,
        r_x: torch.Tensor,
        r_old_logits: torch.Tensor,
        r_old_val: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loss = self._ppo_loss(x_mb, act_mb, old_logp, old_val, adv_mb, ret_mb)
        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_bf16):
            r_logits, r_val, _ = self.net(r_x)
        old_lp = F.log_softmax(r_old_logits.float(), dim=-1)
        new_lp = F.log_softmax(r_logits.float(), dim=-1)
        kl_loss = (old_lp.exp() * (old_lp - new_lp)).sum(dim=-1).mean()
        vd_loss = 0.5 * F.smooth_l1_loss(r_val.float(), r_old_val.float())
        self._finish_bwd(loss + self.kl_coef * kl_loss + self.val_distill_coef * vd_loss)
        return kl_loss.detach(), vd_loss.detach()

    def _distill_full_step(
        self,
        x_mb: torch.Tensor,
        act_mb: torch.Tensor,
        old_logp: torch.Tensor,
        old_val: torch.Tensor,
        adv_mb: torch.Tensor,
        ret_mb: torch.Tensor,
        r_x: torch.Tensor,
        r_old_logits: torch.Tensor,
        r_old_val: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kl_t, vd_t = self._distill_fwd_bwd(x_mb, act_mb, old_logp, old_val, adv_mb, ret_mb, r_x, r_old_logits, r_old_val)
        self.optimizer.step()
        return kl_t, vd_t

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
        b_logits = self._buf_logits.reshape(B, self.spec.num_actions)
        b_adv, b_ret = adv.reshape(B), ret.reshape(B)
        mb = max(1, B // self.num_minibatches)
        b_obs: torch.Tensor | None = None
        if use_gpu_ring:
            c_in, h_px, w_px = (int(v) for v in self.spec.obs_shape)
            if self._gpu_mb_obs is None or self._gpu_mb_obs.shape[0] < mb:
                self._gpu_mb_obs = torch.empty((mb, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)
            if self._gpu_res_obs_buf is None:
                self._gpu_res_obs_buf = torch.empty((self.replay_batch_size, h_px, w_px, c_in), dtype=self._amp_dtype, device=self.device)
            assert self._gpu_res is not None and self._gpu_ring_states is not None and self._gpu_ring_resets is not None
            res_size = self._gpu_res.size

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

            def sample_res() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                assert self._gpu_res is not None and self._gpu_res_obs_buf is not None
                return self._gpu_res.sample_render(
                    self.replay_batch_size, self._gpu_res_obs_buf, obs_format=self.preferred_obs_format, stream=stream
                )
        else:
            assert self._buf_obs is not None and self.reservoir is not None
            b_obs = self._buf_obs.reshape(B, *self.spec.obs_shape)
            res_size = self.reservoir.size

            def get_obs(idx: torch.Tensor) -> torch.Tensor:
                assert b_obs is not None
                return self._to_float(b_obs[idx])

            def sample_res() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                assert self.reservoir is not None
                r_obs, r_logits, r_val = self.reservoir.sample(self.replay_batch_size, self._rng, self.device)
                return self._to_float(r_obs), r_logits, r_val

        do_distill = res_size >= self.replay_batch_size and (self.kl_coef > 0.0 or self.val_distill_coef > 0.0)
        for _ in range(self.update_epochs):
            perm = torch.randperm(B, device=self.device)
            for start in range(0, B, mb):
                idx = perm[start : start + mb]
                x_mb = get_obs(idx)
                if do_distill:
                    r_x, r_old_logits, r_old_val = sample_res()
                    self._last_kl_t, self._last_vd_t = self._mb_distill_step(
                        x_mb, b_act[idx], b_logp[idx], b_val[idx], b_adv[idx], b_ret[idx], r_x, r_old_logits, r_old_val
                    )
                else:
                    self._mb_step(x_mb, b_act[idx], b_logp[idx], b_val[idx], b_adv[idx], b_ret[idx])
                if self._is_hb:
                    self.optimizer.step()

        k_ins = min(B, self.insert_per_update)
        ins_idx = torch.randperm(B, device=self.device)[:k_ins]
        if use_gpu_ring:
            assert self._gpu_res is not None and self._gpu_ring_states is not None and self._gpu_ring_resets is not None
            fs = self.spec.frame_stack
            t_cur = self._buf_t[ins_idx // N]
            e_cur = ins_idx % N
            slots_t = torch.empty((k_ins, fs), dtype=torch.int64, device=self.device)
            slots_t[:, fs - 1] = t_cur
            stopped = self._gpu_ring_resets[t_cur, e_cur].bool()
            for f in range(fs - 2, -1, -1):
                t_prev = (t_cur - 1) % self._ring_cap
                t_cur = torch.where(stopped, t_cur, t_prev)
                slots_t[:, f] = t_cur
                stopped = stopped | self._gpu_ring_resets[t_cur, e_cur].bool()
            self._gpu_res.add_batch(self._gpu_ring_states[slots_t, e_cur.unsqueeze(1)], b_logits[ins_idx], b_val[ins_idx])
        else:
            assert self.reservoir is not None and b_obs is not None
            self.reservoir.add_batch(
                b_obs[ins_idx].cpu().numpy(),
                b_logits[ins_idx].cpu().numpy(),
                b_val[ins_idx].cpu().numpy(),
                self._rng,
            )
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
        self._buf_logits[self._ptr].copy_(logits.float())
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
            st_bytes = int(states_t.shape[1])
            self._gpu_ring_states = torch.empty((self._ring_cap, n, st_bytes), dtype=torch.uint8, device=self.device)
            self._gpu_ring_resets = torch.ones((self._ring_cap, n), dtype=torch.uint8, device=self.device)
            self._ones_u8 = torch.ones(n, dtype=torch.uint8, device=self.device)
            self._gpu_res = _GPUStateDistillReservoir(
                self.reservoir_cap, self.spec.frame_stack, st_bytes, self.spec.num_actions, self.device
            )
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
        self._buf_logits[self._ptr].copy_(logits.float())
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
        res_sz = float(self._gpu_res.size) if self._gpu_res is not None else (float(self.reservoir.size) if self.reservoir is not None else 0.0)
        out: dict[str, float] = {
            "clear_kl": float(self._last_kl_t.item()) if self._last_kl_t is not None else 0.0,
            "clear_val_loss": float(self._last_vd_t.item()) if self._last_vd_t is not None else 0.0,
            "reservoir_size": res_sz,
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
        torch.save({"net": self.net.state_dict(), "updates": self.updates}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(ckpt["net"])
        self.updates = int(ckpt.get("updates", 0))
