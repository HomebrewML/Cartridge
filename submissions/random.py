"""Standalone uniform-random baseline submission for Cartridge."""

from __future__ import annotations

import numpy as np

from cartridge.agent import Agent, EnvSpec

SEARCH_SPACE: list[dict[str, object]] = []


class RandomSubmission(Agent):
    """Uniform random policy across the 18 unified Atari actions (CPU & GPU-resident)."""

    cost_weight: float = 0.2
    preferred_obs_format: str = "none"

    def __init__(self, spec: EnvSpec) -> None:
        self.spec = spec
        self._rng = np.random.default_rng(spec.seed)
        self._gen: object = None

    def act(
        self,
        obs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        *,
        eval_mode: bool = False,
    ) -> np.ndarray:
        return self._rng.integers(0, self.spec.num_actions, size=obs.shape[0], dtype=np.int32)

    def act_gpu(
        self,
        obs_gpu: object,
        states_gpu: object,
        rewards_gpu: object,
        dones_gpu: object,
        *,
        eval_mode: bool = False,
        stream: int = 0,
    ) -> object:
        import torch

        if self._gen is None:
            g = torch.Generator(device=self.spec.device)
            g.manual_seed(int(self.spec.seed))
            self._gen = g
        n = int(states_gpu.shape[0])  # type: ignore[attr-defined]
        return torch.randint(0, self.spec.num_actions, (n,), dtype=torch.int32, device=self.spec.device, generator=self._gen)  # type: ignore[arg-type]
