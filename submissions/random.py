"""Standalone uniform-random baseline submission for Cartridge."""

from __future__ import annotations

import numpy as np

from cartridge.agent import Agent, EnvSpec

SEARCH_SPACE: list[dict[str, object]] = []


class RandomSubmission(Agent):
    """Uniform random policy across the 18 unified Atari actions."""

    def __init__(self, spec: EnvSpec) -> None:
        self.spec = spec
        self._rng = np.random.default_rng(spec.seed)

    def act(
        self,
        obs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        *,
        eval_mode: bool = False,
    ) -> np.ndarray:
        return self._rng.integers(0, self.spec.num_actions, size=obs.shape[0], dtype=np.int32)
