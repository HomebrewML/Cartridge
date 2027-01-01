# Contributing to Cartridge

Cartridge keeps a strict boundary between the benchmark and the algorithms tested on it:

- **`cartridge/`** is the pure benchmark engine — 17 single-source C11 + optional CUDA visual RGB Atari games (`(12, 64, 64)` `uint8`, 18 unified Atari actions), one composable `Phase` + `Schedule` protocol, continuous frozen-policy evaluation, behavioral canaries, a VRAM-aware `JobPool`, and a thin PrismBO HPO adapter. It has zero PyTorch and zero agent code.
- **`cartridge/benchmarks/`** holds canonical `Schedule` JSON benchmarks.
- **`submissions/`** holds 21 completely standalone, single-file algorithm submissions (zero shared helper modules between submissions), plus reusable JSON presets under `submissions/tuned/presets/`.

## Submitting an Algorithm

Drop one standalone file into `submissions/my_method.py` implementing `cartridge.Agent`:

```python
import numpy as np
from cartridge import Agent, EnvSpec

SEARCH_SPACE = [
    {"name": "lr", "low": 1e-4, "high": 1e-3, "log": True, "role": "lr"},
]


class MySubmission(Agent):
    def __init__(self, spec: EnvSpec, *, lr: float = 3e-4) -> None:
        self.spec = spec
        self._rng = np.random.default_rng(spec.seed)

    def act(self, obs, rewards, dones, *, eval_mode=False):
        # obs: uint8 (N, 12, 64, 64) | rewards: float32 (N,) | dones: int32 (N,)
        # dones codes: 0=running, 1=life_loss, 2=game_over, 3=truncated
        return self._rng.integers(0, self.spec.num_actions, size=obs.shape[0], dtype=np.int32)
```

### Submission Contract

- **Strictly boundary-free**: The benchmark never delivers task IDs or phase-switch hooks. Handle shifts purely from `(obs, rewards, dones)`.
- **100% visual RGB**: Observations are always contiguous `uint8` CHW `(N, frame_stack * 3, 64, 64)` across 18 unified Atari actions.
- **Standalone isolation**: Keep every submission self-contained in one file with zero imports from other submissions.
- **Eval isolation**: Never mutate weights, optimizer states, replay buffers, or training counters when `eval_mode=True` (and accept arbitrary batch sizes `obs.shape[0]`).
- **Strict kwargs**: Declare explicit typed `__init__` parameters (no `**kwargs` swallowing).
- **Optional checkpoints**: `save(path)` and `load(path)` are optional fail-loud hooks (the base `Agent` raises `NotImplementedError`; callers check `agent_supports_checkpoints(agent)`).
- **Optional VRAM estimation**: Override `Agent.estimate_vram_gb(cls, hparams)` to advertise peak GiB usage for VRAM-aware First-Fit Decreasing packing in `JobPool` (defaults to `1.5` GiB).
- **JSON presets**: `load_submission()` resolves `.json` preset files (such as `submissions/tuned/presets/rainbow_recency.json`) with precedence `base_inline < preset < hparams_file < inline < extra_hparams`.
- **Polymorphic diagnostics**: `diagnostics(sample_obs)` accepts both CPU `np.ndarray` and GPU DLPack / `torch.Tensor` observations (capped consistently at `<= 64` rows).

## Tuning & Evaluating

```bash
# Tune SEARCH_SPACE with PrismBO on a disjoint tuning seed:
cartridge tune submissions/my_method.py --benchmark breakout_pong --trials 16 --batch-size 8 --device cuda:0,cuda:1 --workers 8 --out-dir results/hpo/my_method

# Evaluate across held-out seeds and inspect behavioral canaries, diagnostics & LaTeX tables:
cartridge run submissions/my_method.py --benchmark breakout_pong --hparams results/hpo/my_method/best_hparams.json --checkpoints --device cuda:0 --out-dir results/breakout_pong
cartridge report results/breakout_pong --compare ppo --canaries --diagnostics --plot figures/curves.png --diag-plot figures/diagnostics.png
cartridge report --suite results/ --compare ppo --forest-plot figures/suite_forest.png --format latex
```

## Quality Gates

1. `CARTRIDGE_NATIVE=1 pip install --no-build-isolation --no-deps -e .` builds with 0 C11 warnings.
2. Zero `except ` blocks across `cartridge/`, `submissions/`, `scripts/`, and `setup.py`.
3. Zero `import torch` statements inside `cartridge/`.
4. `ruff check cartridge/ submissions/ scripts/ tests/ setup.py`, `cartridge doctor`, and `pytest -q` all pass.
