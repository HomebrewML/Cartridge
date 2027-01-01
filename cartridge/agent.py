"""Minimal boundary-free submission interface and dynamic standalone file loader."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import sys
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

SUBMISSIONS_DIR = Path(__file__).resolve().parent.parent / "submissions"


@dataclass(frozen=True, slots=True)
class EnvSpec:
    """Observation, action, and budget metadata passed once when constructing a submission."""

    obs_shape: tuple[int, int, int] = (12, 64, 64)
    num_actions: int = 18
    num_envs: int = 256
    frame_stack: int = 4
    frameskip: int = 4
    total_steps: int = 0
    seed: int = 0
    device: str = "cpu"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Agent(ABC):
    """Minimal strictly boundary-free vectorized RL agent interface.

    `dones` carries the integer Atari boundary code per env:
      0 = step ongoing, 1 = life lost, 2 = game over, 3 = truncated.
    Agents receive zero task IDs or phase-switch notifications.
    """

    spec: EnvSpec
    preferred_obs_format: str = "nhwc_bf16"
    cost_weight: float = 1.0

    @classmethod
    def estimate_cost(cls, hparams: dict[str, Any] | None = None) -> float:
        """Return relative runtime cost weight for Longest-Processing-Time-First scheduling."""
        opt = str((hparams or {}).get("opt", "")).strip().lower()
        return float(cls.cost_weight) * (1.4 if opt.startswith("hb:") else 1.0)

    @abstractmethod
    def __init__(self, spec: EnvSpec, **kwargs: Any) -> None:
        """Initialize policy, optimizer, and internal buffers from `spec` and kwargs."""

    @abstractmethod
    def act(
        self,
        obs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        *,
        eval_mode: bool = False,
    ) -> np.ndarray:
        """Observe one vectorized transition and return `int32` actions of shape `(num_envs,)`."""

    def act_gpu(
        self,
        obs_gpu: Any,
        states_gpu: Any,
        rewards_gpu: Any,
        dones_gpu: Any,
        *,
        eval_mode: bool = False,
        stream: int = 0,
    ) -> Any:
        """Optional zero-copy GPU-resident transition hook returning CUDA int32 DLPack actions."""
        raise NotImplementedError("This submission does not implement act_gpu()")

    def cuda_stream(self) -> int:
        """Optional CUDA stream pointer (0 = default stream) for synchronizing GPU env kernels."""
        return 0

    def diagnostics(self, sample_obs: Any | None = None) -> dict[str, float]:
        """Optional internal telemetry (e.g. dormant fraction, feature rank, grad norm).

        Accepts polymorphic CPU `np.ndarray` or GPU DLPack / `torch.Tensor` observations
        (capped consistently at `<= 64` rows).
        """
        return {}

    def save(self, path: str) -> None:
        """Optional checkpoint save hook for rollout rendering and analysis."""
        raise NotImplementedError("This submission does not implement checkpoint save()")

    def load(self, path: str) -> None:
        """Optional checkpoint load hook."""
        raise NotImplementedError("This submission does not implement checkpoint load()")


def agent_supports_gpu(agent: Agent) -> bool:
    """Return True when `agent` structurally overrides `Agent.act_gpu`."""
    return type(agent).act_gpu is not Agent.act_gpu


def agent_supports_checkpoints(agent: Agent) -> bool:
    """Return True when `agent` structurally overrides both `Agent.save` and `Agent.load`."""
    return type(agent).save is not Agent.save and type(agent).load is not Agent.load


def load_hparams_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON hyperparameter dict, unwrapping PrismBO's `best_hparams` object when present."""
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in hparams file {path}, got {type(loaded).__name__}")  # noqa: TRY004
    if "best_hparams" in loaded and isinstance(loaded["best_hparams"], dict):
        return dict(loaded["best_hparams"])
    return dict(loaded)


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "none":
        return None
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.lstrip("+-").isdigit():
        return int(s)
    # Check float without try/except: valid decimal or scientific notation.
    body = s.lstrip("+-")
    if body:
        mant, _, exp = body.lower().partition("e")
        mant_ok = mant.replace(".", "", 1).isdigit() and mant != "."
        exp_ok = (not exp) or exp.lstrip("+-").isdigit()
        if mant_ok and exp_ok:
            return float(s)
    return s


def _split_spec(spec: str) -> tuple[str, str | None, dict[str, Any]]:
    """Split `'target[:ClassName][:k=v,k2=v2]'` into `(target, class_name, overrides)`."""
    raw = spec.strip()
    if Path(raw).is_file():
        return raw, None, {}
    target, sep, rest = raw.partition(":")
    if not sep or not rest:
        return target, None, {}

    class_name: str | None = None
    head, sep2, tail = rest.partition(":")
    if "=" not in head:
        class_name = head.strip() or None
        kv_str = tail if sep2 else ""
    else:
        kv_str = rest

    overrides: dict[str, Any] = {}
    if kv_str:
        for item in kv_str.split(","):
            item = item.strip()
            if not item:
                continue
            k, v = item.split("=", 1)
            overrides[k.strip()] = _parse_scalar(v)
    return target, class_name, overrides


_MODULE_CACHE: dict[str, tuple[int, Any]] = {}


def _load_module_from_file(path: Path) -> Any:
    resolved = path.resolve()
    key = str(resolved)
    mtime_ns = resolved.stat().st_mtime_ns
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).hexdigest()
    mod_name = f"cartridge_sub_{path.stem}_{digest}"
    cached = _MODULE_CACHE.get(key)
    if cached is not None and cached[0] == mtime_ns and sys.modules.get(mod_name) is cached[1]:
        return cached[1]
    spec = importlib.util.spec_from_file_location(mod_name, key)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load submission file: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _MODULE_CACHE[key] = (mtime_ns, mod)
    return mod


def _resolve_agent_class(mod: Any, class_name: str | None, label: str) -> type[Agent]:
    if class_name is not None:
        obj = getattr(mod, class_name, None)
        if not (isinstance(obj, type) and issubclass(obj, Agent)):
            raise TypeError(f"{label}:{class_name} is not a subclass of cartridge.Agent")
        return obj
    explicit = getattr(mod, "AGENT_CLASS", None)
    if explicit is not None:
        if not (isinstance(explicit, type) and issubclass(explicit, Agent)):
            raise TypeError(f"{label}.AGENT_CLASS is not a subclass of cartridge.Agent")
        return explicit
    found = [
        obj
        for _, obj in inspect.getmembers(mod, inspect.isclass)
        if issubclass(obj, Agent) and obj is not Agent and obj.__module__ == mod.__name__
    ]
    if len(found) == 1:
        return found[0]
    raise ValueError(
        f"Submission '{label}' must define exactly one cartridge.Agent subclass (or AGENT_CLASS); found {len(found)}"
    )


class _BuiltinRandomAgent(Agent):
    """Fallback uniform-random agent when running outside a repo checkout."""

    preferred_obs_format: str = "none"

    def __init__(self, spec: EnvSpec) -> None:
        self.spec = spec
        self._rng = np.random.default_rng(spec.seed)

    def act(self, obs: np.ndarray, rewards: np.ndarray, dones: np.ndarray, *, eval_mode: bool = False) -> np.ndarray:
        return self._rng.integers(0, self.spec.num_actions, size=obs.shape[0], dtype=np.int32)


@dataclass(frozen=True)
class LoadedSubmission:
    """Resolved submission class, name, inline kwargs, and optional PrismBO search space."""

    name: str
    spec: str
    cls: type[Agent]
    hparams: dict[str, Any]
    search_space: list[dict[str, Any]]


def load_submission(
    spec: str,
    *,
    hparams_file: str | Path | None = None,
    extra_hparams: dict[str, Any] | None = None,
    name: str | None = None,
) -> LoadedSubmission:
    """Load a standalone submission file, short name under `submissions/`, or `module:Class`."""
    target, class_name, inline_hp = _split_spec(spec)
    path = Path(target)
    mod: Any = None
    if path.is_file():
        mod = _load_module_from_file(path)
        default_name = path.stem
        cls = _resolve_agent_class(mod, class_name, target)
    elif (SUBMISSIONS_DIR / f"{target.removesuffix('.py')}.py").is_file():
        sub_path = SUBMISSIONS_DIR / f"{target.removesuffix('.py')}.py"
        mod = _load_module_from_file(sub_path)
        default_name = sub_path.stem
        cls = _resolve_agent_class(mod, class_name, target)
    elif target == "random" and class_name is None:
        default_name = "random"
        cls = _BuiltinRandomAgent
    else:
        mod = importlib.import_module(target)
        default_name = class_name or target.rsplit(".", 1)[-1]
        cls = _resolve_agent_class(mod, class_name, target)
    merged: dict[str, Any] = {}
    if hparams_file is not None:
        merged.update(load_hparams_json(hparams_file))
    merged.update(inline_hp)
    if extra_hparams:
        merged.update(extra_hparams)

    space_fn = getattr(mod, "search_space_for", None) if mod is not None else None
    if callable(space_fn):
        raw_space = space_fn(dict(merged))
    else:
        raw_space = getattr(mod, "SEARCH_SPACE", None) if mod is not None else None
    search_space = [dict(item) for item in raw_space] if raw_space else []

    if name:
        eff_name = name
    elif inline_hp:
        tag = ",".join(f"{k}={v}" for k, v in inline_hp.items())
        eff_name = f"{default_name}({tag})"
    else:
        eff_name = default_name

    return LoadedSubmission(
        name=eff_name,
        spec=spec,
        cls=cls,
        hparams=merged,
        search_space=search_space,
    )


def list_submissions() -> list[str]:
    """Return sorted stems of standalone submission files under `submissions/`."""
    if not SUBMISSIONS_DIR.is_dir():
        return ["random"]
    return sorted(p.stem for p in SUBMISSIONS_DIR.glob("*.py") if not p.name.startswith("_"))
