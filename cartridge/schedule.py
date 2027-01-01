"""Composable continual RL protocol: one `Phase` + `Schedule` primitive."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, replace
from importlib.resources import files
from pathlib import Path
from typing import Any

from cartridge.games import GAME_LIST, resolve_game_id


@dataclass(frozen=True, slots=True)
class Phase:
    """One contiguous environment segment inside a continual stream."""

    game: str
    steps: int = 2_500_000
    variant_id: int = 0
    speed_scale: float = 1.0
    obs_mode: str = "full"
    reward_mode: str = "dense"
    sticky: float = 0.25
    seed_pool_size: int = 0
    frameskip: int = 4
    max_episode_steps: int = 2500
    max_steps_without_reward: int = 4500
    label: str = ""

    def __post_init__(self) -> None:
        resolve_game_id(self.game)
        if isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError(f"Phase.steps must be >= 1, got {self.steps!r}")
        if isinstance(self.variant_id, bool) or self.variant_id not in (0, 1):
            raise ValueError(f"Phase.variant_id must be 0 or 1, got {self.variant_id!r}")
        if self.obs_mode not in ("full", "partial"):
            raise ValueError(f"Invalid obs_mode={self.obs_mode!r}")
        if self.reward_mode not in ("dense", "episodic"):
            raise ValueError(f"Invalid reward_mode={self.reward_mode!r}")
        if isinstance(self.sticky, bool) or not (math.isfinite(float(self.sticky)) and 0.0 <= float(self.sticky) <= 1.0):
            raise ValueError(f"Phase.sticky must be finite in [0.0, 1.0], got {self.sticky!r}")
        if isinstance(self.speed_scale, bool) or not (
            math.isfinite(float(self.speed_scale)) and 0.25 <= float(self.speed_scale) <= 4.0
        ):
            raise ValueError(f"Phase.speed_scale must be finite in [0.25, 4.0], got {self.speed_scale!r}")
        if isinstance(self.frameskip, bool) or self.frameskip < 1:
            raise ValueError(f"Phase.frameskip must be >= 1, got {self.frameskip!r}")
        if isinstance(self.seed_pool_size, bool) or self.seed_pool_size < 0:
            raise ValueError(f"Phase.seed_pool_size must be >= 0, got {self.seed_pool_size!r}")
        if isinstance(self.max_episode_steps, bool) or self.max_episode_steps < 1:
            raise ValueError(f"Phase.max_episode_steps must be >= 1, got {self.max_episode_steps!r}")
        if isinstance(self.max_steps_without_reward, bool) or self.max_steps_without_reward < 1:
            raise ValueError(f"Phase.max_steps_without_reward must be >= 1, got {self.max_steps_without_reward!r}")

    @property
    def key(self) -> str:
        """Stable identifier for this environment configuration."""
        if self.label:
            return self.label
        tags: list[str] = []
        if self.variant_id != 0:
            tags.append(f"v{self.variant_id}")
        if abs(self.speed_scale - 1.0) > 1e-6:
            tags.append(f"x{self.speed_scale:g}")
        if self.obs_mode != "full":
            tags.append(self.obs_mode)
        if self.reward_mode != "dense":
            tags.append(self.reward_mode)
        if abs(self.sticky - 0.25) > 1e-6:
            tags.append(f"s{self.sticky:g}")
        if self.seed_pool_size > 0:
            tags.append(f"pool{self.seed_pool_size}")
        if self.frameskip != 4:
            tags.append(f"fs{self.frameskip}")
        return f"{self.game}:{':'.join(tags)}" if tags else self.game

    def reconfigure(self, **changes: Any) -> Phase:
        """Return a modified copy of this phase (e.g. visual shift, speed, POMDP)."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"game": self.game, "steps": self.steps}
        defaults = Phase(game=self.game, steps=self.steps)
        for field_name in (
            "variant_id", "speed_scale", "obs_mode", "reward_mode", "sticky",
            "seed_pool_size", "frameskip", "max_episode_steps", "max_steps_without_reward", "label",
        ):
            val = getattr(self, field_name)
            if val != getattr(defaults, field_name):
                d[field_name] = val
        return d

    @classmethod
    def from_spec(cls, item: str | Phase | dict[str, Any], *, default_steps: int = 2_500_000) -> Phase:
        if isinstance(item, Phase):
            return item
        if isinstance(item, str):
            return cls(game=item, steps=default_steps)
        data = dict(item)
        data.setdefault("steps", default_steps)
        return cls(**data)


def _unique_phases(items: tuple[Phase, ...]) -> tuple[Phase, ...]:
    seen: dict[str, Phase] = {}
    for p in items:
        if p.key not in seen:
            seen[p.key] = p
    return tuple(seen.values())


@dataclass(frozen=True)
class Schedule:
    """Composable sequence of environment phases with explicit continuous evaluation targets."""

    phases: tuple[Phase, ...]
    eval_games: tuple[Phase, ...] = ()
    eval_every: int = 250_000
    eval_episodes: int = 32
    frame_stack: int = 4
    num_envs: int = 256
    seeds: tuple[int, ...] = (100, 101, 102)
    name: str = ""

    def __post_init__(self) -> None:
        if not self.phases:
            raise ValueError("Schedule must contain at least one Phase")
        if self.eval_every < 0:
            raise ValueError(f"Schedule.eval_every must be >= 0, got {self.eval_every}")
        if self.eval_episodes < 0:
            raise ValueError(f"Schedule.eval_episodes must be >= 0, got {self.eval_episodes}")
        if self.frame_stack < 1 or self.frame_stack > 16:
            raise ValueError(f"Schedule.frame_stack must be in [1, 16], got {self.frame_stack}")
        if self.num_envs < 1:
            raise ValueError(f"Schedule.num_envs must be >= 1, got {self.num_envs}")
        object.__setattr__(self, "phases", tuple(self.phases))
        ev = _unique_phases(tuple(self.eval_games)) if self.eval_games else _unique_phases(self.phases)
        object.__setattr__(self, "eval_games", ev)
        seeds = tuple(int(s) for s in self.seeds)
        if not seeds:
            raise ValueError("Schedule.seeds must contain at least one seed")
        object.__setattr__(self, "seeds", seeds)
        if not self.name:
            uniq = list(dict.fromkeys(p.key for p in self.phases))
            object.__setattr__(self, "name", "_".join(uniq[:4]))

    @property
    def total_steps(self) -> int:
        return sum(p.steps for p in self.phases)

    @property
    def total_frames(self) -> int:
        return sum(p.steps * p.frameskip for p in self.phases)

    def __add__(self, other: Schedule) -> Schedule:
        """Concatenate two schedules sequentially and union their evaluation targets."""
        return replace(
            self,
            phases=self.phases + other.phases,
            eval_games=_unique_phases(self.eval_games + other.eval_games),
            name=f"{self.name}_plus_{other.name}" if self.name and other.name else (self.name or other.name),
        )

    def __mul__(self, rounds: int) -> Schedule:
        """Repeat a schedule for `rounds` cycles (e.g. `s * 2` for ABAB, `s * 6` for a 6-round loop)."""
        k = int(rounds)
        if k < 1:
            raise ValueError(f"Schedule repeat count must be >= 1, got {rounds}")
        return replace(self, phases=self.phases * k, name=f"{self.name}_x{k}" if k > 1 else self.name)

    def __rmul__(self, rounds: int) -> Schedule:
        return self.__mul__(rounds)

    def reconfigure(self, **changes: Any) -> Schedule:
        """Apply environment changes (e.g. `variant_id=1`, `speed_scale=1.25`, `obs_mode='partial'`) to every phase."""
        had_default_eval = self.eval_games == _unique_phases(self.phases)
        new_phases = tuple(p.reconfigure(**changes) for p in self.phases)
        return replace(
            self,
            phases=new_phases,
            eval_games=_unique_phases(new_phases) if had_default_eval else self.eval_games,
        )

    def with_steps(self, steps: int, *, eval_every: int | None = None) -> Schedule:
        """Override per-phase step count (and optionally `eval_every`)."""
        new_phases = tuple(replace(p, steps=steps) for p in self.phases)
        ev = eval_every if eval_every is not None else min(self.eval_every, steps)
        return replace(self, phases=new_phases, eval_every=ev)

    def scale_steps(self, scale: float) -> Schedule:
        """Scale all phase step budgets and `eval_every` proportionally."""
        s = float(scale)
        if s <= 0.0:
            raise ValueError(f"scale must be > 0, got {scale}")
        new_phases = tuple(replace(p, steps=max(1, round(p.steps * s))) for p in self.phases)
        ev = max(1, round(self.eval_every * s)) if self.eval_every > 0 else 0
        return replace(self, phases=new_phases, eval_every=ev)

    @classmethod
    def from_games(
        cls,
        games: list[str] | tuple[str, ...],
        *,
        rounds: int = 1,
        steps: int = 2_500_000,
        eval_games: list[str | Phase | dict[str, Any]] | tuple[str | Phase | dict[str, Any], ...] | None = None,
        eval_every: int = 250_000,
        eval_episodes: int = 32,
        frame_stack: int = 4,
        num_envs: int = 256,
        seeds: tuple[int, ...] = (100, 101, 102),
        name: str = "",
        **phase_kwargs: Any,
    ) -> Schedule:
        """Construct a schedule directly from game names and an optional repeat count."""
        if int(rounds) < 1:
            raise ValueError(f"rounds must be >= 1, got {rounds}")
        base = tuple(Phase(game=g, steps=int(steps), **phase_kwargs) for g in games)
        phases = base * int(rounds)
        ev = _parse_eval_games(eval_games, default_steps=int(steps)) if eval_games is not None else ()
        return cls(
            phases=phases,
            eval_games=ev,
            eval_every=int(eval_every),
            eval_episodes=int(eval_episodes),
            frame_stack=int(frame_stack),
            num_envs=int(num_envs),
            seeds=tuple(seeds),
            name=name,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "phases": [p.to_dict() for p in self.phases],
            "eval_games": [p.to_dict() for p in self.eval_games],
            "eval_every": self.eval_every,
            "eval_episodes": self.eval_episodes,
            "frame_stack": self.frame_stack,
            "num_envs": self.num_envs,
            "seeds": list(self.seeds),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Schedule:
        default_steps = int(data.get("steps", 2_500_000))
        if "phases" in data:
            raw_phases = tuple(Phase.from_spec(p, default_steps=default_steps) for p in data["phases"])
            rounds = int(data.get("rounds", 1))
            if rounds < 1:
                raise ValueError(f"rounds must be >= 1, got {rounds}")
            phases = raw_phases * rounds
        elif "games" in data:
            keys = (
                "variant_id",
                "speed_scale",
                "obs_mode",
                "reward_mode",
                "sticky",
                "seed_pool_size",
                "frameskip",
                "max_episode_steps",
                "max_steps_without_reward",
            )
            phase_extras = {k: data[k] for k in keys if k in data}
            if "label" in data and len(data["games"]) == 1:
                phase_extras["label"] = data["label"]
            raw_phases = tuple(Phase(game=g, steps=default_steps, **phase_extras) for g in data["games"])
            rounds = int(data.get("rounds", 1))
            if rounds < 1:
                raise ValueError(f"rounds must be >= 1, got {rounds}")
            phases = raw_phases * rounds
        else:
            raise ValueError("Schedule JSON must specify either 'phases' or 'games'")

        ev = _parse_eval_games(data.get("eval_games"), default_steps=default_steps)
        return cls(
            phases=phases,
            eval_games=ev,
            eval_every=int(data.get("eval_every", 250_000)),
            eval_episodes=int(data.get("eval_episodes", 32)),
            frame_stack=int(data.get("frame_stack", 4)),
            num_envs=int(data.get("num_envs", 256)),
            seeds=tuple(int(s) for s in data.get("seeds", (100, 101, 102))),
            name=str(data.get("name", "")),
        )

    def save(self, path: str | os.PathLike[str]) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return str(p)

    @classmethod
    def load(cls, path_or_name: str | os.PathLike[str]) -> Schedule:
        """Load a schedule from a JSON path or a bundled name inside `cartridge/benchmarks/`."""
        cand = Path(path_or_name)
        if cand.is_file():
            return cls.from_dict(json.loads(cand.read_text(encoding="utf-8")))
        stem = str(path_or_name).removesuffix(".json")
        res = files("cartridge").joinpath("benchmarks", f"{stem}.json")
        if res.is_file():
            return cls.from_dict(json.loads(res.read_text(encoding="utf-8")))
        avail = list_benchmarks()
        raise FileNotFoundError(f"Schedule '{path_or_name}' not found. Bundled benchmarks: {', '.join(avail)}")


def _parse_eval_games(
    raw: Any,
    *,
    default_steps: int,
) -> tuple[Phase, ...]:
    if not raw:
        return ()
    if raw == "all" or raw == ["all"] or raw == ("all",):
        return tuple(Phase(game=g, steps=default_steps) for g in GAME_LIST)
    out: list[Phase] = []
    for item in raw:
        if item == "all":
            out.extend(Phase(game=g, steps=default_steps) for g in GAME_LIST)
        else:
            out.append(Phase.from_spec(item, default_steps=default_steps))
    return _unique_phases(tuple(out))


def list_benchmarks() -> list[str]:
    """Return names of canonical JSON benchmark instances bundled in `cartridge/benchmarks/`."""
    bdir = files("cartridge").joinpath("benchmarks")
    if not bdir.is_dir():
        return []
    return sorted(p.name[:-5] for p in bdir.iterdir() if p.name.endswith(".json"))


def phase_dict(phase: Phase) -> dict[str, Any]:
    return asdict(phase)
