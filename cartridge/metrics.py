"""Self-contained run trace schema, behavioral canaries, and continuous evaluation metrics."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cartridge.games import normalize_score


@dataclass
class EvalPoint:
    """One frozen-policy evaluation snapshot taken continuously along the stream."""

    step: int
    frames: int
    phase_idx: int
    active_key: str
    scores: dict[str, float]
    diagnostics: dict[str, float] = field(default_factory=dict)


@dataclass
class PhaseRecord:
    """Online training summary for one segment of the schedule."""

    phase_idx: int
    game: str
    key: str
    start_step: int
    end_step: int
    steps: int
    episodes: int
    online_mean: float
    online_early: float
    online_final: float
    online_curve: list[tuple[int, float]] = field(default_factory=list)
    wall_seconds: float = 0.0
    checkpoint: str = ""


@dataclass
class RunTrace:
    """Complete self-contained artifact for one seed of one submission on one schedule."""

    submission: str
    name: str
    seed: int
    hparams: dict[str, Any]
    schedule: dict[str, Any]
    phases: list[PhaseRecord]
    eval_points: list[EvalPoint]
    total_steps: int
    total_frames: int
    total_wall_seconds: float
    sps: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | os.PathLike[str]) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        return str(p)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> RunTrace:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        phases = [
            PhaseRecord(
                phase_idx=int(p["phase_idx"]),
                game=str(p["game"]),
                key=str(p["key"]),
                start_step=int(p["start_step"]),
                end_step=int(p["end_step"]),
                steps=int(p["steps"]),
                episodes=int(p["episodes"]),
                online_mean=float(p["online_mean"]),
                online_early=float(p["online_early"]),
                online_final=float(p["online_final"]),
                online_curve=[(int(s), float(v)) for s, v in p.get("online_curve", [])],
                wall_seconds=float(p.get("wall_seconds", 0.0)),
                checkpoint=str(p.get("checkpoint", "")),
            )
            for p in raw["phases"]
        ]
        eval_points = [
            EvalPoint(
                step=int(e["step"]),
                frames=int(e["frames"]),
                phase_idx=int(e["phase_idx"]),
                active_key=str(e["active_key"]),
                scores={str(k): float(v) for k, v in e["scores"].items()},
                diagnostics={str(k): float(v) for k, v in e.get("diagnostics", {}).items()},
            )
            for e in raw["eval_points"]
        ]
        return cls(
            submission=str(raw["submission"]),
            name=str(raw["name"]),
            seed=int(raw["seed"]),
            hparams=dict(raw.get("hparams", {})),
            schedule=dict(raw["schedule"]),
            phases=phases,
            eval_points=eval_points,
            total_steps=int(raw["total_steps"]),
            total_frames=int(raw["total_frames"]),
            total_wall_seconds=float(raw["total_wall_seconds"]),
            sps=float(raw["sps"]),
        )


def _score_at_step(eval_points: list[EvalPoint], step: int, key: str) -> float:
    best_ep: EvalPoint | None = None
    best_dist = 10**18
    for ep in eval_points:
        if key not in ep.scores:
            continue
        dist = abs(ep.step - step)
        if dist < best_dist:
            best_dist = dist
            best_ep = ep
    return float(best_ep.scores[key]) if best_ep is not None else float("nan")


def _trapz_mean(xs: list[float], ys: list[float]) -> float:
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if not pts:
        return float("nan")
    if len(pts) == 1 or pts[-1][0] <= pts[0][0]:
        return float(np.mean([y for _, y in pts]))
    area = 0.0
    for i in range(1, len(pts)):
        area += 0.5 * (pts[i - 1][1] + pts[i][1]) * (pts[i][0] - pts[i - 1][0])
    return float(area / (pts[-1][0] - pts[0][0]))


def summarize_trace(trace: RunTrace) -> dict[str, Any]:
    """Compute behavioral canaries (Forgetting & Plasticity) and continuous eval summaries."""
    pts = sorted(trace.eval_points, key=lambda e: e.step)
    eval_keys: list[str] = list(dict.fromkeys(k for ep in pts for k in ep.scores))

    per_game: dict[str, dict[str, Any]] = {}
    for g in eval_keys:
        xs = [float(ep.step) for ep in pts if g in ep.scores]
        ys = [float(ep.scores[g]) for ep in pts if g in ep.scores]
        finite_ys = [y for y in ys if math.isfinite(y)]
        auc = _trapz_mean(xs, ys)
        final = finite_ys[-1] if finite_ys else float("nan")
        peak = max(finite_ys) if finite_ys else float("nan")
        per_game[g] = {
            "eval_auc": auc,
            "eval_final": final,
            "eval_peak": peak,
            "norm_auc": normalize_score(g, auc) if math.isfinite(auc) else float("nan"),
            "norm_final": normalize_score(g, final) if math.isfinite(final) else float("nan"),
            "rounds": [],
        }

    # Behavioral canaries per repeated game across rounds:
    #   Forgetting canary = score upon returning to game - score at end of previous round on that game
    #   Plasticity canary = score at end of current round - score at end of previous round on that game
    visits: dict[str, list[PhaseRecord]] = {}
    for ph in trace.phases:
        visits.setdefault(ph.key, []).append(ph)

    forgetting_deltas: list[float] = []
    plasticity_deltas: list[float] = []
    norm_forgetting: list[float] = []
    norm_plasticity: list[float] = []

    for g, ph_list in visits.items():
        if g not in per_game:
            continue
        rounds_out: list[dict[str, float | int]] = []
        prev_end = float("nan")
        prev_end_step = -1
        for r_idx, ph in enumerate(ph_list):
            ret_score = _score_at_step(pts, ph.start_step, g)
            end_score = _score_at_step(pts, ph.end_step, g)
            away_vals = [
                float(ep.scores[g])
                for ep in pts
                if prev_end_step < ep.step <= ph.start_step and g in ep.scores
            ] if r_idx > 0 else []
            min_away = min(away_vals) if away_vals else float("nan")
            forgot = (ret_score - prev_end) if (r_idx > 0 and math.isfinite(ret_score) and math.isfinite(prev_end)) else float("nan")
            plast = (end_score - prev_end) if (r_idx > 0 and math.isfinite(end_score) and math.isfinite(prev_end)) else float("nan")
            if math.isfinite(forgot):
                forgetting_deltas.append(forgot)
                norm_forgetting.append(normalize_score(g, ret_score) - normalize_score(g, prev_end))
            if math.isfinite(plast):
                plasticity_deltas.append(plast)
                norm_plasticity.append(normalize_score(g, end_score) - normalize_score(g, prev_end))
            rounds_out.append(
                {
                    "round": r_idx,
                    "phase_idx": ph.phase_idx,
                    "return_score": ret_score,
                    "min_away": min_away,
                    "end_score": end_score,
                    "forgetting_canary": forgot,
                    "plasticity_canary": plast,
                }
            )
            prev_end = end_score
            prev_end_step = ph.end_step
        per_game[g]["rounds"] = rounds_out

    norm_aucs = [v["norm_auc"] for v in per_game.values() if math.isfinite(v["norm_auc"])]
    norm_finals = [v["norm_final"] for v in per_game.values() if math.isfinite(v["norm_final"])]
    mean_norm_auc = float(np.mean(norm_aucs)) if norm_aucs else float("nan")
    mean_norm_final = float(np.mean(norm_finals)) if norm_finals else float("nan")
    mean_norm_forgot = float(np.mean(norm_forgetting)) if norm_forgetting else float("nan")
    mean_norm_plast = float(np.mean(norm_plasticity)) if norm_plasticity else float("nan")

    # Aggregate latest diagnostics across eval checkpoints.
    diag_keys = sorted({k for ep in pts for k in ep.diagnostics})
    diag_summary = {
        k: float(np.mean([ep.diagnostics[k] for ep in pts if k in ep.diagnostics and math.isfinite(ep.diagnostics[k])]))
        for k in diag_keys
        if any(k in ep.diagnostics and math.isfinite(ep.diagnostics[k]) for ep in pts)
    }

    return {
        "name": trace.name,
        "seed": trace.seed,
        "eval_games": eval_keys,
        "per_game": per_game,
        "mean_norm_auc": mean_norm_auc,
        "mean_norm_final": mean_norm_final,
        "mean_norm_forgetting": mean_norm_forgot,
        "mean_norm_plasticity": mean_norm_plast,
        "forgetting_deltas": forgetting_deltas,
        "plasticity_deltas": plasticity_deltas,
        "diagnostics": diag_summary,
        "sps": trace.sps,
        "wall_seconds": trace.total_wall_seconds,
    }


def hpo_objective(trace: RunTrace) -> float:
    """Single bounded-scale continual capability score for PrismBO (higher is better).

    Combines continuous evaluation AUC across all `eval_games` (60%) and final continual
    capability across all `eval_games` (40%) using fixed per-game `(random, ref)` anchors,
    naturally rewarding learning speed, retention while away, and final multi-game mastery.
    """
    s = summarize_trace(trace)
    auc = float(s["mean_norm_auc"])
    fin = float(s["mean_norm_final"])
    parts: list[tuple[float, float]] = []
    if math.isfinite(auc):
        parts.append((0.6, auc))
    if math.isfinite(fin):
        parts.append((0.4, fin))
    if not parts:
        return -10.0
    return float(sum(w * v for w, v in parts) / sum(w for w, _ in parts))


def iqm(values: list[float] | np.ndarray) -> float:
    """Interquartile mean across finite observations."""
    arr = np.asarray([float(x) for x in values if math.isfinite(float(x))], dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    if arr.size < 4:
        return float(np.mean(arr))
    arr.sort()
    q = int(arr.size // 4)
    return float(np.mean(arr[q : arr.size - q]))


def mean_se(values: list[float]) -> tuple[float, float]:
    vals = [float(x) for x in values if math.isfinite(float(x))]
    if not vals:
        return float("nan"), float("nan")
    m = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return m, se


def paired_bootstrap_ci(
    a: list[float], b: list[float], *, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for mean(a - b)."""
    if len(a) != len(b):
        raise ValueError(f"paired_bootstrap_ci requires equal lengths, got {len(a)} and {len(b)}")
    diffs = np.asarray(
        [float(x) - float(y) for x, y in zip(a, b) if math.isfinite(float(x)) and math.isfinite(float(y))],
        dtype=np.float64,
    )
    if diffs.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    boots = diffs[idx].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def bootstrap_iqm_ci(
    values: list[float] | np.ndarray, *, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Bootstrap 95% CI around the interquartile mean (rliable-style)."""
    arr = np.asarray([float(x) for x in values if math.isfinite(float(x))], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = iqm(arr)
    if arr.size == 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    draws = np.sort(arr[idx], axis=1)
    q = int(arr.size // 4)
    boots = draws[:, q : arr.size - q].mean(axis=1) if arr.size >= 4 else draws.mean(axis=1)
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def probability_of_improvement(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    """Mann-Whitney U probability of improvement P(X > Y) + 0.5 P(X == Y) (Agarwal et al., 2021)."""
    xa = np.asarray([float(x) for x in a if math.isfinite(float(x))], dtype=np.float64)
    xb = np.asarray([float(x) for x in b if math.isfinite(float(x))], dtype=np.float64)
    if xa.size == 0 or xb.size == 0:
        return float("nan")
    diff = xa[:, None] - xb[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return wins / float(xa.size * xb.size)
