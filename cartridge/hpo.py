"""Thin PrismBO hyperparameter optimization adapter (`HomebrewML/LightBench@feat/prismbo-v5`)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from cartridge.agent import load_submission
from cartridge.metrics import RunTrace, hpo_objective
from cartridge.runner import RunConfig, run_jobs_parallel
from cartridge.schedule import Schedule


def _import_prismbo() -> tuple[Any, Any, Any, Any]:
    """Import `PrismBO`, `PrismBOConfig`, `SearchSpace`, `ParamSpec` from LightBench."""
    if importlib.util.find_spec("lightbench") is None or importlib.util.find_spec("lightbench.hpo") is None:
        raise ImportError(
            "PrismBO requires LightBench's feat/prismbo-v5 branch:\n"
            "  pip install 'git+https://github.com/HomebrewML/LightBench.git@feat/prismbo-v5'"
        )
    mod = importlib.import_module("lightbench.hpo")
    if not hasattr(mod, "PrismBO"):
        raise ImportError(
            "Installed `lightbench` does not expose `lightbench.hpo.PrismBO`. Install the PrismBO v5 branch:\n"
            "  pip install 'git+https://github.com/HomebrewML/LightBench.git@feat/prismbo-v5'"
        )
    return mod.PrismBO, mod.PrismBOConfig, mod.SearchSpace, mod.ParamSpec


def build_search_space(raw_space: list[dict[str, Any]]) -> Any:
    """Convert a submission's `SEARCH_SPACE` list of dicts into a PrismBO `SearchSpace`."""
    _, _, SearchSpace, ParamSpec = _import_prismbo()
    specs = [
        ParamSpec(
            name=str(item["name"]),
            low=float(item["low"]),
            high=float(item["high"]),
            log=bool(item.get("log", False)),
            is_int=bool(item.get("is_int", False)),
            step=float(item["step"]) if item.get("step") is not None else None,
            role=str(item.get("role", "generic")),
            group=str(item["group"]) if item.get("group") is not None else None,
        )
        for item in raw_space
    ]
    return SearchSpace(specs)


def tune_submission(
    submission: str,
    schedule: Schedule | str | Path,
    *,
    trials: int = 16,
    batch_size: int = 4,
    tune_seed: int = 0,
    step_scale: float = 1.0,
    config: RunConfig | None = None,
    out_dir: str | Path = "results/hpo",
    prismbo_seed: int = 0,
    resume: bool = True,
) -> dict[str, Any]:
    """Optimize a standalone submission's `SEARCH_SPACE` on `schedule` using PrismBO."""
    PrismBO, PrismBOConfig, _, _ = _import_prismbo()
    sched = schedule if isinstance(schedule, Schedule) else Schedule.load(schedule)
    if int(tune_seed) in set(sched.seeds):
        raise ValueError(f"tune_seed={tune_seed} overlaps held-out schedule.seeds={list(sched.seeds)}")
    tune_sched = sched.scale_steps(step_scale) if abs(step_scale - 1.0) > 1e-9 else sched

    loaded = load_submission(submission)
    if not loaded.search_space:
        raise ValueError(f"Submission '{loaded.name}' does not define a non-empty SEARCH_SPACE for PrismBO")

    space = build_search_space(loaded.search_space)
    n_init = max(3, min(int(trials) // 2, len(space.params) + 1))
    bo = PrismBO(space, config=PrismBOConfig(n_init=n_init), seed=int(prismbo_seed))

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / "hpo_trials.jsonl"
    traces_dir = root / "trial_traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    if resume and log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            history.append(row)
            bo.tell(row["params"], loss=-float(row["score"]) if math.isfinite(float(row["score"])) else float("inf"))

    cfg = config if config is not None else RunConfig()
    sched_dict = tune_sched.to_dict()
    fixed_hp = dict(loaded.hparams)

    while len(history) < int(trials):
        q = min(max(1, int(batch_size)), int(trials) - len(history))
        proposed = bo.suggest(n=q)
        jobs: list[dict[str, Any]] = []
        batch_meta: list[tuple[int, dict[str, Any], dict[str, Any], Path]] = []
        for params in proposed:
            tid = len(history) + len(batch_meta)
            merged_hp = {**fixed_hp, **params}
            tpath = traces_dir / f"trial_{tid:04d}.json"
            batch_meta.append((tid, dict(params), merged_hp, tpath))
            jobs.append(
                {
                    "submission": loaded.spec,
                    "name": f"{loaded.name}_t{tid}",
                    "seed": int(tune_seed),
                    "hparams": merged_hp,
                    "schedule": sched_dict,
                    "config": asdict(cfg),
                    "out_path": str(tpath),
                    "checkpoint_dir": None,
                }
            )

        t0 = time.perf_counter()
        run_jobs_parallel(jobs, workers=max(1, min(cfg.workers, len(jobs))), device=cfg.device)
        batch_wall = time.perf_counter() - t0

        with log_path.open("a", encoding="utf-8") as fh:
            for tid, params, merged_hp, tpath in batch_meta:
                trace = RunTrace.load(tpath)
                score = float(hpo_objective(trace))
                loss = -score if math.isfinite(score) else float("inf")
                bo.tell(params, loss=loss)
                row = {
                    "trial_id": tid,
                    "submission": loaded.name,
                    "params": params,
                    "hparams": merged_hp,
                    "score": score,
                    "sps": trace.sps,
                    "wall_seconds": trace.total_wall_seconds,
                    "batch_wall_seconds": batch_wall,
                }
                history.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"[prismbo] {loaded.name} trial={tid}/{trials} score={score:+.4f} params={params}", flush=True)

    best_row = max(history, key=lambda r: float(r["score"]))
    result = {
        "submission": loaded.spec,
        "name": loaded.name,
        "schedule": sched.name,
        "tune_seed": int(tune_seed),
        "step_scale": float(step_scale),
        "n_trials": len(history),
        "best_score": float(best_row["score"]),
        "best_hparams": dict(best_row["hparams"]),
        "best_trial_id": int(best_row["trial_id"]),
    }
    (root / "best_hparams.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
