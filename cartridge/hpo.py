"""Thin asynchronous PrismBO hyperparameter optimization adapter (`HomebrewML/LightBench@feat/prismbo-v5`)."""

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
from cartridge.runner import JobPool, RunConfig, resolve_workers
from cartridge.schedule import Schedule

PRISMBO_INSTALL_SPEC = "git+https://github.com/HomebrewML/LightBench.git@feat/prismbo-v5"


def _import_prismbo() -> tuple[Any, Any, Any, Any]:
    """Import `PrismBO`, `PrismBOConfig`, `SearchSpace`, `ParamSpec` from LightBench."""
    if importlib.util.find_spec("lightbench") is None or importlib.util.find_spec("lightbench.hpo") is None:
        raise ImportError(
            f"PrismBO requires LightBench's feat/prismbo-v5 branch:\n  pip install '{PRISMBO_INSTALL_SPEC}'"
        )
    mod = importlib.import_module("lightbench.hpo")
    if not hasattr(mod, "PrismBO"):
        raise ImportError(
            f"Installed `lightbench` does not expose `lightbench.hpo.PrismBO`. Install the PrismBO v5 branch:\n"
            f"  pip install '{PRISMBO_INSTALL_SPEC}'"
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
    """Optimize a standalone submission's `SEARCH_SPACE` on `schedule` via the unified async `JobPool`."""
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
    meta_path = root / "hpo_meta.json"
    traces_dir = root / "trial_traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    cfg = config if config is not None else RunConfig()
    sched_dict = tune_sched.to_dict()
    fixed_hp = dict(loaded.hparams)
    meta = {
        "submission": loaded.spec,
        "schedule": sched_dict,
        "tune_seed": int(tune_seed),
        "step_scale": float(step_scale),
        "fixed_hparams": fixed_hp,
        "search_params": [str(item["name"]) for item in loaded.search_space],
    }
    if resume and meta_path.is_file():
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing_meta != meta:
            raise ValueError(
                f"Existing HPO directory {root} has mismatched metadata in {meta_path}; "
                "pass --no-resume or use a fresh --out-dir"
            )
    if not resume or not meta_path.is_file():
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    history: list[dict[str, Any]] = []
    if resume and log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            history.append(row)
            bo.tell(row["params"], loss=-float(row["score"]) if math.isfinite(float(row["score"])) else float("inf"))

    total_trials = int(trials)
    max_concurrent = resolve_workers(cfg.workers, cfg.device, min(total_trials, max(1, int(batch_size))))
    trial_vram = float(loaded.cls.estimate_vram_gb(fixed_hp))
    next_tid = max((int(r["trial_id"]) for r in history), default=-1) + 1
    queued_params: list[dict[str, Any]] = []
    log_mode = "a" if resume else "w"

    with (
        JobPool(max_workers=max_concurrent, device=cfg.device, prefix="cartridge_hpo_") as pool,
        log_path.open(log_mode, encoding="utf-8") as fh,
    ):
        while len(history) < total_trials:
            slots_free = min(pool.available_slots(trial_vram), total_trials - next_tid)
            if slots_free > 0 and not queued_params:
                queued_params.extend(dict(p) for p in bo.suggest(n=slots_free))

            while queued_params and next_tid < total_trials:
                params = queued_params[0]
                merged_hp = {**fixed_hp, **params}
                job_vram = float(loaded.cls.estimate_vram_gb(merged_hp))
                if not pool.can_fit(job_vram):
                    break
                queued_params.pop(0)
                tid = next_tid
                next_tid += 1
                tpath = traces_dir / f"trial_{tid:04d}.json"
                job = {
                    "submission": loaded.spec,
                    "name": f"{loaded.name}_t{tid}",
                    "seed": int(tune_seed),
                    "hparams": merged_hp,
                    "cost_weight": float(loaded.cls.estimate_cost(merged_hp)),
                    "vram_gb": job_vram,
                    "schedule": sched_dict,
                    "config": asdict(cfg),
                    "out_path": str(tpath),
                    "checkpoint_dir": None,
                }
                pool.submit(job, label=f"trial {tid}", meta=(tid, params, merged_hp, tpath))

            completed = pool.poll_completed()
            for (tid, params, merged_hp, tpath), wall in completed:
                trace = RunTrace.load(tpath)
                score = float(hpo_objective(trace))
                bo.tell(params, loss=-score if math.isfinite(score) else float("inf"))
                row = {
                    "trial_id": tid,
                    "submission": loaded.name,
                    "params": params,
                    "hparams": merged_hp,
                    "score": score,
                    "sps": trace.sps,
                    "wall_seconds": trace.total_wall_seconds,
                    "batch_wall_seconds": wall,
                }
                history.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"[prismbo] {loaded.name} trial={tid}/{total_trials} score={score:+.4f} params={params}", flush=True)

            if not completed and pool.active_count > 0:
                time.sleep(0.15)

    if not history:
        raise ValueError(f"No HPO trials completed for '{loaded.name}' (trials={total_trials})")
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
    (root / "best_hparams.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
