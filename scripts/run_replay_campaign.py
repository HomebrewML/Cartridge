#!/usr/bin/env python3
"""Resumable Vast.ai campaign driver for Rainbow replay-buffer scaling laws."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from cartridge.agent import load_hparams_json, load_submission
from cartridge.runner import RunConfig, estimate_job_cost, run_once
from cartridge.schedule import Schedule

ROOT = Path(__file__).resolve().parent.parent
SUB_DIR = ROOT / "submissions" / "replay_scaling"
SCHED_DIR = ROOT / "scripts" / "schedules"
DEFAULT_OUT_ROOT = ROOT / "results" / "rainbow_replay_scaling"

ALL_SUBS: list[tuple[str, int]] = [
    ("rainbow_buf_2k", 2_048),
    ("rainbow_buf_10k", 10_000),
    ("rainbow_buf_50k", 50_000),
    ("rainbow_buf_250k", 250_000),
    ("rainbow_buf_1m", 1_000_000),
    ("rainbow_buf_2p5m", 2_500_000),
    ("rainbow_buf_3p5m", 3_500_000),
    ("rainbow_buf_5m", 5_000_000),
    ("rainbow_buf_10m", 10_000_000),
]
BUF_BY_NAME: dict[str, int] = dict(ALL_SUBS)

CANONICAL_RAINBOW_HP: dict[str, Any] = {
    "lr": 0.0008,
    "tau": 0.0062910633581967825,
    "eps_end": 0.028032119458662207,
    "grad_steps": 2,
    "n_step": 2,
}

STAT_ANCHOR_SUBS = ["rainbow_buf_2k", "rainbow_buf_50k", "rainbow_buf_1m", "rainbow_buf_10m"]
LOOP_SUBS = ["rainbow_buf_10k", "rainbow_buf_50k", "rainbow_buf_250k", "rainbow_buf_1m", "rainbow_buf_5m", "rainbow_buf_10m"]
G17_SUBS = ["rainbow_buf_10k", "rainbow_buf_50k", "rainbow_buf_1m", "rainbow_buf_5m", "rainbow_buf_10m"]
NSTEP_SUBS = ["rainbow_buf_50k", "rainbow_buf_1m", "rainbow_buf_5m", "rainbow_buf_10m"]
RR_BUF_SUBS = ["rainbow_buf_2k", "rainbow_buf_50k", "rainbow_buf_1m", "rainbow_buf_10m"]
RR_GRID_BASE_HP: dict[str, Any] = {"lr": 5e-4, "tau": 0.015, "eps_end": 0.02, "n_step": 2}


def _slot_weight(buf_size: int) -> float:
    """Fraction of one 24 GB GPU slot required (strictly enforces VRAM guard)."""
    if buf_size >= 10_000_000:
        return 0.50  # max 2/GPU
    if buf_size >= 3_500_000:
        return 0.33  # max 3/GPU
    return 0.25  # max 4/GPU


def _vram_est_gb(buf_size: int, is_clear: bool = False) -> float:
    # ~625B/entry on GPU ring (+ ~1.2 GB PyTorch/CUDA/compile base); rainbow_clear FIFO+reservoir ~740B/entry
    per_entry = 740.0 if is_clear else 625.0
    return 1.2 + (float(buf_size) * per_entry) / (1024.0**3)


def _sub_path(name: str) -> str:
    return str(SUB_DIR / f"{name}.py")


def _load_tuned_hp(out_root: Path, sub_name: str, *, stationary: bool = False) -> dict[str, Any]:
    subdir = "hpo_stationary_breakout" if stationary else "hpo_breakout_pong"
    cand = out_root / subdir / sub_name / "best_hparams.json"
    if not cand.is_file():
        raise FileNotFoundError(f"Missing tuned hparams: {cand}")
    return load_hparams_json(cand)


def _load_schedule(name: str) -> Schedule:
    local = SCHED_DIR / f"{name}.json"
    if local.is_file():
        return Schedule.load(local)
    return Schedule.load(name)


def _run_vram_aware_pool(jobs: list[dict[str, Any]], *, num_gpus: int, max_vram_gb: float = 19.5) -> None:
    """Execute independent jobs across GPUs respecting LPT ordering, slot weights, and VRAM budgets."""
    pending = [j for j in jobs if not (j.get("resume", True) and Path(j["out_path"]).is_file())]
    if not pending:
        print("[pool] All jobs already complete; skipping.", flush=True)
        return
    # Sort by highest slot weight first, then highest estimated runtime cost (LPT)
    pending.sort(
        key=lambda j: (float(j["slot_weight"]), float(estimate_job_cost(j))),
        reverse=True,
    )
    print(f"[pool] Dispatching {len(pending)}/{len(jobs)} jobs across {num_gpus} GPU(s) (max_vram={max_vram_gb:.1f}GB/GPU)", flush=True)

    devices = [f"cuda:{i}" for i in range(num_gpus)]
    used_slots: dict[str, float] = {d: 0.0 for d in devices}
    used_vram: dict[str, float] = {d: 0.0 for d in devices}
    used_count: dict[str, int] = {d: 0 for d in devices}
    active: list[tuple[subprocess.Popen[bytes], Any, Path, str, str, float, float, float]] = []
    done_count = 0
    total_count = len(pending)
    t_pool_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="cartridge_replay_") as tdir:
        jid = 0
        try:
            while pending or active:
                # Try to place waiting jobs on the least-loaded fitting GPU
                still_pending: list[dict[str, Any]] = []
                for job in pending:
                    sw = float(job["slot_weight"])
                    vg = float(job["vram_gb"])
                    fitting = [
                        d
                        for d in devices
                        if used_slots[d] + sw <= 1.001
                        and used_vram[d] + vg <= max_vram_gb
                        and used_count[d] < 4
                    ]
                    if not fitting:
                        still_pending.append(job)
                        continue
                    dev = min(fitting, key=lambda d: (used_slots[d], used_vram[d], used_count[d]))
                    gpu_idx = dev.split(":", 1)[1] if ":" in dev else "0"
                    job_payload = {
                        "submission": job["submission"],
                        "name": job["name"],
                        "seed": int(job["seed"]),
                        "hparams": dict(job["hparams"]),
                        "schedule": job["schedule"],
                        "config": {**job["config"], "device": "cuda:0"},
                        "out_path": str(job["out_path"]),
                        "checkpoint_dir": job.get("checkpoint_dir"),
                    }
                    jp = Path(tdir) / f"job_{jid}.json"
                    lp = Path(tdir) / f"job_{jid}.log"
                    jid += 1
                    Path(job["out_path"]).parent.mkdir(parents=True, exist_ok=True)
                    jp.write_text(json.dumps(job_payload), encoding="utf-8")
                    log_fh = lp.open("w", encoding="utf-8")
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = gpu_idx
                    env.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(tempfile.gettempdir(), "cartridge_inductor_cache"))
                    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            "-c",
                            "import sys; from cartridge.runner import _worker_entrypoint; _worker_entrypoint(sys.argv[1])",
                            str(jp),
                        ],
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        env=env,
                    )
                    used_slots[dev] += sw
                    used_vram[dev] += vg
                    used_count[dev] += 1
                    lbl = f"{job['label']} seed={job['seed']}"
                    active.append((proc, log_fh, lp, lbl, dev, sw, vg, time.perf_counter()))
                pending = still_pending

                # Poll active workers
                next_active = []
                failed: list[str] = []
                for item in active:
                    proc, log_fh, lp, lbl, dev, sw, vg, t0 = item
                    rc = proc.poll()
                    if rc is None:
                        next_active.append(item)
                        continue
                    used_slots[dev] = max(0.0, used_slots[dev] - sw)
                    used_vram[dev] = max(0.0, used_vram[dev] - vg)
                    used_count[dev] = max(0, used_count[dev] - 1)
                    log_fh.close()
                    dt = time.perf_counter() - t0
                    done_count += 1
                    if rc != 0:
                        tail = lp.read_text(encoding="utf-8", errors="replace").strip()[-1200:]
                        failed.append(f"[FAIL] {lbl} [{dev}] rc={rc} ({dt:.1f}s):\n{tail}")
                    else:
                        print(f"[done {done_count}/{total_count}] {lbl} [{dev}] {dt:.1f}s", flush=True)
                active = next_active
                if failed:
                    raise RuntimeError("\n".join(failed))
                if active:
                    time.sleep(0.5)
        finally:
            for proc, log_fh, *_ in active:
                if proc.poll() is None:
                    proc.terminate()
                log_fh.close()
    elapsed = time.perf_counter() - t_pool_start
    print(f"[pool] Completed {done_count} jobs in {elapsed:.1f}s ({elapsed/60.0:.2f} min).", flush=True)


def _make_job(
    *,
    submission: str,
    name: str,
    label: str,
    schedule: Schedule,
    seed: int,
    hparams: dict[str, Any],
    out_path: Path,
    buf_size: int,
    is_clear: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    return {
        "submission": submission,
        "name": name,
        "label": label,
        "schedule": schedule.to_dict(),
        "seed": int(seed),
        "hparams": dict(hparams),
        "config": asdict(RunConfig(device="cuda:0", workers=1, num_threads=1, save_checkpoints=False, resume=resume)),
        "out_path": str(out_path),
        "checkpoint_dir": None,
        "slot_weight": _slot_weight(buf_size),
        "vram_gb": _vram_est_gb(buf_size, is_clear=is_clear),
        "resume": resume,
    }


def _cmd_smoke(out_root: Path) -> int:
    import torch

    out_root.mkdir(parents=True, exist_ok=True)
    sched = Schedule.from_games(["breakout", "pong"], rounds=1, steps=50_000, eval_every=25_000, eval_episodes=8, num_envs=256)
    results: dict[str, Any] = {}
    for name in ("rainbow_buf_2k", "rainbow_buf_1m", "rainbow_buf_10m"):
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        t0 = time.perf_counter()
        tr = run_once(
            _sub_path(name),
            sched,
            seed=777,
            hparams={"rr_level": 0, "n_step": 3},
            config=RunConfig(device="cuda:0", workers=1, num_threads=1),
            out_path=out_root / f"smoke_{name}.json",
        )
        dt = time.perf_counter() - t0
        peak_mib = torch.cuda.max_memory_allocated(0) / (1024.0**2)
        last_diag = tr.eval_points[-1].diagnostics
        p0_diag = tr.eval_points[2].diagnostics if len(tr.eval_points) > 2 else {}
        all_finite = all(math.isfinite(float(v)) for v in last_diag.values())
        results[name] = {
            "wall_s": round(dt, 2),
            "sps": round(tr.sps, 1),
            "peak_vram_mib": round(peak_mib, 1),
            "all_diag_finite": all_finite,
            "n_diag_keys": len(last_diag),
            "phase0_end_buf_active_frac": p0_diag.get("buf_active_game_frac"),
            "phase1_end_buf_active_frac": last_diag.get("buf_active_game_frac"),
            "phase1_end_buf_game_entropy": last_diag.get("buf_game_entropy"),
            "phase1_end_buf_num_games": last_diag.get("buf_num_games"),
            "sample_age_steps": last_diag.get("sample_age_steps"),
            "buffer_size": last_diag.get("buffer_size"),
            "action_agree": last_diag.get("action_agree"),
            "c51_loss": last_diag.get("c51_loss"),
            "td_abs_err": last_diag.get("td_abs_err"),
            "conv_dormant_frac": last_diag.get("conv_dormant_frac"),
            "dormant_frac": last_diag.get("dormant_frac"),
            "feature_rank": last_diag.get("feature_rank"),
            "weight_norm": last_diag.get("weight_norm"),
            "grad_norm": last_diag.get("grad_norm"),
        }
        print(f"[smoke] {name}: {json.dumps(results[name], indent=2)}", flush=True)
    (out_root / "smoke_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


def _run_tune_procs(tasks: list[dict[str, Any]]) -> None:
    procs: list[tuple[subprocess.Popen[bytes], Any, str, float]] = []
    for t in tasks:
        out_dir = Path(t["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "best_hparams.json").is_file():
            print(f"[tune-skip] {t['label']} already has best_hparams.json", flush=True)
            continue
        log_path = out_dir / "tune.log"
        log_fh = log_path.open("a", encoding="utf-8")
        cmd = [
            "cartridge",
            "tune",
            t["submission"],
            "--benchmark",
            t["benchmark"],
            "--step-scale",
            "1.0",
            "--trials",
            str(t["trials"]),
            "--batch-size",
            str(t["batch_size"]),
            "--workers",
            str(t["workers"]),
            "--device",
            t["device"],
            "--tune-seed",
            "0",
            "--prismbo-seed",
            "0",
            "--out-dir",
            str(out_dir),
        ]
        env = os.environ.copy()
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(tempfile.gettempdir(), "cartridge_inductor_cache"))
        env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
        print(f"[tune-start] {t['label']} -> {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        procs.append((proc, log_fh, t["label"], time.perf_counter()))

    failed: list[str] = []
    while procs:
        next_procs = []
        for proc, log_fh, label, t0 in procs:
            rc = proc.poll()
            if rc is None:
                next_procs.append((proc, log_fh, label, t0))
                continue
            log_fh.close()
            dt = time.perf_counter() - t0
            if rc != 0:
                failed.append(f"{label} failed (rc={rc}) after {dt:.1f}s")
            else:
                print(f"[tune-done] {label} in {dt:.1f}s ({dt/60.0:.2f} min)", flush=True)
        procs = next_procs
        if procs:
            time.sleep(2.0)
    if failed:
        raise RuntimeError("\n".join(failed))


def _cmd_hpo_wave1(out_root: Path, num_gpus: int, trials: int) -> int:
    wave1 = [name for name, _ in ALL_SUBS if name != "rainbow_buf_10m"]
    tasks = []
    if num_gpus >= 8:
        for i, name in enumerate(wave1):
            w = 3 if BUF_BY_NAME[name] >= 3_500_000 else 4
            tasks.append({
                "label": f"bp_{name}",
                "submission": _sub_path(name),
                "benchmark": "breakout_pong",
                "trials": trials,
                "batch_size": w,
                "workers": w,
                "device": f"cuda:{i}",
                "out_dir": str(out_root / "hpo_breakout_pong" / name),
            })
        _run_tune_procs(tasks)
    else:
        # 4-GPU fallback: run in two waves of 4
        for chunk in (wave1[:4], wave1[4:]):
            tasks = []
            for i, name in enumerate(chunk):
                w = 3 if BUF_BY_NAME[name] >= 3_500_000 else 4
                tasks.append({
                    "label": f"bp_{name}",
                    "submission": _sub_path(name),
                    "benchmark": "breakout_pong",
                    "trials": trials,
                    "batch_size": w,
                    "workers": w,
                    "device": f"cuda:{i}",
                    "out_dir": str(out_root / "hpo_breakout_pong" / name),
                })
            _run_tune_procs(tasks)
    return 0


def _cmd_hpo_wave2(out_root: Path, num_gpus: int, trials: int) -> int:
    stat_bench = str(SCHED_DIR / "stationary_breakout.json")
    if num_gpus >= 8:
        tasks = [
            {
                "label": "bp_rainbow_buf_10m",
                "submission": _sub_path("rainbow_buf_10m"),
                "benchmark": "breakout_pong",
                "trials": trials,
                "batch_size": 6,
                "workers": 6,
                "device": "cuda:0,cuda:1,cuda:2",
                "out_dir": str(out_root / "hpo_breakout_pong" / "rainbow_buf_10m"),
            },
            {
                "label": "stat_rainbow_buf_10m",
                "submission": _sub_path("rainbow_buf_10m"),
                "benchmark": stat_bench,
                "trials": trials,
                "batch_size": 4,
                "workers": 4,
                "device": "cuda:3,cuda:4",
                "out_dir": str(out_root / "hpo_stationary_breakout" / "rainbow_buf_10m"),
            },
            {
                "label": "stat_rainbow_buf_2k",
                "submission": _sub_path("rainbow_buf_2k"),
                "benchmark": stat_bench,
                "trials": trials,
                "batch_size": 4,
                "workers": 4,
                "device": "cuda:5",
                "out_dir": str(out_root / "hpo_stationary_breakout" / "rainbow_buf_2k"),
            },
            {
                "label": "stat_rainbow_buf_50k",
                "submission": _sub_path("rainbow_buf_50k"),
                "benchmark": stat_bench,
                "trials": trials,
                "batch_size": 4,
                "workers": 4,
                "device": "cuda:6",
                "out_dir": str(out_root / "hpo_stationary_breakout" / "rainbow_buf_50k"),
            },
            {
                "label": "stat_rainbow_buf_1m",
                "submission": _sub_path("rainbow_buf_1m"),
                "benchmark": stat_bench,
                "trials": trials,
                "batch_size": 4,
                "workers": 4,
                "device": "cuda:7",
                "out_dir": str(out_root / "hpo_stationary_breakout" / "rainbow_buf_1m"),
            },
        ]
        _run_tune_procs(tasks)
    else:
        _run_tune_procs([
            {
                "label": "bp_rainbow_buf_10m",
                "submission": _sub_path("rainbow_buf_10m"),
                "benchmark": "breakout_pong",
                "trials": trials,
                "batch_size": 4,
                "workers": 4,
                "device": "cuda:0,cuda:1",
                "out_dir": str(out_root / "hpo_breakout_pong" / "rainbow_buf_10m"),
            },
            {
                "label": "stat_rainbow_buf_10m",
                "submission": _sub_path("rainbow_buf_10m"),
                "benchmark": stat_bench,
                "trials": trials,
                "batch_size": 4,
                "workers": 4,
                "device": "cuda:2,cuda:3",
                "out_dir": str(out_root / "hpo_stationary_breakout" / "rainbow_buf_10m"),
            },
        ])
        _run_tune_procs([
            {
                "label": f"stat_{nm}",
                "submission": _sub_path(nm),
                "benchmark": stat_bench,
                "trials": trials,
                "batch_size": 4,
                "workers": 4,
                "device": f"cuda:{i}",
                "out_dir": str(out_root / "hpo_stationary_breakout" / nm),
            }
            for i, nm in enumerate(("rainbow_buf_2k", "rainbow_buf_50k", "rainbow_buf_1m"))
        ])
    return 0


def _cmd_eval_core(out_root: Path, num_gpus: int) -> int:
    bp_sched = _load_schedule("breakout_pong")
    sb_sched = _load_schedule("stationary_breakout")
    jobs: list[dict[str, Any]] = []

    # 1. breakout_pong_tuned (9 x 5 seeds)
    for name, bsz in ALL_SUBS:
        hp = _load_tuned_hp(out_root, name, stationary=False)
        for seed in (100, 101, 102, 103, 104):
            jobs.append(_make_job(
                submission=_sub_path(name),
                name=name,
                label=f"bp_tuned/{name}",
                schedule=bp_sched,
                seed=seed,
                hparams=hp,
                out_path=out_root / "breakout_pong_tuned" / name / f"seed_{seed}.json",
                buf_size=bsz,
            ))

    # 2. breakout_pong_fixed_hp (9 x 3 seeds)
    for name, bsz in ALL_SUBS:
        for seed in (100, 101, 102):
            jobs.append(_make_job(
                submission=_sub_path(name),
                name=name,
                label=f"bp_fixed/{name}",
                schedule=bp_sched,
                seed=seed,
                hparams=CANONICAL_RAINBOW_HP,
                out_path=out_root / "breakout_pong_fixed_hp" / name / f"seed_{seed}.json",
                buf_size=bsz,
            ))

    # 3. stationary_breakout (continual HPs, 9 x 3 seeds)
    for name, bsz in ALL_SUBS:
        hp = _load_tuned_hp(out_root, name, stationary=False)
        for seed in (100, 101, 102):
            jobs.append(_make_job(
                submission=_sub_path(name),
                name=name,
                label=f"stat_brk/{name}",
                schedule=sb_sched,
                seed=seed,
                hparams=hp,
                out_path=out_root / "stationary_breakout" / name / f"seed_{seed}.json",
                buf_size=bsz,
            ))

    # 4. stationary_breakout_tuned (stationary HPs, 4 anchors x 3 seeds)
    for name in STAT_ANCHOR_SUBS:
        bsz = BUF_BY_NAME[name]
        hp = _load_tuned_hp(out_root, name, stationary=True)
        for seed in (100, 101, 102):
            jobs.append(_make_job(
                submission=_sub_path(name),
                name=name,
                label=f"stat_brk_tuned/{name}",
                schedule=sb_sched,
                seed=seed,
                hparams=hp,
                out_path=out_root / "stationary_breakout_tuned" / name / f"seed_{seed}.json",
                buf_size=bsz,
            ))

    _run_vram_aware_pool(jobs, num_gpus=num_gpus)
    return 0


def _cmd_eval_suite(out_root: Path, num_gpus: int, only_bench: str | None = None) -> int:
    all_names = [n for n, _ in ALL_SUBS]
    benches: list[tuple[str, str, list[str], dict[str, Any] | None]] = [
        ("stationary_breakout_fixed_hp", "stationary_breakout", all_names, CANONICAL_RAINBOW_HP),
        ("stationary_ms_pacman", "stationary_ms_pacman", all_names, None),
        ("stationary_ms_pacman_fixed_hp", "stationary_ms_pacman", all_names, CANONICAL_RAINBOW_HP),
        ("sticky_breakout", "sticky_breakout", all_names, None),
        ("delayed_breakout", "delayed_breakout", all_names, None),
        ("reconfig_breakout", "reconfig_breakout", all_names, None),
        ("procedural_gen", "procedural_gen", all_names, None),
        ("atari_4g", "atari_4g", all_names, None),
        ("breakout_pong_loop", "breakout_pong_loop", LOOP_SUBS, None),
        ("atari_17g", "atari_17g", G17_SUBS, None),
    ]
    if only_bench:
        wanted = {x.strip() for x in only_bench.split(",") if x.strip()}
        benches = [b for b in benches if b[0] in wanted]

    jobs: list[dict[str, Any]] = []
    for out_tag, sched_name, sub_names, fixed_hp in benches:
        sched = _load_schedule(sched_name)
        for name in sub_names:
            bsz = BUF_BY_NAME[name]
            hp = dict(fixed_hp) if fixed_hp is not None else _load_tuned_hp(out_root, name, stationary=False)
            for seed in (100, 101, 102):
                jobs.append(_make_job(
                    submission=_sub_path(name),
                    name=name,
                    label=f"{out_tag}/{name}",
                    schedule=sched,
                    seed=seed,
                    hparams=hp,
                    out_path=out_root / out_tag / name / f"seed_{seed}.json",
                    buf_size=bsz,
                ))

    _run_vram_aware_pool(jobs, num_gpus=num_gpus)
    return 0


def _cmd_ablations(out_root: Path, num_gpus: int) -> int:
    bp_sched = _load_schedule("breakout_pong")
    sb_sched = _load_schedule("stationary_breakout")
    a4_sched = _load_schedule("atari_4g")
    clear_hp_base = load_hparams_json(ROOT / "submissions" / "tuned" / "breakout_pong" / "rainbow_clear.json")
    jobs: list[dict[str, Any]] = []

    # 1. N-step off-policy bias isolation: {50k, 1m, 5m, 10m} x n_step in {1, 3, 5}
    for name in NSTEP_SUBS:
        bsz = BUF_BY_NAME[name]
        base_hp = _load_tuned_hp(out_root, name, stationary=False)
        for n_step in (1, 3, 5):
            hp = {**base_hp, "n_step": n_step}
            tag = f"{name}_n{n_step}"
            for btag, sched in (("breakout_pong", bp_sched), ("stationary_breakout", sb_sched)):
                for seed in (100, 101, 102):
                    jobs.append(_make_job(
                        submission=_sub_path(name),
                        name=tag,
                        label=f"nstep_{btag}/{tag}",
                        schedule=sched,
                        seed=seed,
                        hparams=hp,
                        out_path=out_root / "ablation_nstep" / btag / tag / f"seed_{seed}.json",
                        buf_size=bsz,
                    ))

    # 2. 2D (B, RR) stationary scaling & dormancy grid: {2k, 50k, 1m, 10m} x rr_level in {-2, 0, 2}
    for name in RR_BUF_SUBS:
        bsz = BUF_BY_NAME[name]
        for rr_lv in (-2, 0, 2):
            hp = {**RR_GRID_BASE_HP, "rr_level": rr_lv}
            tag = f"{name}_rr{rr_lv}"
            for seed in (100, 101, 102):
                jobs.append(_make_job(
                    submission=_sub_path(name),
                    name=tag,
                    label=f"rr_x_buf/{tag}",
                    schedule=sb_sched,
                    seed=seed,
                    hparams=hp,
                    out_path=out_root / "ablation_rr_x_buf" / tag / f"seed_{seed}.json",
                    buf_size=bsz,
                ))

    # 3. Matched-capacity pure FIFO vs hybrid FIFO+Reservoir (rainbow_clear)
    # Capacities: 100k (50k+50k), 1M (500k+500k), 5M (2.5M+2.5M), 10M (5M+5M)
    matched_caps: list[tuple[str, int, str]] = [
        ("100k", 100_000, "rainbow_buf_50k"),   # nearest tuned HP for fifo control
        ("1m", 1_000_000, "rainbow_buf_1m"),
        ("5m", 5_000_000, "rainbow_buf_5m"),
        ("10m", 10_000_000, "rainbow_buf_10m"),
    ]
    for cap_lbl, total_cap, ref_sub in matched_caps:
        half_cap = total_cap // 2
        fifo_base_hp = {**_load_tuned_hp(out_root, ref_sub, stationary=False), "buffer_size": total_cap}
        clear_hp = {**clear_hp_base, "buffer_size": half_cap, "reservoir_size": half_cap}
        for btag, sched in (("breakout_pong", bp_sched), ("atari_4g", a4_sched)):
            for seed in (100, 101, 102):
                jobs.append(_make_job(
                    submission=_sub_path(ref_sub),
                    name=f"fifo_{cap_lbl}",
                    label=f"fvc_{btag}/fifo_{cap_lbl}",
                    schedule=sched,
                    seed=seed,
                    hparams=fifo_base_hp,
                    out_path=out_root / "ablation_fifo_vs_clear" / btag / f"fifo_{cap_lbl}" / f"seed_{seed}.json",
                    buf_size=total_cap,
                    is_clear=False,
                ))
                jobs.append(_make_job(
                    submission=str(ROOT / "submissions" / "rainbow_clear.py"),
                    name=f"clear_{cap_lbl}",
                    label=f"fvc_{btag}/clear_{cap_lbl}",
                    schedule=sched,
                    seed=seed,
                    hparams=clear_hp,
                    out_path=out_root / "ablation_fifo_vs_clear" / btag / f"clear_{cap_lbl}" / f"seed_{seed}.json",
                    buf_size=total_cap,
                    is_clear=True,
                ))

    _run_vram_aware_pool(jobs, num_gpus=num_gpus)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Vast.ai driver for Rainbow replay-buffer scaling laws")
    ap.add_argument(
        "--stage",
        required=True,
        choices=["smoke", "hpo_wave1", "hpo_wave2", "eval_core", "eval_suite", "ablations"],
    )
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--num-gpus", type=int, default=0, help="0 = auto-detect via torch.cuda.device_count()")
    ap.add_argument("--trials", type=int, default=16)
    ap.add_argument("--benchmarks", default=None, help="Optional comma-separated subset for eval_suite")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    if args.num_gpus > 0:
        num_gpus = args.num_gpus
    else:
        import torch

        num_gpus = max(1, int(torch.cuda.device_count()))
    print(f"[campaign] stage={args.stage} num_gpus={num_gpus} out_root={out_root}", flush=True)

    # Sanity-check imports early
    _ = load_submission(_sub_path("rainbow_buf_2k"))

    if args.stage == "smoke":
        return _cmd_smoke(out_root)
    if args.stage == "hpo_wave1":
        return _cmd_hpo_wave1(out_root, num_gpus, args.trials)
    if args.stage == "hpo_wave2":
        return _cmd_hpo_wave2(out_root, num_gpus, args.trials)
    if args.stage == "eval_core":
        return _cmd_eval_core(out_root, num_gpus)
    if args.stage == "eval_suite":
        return _cmd_eval_suite(out_root, num_gpus, args.benchmarks)
    if args.stage == "ablations":
        return _cmd_ablations(out_root, num_gpus)
    raise ValueError(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    raise SystemExit(main())
