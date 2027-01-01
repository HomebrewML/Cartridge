#!/usr/bin/env python3
"""Resumable Phase 2 Vast.ai campaign driver for mega-scale Rainbow replay-buffer scaling laws (up to 40M / 160M frames)."""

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
DEFAULT_OUT_ROOT = ROOT / "results" / "rainbow_replay_scaling_v2"

MEGA_SUBS: list[tuple[str, int]] = [
    ("rainbow_buf_50k", 50_000),
    ("rainbow_buf_250k", 250_000),
    ("rainbow_buf_1m", 1_000_000),
    ("rainbow_buf_5m", 5_000_000),
    ("rainbow_buf_10m", 10_000_000),
    ("rainbow_buf_20m", 20_000_000),
    ("rainbow_buf_40m", 40_000_000),
]
BUF_BY_NAME: dict[str, int] = dict(MEGA_SUBS)

G8_HPO_SUBS = ["rainbow_buf_50k", "rainbow_buf_1m", "rainbow_buf_10m", "rainbow_buf_20m", "rainbow_buf_40m"]
G16_HPO_SUBS = ["rainbow_buf_1m", "rainbow_buf_20m", "rainbow_buf_40m"]
FIXED_HP_SUBS = ["rainbow_buf_50k", "rainbow_buf_1m", "rainbow_buf_10m", "rainbow_buf_20m", "rainbow_buf_40m"]

CANONICAL_RAINBOW_HP: dict[str, Any] = {
    "lr": 0.0008,
    "tau": 0.0062910633581967825,
    "eps_end": 0.028032119458662207,
    "grad_steps": 2,
    "n_step": 2,
}


def _detect_gpu_vram_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 24.0
    props = torch.cuda.get_device_properties(0)
    return float(props.total_memory) / (1024.0**3)


def _vram_est_gb(
    buf_size: int,
    *,
    is_clear: bool = False,
    width_mult: float = 1.0,
    batch_size: int = 256,
) -> float:
    base = 1.6 + (0.6 if float(width_mult) > 1.5 else 0.0) + (0.4 if int(batch_size) >= 512 else 0.0)
    per_entry = 750.0 if is_clear else 630.0
    return base + (float(buf_size) * per_entry) / (1024.0**3)


def _slot_weight(vram_gb: float, max_vram_gb: float) -> float:
    return max(0.25, float(vram_gb) / max(1.0, float(max_vram_gb)))


def _max_workers_per_gpu(vram_gb: float, max_vram_gb: float) -> int:
    return max(1, min(4, int(float(max_vram_gb) // max(0.1, float(vram_gb)))))


def _sub_path(name: str) -> str:
    return str(SUB_DIR / f"{name}.py")


def _load_schedule(name: str) -> Schedule:
    local = SCHED_DIR / f"{name}.json"
    if local.is_file():
        return Schedule.load(local)
    return Schedule.load(name)


def _load_tuned_hp(out_root: Path, suite: str, sub_name: str) -> dict[str, Any]:
    cand = out_root / suite / sub_name / "best_hparams.json"
    if not cand.is_file():
        raise FileNotFoundError(f"Missing tuned hparams: {cand}")
    return load_hparams_json(cand)


def _run_vram_aware_pool(jobs: list[dict[str, Any]], *, num_gpus: int, max_vram_gb: float) -> None:
    """Execute independent jobs across GPUs respecting LPT ordering, slot weights, and VRAM budgets."""
    pending = [j for j in jobs if not (j.get("resume", True) and Path(j["out_path"]).is_file())]
    if not pending:
        print("[pool] All jobs already complete; skipping.", flush=True)
        return
    pending.sort(
        key=lambda j: (float(j["slot_weight"]), float(estimate_job_cost(j))),
        reverse=True,
    )
    print(
        f"[pool] Dispatching {len(pending)}/{len(jobs)} jobs across {num_gpus} GPU(s) (max_vram={max_vram_gb:.1f}GB/GPU)",
        flush=True,
    )

    devices = [f"cuda:{i}" for i in range(num_gpus)]
    used_slots: dict[str, float] = {d: 0.0 for d in devices}
    used_vram: dict[str, float] = {d: 0.0 for d in devices}
    used_count: dict[str, int] = {d: 0 for d in devices}
    active: list[tuple[subprocess.Popen[bytes], Any, Path, str, str, float, float, float]] = []
    done_count = 0
    total_count = len(pending)
    t_pool_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="cartridge_replay_v2_") as tdir:
        jid = 0
        try:
            while pending or active:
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
                    env["OMP_NUM_THREADS"] = "1"
                    env["MKL_NUM_THREADS"] = "1"
                    env["OPENBLAS_NUM_THREADS"] = "1"
                    env["NUMEXPR_NUM_THREADS"] = "1"
                    env["VECLIB_MAXIMUM_THREADS"] = "1"
                    env.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(tempfile.gettempdir(), "cartridge_inductor_cache"))
                    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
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
    max_vram_gb: float,
    is_clear: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    width_mult = float(hparams.get("width_mult", 1.0))
    batch_size = int(hparams.get("batch_size", 256))
    vg = _vram_est_gb(buf_size, is_clear=is_clear, width_mult=width_mult, batch_size=batch_size)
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
        "slot_weight": _slot_weight(vg, max_vram_gb),
        "vram_gb": vg,
        "resume": resume,
    }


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
        env = os.environ.copy()
        if "cuda_visible" in t:
            env["CUDA_VISIBLE_DEVICES"] = str(t["cuda_visible"])
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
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
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(tempfile.gettempdir(), "cartridge_inductor_cache"))
        env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        print(f"[tune-start] {t['label']} (vis={env.get('CUDA_VISIBLE_DEVICES', 'all')}) -> {' '.join(cmd)}", flush=True)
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


def _cmd_smoke(out_root: Path) -> int:
    import torch

    out_root.mkdir(parents=True, exist_ok=True)
    sched = Schedule.from_games(["ms_pacman", "space_invaders"], rounds=1, steps=25_000, eval_every=25_000, eval_episodes=8, num_envs=256)
    cases: list[tuple[str, str, dict[str, Any]]] = [
        ("rainbow_buf_10m_default", _sub_path("rainbow_buf_10m"), {"rr_level": 0, "n_step": 3}),
        ("rainbow_buf_20m_default", _sub_path("rainbow_buf_20m"), {"rr_level": 0, "n_step": 3}),
        ("rainbow_buf_40m_default", _sub_path("rainbow_buf_40m"), {"rr_level": 0, "n_step": 3}),
        (
            "rainbow_buf_40m_w2_rec50_bs512_rr3",
            _sub_path("rainbow_buf_40m"),
            {"rr_level": 3, "n_step": 3, "width_mult": 2.0, "recent_frac": 0.5, "recent_window": 250_000, "batch_size": 512},
        ),
        (
            "rainbow_clear_40m",
            str(ROOT / "submissions" / "rainbow_clear.py"),
            {"buffer_size": 20_000_000, "reservoir_size": 20_000_000, "grad_steps": 1, "n_step": 3},
        ),
    ]
    results: dict[str, Any] = {
        "_gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "_gpu_vram_gb": round(_detect_gpu_vram_gb(), 2),
    }
    for label, sub_path, hp in cases:
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        t0 = time.perf_counter()
        tr = run_once(
            sub_path,
            sched,
            seed=777,
            hparams=hp,
            config=RunConfig(device="cuda:0", workers=1, num_threads=1),
            out_path=out_root / f"smoke_v2_{label}.json",
        )
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated(0) / (1024.0**3)
        last_diag = tr.eval_points[-1].diagnostics
        all_finite = all(math.isfinite(float(v)) for v in last_diag.values())
        entry = {
            "wall_s": round(dt, 2),
            "sps": round(tr.sps, 1),
            "peak_vram_gb": round(peak_gb, 3),
            "all_diag_finite": all_finite,
            "n_diag_keys": len(last_diag),
            "buffer_size": last_diag.get("buffer_size"),
            "sample_age_steps": last_diag.get("sample_age_steps"),
            "effective_rr": last_diag.get("effective_rr"),
            "dormant_frac": last_diag.get("dormant_frac"),
            "conv_dormant_frac": last_diag.get("conv_dormant_frac"),
            "feature_rank": last_diag.get("feature_rank"),
        }
        results[label] = entry
        print(f"[smoke-v2] {label}: {json.dumps(entry)}", flush=True)
    (out_root / "smoke_v2_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


def _single_gpu_tune_task(label: str, sub_name: str, bench: str, gpu_idx: int, trials: int, max_vram_gb: float, out_dir: Path) -> dict[str, Any]:
    vg = _vram_est_gb(BUF_BY_NAME[sub_name])
    w = _max_workers_per_gpu(vg, max_vram_gb)
    return {
        "label": label,
        "submission": _sub_path(sub_name),
        "benchmark": bench,
        "trials": trials,
        "batch_size": w,
        "workers": w,
        "cuda_visible": str(gpu_idx),
        "device": "cuda:0",
        "out_dir": str(out_dir),
    }


def _multi_gpu_tune_task(label: str, sub_name: str, bench: str, gpu_indices: list[int], trials: int, max_vram_gb: float, out_dir: Path) -> dict[str, Any]:
    vg = _vram_est_gb(BUF_BY_NAME[sub_name])
    per_gpu = _max_workers_per_gpu(vg, max_vram_gb)
    w = max(1, min(4, per_gpu * len(gpu_indices)))
    dev = ",".join(f"cuda:{i}" for i in range(len(gpu_indices)))
    return {
        "label": label,
        "submission": _sub_path(sub_name),
        "benchmark": bench,
        "trials": trials,
        "batch_size": w,
        "workers": w,
        "cuda_visible": ",".join(str(i) for i in gpu_indices),
        "device": dev,
        "out_dir": str(out_dir),
    }


def _cmd_hpo_4g(out_root: Path, num_gpus: int, trials: int, max_vram_gb: float) -> int:
    bench = str(SCHED_DIR / "atari_4g_hard_r2.json")
    names = [n for n, _ in MEGA_SUBS]
    if num_gpus >= 8:
        tasks = [
            _single_gpu_tune_task(f"4g_{n}", n, bench, i, trials, max_vram_gb, out_root / "hpo_4g_hard" / n)
            for i, n in enumerate(names[:6])
        ]
        tasks.append(
            _multi_gpu_tune_task("4g_rainbow_buf_40m", "rainbow_buf_40m", bench, [6, 7], trials, max_vram_gb, out_root / "hpo_4g_hard" / "rainbow_buf_40m")
        )
        _run_tune_procs(tasks)
    else:
        for start in range(0, len(names), num_gpus):
            chunk = names[start : start + num_gpus]
            tasks = [
                _single_gpu_tune_task(f"4g_{n}", n, bench, i, trials, max_vram_gb, out_root / "hpo_4g_hard" / n)
                for i, n in enumerate(chunk)
            ]
            _run_tune_procs(tasks)
    return 0


def _cmd_hpo_8g_16g(out_root: Path, num_gpus: int, trials: int, max_vram_gb: float) -> int:
    bench_8g = str(SCHED_DIR / "atari_8g_r1.json")
    bench_16g = str(SCHED_DIR / "atari_16g_r1_5m.json")
    specs: list[tuple[str, str, str, Path]] = [
        (f"8g_{n}", n, bench_8g, out_root / "hpo_8g" / n) for n in G8_HPO_SUBS
    ] + [
        (f"16g_{n}", n, bench_16g, out_root / "hpo_16g" / n) for n in G16_HPO_SUBS
    ]
    w_40m = _max_workers_per_gpu(_vram_est_gb(40_000_000), max_vram_gb)
    if num_gpus >= 8 and w_40m >= 2:
        # 72 GB class GPU: all 8 tasks run simultaneously (1 GPU each, 2+ workers each)
        tasks = [
            _single_gpu_tune_task(lbl, sub_name, bench, i, trials, max_vram_gb, od)
            for i, (lbl, sub_name, bench, od) in enumerate(specs)
        ]
        _run_tune_procs(tasks)
    elif num_gpus >= 8:
        # 48 GB class GPU: run 40m tasks with 2 GPUs each across 2 balanced waves
        wave1 = specs[:5]  # 50k, 1m, 10m, 20m, 40m (8g)
        wave2 = specs[5:]  # 1m, 20m, 40m (16g)
        t1 = [
            _single_gpu_tune_task(lbl, sn, b, i, trials, max_vram_gb, od)
            for i, (lbl, sn, b, od) in enumerate(wave1[:4])
        ]
        t1.append(_multi_gpu_tune_task(wave1[4][0], wave1[4][1], wave1[4][2], [4, 5, 6, 7], trials, max_vram_gb, wave1[4][3]))
        _run_tune_procs(t1)
        t2 = [
            _single_gpu_tune_task(wave2[0][0], wave2[0][1], wave2[0][2], 0, trials, max_vram_gb, wave2[0][3]),
            _multi_gpu_tune_task(wave2[1][0], wave2[1][1], wave2[1][2], [1, 2], trials, max_vram_gb, wave2[1][3]),
            _multi_gpu_tune_task(wave2[2][0], wave2[2][1], wave2[2][2], [3, 4, 5, 6], trials, max_vram_gb, wave2[2][3]),
        ]
        _run_tune_procs(t2)
    else:
        for start in range(0, len(specs), num_gpus):
            chunk = specs[start : start + num_gpus]
            tasks = [
                _single_gpu_tune_task(lbl, sn, b, i, trials, max_vram_gb, od)
                for i, (lbl, sn, b, od) in enumerate(chunk)
            ]
            _run_tune_procs(tasks)
    return 0


def _cmd_eval_mega(out_root: Path, num_gpus: int, max_vram_gb: float) -> int:
    jobs: list[dict[str, Any]] = []
    seeds = (100, 101, 102)

    # 1. Primary 7-point scaling curves using hpo_4g_hard HPs on all 4 schedules (7 x 3 x 4 = 84)
    for bench in ("atari_4g_r4", "atari_8g_r2", "atari_16g_r2", "atari_16g_r1_10m"):
        sched = _load_schedule(bench)
        for name, bsz in MEGA_SUBS:
            hp = _load_tuned_hp(out_root, "hpo_4g_hard", name)
            for seed in seeds:
                jobs.append(_make_job(
                    submission=_sub_path(name),
                    name=name,
                    label=f"{bench}/{name}",
                    schedule=sched,
                    seed=seed,
                    hparams=hp,
                    out_path=out_root / bench / name / f"seed_{seed}.json",
                    buf_size=bsz,
                    max_vram_gb=max_vram_gb,
                ))

    # 2. Native K-tuned comparisons: atari_8g_r2_native_hp (5 x 3 = 15)
    sched_8g = _load_schedule("atari_8g_r2")
    for name in G8_HPO_SUBS:
        bsz = BUF_BY_NAME[name]
        hp = _load_tuned_hp(out_root, "hpo_8g", name)
        for seed in seeds:
            jobs.append(_make_job(
                submission=_sub_path(name),
                name=name,
                label=f"atari_8g_r2_native_hp/{name}",
                schedule=sched_8g,
                seed=seed,
                hparams=hp,
                out_path=out_root / "atari_8g_r2_native_hp" / name / f"seed_{seed}.json",
                buf_size=bsz,
                max_vram_gb=max_vram_gb,
            ))

    # 3. Native K-tuned comparisons: atari_16g_r2_native_hp & atari_16g_r1_10m_native_hp (3 x 3 x 2 = 18)
    for out_tag, bench in (
        ("atari_16g_r2_native_hp", "atari_16g_r2"),
        ("atari_16g_r1_10m_native_hp", "atari_16g_r1_10m"),
    ):
        sched = _load_schedule(bench)
        for name in G16_HPO_SUBS:
            bsz = BUF_BY_NAME[name]
            hp = _load_tuned_hp(out_root, "hpo_16g", name)
            for seed in seeds:
                jobs.append(_make_job(
                    submission=_sub_path(name),
                    name=name,
                    label=f"{out_tag}/{name}",
                    schedule=sched,
                    seed=seed,
                    hparams=hp,
                    out_path=out_root / out_tag / name / f"seed_{seed}.json",
                    buf_size=bsz,
                    max_vram_gb=max_vram_gb,
                ))

    # 4. Fixed-HP controls (CANONICAL_RAINBOW_HP): atari_4g_r4_fixed_hp & atari_8g_r2_fixed_hp (5 x 3 x 2 = 30)
    for out_tag, bench in (
        ("atari_4g_r4_fixed_hp", "atari_4g_r4"),
        ("atari_8g_r2_fixed_hp", "atari_8g_r2"),
    ):
        sched = _load_schedule(bench)
        for name in FIXED_HP_SUBS:
            bsz = BUF_BY_NAME[name]
            for seed in seeds:
                jobs.append(_make_job(
                    submission=_sub_path(name),
                    name=name,
                    label=f"{out_tag}/{name}",
                    schedule=sched,
                    seed=seed,
                    hparams=CANONICAL_RAINBOW_HP,
                    out_path=out_root / out_tag / name / f"seed_{seed}.json",
                    buf_size=bsz,
                    max_vram_gb=max_vram_gb,
                ))

    _run_vram_aware_pool(jobs, num_gpus=num_gpus, max_vram_gb=max_vram_gb)
    return 0


def _cmd_ablations_mega(out_root: Path, num_gpus: int, max_vram_gb: float) -> int:
    sched_4g = _load_schedule("atari_4g_r4")
    sched_8g = _load_schedule("atari_8g_r2")
    sched_16g = _load_schedule("atari_16g_r2")
    clear_hp_base = load_hparams_json(ROOT / "submissions" / "tuned" / "breakout_pong" / "rainbow_clear.json")
    seeds = (100, 101, 102)
    jobs: list[dict[str, Any]] = []

    def _hp_16g_or_4g(sub_name: str) -> dict[str, Any]:
        suite = "hpo_16g" if sub_name in G16_HPO_SUBS else "hpo_4g_hard"
        return _load_tuned_hp(out_root, suite, sub_name)

    # Ablation A: Network Capacity x Buffer Size (width_mult=2.0 -> ~1.42M params)
    for name in ("rainbow_buf_1m", "rainbow_buf_10m", "rainbow_buf_20m", "rainbow_buf_40m"):
        bsz = BUF_BY_NAME[name]
        hp8 = {**_load_tuned_hp(out_root, "hpo_8g", name), "width_mult": 2.0}
        hp16 = {**_hp_16g_or_4g(name), "width_mult": 2.0}
        for seed in seeds:
            jobs.append(_make_job(
                submission=_sub_path(name),
                name=f"{name}_w2",
                label=f"w2_8g/{name}",
                schedule=sched_8g,
                seed=seed,
                hparams=hp8,
                out_path=out_root / "ablation_width2x" / "atari_8g_r2" / name / f"seed_{seed}.json",
                buf_size=bsz,
                max_vram_gb=max_vram_gb,
            ))
            jobs.append(_make_job(
                submission=_sub_path(name),
                name=f"{name}_w2",
                label=f"w2_16g/{name}",
                schedule=sched_16g,
                seed=seed,
                hparams=hp16,
                out_path=out_root / "ablation_width2x" / "atari_16g_r2" / name / f"seed_{seed}.json",
                buf_size=bsz,
                max_vram_gb=max_vram_gb,
            ))
    for name in ("rainbow_buf_10m", "rainbow_buf_40m"):
        bsz = BUF_BY_NAME[name]
        hp4 = {**_load_tuned_hp(out_root, "hpo_4g_hard", name), "width_mult": 2.0}
        for seed in seeds:
            jobs.append(_make_job(
                submission=_sub_path(name),
                name=f"{name}_w2",
                label=f"w2_4g/{name}",
                schedule=sched_4g,
                seed=seed,
                hparams=hp4,
                out_path=out_root / "ablation_width2x" / "atari_4g_r4" / name / f"seed_{seed}.json",
                buf_size=bsz,
                max_vram_gb=max_vram_gb,
            ))

    # Ablation B: Matched-capacity rainbow_clear (B/2 + B/2) vs pure FIFO (in eval_mega) at 1M, 10M, 20M, 40M
    for cap_lbl, total_cap in (("1m", 1_000_000), ("10m", 10_000_000), ("20m", 20_000_000), ("40m", 40_000_000)):
        half_cap = total_cap // 2
        clear_hp = {**clear_hp_base, "buffer_size": half_cap, "reservoir_size": half_cap}
        for btag, sched in (("atari_4g_r4", sched_4g), ("atari_8g_r2", sched_8g), ("atari_16g_r2", sched_16g)):
            for seed in seeds:
                jobs.append(_make_job(
                    submission=str(ROOT / "submissions" / "rainbow_clear.py"),
                    name=f"clear_{cap_lbl}",
                    label=f"clear_{btag}/{cap_lbl}",
                    schedule=sched,
                    seed=seed,
                    hparams=clear_hp,
                    out_path=out_root / "ablation_fifo_vs_clear_mega" / btag / f"clear_{cap_lbl}" / f"seed_{seed}.json",
                    buf_size=total_cap,
                    max_vram_gb=max_vram_gb,
                    is_clear=True,
                ))

    # Ablation C: 1/K dilution & stale-cycle rescues
    # C1. rr8 (rr_level=3 -> RR=8.0) on atari_16g_r2 at {20m, 40m}
    for name in ("rainbow_buf_20m", "rainbow_buf_40m"):
        bsz = BUF_BY_NAME[name]
        hp = {**_load_tuned_hp(out_root, "hpo_16g", name), "rr_level": 3}
        for seed in seeds:
            jobs.append(_make_job(
                submission=_sub_path(name),
                name=f"{name}_rr8",
                label=f"rr8_16g/{name}",
                schedule=sched_16g,
                seed=seed,
                hparams=hp,
                out_path=out_root / "ablation_dilution_rescue" / "rr8" / "atari_16g_r2" / name / f"seed_{seed}.json",
                buf_size=bsz,
                max_vram_gb=max_vram_gb,
            ))

    # C2. bs512 (batch_size=512) on atari_16g_r2 at {10m, 20m, 40m}
    for name in ("rainbow_buf_10m", "rainbow_buf_20m", "rainbow_buf_40m"):
        bsz = BUF_BY_NAME[name]
        hp = {**_hp_16g_or_4g(name), "batch_size": 512}
        for seed in seeds:
            jobs.append(_make_job(
                submission=_sub_path(name),
                name=f"{name}_bs512",
                label=f"bs512_16g/{name}",
                schedule=sched_16g,
                seed=seed,
                hparams=hp,
                out_path=out_root / "ablation_dilution_rescue" / "bs512" / "atari_16g_r2" / name / f"seed_{seed}.json",
                buf_size=bsz,
                max_vram_gb=max_vram_gb,
            ))

    # C3. recency50 (recent_frac=0.5, recent_window=250_000) across 16g {10m,20m,40m}, 8g {10m,20m}, 4g {20m,40m}
    rec_cfg = {"recent_frac": 0.5, "recent_window": 250_000}
    for btag, sched, names, hp_fn in (
        ("atari_16g_r2", sched_16g, ("rainbow_buf_10m", "rainbow_buf_20m", "rainbow_buf_40m"), _hp_16g_or_4g),
        ("atari_8g_r2", sched_8g, ("rainbow_buf_10m", "rainbow_buf_20m"), lambda n: _load_tuned_hp(out_root, "hpo_8g", n)),
        ("atari_4g_r4", sched_4g, ("rainbow_buf_20m", "rainbow_buf_40m"), lambda n: _load_tuned_hp(out_root, "hpo_4g_hard", n)),
    ):
        for name in names:
            bsz = BUF_BY_NAME[name]
            hp = {**hp_fn(name), **rec_cfg}
            for seed in seeds:
                jobs.append(_make_job(
                    submission=_sub_path(name),
                    name=f"{name}_rec50",
                    label=f"rec50_{btag}/{name}",
                    schedule=sched,
                    seed=seed,
                    hparams=hp,
                    out_path=out_root / "ablation_dilution_rescue" / "recency50" / btag / name / f"seed_{seed}.json",
                    buf_size=bsz,
                    max_vram_gb=max_vram_gb,
                ))

    # C4. width2x_recency50 on atari_16g_r2 at {20m, 40m}
    for name in ("rainbow_buf_20m", "rainbow_buf_40m"):
        bsz = BUF_BY_NAME[name]
        hp = {**_load_tuned_hp(out_root, "hpo_16g", name), "width_mult": 2.0, **rec_cfg}
        for seed in seeds:
            jobs.append(_make_job(
                submission=_sub_path(name),
                name=f"{name}_w2_rec50",
                label=f"w2rec50_16g/{name}",
                schedule=sched_16g,
                seed=seed,
                hparams=hp,
                out_path=out_root / "ablation_dilution_rescue" / "width2x_recency50" / "atari_16g_r2" / name / f"seed_{seed}.json",
                buf_size=bsz,
                max_vram_gb=max_vram_gb,
            ))

    _run_vram_aware_pool(jobs, num_gpus=num_gpus, max_vram_gb=max_vram_gb)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 2 Vast.ai driver for mega-scale Rainbow replay-buffer scaling laws")
    ap.add_argument(
        "--stage",
        required=True,
        choices=["smoke", "hpo_4g", "hpo_8g_16g", "eval_mega", "ablations_mega"],
    )
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--num-gpus", type=int, default=0, help="0 = auto-detect via torch.cuda.device_count()")
    ap.add_argument("--max-vram-gb", type=float, default=0.0, help="0 = auto-detect 86% of GPU VRAM")
    ap.add_argument("--trials", type=int, default=16)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    import torch

    num_gpus = args.num_gpus if args.num_gpus > 0 else max(1, int(torch.cuda.device_count()))
    gpu_vram_gb = _detect_gpu_vram_gb()
    max_vram_gb = args.max_vram_gb if args.max_vram_gb > 0 else gpu_vram_gb * 0.86
    print(
        f"[campaign-v2] stage={args.stage} num_gpus={num_gpus} gpu_vram={gpu_vram_gb:.1f}GB "
        f"max_vram={max_vram_gb:.1f}GB out_root={out_root}",
        flush=True,
    )

    _ = load_submission(_sub_path("rainbow_buf_40m"))

    if args.stage == "smoke":
        return _cmd_smoke(out_root)
    if args.stage == "hpo_4g":
        return _cmd_hpo_4g(out_root, num_gpus, args.trials, max_vram_gb)
    if args.stage == "hpo_8g_16g":
        return _cmd_hpo_8g_16g(out_root, num_gpus, args.trials, max_vram_gb)
    if args.stage == "eval_mega":
        return _cmd_eval_mega(out_root, num_gpus, max_vram_gb)
    if args.stage == "ablations_mega":
        return _cmd_ablations_mega(out_root, num_gpus, max_vram_gb)
    raise ValueError(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    raise SystemExit(main())
