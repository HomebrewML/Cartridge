"""Continuous-stream benchmark runner with unbiased evaluation and multi-GPU dispatch."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cartridge.agent import Agent, EnvSpec, LoadedSubmission, load_submission
from cartridge.env import NUM_ACTIONS, AtariCEnv
from cartridge.metrics import EvalPoint, PhaseRecord, RunTrace
from cartridge.schedule import Phase, Schedule


@dataclass
class RunConfig:
    """Execution settings for `run_once` and `run_benchmark`."""

    device: str = "cpu"
    workers: int = 1
    num_threads: int = 1
    eval_episodes: int | None = None
    eval_every: int | None = None
    num_envs: int | None = None
    save_checkpoints: bool = False
    resume: bool = True


def _safe_dir_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "submission"


def _evaluate_phase(
    agent: Agent,
    eval_env: AtariCEnv,
    phase: Phase,
    *,
    eval_episodes: int,
    seed: int,
) -> float:
    """Run an unbiased frozen-policy rollout using per-env episode quotas."""
    n_envs = eval_env.num_envs_int
    eval_env.configure(
        obs_mode=phase.obs_mode,
        reward_mode="dense",
        sticky=phase.sticky,
        variant_id=phase.variant_id,
        speed_scale=phase.speed_scale,
        seed_pool_size=phase.seed_pool_size,
    )
    obs = eval_env.switch_game(phase.game, seed=seed)

    base_q, rem = divmod(eval_episodes, n_envs)
    quotas = np.full(n_envs, base_q, dtype=np.int32)
    quotas[:rem] += 1
    counts = np.zeros(n_envs, dtype=np.int32)
    returns: list[float] = []

    rewards = np.zeros(n_envs, dtype=np.float32)
    dones = np.full(n_envs, 2, dtype=np.int32)
    max_ticks = max(phase.max_episode_steps + 200, 3000) * (max(1, base_q) + 2)

    for _ in range(max_ticks):
        actions = agent.act(obs, rewards, dones, eval_mode=True)
        eval_env.step(actions)
        obs = eval_env.observations
        rewards = eval_env.rewards
        dones = eval_env.boundaries

        finished = np.nonzero((dones >= 2) & (counts < quotas))[0]
        if finished.size > 0:
            for idx in finished:
                returns.append(float(eval_env.ep_scores[idx]))
                counts[idx] += 1
            if int(np.sum(counts)) >= eval_episodes:
                break

    if not returns:
        return float("nan")
    return float(np.mean(returns[:eval_episodes]))


def _evaluate_all(
    agent: Agent,
    eval_env: AtariCEnv,
    schedule: Schedule,
    *,
    step: int,
    frames: int,
    phase_idx: int,
    active_key: str,
    eval_episodes: int,
    seed: int,
    sample_obs: np.ndarray,
) -> EvalPoint:
    scores: dict[str, float] = {}
    for idx, target in enumerate(schedule.eval_games):
        eval_seed = int(seed) if target.seed_pool_size > 0 else ((seed * 1_000_003 + idx * 9_973 + 17) & 0x7FFFFFFF)
        scores[target.key] = _evaluate_phase(
            agent,
            eval_env,
            target,
            eval_episodes=eval_episodes,
            seed=eval_seed,
        )
    raw_diag = agent.diagnostics(sample_obs)
    diag = {str(k): float(v) for k, v in raw_diag.items() if math.isfinite(float(v))}
    return EvalPoint(
        step=int(step),
        frames=int(frames),
        phase_idx=int(phase_idx),
        active_key=active_key,
        scores=scores,
        diagnostics=diag,
    )


def run_once(
    submission: str | LoadedSubmission,
    schedule: Schedule | str | os.PathLike[str],
    *,
    seed: int = 100,
    hparams: dict[str, Any] | None = None,
    hparams_file: str | Path | None = None,
    name: str | None = None,
    config: RunConfig | None = None,
    out_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
) -> RunTrace:
    """Execute one seed of one submission on a boundary-free continuous `Schedule`."""
    sched = schedule if isinstance(schedule, Schedule) else Schedule.load(schedule)
    cfg = config if config is not None else RunConfig()
    loaded = (
        submission
        if isinstance(submission, LoadedSubmission)
        else load_submission(submission, hparams_file=hparams_file, extra_hparams=hparams, name=name)
    )
    eff_hp = dict(loaded.hparams)
    if isinstance(submission, LoadedSubmission) and hparams:
        eff_hp.update(hparams)

    num_envs = int(cfg.num_envs if cfg.num_envs is not None else sched.num_envs)
    eval_episodes = int(cfg.eval_episodes if cfg.eval_episodes is not None else sched.eval_episodes)
    eval_every = int(cfg.eval_every if cfg.eval_every is not None else sched.eval_every)
    p0 = sched.phases[0]

    env = AtariCEnv(
        game=p0.game,
        num_envs=num_envs,
        frameskip=p0.frameskip,
        frame_stack=sched.frame_stack,
        obs_mode=p0.obs_mode,
        reward_mode=p0.reward_mode,
        action_set="full",
        sticky=p0.sticky,
        seed_pool_size=p0.seed_pool_size,
        variant_id=p0.variant_id,
        speed_scale=p0.speed_scale,
        max_steps_without_reward=p0.max_steps_without_reward,
        max_episode_steps=p0.max_episode_steps,
        num_threads=cfg.num_threads,
        seed=seed,
    )
    eval_n = min(num_envs, min(64, eval_episodes)) if eval_episodes > 0 else 1
    ev0 = sched.eval_games[0]
    eval_env = AtariCEnv(
        game=ev0.game,
        num_envs=eval_n,
        frameskip=ev0.frameskip,
        frame_stack=sched.frame_stack,
        action_set="full",
        max_steps_without_reward=ev0.max_steps_without_reward,
        max_episode_steps=ev0.max_episode_steps,
        num_threads=cfg.num_threads,
        seed=seed + 10_000,
    )

    spec = EnvSpec(
        obs_shape=env.obs_shape,
        num_actions=NUM_ACTIONS,
        num_envs=num_envs,
        frame_stack=sched.frame_stack,
        frameskip=p0.frameskip,
        total_steps=sched.total_steps,
        seed=int(seed),
        device=cfg.device,
    )
    agent = loaded.cls(spec, **eff_hp)

    eval_points: list[EvalPoint] = []
    phase_records: list[PhaseRecord] = []
    global_step = 0
    global_frames = 0
    next_eval_step = eval_every if eval_every > 0 else 10**18
    t_run_start = time.perf_counter()

    try:
        obs, _ = env.reset(seed=seed)
        rewards = np.zeros(num_envs, dtype=np.float32)
        dones = np.full(num_envs, 2, dtype=np.int32)

        if eval_episodes > 0:
            eval_points.append(
                _evaluate_all(
                    agent,
                    eval_env,
                    sched,
                    step=0,
                    frames=0,
                    phase_idx=0,
                    active_key=p0.key,
                    eval_episodes=eval_episodes,
                    seed=seed,
                    sample_obs=obs[: min(32, num_envs)].copy(),
                )
            )

        for phase_idx, phase in enumerate(sched.phases):
            t_ph_start = time.perf_counter()
            start_step = global_step
            if phase_idx > 0:
                # Boundary-free stream switch: reconfigure and hot-swap env without telling the agent.
                env.configure(
                    obs_mode=phase.obs_mode,
                    reward_mode=phase.reward_mode,
                    sticky=phase.sticky,
                    variant_id=phase.variant_id,
                    speed_scale=phase.speed_scale,
                    seed_pool_size=phase.seed_pool_size,
                )
                ph_seed = (seed * 1_000_003 + phase_idx * 97_531 + 31) & 0x7FFFFFFF
                obs = env.switch_game(phase.game, seed=ph_seed)
                rewards = np.zeros(num_envs, dtype=np.float32)
                dones = np.full(num_envs, 3, dtype=np.int32)

            ep_returns: list[float] = []
            curve_pts: list[tuple[int, float]] = []
            curve_stride = max(num_envs, phase.steps // 20)
            next_curve = curve_stride
            ph_steps_done = 0

            while ph_steps_done < phase.steps:
                actions = agent.act(obs, rewards, dones, eval_mode=False)
                env.step(actions)
                obs = env.observations
                rewards = env.rewards
                dones = env.boundaries

                ph_steps_done += num_envs
                global_step += num_envs
                global_frames += num_envs * phase.frameskip

                done_mask = dones >= 2
                if np.any(done_mask):
                    ep_returns.extend(env.ep_scores[done_mask].tolist())

                if ph_steps_done >= next_curve and ep_returns:
                    win = ep_returns[-max(8, min(32, len(ep_returns))) :]
                    curve_pts.append((global_step, float(np.mean(win))))
                    next_curve += curve_stride

                # Continuous mid-phase evaluation (skip exact end-of-phase step; evaluated right below).
                if eval_episodes > 0 and global_step >= next_eval_step and ph_steps_done < phase.steps:
                    eval_points.append(
                        _evaluate_all(
                            agent,
                            eval_env,
                            sched,
                            step=global_step,
                            frames=global_frames,
                            phase_idx=phase_idx,
                            active_key=phase.key,
                            eval_episodes=eval_episodes,
                            seed=seed,
                            sample_obs=obs[: min(32, num_envs)].copy(),
                        )
                    )
                    while next_eval_step <= global_step:
                        next_eval_step += eval_every

            # Exact phase-end evaluation checkpoint (anchors Forgetting and Plasticity canaries).
            if eval_episodes > 0:
                eval_points.append(
                    _evaluate_all(
                        agent,
                        eval_env,
                        sched,
                        step=global_step,
                        frames=global_frames,
                        phase_idx=phase_idx,
                        active_key=phase.key,
                        eval_episodes=eval_episodes,
                        seed=seed,
                        sample_obs=obs[: min(32, num_envs)].copy(),
                    )
                )
                while next_eval_step <= global_step:
                    next_eval_step += eval_every

            ckpt_rel = ""
            if cfg.save_checkpoints and checkpoint_dir is not None:
                cdir = Path(checkpoint_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                cpath = cdir / f"seed_{seed}_phase_{phase_idx}.pt"
                agent.save(str(cpath))
                if cpath.is_file():
                    ckpt_rel = str(cpath)

            n_ep = len(ep_returns)
            if n_ep > 0:
                k_win = max(1, min(20, max(1, n_ep // 5)))
                on_mean = float(np.mean(ep_returns))
                on_early = float(np.mean(ep_returns[:k_win]))
                on_final = float(np.mean(ep_returns[-k_win:]))
            else:
                on_mean = on_early = on_final = float("nan")

            phase_records.append(
                PhaseRecord(
                    phase_idx=phase_idx,
                    game=phase.game,
                    key=phase.key,
                    start_step=start_step,
                    end_step=global_step,
                    steps=ph_steps_done,
                    episodes=n_ep,
                    online_mean=on_mean,
                    online_early=on_early,
                    online_final=on_final,
                    online_curve=curve_pts,
                    wall_seconds=time.perf_counter() - t_ph_start,
                    checkpoint=ckpt_rel,
                )
            )
    finally:
        env.close()
        eval_env.close()

    total_wall = time.perf_counter() - t_run_start
    trace = RunTrace(
        submission=loaded.spec,
        name=loaded.name,
        seed=int(seed),
        hparams=eff_hp,
        schedule=sched.to_dict(),
        phases=phase_records,
        eval_points=eval_points,
        total_steps=global_step,
        total_frames=global_frames,
        total_wall_seconds=total_wall,
        sps=float(global_step / max(total_wall, 1e-6)),
    )
    if out_path is not None:
        trace.save(out_path)
    return trace


def _worker_entrypoint(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    sched = Schedule.from_dict(job["schedule"])
    cfg = RunConfig(**job["config"])
    run_once(
        job["submission"],
        sched,
        seed=int(job["seed"]),
        hparams=dict(job.get("hparams", {})),
        name=job.get("name"),
        config=cfg,
        out_path=job["out_path"],
        checkpoint_dir=job.get("checkpoint_dir"),
    )


def run_jobs_parallel(jobs: list[dict[str, Any]], *, workers: int, device: str) -> None:
    """Execute independent run jobs in parallel subprocesses round-robined across devices."""
    if not jobs:
        return
    devices = [d.strip() for d in device.split(",") if d.strip()] or ["cpu"]
    if workers <= 1 or len(jobs) == 1:
        for idx, job in enumerate(jobs):
            job["config"]["device"] = devices[idx % len(devices)]
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
                json.dump(job, fh)
                jp = fh.name
            try:
                _worker_entrypoint(jp)
            finally:
                os.remove(jp)
        return

    with tempfile.TemporaryDirectory(prefix="cartridge_jobs_") as tdir:
        queue: list[tuple[str, str]] = []
        for idx, job in enumerate(jobs):
            dev = devices[idx % len(devices)]
            job["config"]["device"] = dev
            jp = os.path.join(tdir, f"job_{idx}.json")
            Path(jp).write_text(json.dumps(job), encoding="utf-8")
            queue.append((jp, f"{job.get('name', job['submission'])} seed={job['seed']} [{dev}]"))

        active: list[tuple[subprocess.Popen[str], str]] = []
        failed: list[str] = []
        max_w = max(1, int(workers))
        q_idx = 0

        while q_idx < len(queue) or active:
            while q_idx < len(queue) and len(active) < max_w:
                jp, label = queue[q_idx]
                q_idx += 1
                proc = subprocess.Popen(
                    [sys.executable, "-c", "import sys; from cartridge.runner import _worker_entrypoint; _worker_entrypoint(sys.argv[1])", jp],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                active.append((proc, label))

            next_active: list[tuple[subprocess.Popen[str], str]] = []
            for proc, label in active:
                rc = proc.poll()
                if rc is None:
                    next_active.append((proc, label))
                else:
                    out, err = proc.communicate()
                    if rc != 0:
                        failed.append(f"{label} failed (rc={rc}): {(err or out).strip()[-600:]}")
                    else:
                        print(f"[done] {label}", flush=True)
            active = next_active
            if active:
                time.sleep(0.2)

        if failed:
            raise RuntimeError("\n".join(failed))


def run_benchmark(
    submissions: list[str],
    schedule: Schedule | str | os.PathLike[str],
    *,
    seeds: tuple[int, ...] | list[int] | None = None,
    config: RunConfig | None = None,
    out_dir: str | Path = "results/run",
    hparams_map: dict[str, dict[str, Any]] | None = None,
    hparams_file: str | Path | None = None,
) -> dict[str, list[RunTrace]]:
    """Run one or more submissions across seeds and store self-contained JSON traces under `out_dir`."""
    sched = schedule if isinstance(schedule, Schedule) else Schedule.load(schedule)
    cfg = config if config is not None else RunConfig()
    run_seeds = tuple(int(s) for s in (seeds if seeds is not None else sched.seeds))
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    sched.save(root / "schedule.json")

    jobs: list[dict[str, Any]] = []
    out_paths: dict[str, list[Path]] = {}
    sched_dict = sched.to_dict()

    for raw_spec in submissions:
        loaded = load_submission(raw_spec, hparams_file=hparams_file)
        hp: dict[str, Any] = {}
        if hparams_map and loaded.name in hparams_map:
            hp.update(hparams_map[loaded.name])
        hp.update(loaded.hparams)

        sub_dir = root / _safe_dir_name(loaded.name)
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "hparams.json").write_text(
            json.dumps({"submission": loaded.spec, "name": loaded.name, "hparams": hp}, indent=2) + "\n",
            encoding="utf-8",
        )
        ckpt_dir = str(sub_dir / "checkpoints") if cfg.save_checkpoints else None
        out_paths[loaded.name] = []
        for sd in run_seeds:
            tp = sub_dir / f"seed_{sd}.json"
            out_paths[loaded.name].append(tp)
            if not (cfg.resume and tp.is_file()):
                jobs.append(
                    {
                        "submission": loaded.spec,
                        "name": loaded.name,
                        "seed": int(sd),
                        "hparams": hp,
                        "schedule": sched_dict,
                        "config": asdict(cfg),
                        "out_path": str(tp),
                        "checkpoint_dir": ckpt_dir,
                    }
                )

    run_jobs_parallel(jobs, workers=cfg.workers, device=cfg.device)
    return {name: [RunTrace.load(p) for p in paths] for name, paths in out_paths.items()}
