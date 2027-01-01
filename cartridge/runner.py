"""Unified boundary-free continual RL execution loop, batched unbiased evaluation, and LPT multi-GPU pool."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np

from cartridge.agent import (
    Agent,
    EnvSpec,
    LoadedSubmission,
    agent_supports_checkpoints,
    agent_supports_gpu,
    load_submission,
)
from cartridge.cuda_env import AtariCUDAEnv, cuda_device_total_memory_gb, has_cuda_engine, parse_cuda_device_id
from cartridge.env import NUM_ACTIONS, OBS_MODE_MAP, REWARD_MODE_MAP, AtariCEnv
from cartridge.games import resolve_game_id
from cartridge.metrics import EvalPoint, PhaseRecord, RunTrace
from cartridge.schedule import Phase, Schedule

_DEFAULT_WORKERS_PER_GPU = 4


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Execution controls orthogonal to the scientific schedule and submission hparams."""

    device: str = "cpu"
    workers: int = 0  # 0 = auto (1 on CPU, up to 4 per GPU on CUDA)
    num_threads: int = 1
    save_checkpoints: bool = False
    resume: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) or self.workers < 0:
            raise ValueError(f"RunConfig.workers must be an int >= 0, got {self.workers!r}")
        if isinstance(self.num_threads, bool) or not isinstance(self.num_threads, int) or self.num_threads < 1:
            raise ValueError(f"RunConfig.num_threads must be an int >= 1, got {self.num_threads!r}")


def _pool_seed(root_seed: int, game_id: int) -> int:
    """Derive a deterministic per-game seed shared between train and eval when `seed_pool_size > 0`."""
    return (int(root_seed) * 1_000_003 + int(game_id) * 9_973 + 1_009) & 0x7FFFFFFF


def _safe_dir_name(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in name).strip("_") or "submission"


def resolve_devices(device: str) -> list[str]:
    return [d.strip() for d in str(device).split(",") if d.strip()] or ["cpu"]


def resolve_workers(workers: int, device: str, n_jobs: int) -> int:
    """Resolve explicit or auto (`0`) concurrency: 1 on CPU, up to 4 per CUDA GPU."""
    n = max(1, int(n_jobs))
    if int(workers) > 0:
        return min(int(workers), n)
    devices = resolve_devices(device)
    if any(d.startswith("cuda") for d in devices):
        return min(n, _DEFAULT_WORKERS_PER_GPU * len(devices))
    return 1


def _build_eval_layout(
    eval_games: tuple[Phase, ...],
    *,
    eval_episodes: int,
    per_game_n: int,
    seed: int,
    pool_seed_root: int | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, list[tuple[str, int, int]]]:
    """Pack `(G eval_games x per_game_n envs)` into flat arrays for `configure_envs(..., local_n=per_game_n)`."""
    g_games = len(eval_games)
    total_envs = g_games * per_game_n

    game_ids = np.zeros(total_envs, dtype=np.int32)
    obs_modes = np.zeros(total_envs, dtype=np.int32)
    reward_modes = np.full(total_envs, REWARD_MODE_MAP["dense"], dtype=np.int32)
    sticky_probs = np.zeros(total_envs, dtype=np.float32)
    variant_ids = np.zeros(total_envs, dtype=np.int32)
    speed_scales = np.ones(total_envs, dtype=np.float32)
    seed_pool_sizes = np.zeros(total_envs, dtype=np.int32)
    frameskips = np.full(total_envs, 4, dtype=np.int32)
    max_ep_steps = np.full(total_envs, 2500, dtype=np.int32)
    max_no_rew = np.full(total_envs, 4500, dtype=np.int32)
    env_seeds = np.zeros(total_envs, dtype=np.uint64)
    quotas = np.zeros(total_envs, dtype=np.int32)

    base_q, rem = divmod(eval_episodes, per_game_n)
    per_game_q = np.full(per_game_n, base_q, dtype=np.int32)
    per_game_q[:rem] += 1

    slices: list[tuple[str, int, int]] = []
    for g_idx, target in enumerate(eval_games):
        lo = g_idx * per_game_n
        hi = lo + per_game_n
        gid = resolve_game_id(target.game)
        if target.seed_pool_size > 0:
            ev_seed = _pool_seed(seed if pool_seed_root is None else pool_seed_root, gid)
        else:
            ev_seed = (int(seed) * 1_000_003 + g_idx * 9_973 + 17) & 0x7FFFFFFF
        game_ids[lo:hi] = gid
        obs_modes[lo:hi] = OBS_MODE_MAP[target.obs_mode]
        sticky_probs[lo:hi] = float(target.sticky)
        variant_ids[lo:hi] = int(target.variant_id)
        speed_scales[lo:hi] = float(target.speed_scale)
        seed_pool_sizes[lo:hi] = int(target.seed_pool_size)
        frameskips[lo:hi] = int(target.frameskip)
        max_ep_steps[lo:hi] = int(target.max_episode_steps)
        max_no_rew[lo:hi] = int(target.max_steps_without_reward)
        env_seeds[lo:hi] = np.uint64(ev_seed & 0xFFFFFFFFFFFFFFFF)
        quotas[lo:hi] = per_game_q
        slices.append((target.key, lo, hi))

    cfg_arrays = {
        "game_ids": game_ids,
        "obs_modes": obs_modes,
        "reward_modes": reward_modes,
        "sticky_probs": sticky_probs,
        "variant_ids": variant_ids,
        "speed_scales": speed_scales,
        "seed_pool_sizes": seed_pool_sizes,
        "seeds": env_seeds,
        "frameskips": frameskips,
        "max_episode_steps": max_ep_steps,
        "max_steps_without_reward": max_no_rew,
    }
    return cfg_arrays, quotas, slices


def _evaluate_all_batched(
    agent: Agent,
    eval_env: AtariCEnv | AtariCUDAEnv,
    schedule: Schedule,
    *,
    is_gpu: bool,
    per_game_n: int,
    step: int,
    frames: int,
    phase_idx: int,
    active_key: str,
    eval_episodes: int,
    seed: int,
    sample_obs: Any,
    pool_seed_root: int | None = None,
    stream: int = 0,
) -> EvalPoint:
    """Evaluate all schedule eval games simultaneously in one masked heterogeneous environment."""
    cfg_arrays, quotas, slices = _build_eval_layout(
        schedule.eval_games,
        eval_episodes=eval_episodes,
        per_game_n=per_game_n,
        seed=seed,
        pool_seed_root=pool_seed_root,
    )
    base_q = max(1, (eval_episodes + per_game_n - 1) // max(1, per_game_n))
    max_ep = max(p.max_episode_steps for p in schedule.eval_games)
    max_ticks = max(max_ep + 200, 3000) * (base_q + 2)

    if eval_episodes <= 0:
        raw_diag = agent.diagnostics(sample_obs)
        scores = {key: float("nan") for key, _, _ in slices}
        diag = {str(k): float(v) for k, v in raw_diag.items() if math.isfinite(float(v))}
        return EvalPoint(
            step=int(step),
            frames=int(frames),
            phase_idx=int(phase_idx),
            active_key=active_key,
            scores=scores,
            diagnostics=diag,
        )

    if is_gpu:
        eval_env.configure_envs(**cfg_arrays, render=True, stream=stream, local_n=per_game_n)
        eval_env.eval_init(quotas, stream=stream)
        check_every = 64 if eval_episodes >= 8 else 8
        for tick in range(max_ticks):
            actions_gpu = agent.act_gpu(
                eval_env.observations_gpu,
                eval_env.states_gpu,
                eval_env.rewards_gpu,
                eval_env.boundaries_gpu,
                eval_mode=True,
                stream=stream,
            )
            eval_env.eval_step(actions_gpu, stream=stream)
            if (tick + 1) % check_every == 0 and eval_env.eval_remaining(stream=stream) <= 0:
                break
        sums, counts = eval_env.eval_results(stream=stream)
        raw_diag = agent.diagnostics(sample_obs)
    else:
        obs = eval_env.configure_envs(**cfg_arrays, local_n=per_game_n)
        eval_env.eval_init(quotas)
        rewards = eval_env.rewards
        dones = eval_env.boundaries
        for _ in range(max_ticks):
            if eval_env.eval_remaining() <= 0:
                break
            actions = agent.act(obs, rewards, dones, eval_mode=True)
            eval_env.eval_step(actions)
            obs = eval_env.observations
            rewards = eval_env.rewards
            dones = eval_env.boundaries
        sums, counts = eval_env.eval_results()
        raw_diag = agent.diagnostics(sample_obs)

    scores: dict[str, float] = {}
    for key, lo, hi in slices:
        tot_cnt = int(np.sum(counts[lo:hi]))
        scores[key] = float(np.sum(sums[lo:hi]) / tot_cnt) if tot_cnt > 0 else float("nan")

    diag = {str(k): float(v) for k, v in raw_diag.items() if math.isfinite(float(v))}
    return EvalPoint(
        step=int(step),
        frames=int(frames),
        phase_idx=int(phase_idx),
        active_key=active_key,
        scores=scores,
        diagnostics=diag,
    )


class _EnvSession:
    """Thin backend adapter unifying CPU (`AtariCEnv`) and CUDA (`AtariCUDAEnv`) execution in `run_once`."""

    def __init__(
        self,
        *,
        is_gpu: bool,
        agent: Agent,
        schedule: Schedule,
        num_envs: int,
        eval_episodes: int,
        cfg: RunConfig,
        seed: int,
    ) -> None:
        self.is_gpu = is_gpu
        self.stream = int(agent.cuda_stream()) if is_gpu else 0
        p0 = schedule.phases[0]
        ev0 = schedule.eval_games[0]
        n_eval_games = len(schedule.eval_games)
        per_game_cap = 32 if n_eval_games <= 4 else 16
        self.per_game_n = max(1, min(eval_episodes, per_game_cap))
        eval_total_n = self.per_game_n * n_eval_games

        if is_gpu:
            obs_fmt = str(getattr(agent, "preferred_obs_format", "nhwc_bf16"))
            self.train_env: AtariCEnv | AtariCUDAEnv = AtariCUDAEnv(
                game=p0.game,
                num_envs=num_envs,
                frameskip=p0.frameskip,
                frame_stack=schedule.frame_stack,
                obs_format=obs_fmt,
                obs_mode=p0.obs_mode,
                reward_mode=p0.reward_mode,
                sticky=p0.sticky,
                seed_pool_size=p0.seed_pool_size,
                variant_id=p0.variant_id,
                speed_scale=p0.speed_scale,
                max_steps_without_reward=p0.max_steps_without_reward,
                max_episode_steps=p0.max_episode_steps,
                device=cfg.device,
                seed=seed,
                stream=self.stream,
            )
            self.eval_env: AtariCEnv | AtariCUDAEnv = AtariCUDAEnv(
                game=ev0.game,
                num_envs=eval_total_n,
                frameskip=ev0.frameskip,
                frame_stack=schedule.frame_stack,
                obs_format=obs_fmt,
                obs_mode=ev0.obs_mode,
                reward_mode="dense",
                sticky=ev0.sticky,
                seed_pool_size=ev0.seed_pool_size,
                variant_id=ev0.variant_id,
                speed_scale=ev0.speed_scale,
                max_steps_without_reward=ev0.max_steps_without_reward,
                max_episode_steps=ev0.max_episode_steps,
                device=cfg.device,
                seed=seed + 10_000,
                stream=self.stream,
            )
        else:
            self.train_env = AtariCEnv(
                game=p0.game,
                num_envs=num_envs,
                frameskip=p0.frameskip,
                frame_stack=schedule.frame_stack,
                obs_mode=p0.obs_mode,
                reward_mode=p0.reward_mode,
                sticky=p0.sticky,
                seed_pool_size=p0.seed_pool_size,
                variant_id=p0.variant_id,
                speed_scale=p0.speed_scale,
                max_steps_without_reward=p0.max_steps_without_reward,
                max_episode_steps=p0.max_episode_steps,
                num_threads=cfg.num_threads,
                seed=seed,
            )
            self.eval_env = AtariCEnv(
                game=ev0.game,
                num_envs=eval_total_n,
                frameskip=ev0.frameskip,
                frame_stack=schedule.frame_stack,
                obs_mode=ev0.obs_mode,
                reward_mode="dense",
                sticky=ev0.sticky,
                seed_pool_size=ev0.seed_pool_size,
                variant_id=ev0.variant_id,
                speed_scale=ev0.speed_scale,
                max_steps_without_reward=ev0.max_steps_without_reward,
                max_episode_steps=ev0.max_episode_steps,
                num_threads=cfg.num_threads,
                seed=seed + 10_000,
            )

    def configure_phase(self, phase: Phase, phase_seed: int, *, first_phase: bool) -> None:
        if first_phase:
            # __init__ already initialized and rendered phase 0 with seed=phase_seed (zero double-reset).
            return
        if self.is_gpu:
            assert isinstance(self.train_env, AtariCUDAEnv)
            self.train_env.configure(
                obs_mode=phase.obs_mode,
                reward_mode=phase.reward_mode,
                sticky=phase.sticky,
                variant_id=phase.variant_id,
                speed_scale=phase.speed_scale,
                seed_pool_size=phase.seed_pool_size,
                frameskip=phase.frameskip,
                max_episode_steps=phase.max_episode_steps,
                max_steps_without_reward=phase.max_steps_without_reward,
                stream=self.stream,
            )
            self.train_env.switch_game(phase.game, seed=phase_seed, stream=self.stream)
        else:
            assert isinstance(self.train_env, AtariCEnv)
            self.train_env.configure(
                obs_mode=phase.obs_mode,
                reward_mode=phase.reward_mode,
                sticky=phase.sticky,
                variant_id=phase.variant_id,
                speed_scale=phase.speed_scale,
                seed_pool_size=phase.seed_pool_size,
                frameskip=phase.frameskip,
                max_episode_steps=phase.max_episode_steps,
                max_steps_without_reward=phase.max_steps_without_reward,
            )
            self.train_env.switch_game(phase.game, seed=phase_seed)

    def sample_obs(self) -> Any:
        if self.is_gpu:
            assert isinstance(self.train_env, AtariCUDAEnv)
            if self.train_env.obs_format == "none":
                return None
            return self.train_env.observations_gpu
        assert isinstance(self.train_env, AtariCEnv)
        return self.train_env.observations[: min(64, self.train_env.num_envs_int)]

    def step_agent(self, agent: Agent) -> None:
        if self.is_gpu:
            assert isinstance(self.train_env, AtariCUDAEnv)
            actions_gpu = agent.act_gpu(
                self.train_env.observations_gpu,
                self.train_env.states_gpu,
                self.train_env.rewards_gpu,
                self.train_env.boundaries_gpu,
                eval_mode=False,
                stream=self.stream,
            )
            self.train_env.step(actions_gpu, stream=self.stream)
        else:
            assert isinstance(self.train_env, AtariCEnv)
            actions = agent.act(
                self.train_env.observations,
                self.train_env.rewards,
                self.train_env.boundaries,
                eval_mode=False,
            )
            self.train_env.step(actions)

    def drain_episodes(self) -> list[float]:
        if self.is_gpu:
            assert isinstance(self.train_env, AtariCUDAEnv)
            scores_arr, _ = self.train_env.drain_episodes(stream=self.stream)
        else:
            assert isinstance(self.train_env, AtariCEnv)
            scores_arr, _ = self.train_env.drain_episodes()
        return [float(x) for x in scores_arr] if scores_arr.size > 0 else []

    def evaluate(
        self,
        agent: Agent,
        schedule: Schedule,
        *,
        step: int,
        frames: int,
        phase_idx: int,
        active_key: str,
        eval_episodes: int,
        seed: int,
        pool_seed_root: int | None = None,
    ) -> EvalPoint:
        return _evaluate_all_batched(
            agent,
            self.eval_env,
            schedule,
            is_gpu=self.is_gpu,
            per_game_n=self.per_game_n,
            step=step,
            frames=frames,
            phase_idx=phase_idx,
            active_key=active_key,
            eval_episodes=eval_episodes,
            seed=seed,
            sample_obs=self.sample_obs(),
            pool_seed_root=pool_seed_root,
            stream=self.stream,
        )

    def close(self) -> None:
        self.train_env.close()
        self.eval_env.close()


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
    """Execute one complete continual RL run on `schedule` and return its structured `RunTrace`."""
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

    num_envs = int(sched.num_envs)
    eval_episodes = int(sched.eval_episodes)
    eval_every = int(sched.eval_every)
    p0 = sched.phases[0]
    p0_seed = _pool_seed(seed, resolve_game_id(p0.game)) if p0.seed_pool_size > 0 else int(seed) * 1009

    spec = EnvSpec(
        obs_shape=(sched.frame_stack * 3, 64, 64),
        num_actions=NUM_ACTIONS,
        num_envs=num_envs,
        frame_stack=sched.frame_stack,
        frameskip=p0.frameskip,
        total_steps=sched.total_steps,
        seed=int(seed),
        device=cfg.device,
    )
    agent = loaded.cls(spec, **eff_hp)
    is_gpu = cfg.device.startswith("cuda") and has_cuda_engine() and agent_supports_gpu(agent)
    session = _EnvSession(
        is_gpu=is_gpu,
        agent=agent,
        schedule=sched,
        num_envs=num_envs,
        eval_episodes=eval_episodes,
        cfg=cfg,
        seed=p0_seed,
    )

    eval_points: list[EvalPoint] = []
    phase_records: list[PhaseRecord] = []
    global_step = 0
    global_frames = 0
    t_run_start = time.perf_counter()

    try:
        # Initial t=0 evaluation before any learning updates.
        eval_points.append(
            session.evaluate(
                agent,
                sched,
                step=0,
                frames=0,
                phase_idx=-1,
                active_key="init",
                eval_episodes=eval_episodes,
                seed=int(seed) * 10_000 + 1,
                pool_seed_root=int(seed),
            )
        )

        for p_idx, phase in enumerate(sched.phases):
            phase_t0 = time.perf_counter()
            start_step = global_step
            phase_seed = (
                _pool_seed(seed, resolve_game_id(phase.game))
                if phase.seed_pool_size > 0
                else int(seed) * 1009 + p_idx * 131
            )
            session.configure_phase(phase, phase_seed, first_phase=(p_idx == 0))

            phase_ep_returns: list[float] = []
            online_curve: list[list[float]] = []
            phase_steps = 0
            next_eval_at = eval_every if eval_every > 0 else phase.steps + 1
            curve_stride = max(num_envs, phase.steps // 20)
            next_curve_at = curve_stride

            while phase_steps < phase.steps:
                session.step_agent(agent)
                phase_steps += num_envs
                global_step += num_envs
                global_frames += num_envs * phase.frameskip

                if phase_steps >= next_curve_at:
                    phase_ep_returns.extend(session.drain_episodes())
                    if phase_ep_returns:
                        tail = phase_ep_returns[-32:]
                        online_curve.append([float(global_step), float(sum(tail) / len(tail))])
                    next_curve_at += curve_stride

                if eval_every > 0 and phase_steps >= next_eval_at and phase_steps < phase.steps:
                    eval_points.append(
                        session.evaluate(
                            agent,
                            sched,
                            step=global_step,
                            frames=global_frames,
                            phase_idx=p_idx,
                            active_key=phase.key,
                            eval_episodes=eval_episodes,
                            seed=int(seed) * 10_000 + p_idx * 100 + len(eval_points),
                            pool_seed_root=int(seed),
                        )
                    )
                    next_eval_at += eval_every

            # Drain any remaining completed episodes at phase end before end-of-phase eval.
            phase_ep_returns.extend(session.drain_episodes())
            eval_points.append(
                session.evaluate(
                    agent,
                    sched,
                    step=global_step,
                    frames=global_frames,
                    phase_idx=p_idx,
                    active_key=phase.key,
                    eval_episodes=eval_episodes,
                    seed=int(seed) * 10_000 + p_idx * 100 + len(eval_points),
                    pool_seed_root=int(seed),
                )
            )

            ckpt_path = ""
            if cfg.save_checkpoints and checkpoint_dir is not None and agent_supports_checkpoints(agent):
                cdir = Path(checkpoint_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                ckpt_file = cdir / f"seed_{seed}_phase_{p_idx}.pt"
                agent.save(str(ckpt_file))
                ckpt_path = str(ckpt_file)

            n_eps = len(phase_ep_returns)
            if n_eps > 0:
                arr_ep = np.asarray(phase_ep_returns, dtype=np.float64)
                online_mean = float(np.mean(arr_ep))
                k_win = max(1, min(20, n_eps // 5 or 1))
                online_early = float(np.mean(arr_ep[:k_win]))
                online_final = float(np.mean(arr_ep[-k_win:]))
            else:
                online_mean = online_early = online_final = float("nan")

            phase_records.append(
                PhaseRecord(
                    phase_idx=p_idx,
                    game=phase.game,
                    key=phase.key,
                    start_step=start_step,
                    end_step=global_step,
                    steps=phase_steps,
                    episodes=n_eps,
                    online_mean=online_mean,
                    online_early=online_early,
                    online_final=online_final,
                    online_curve=online_curve,
                    wall_seconds=time.perf_counter() - phase_t0,
                    checkpoint=ckpt_path,
                )
            )
    finally:
        session.close()

    total_wall = time.perf_counter() - t_run_start
    trace = RunTrace(
        submission=loaded.spec,
        name=loaded.name,
        seed=int(seed),
        schedule=sched.to_dict(),
        hparams=eff_hp,
        phases=phase_records,
        eval_points=eval_points,
        total_steps=global_step,
        total_frames=global_frames,
        total_wall_seconds=total_wall,
        sps=global_step / max(total_wall, 1e-6),
    )
    if out_path is not None:
        trace.save(out_path)
    return trace


def _worker_entrypoint(job_path: str) -> None:
    """Subprocess entrypoint for one isolated seed/trial job."""
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    cfg = RunConfig(**job["config"])
    sched = Schedule.from_dict(job["schedule"])
    run_once(
        job["submission"],
        sched,
        seed=int(job["seed"]),
        hparams=job.get("hparams"),
        name=job.get("name"),
        config=cfg,
        out_path=job["out_path"],
        checkpoint_dir=job.get("checkpoint_dir"),
    )


def estimate_job_cost(job: dict[str, Any]) -> float:
    """Longest-Processing-Time-First (LPT) cost using the submission's `estimate_cost()`."""
    weight = float(job.get("cost_weight", 0.0))
    if weight <= 0.0:
        sub_spec = str(job.get("submission", ""))
        if sub_spec:
            hp = job.get("hparams")
            loaded = load_submission(sub_spec, extra_hparams=hp if isinstance(hp, dict) else None)
            weight = float(loaded.cls.estimate_cost(loaded.hparams))
        else:
            weight = 1.0
    sched = job.get("schedule", {})
    phases = sched.get("phases", []) if isinstance(sched, dict) else []
    total_steps = sum(int(p.get("steps", 0)) for p in phases) if phases else 1
    return weight * max(1, total_steps)


def estimate_job_vram_gb(job: dict[str, Any]) -> float:
    """Estimate peak GPU memory in GiB for VRAM-aware First-Fit Decreasing pool packing."""
    vram = float(job.get("vram_gb", 0.0))
    if vram > 0.0:
        return vram
    sub_spec = str(job.get("submission", ""))
    if sub_spec:
        hp = job.get("hparams")
        loaded = load_submission(sub_spec, extra_hparams=hp if isinstance(hp, dict) else None)
        return max(0.1, float(loaded.cls.estimate_vram_gb(loaded.hparams)))
    return 1.5


class JobPool:
    """Unified worker pool: runs in-process for `max_workers <= 1`, or VRAM-aware LPT subprocesses."""

    def __init__(
        self,
        *,
        max_workers: int,
        device: str,
        prefix: str = "cartridge_jobs_",
        max_vram_gb: float | None = None,
    ) -> None:
        self.max_workers = max(1, int(max_workers))
        self.devices = resolve_devices(device)
        self._dev_busy: dict[str, int] = {d: 0 for d in self.devices}
        self._dev_vram_used: dict[str, float] = {d: 0.0 for d in self.devices}
        self._dev_vram_budget: dict[str, float] = {}
        for d in self.devices:
            if d.startswith("cuda"):
                if max_vram_gb is not None:
                    self._dev_vram_budget[d] = max(0.5, float(max_vram_gb))
                else:
                    tot = cuda_device_total_memory_gb(parse_cuda_device_id(d))
                    self._dev_vram_budget[d] = (0.85 * tot) if tot > 0.0 else math.inf
            else:
                self._dev_vram_budget[d] = math.inf
        self._prefix = prefix
        self._tdir_obj: tempfile.TemporaryDirectory[str] | None = None
        self._tdir: str = ""
        self._next_id = 0
        self._active: list[tuple[subprocess.Popen[bytes], Any, Path, str, str, float, Any, float]] = []
        self._ready: list[tuple[Any, float]] = []

    def _pick_device(self, vram_gb: float) -> str | None:
        if self.max_workers <= 1:
            return self.devices[0] if not self._active else None
        if len(self._active) >= self.max_workers:
            return None
        v = max(0.0, float(vram_gb))
        fitting = [
            d
            for d in self.devices
            if self._dev_busy[d] == 0 or (self._dev_vram_used[d] + v <= self._dev_vram_budget[d] + 1e-9)
        ]
        if not fitting:
            return None
        return min(fitting, key=lambda d: (self._dev_busy[d], self._dev_vram_used[d]))

    def can_fit(self, vram_gb: float = 0.0) -> bool:
        """Return True when a job requiring `vram_gb` can be launched immediately."""
        return self._pick_device(vram_gb) is not None

    def available_slots(self, vram_gb: float = 0.0) -> int:
        """Return how many concurrent jobs of size `vram_gb` fit right now across all devices."""
        if self.max_workers <= 1:
            return 1 if not self._active else 0
        rem_global = self.max_workers - len(self._active)
        if rem_global <= 0:
            return 0
        v = max(0.0, float(vram_gb))
        total_slots = 0
        for d in self.devices:
            budget = self._dev_vram_budget[d]
            if not math.isfinite(budget) or v <= 0.0:
                return rem_global
            if self._dev_busy[d] == 0:
                total_slots += max(1, int((budget + 1e-9) // v))
            else:
                rem_mem = budget - self._dev_vram_used[d]
                if rem_mem + 1e-9 >= v:
                    total_slots += int((rem_mem + 1e-9) // v)
        return min(rem_global, total_slots)

    def __enter__(self) -> Self:
        if self.max_workers > 1:
            self._tdir_obj = tempfile.TemporaryDirectory(prefix=self._prefix)
            self._tdir = self._tdir_obj.name
        return self

    def __exit__(self, *_: object) -> None:
        for proc, *_ in self._active:
            if proc.poll() is None:
                proc.terminate()
        deadline = time.monotonic() + 2.0
        for proc, log_fh, *_ in self._active:
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log_fh.close()
        self._active.clear()
        if self._tdir_obj is not None:
            self._tdir_obj.cleanup()
            self._tdir_obj = None

    @property
    def active_count(self) -> int:
        return len(self._active)

    def submit(self, job: dict[str, Any], *, label: str, meta: Any = None) -> None:
        vram_gb = estimate_job_vram_gb(job)
        dev = self._pick_device(vram_gb)
        if dev is None:
            raise RuntimeError(f"JobPool cannot fit '{label}' ({vram_gb:.2f} GiB) within active worker/VRAM budgets")
        job_copy = dict(job)
        job_copy["config"] = {**job["config"], "device": dev}

        if self.max_workers <= 1:
            t0 = time.perf_counter()
            run_once(
                job_copy["submission"],
                Schedule.from_dict(job_copy["schedule"]),
                seed=int(job_copy["seed"]),
                hparams=job_copy.get("hparams"),
                name=job_copy.get("name"),
                config=RunConfig(**job_copy["config"]),
                out_path=job_copy["out_path"],
                checkpoint_dir=job_copy.get("checkpoint_dir"),
            )
            self._ready.append((meta, time.perf_counter() - t0))
            return

        jid = self._next_id
        self._next_id += 1
        jp = os.path.join(self._tdir, f"job_{jid}.json")
        Path(jp).write_text(json.dumps(job_copy), encoding="utf-8")
        log_path = Path(self._tdir) / f"job_{jid}.log"
        log_fh = log_path.open("w", encoding="utf-8")
        env = os.environ.copy()
        thr = str(max(1, int(job_copy["config"].get("num_threads", 1))))
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(var, thr)
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(tempfile.gettempdir(), "cartridge_inductor_cache"))
        env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys; from cartridge.runner import _worker_entrypoint; _worker_entrypoint(sys.argv[1])",
                jp,
            ],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
        self._dev_busy[dev] += 1
        self._dev_vram_used[dev] += max(0.0, vram_gb)
        self._active.append((proc, log_fh, log_path, label, dev, max(0.0, vram_gb), meta, time.perf_counter()))

    def poll_completed(self) -> list[tuple[Any, float]]:
        done: list[tuple[Any, float]] = list(self._ready)
        self._ready.clear()
        if not self._active:
            return done
        next_active: list[tuple[subprocess.Popen[bytes], Any, Path, str, str, float, Any, float]] = []
        failed: list[str] = []
        for item in self._active:
            proc, log_fh, log_path, label, dev, vram_gb, meta, t0 = item
            rc = proc.poll()
            if rc is None:
                next_active.append(item)
                continue
            self._dev_busy[dev] = max(0, self._dev_busy[dev] - 1)
            self._dev_vram_used[dev] = (
                0.0 if self._dev_busy[dev] == 0 else max(0.0, self._dev_vram_used[dev] - vram_gb)
            )
            log_fh.close()
            if rc != 0:
                tail = log_path.read_text(encoding="utf-8", errors="replace").strip()[-800:]
                failed.append(f"{label} [{dev}] failed (rc={rc}): {tail}")
            else:
                done.append((meta, time.perf_counter() - t0))
        self._active = next_active
        if failed:
            raise RuntimeError("\n".join(failed))
        return done


def run_jobs_parallel(
    jobs: list[dict[str, Any]],
    *,
    workers: int,
    device: str,
    max_vram_gb: float | None = None,
) -> None:
    """Execute independent jobs using VRAM-aware First-Fit Decreasing + LPT ordering."""
    if not jobs:
        return
    ordered = [
        j
        for _, j in sorted(
            (((estimate_job_vram_gb(j), estimate_job_cost(j)), j) for j in jobs),
            key=lambda pair: pair[0],
            reverse=True,
        )
    ]
    max_w = resolve_workers(workers, device, len(ordered))
    pending = list(ordered)
    with JobPool(max_workers=max_w, device=device, max_vram_gb=max_vram_gb) as pool:
        while pending or pool.active_count > 0:
            still_pending: list[dict[str, Any]] = []
            for job in pending:
                if pool.can_fit(estimate_job_vram_gb(job)):
                    lbl = f"{job.get('name', job['submission'])} seed={job['seed']}"
                    pool.submit(job, label=lbl, meta=lbl)
                else:
                    still_pending.append(job)
            pending = still_pending
            for lbl, _ in pool.poll_completed():
                if max_w > 1:
                    print(f"[done] {lbl}", flush=True)
            if pool.active_count > 0:
                time.sleep(0.15)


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
    """Run one or more submissions across all seeds on `schedule`, resuming existing seed JSONs."""
    sched = schedule if isinstance(schedule, Schedule) else Schedule.load(schedule)
    cfg = config if config is not None else RunConfig()
    seed_list = tuple(int(s) for s in (seeds if seeds is not None else sched.seeds))
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    sched.save(root / "schedule.json")

    loaded_list = [load_submission(s, hparams_file=hparams_file) for s in submissions]
    sched_dict = sched.to_dict()
    cfg_dict = asdict(cfg)

    jobs: list[dict[str, Any]] = []
    expected: dict[str, list[Path]] = {}
    for loaded in loaded_list:
        sub_dir = root / _safe_dir_name(loaded.name)
        sub_dir.mkdir(parents=True, exist_ok=True)
        extra_hp = dict(loaded.hparams)
        if hparams_map and loaded.name in hparams_map:
            extra_hp = {**hparams_map[loaded.name], **extra_hp}
        cost_w = float(loaded.cls.estimate_cost(extra_hp))
        vram_gb = float(loaded.cls.estimate_vram_gb(extra_hp))
        paths: list[Path] = []
        for sd in seed_list:
            out_path = sub_dir / f"seed_{sd}.json"
            paths.append(out_path)
            if cfg.resume and out_path.is_file():
                existing = RunTrace.load(out_path)
                if (
                    existing.schedule != sched_dict
                    or existing.hparams != extra_hp
                    or existing.seed != int(sd)
                    or existing.submission != loaded.spec
                ):
                    raise ValueError(
                        f"Existing trace {out_path} has mismatched schedule, hparams, seed, or submission; "
                        "pass --no-resume or use a fresh --out-dir"
                    )
                continue
            jobs.append(
                {
                    "submission": loaded.spec,
                    "name": loaded.name,
                    "seed": int(sd),
                    "hparams": extra_hp,
                    "cost_weight": cost_w,
                    "vram_gb": vram_gb,
                    "schedule": sched_dict,
                    "config": dict(cfg_dict),
                    "out_path": str(out_path),
                    "checkpoint_dir": str(sub_dir / "checkpoints") if cfg.save_checkpoints else None,
                }
            )
        expected[loaded.name] = paths

    run_jobs_parallel(jobs, workers=cfg.workers, device=cfg.device)

    results: dict[str, list[RunTrace]] = {}
    for sub_name, paths in expected.items():
        results[sub_name] = [RunTrace.load(p) for p in paths]
    return results
