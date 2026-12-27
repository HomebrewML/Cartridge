"""Pure-RGB 17-game gallery, HUD-scored trained rollout GIFs, and transfer comparison GIFs."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from cartridge.agent import EnvSpec, load_submission
from cartridge.env import NUM_ACTIONS, AtariCEnv
from cartridge.games import GAME_LIST


def _upscale_nearest(frame: np.ndarray, scale: int) -> np.ndarray:
    if scale <= 1:
        return frame
    return np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)


def _decorate_frame(
    frame: np.ndarray,
    header: str,
    score: float,
    *,
    accent: tuple[int, int, int] = (72, 187, 255),
) -> Image.Image:
    h, w, _ = frame.shape
    bar_h = 22
    canvas = Image.new("RGB", (w, h + bar_h), (14, 18, 30))
    canvas.paste(Image.fromarray(frame, mode="RGB"), (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, bar_h - 2), (w - 1, bar_h - 1)], fill=accent)
    score_str = f"{score:+.0f}" if score < 0.0 else f"{score:.0f}"
    draw.text((6, 4), header[:26], fill=(232, 238, 252))
    text_w = max(36, len(score_str) * 7 + 8)
    draw.text((max(6, w - text_w), 4), score_str, fill=(255, 214, 102))
    return canvas


def render_game_frame(
    game: str,
    *,
    variant_id: int = 0,
    obs_mode: str = "full",
    steps: int = 25,
    seed: int = 0,
    scale: int = 4,
) -> np.ndarray:
    """Step one RGB game deterministically and return an upscaled uint8 RGB frame."""
    rng = np.random.default_rng(seed)
    with AtariCEnv(
        game=game,
        num_envs=1,
        frameskip=4,
        frame_stack=4,
        obs_mode=obs_mode,
        variant_id=variant_id,
        seed=seed,
    ) as env:
        env.reset(seed=seed)
        for _ in range(max(0, int(steps))):
            act = np.array([int(rng.integers(0, NUM_ACTIONS))], dtype=np.int32)
            env.step(act)
        frame = env.render_rgb(0)
    return _upscale_nearest(frame, int(scale))


def save_frame_png(frame: np.ndarray, output_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(frame, mode="RGB").save(output_path)
    return output_path


def save_gallery_figure(output_path: str, *, scale: int = 3, seed: int = 7) -> str:
    """Render a crisp 4x5 gallery of all 17 C11 RGB games plus 3 visual/POMDP shift tiles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig = plt.figure(figsize=(14.0, 11.4), facecolor="#0b0d17")
    gs = gridspec.GridSpec(4, 5, figure=fig, hspace=0.34, wspace=0.14)

    for idx, game in enumerate(GAME_LIST):
        ax = fig.add_subplot(gs[idx // 5, idx % 5])
        frame = render_game_frame(game, variant_id=0, obs_mode="full", steps=36 + idx * 3, seed=seed + idx, scale=scale)
        ax.imshow(frame, interpolation="nearest")
        ax.set_title(game, color="#e6eefc", fontsize=9.8, fontweight="bold", pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#2c3c66")
            sp.set_linewidth(1.1)

    shift_specs = [
        ("breakout — theme 1", "breakout", 1, "full", 44),
        ("pong — theme 1", "pong", 1, "full", 52),
        ("ms_pacman — partial", "ms_pacman", 0, "partial", 60),
    ]
    for offset, (label, game, vid, om, st) in enumerate(shift_specs):
        cell = len(GAME_LIST) + offset
        ax = fig.add_subplot(gs[cell // 5, cell % 5])
        frame = render_game_frame(game, variant_id=vid, obs_mode=om, steps=st, seed=seed + 19, scale=scale)
        ax.imshow(frame, interpolation="nearest")
        ax.set_title(label, color="#ffd166" if vid == 1 else "#72efdd", fontsize=8.8, fontweight="bold", pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#ff9f43" if vid == 1 else "#45b7d1")
            sp.set_linewidth(1.5)

    fig.suptitle(
        f"Cartridge — {len(GAME_LIST)} Procedural Pure-C11 Visual Atari Games (64×64 RGB)",
        color="#f4f7ff",
        fontsize=14.5,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        "4-frame stacked 64×64 RGB pixels  ·  18 unified Atari actions  ·  Final 3 tiles: visual reconfiguration & POMDP fog",
        color="#a4b4d8",
        fontsize=9.5,
        ha="center",
    )
    fig.savefig(output_path, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return output_path


def _record_submission_frames(
    game: str,
    *,
    submission: str,
    hparams: dict[str, Any] | None,
    checkpoint: str | None,
    frame_stack: int,
    variant_id: int,
    obs_mode: str,
    steps: int,
    scale: int,
    seed: int,
    header: str,
    accent: tuple[int, int, int] = (72, 187, 255),
) -> list[Image.Image]:
    loaded = load_submission(submission, extra_hparams=hparams)
    frames: list[Image.Image] = []
    with AtariCEnv(
        game=game,
        num_envs=1,
        frameskip=4,
        frame_stack=int(frame_stack),
        obs_mode=obs_mode,
        action_set="full",
        variant_id=variant_id,
        seed=seed,
    ) as env:
        obs, _ = env.reset(seed=seed)
        spec = EnvSpec(
            obs_shape=env.obs_shape,
            num_actions=NUM_ACTIONS,
            num_envs=1,
            frame_stack=int(frame_stack),
            frameskip=4,
            total_steps=max(1, int(steps)),
            seed=seed,
            device="cpu",
        )
        agent = loaded.cls(spec, **loaded.hparams)
        if checkpoint:
            agent.load(checkpoint)
        last_r = np.zeros(1, dtype=np.float32)
        last_d = np.full(1, 2, dtype=np.int32)
        ep_score = 0.0
        for _ in range(max(1, int(steps))):
            rgb = _upscale_nearest(env.render_rgb(0), int(scale))
            frames.append(_decorate_frame(rgb, header, ep_score, accent=accent))
            acts = agent.act(obs, last_r, last_d, eval_mode=True)
            env.step(acts)
            if int(env.boundaries[0]) >= 2:
                ep_score = 0.0
            else:
                ep_score += float(env.raw_rewards[0])
            obs = env.observations
            last_r = env.rewards
            last_d = env.boundaries
    return frames


def save_rollout_gif(
    game: str,
    output_path: str,
    *,
    submission: str = "random",
    hparams: dict[str, Any] | None = None,
    checkpoint: str | None = None,
    frame_stack: int = 4,
    variant_id: int = 0,
    obs_mode: str = "full",
    steps: int = 160,
    fps: int = 15,
    scale: int = 4,
    seed: int = 0,
    title: str | None = None,
) -> str:
    """Record a rollout from any standalone submission (optionally from a checkpoint) as an animated GIF."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    header = title or f"{game} · {submission}"
    frames = _record_submission_frames(
        game,
        submission=submission,
        hparams=hparams,
        checkpoint=checkpoint,
        frame_stack=frame_stack,
        variant_id=variant_id,
        obs_mode=obs_mode,
        steps=steps,
        scale=scale,
        seed=seed,
        header=header,
    )
    duration_ms = max(20, round(1000.0 / max(1, fps)))
    frames[0].save(output_path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    return output_path


def save_transfer_gif(
    game: str,
    panels: list[dict[str, Any]],
    output_path: str,
    *,
    frame_stack: int = 4,
    variant_id: int = 0,
    obs_mode: str = "full",
    steps: int = 180,
    fps: int = 15,
    scale: int = 3,
    seed: int = 100,
) -> str:
    """Render synchronized side-by-side animated GIF panels across checkpoints or submissions."""
    if not panels:
        raise ValueError("panels must be non-empty")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    accents = [(72, 187, 255), (255, 118, 117), (85, 239, 196), (255, 209, 102)]
    all_seqs = [
        _record_submission_frames(
            game,
            submission=str(p["submission"]),
            hparams=p.get("hparams"),
            checkpoint=p.get("checkpoint"),
            frame_stack=frame_stack,
            variant_id=variant_id,
            obs_mode=obs_mode,
            steps=steps,
            scale=scale,
            seed=seed,
            header=str(p.get("label", p["submission"])),
            accent=accents[idx % len(accents)],
        )
        for idx, p in enumerate(panels)
    ]

    pad = 8
    pw, ph = all_seqs[0][0].size
    total_w = len(all_seqs) * pw + (len(all_seqs) + 1) * pad
    total_h = ph + 2 * pad
    stitched: list[Image.Image] = []
    for t in range(len(all_seqs[0])):
        row = Image.new("RGB", (total_w, total_h), (9, 11, 20))
        for idx, seq in enumerate(all_seqs):
            row.paste(seq[t], (pad + idx * (pw + pad), pad))
        stitched.append(row)

    duration_ms = max(20, round(1000.0 / max(1, fps)))
    stitched[0].save(output_path, save_all=True, append_images=stitched[1:], duration=duration_ms, loop=0)
    return output_path
