#!/usr/bin/env python3
"""Render editorial continuous-eval figures, diagnostics, rliable forest plot, 17-game scaling, ablations, gallery, and GIFs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from cartridge.games import GAME_LIST, normalize_score
from cartridge.metrics import _score_at_step, mean_se, summarize_trace
from cartridge.report import (
    _setup_editorial_style,
    load_results,
    load_suite,
    plot_canaries,
    plot_continuous_curves,
    plot_diagnostics,
    plot_suite_forest,
)
from cartridge.visual import save_gallery_figure, save_transfer_gif

CANONICAL_BENCHMARKS = [
    "breakout_pong",
    "breakout_pong_loop",
    "sticky_breakout",
    "delayed_breakout",
    "procedural_gen",
    "reconfig_breakout",
    "atari_4g",
]

# Curated 7-method paradigm subsets (+ dashed random) keep multi-curve plots razor-sharp with zero color collisions.
SHOWCASE_SUBSETS: dict[str, list[str]] = {
    "breakout_pong": [
        "sac_clear", "rainbow_clear", "rainbow", "ppo_ewc(opt=hb:SOAP)",
        "ppo_ewc", "ppo", "sac", "random",
    ],
    "breakout_pong_loop": [
        "sac_clear", "ppo_gru", "ppo", "ppo_ewc",
        "rainbow", "rainbow_clear", "sac", "random",
    ],
    "sticky_breakout": [
        "rainbow_clear", "sac_clear", "rainbow_redo", "ppo_gru",
        "ppo", "sac_reset", "dqn", "random",
    ],
    "delayed_breakout": [
        "sac_clear", "rainbow", "rainbow_clear", "sac",
        "ppo(opt=hb:Muon)", "ppo", "sac_reset", "random",
    ],
    "procedural_gen": [
        "rainbow_clear", "rainbow", "ppo(opt=hb:SOAP)", "sac_clear",
        "sac_reset", "sac", "ppo", "random",
    ],
    "reconfig_breakout": [
        "sac_clear", "rainbow_clear", "rainbow", "ppo_gru",
        "ppo_ewc_redo", "ppo", "sac_reset", "random",
    ],
    "atari_4g": [
        "sac_clear", "rainbow_clear", "rainbow_redo", "ppo_clear(opt=hb:SOAP)",
        "rainbow", "ppo", "dqn_reservoir", "random",
    ],
}

DIAG_SUBSET = [
    "sac_clear", "rainbow_clear", "rainbow", "rainbow_redo", "dqn",
    "ppo_ewc(opt=hb:SOAP)", "ppo",
]


def _find_checkpoint(suite_dir: Path, sub_name: str, seed: int, phase_idx: int) -> Path | None:
    p = suite_dir / sub_name / "checkpoints" / f"seed_{seed}_phase_{phase_idx}.pt"
    return p if p.is_file() else None


def _render_transfer_gifs(bp_dir: Path, fig_dir: Path, *, extras: bool) -> None:
    panels: list[dict[str, Any]] = []
    for sub, p_idx, label in [
        ("sac", 0, "SAC · After Breakout"),
        ("sac", 1, "SAC · After Pong"),
        ("sac_clear", 0, "SAC-CLEAR · After Breakout"),
        ("sac_clear", 1, "SAC-CLEAR · After Pong"),
    ]:
        ck = _find_checkpoint(bp_dir, sub, 100, p_idx)
        if ck is not None:
            panels.append({"submission": sub, "checkpoint": str(ck), "label": label})
    if len(panels) == 4:
        out = save_transfer_gif(
            "breakout",
            panels,
            str(fig_dir / "transfer_breakout_sac_vs_sac_clear.gif"),
            steps=180,
            fps=15,
            scale=3,
            seed=100,
        )
        print(f"Saved {out}")
    if not extras:
        return

    ewc_panels: list[dict[str, Any]] = []
    for sub, p_idx, label in [
        ("ppo", 0, "PPO · After Breakout"),
        ("ppo", 1, "PPO · After Pong"),
        ("ppo_ewc", 0, "EWC · After Breakout"),
        ("ppo_ewc", 1, "EWC · After Pong"),
    ]:
        ck = _find_checkpoint(bp_dir, sub, 100, p_idx)
        if ck is not None:
            ewc_panels.append({"submission": sub, "checkpoint": str(ck), "label": label})
    if len(ewc_panels) == 4:
        out = save_transfer_gif(
            "breakout", ewc_panels, str(fig_dir / "transfer_breakout_ppo_vs_ewc.gif"), steps=180, fps=15, scale=3, seed=100
        )
        print(f"Saved {out}")


def _render_atari_17g_figure(res_root: Path, fig_dir: Path) -> str | None:
    g17_dir = res_root / "atari_17g"
    if not g17_dir.is_dir():
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _setup_editorial_style(plt)
    runs = load_results(g17_dir)
    if not runs:
        return None

    # Compute 17g AUC, 16-prior retention at 85M, and 17x17 normalized evaluation matrices
    stats = []
    mats: dict[str, np.ndarray] = {}
    for name, trs in runs.items():
        aucs = [summarize_trace(t)["mean_norm_auc"] for t in trs]
        p16s = []
        mat_seeds = []
        for t in trs:
            end_ep = max(t.eval_points, key=lambda e: e.step)
            p16s.append(float(np.mean([normalize_score(g, end_ep.scores[g]) for g in GAME_LIST[:-1]])))
            mat = np.zeros((17, 17), dtype=np.float64)
            for row_i, ph in enumerate(t.phases):
                for col_j, g in enumerate(GAME_LIST):
                    mat[row_i, col_j] = normalize_score(g, _score_at_step(t.eval_points, ph.end_step, g))
            mat_seeds.append(mat)
        mats[name] = np.mean(mat_seeds, axis=0)
        am, ase = mean_se(aucs)
        pm, pse = mean_se(p16s)
        stats.append((am, ase, pm, pse, name))

    stats.sort(key=lambda r: r[0], reverse=True)
    # Exclude random bar only if cluttering; actually keeping random at 0.000 anchors the axis cleanly!
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.6), gridspec_kw={"width_ratios": [1.18, 1.0, 1.0]})
    ax_bar, ax_rb, ax_sc = axes

    y = np.arange(len(stats))
    h = 0.38
    aucs_m = [r[0] for r in stats]
    aucs_se = [r[1] for r in stats]
    p16_m = [r[2] for r in stats]
    p16_se = [r[3] for r in stats]
    labels = [r[4] for r in stats]

    ax_bar.barh(y - h / 2, aucs_m, xerr=aucs_se, height=h, color="#1D4ED8", alpha=0.88, capsize=2.5, label="17-Game Norm AUC")
    ax_bar.barh(y + h / 2, p16_m, xerr=p16_se, height=h, color="#059669", alpha=0.86, capsize=2.5, label="16-Prior Retention (85M)")
    ax_bar.axvline(0.0, color="#64748B", linewidth=0.9, linestyle="--")
    ax_bar.set_xlim(-0.048, 0.205)
    for row_i, (am, ase, pm, pse, nm) in enumerate(stats):
        if row_i < 4:
            ax_bar.text(am + ase + 0.004, row_i - h / 2, f"{am:+.3f}", va="center", ha="left", fontsize=7.6, fontweight="bold" if row_i < 2 else "normal", color="#1E3A8A")
        if row_i < 2:
            ax_bar.text(pm + pse + 0.004, row_i + h / 2, f"{pm:+.3f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#065F46")
    ax_bar.set_yticks(y, labels, fontsize=8.5)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Normalized Score (0 = random, 1 = 10M RGB PPO)")
    ax_bar.set_title("A. 17-Game Continual AUC & 85M Retention")
    ax_bar.grid(True, axis="x", alpha=0.45)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="lower right", frameon=False, fontsize=8.3)

    short = [
        "ami", "ast", "bnk", "bmr", "brz", "brk", "cnt", "dmn", "gph",
        "kng", "pac", "png", "qbr", "rdr", "sqt", "inv", "yar",
    ]
    for ax, key, ttl, note in [
        (ax_rb, "rainbow", "B. Rainbow (Acq +1.33, 16-Prior -0.02)", "Diagonal only → total amnesia"),
        (ax_sc, "sac_clear", "C. SAC-CLEAR (Acq +0.32, 16-Prior +0.14)", "Vertical trails → persistent memory"),
    ]:
        if key not in mats:
            continue
        clipped = np.clip(mats[key], 0.0, 1.0)
        im = ax.imshow(clipped, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(17), short, rotation=55, ha="right", fontsize=7.6)
        ax.set_yticks(range(17), short, fontsize=7.6)
        ax.set_xlabel("Evaluated Game")
        if ax is ax_rb:
            ax.set_ylabel("After Training Phase (5M Frames/Game)")
        ax.set_title(ttl, pad=10)
        ax.plot([-0.5, 16.5], [-0.5, 16.5], color="#F8FAFC", linestyle=":", linewidth=1.0, alpha=0.8)
        ax.text(
            0.97,
            0.96,
            note,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color="#F8FAFC",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#0F172A", "alpha": 0.72, "edgecolor": "none"},
        )

    fig.suptitle(
        "17-Game Sequential Continual Atari Scaling (atari_17g · 85M Frames · All 17 Procedural C11 Games)",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.115, right=0.905, top=0.86, bottom=0.17, wspace=0.22)
    cax = fig.add_axes([0.92, 0.17, 0.013, 0.69])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Normalized Score (clipped [0, 1])", fontsize=8.5)
    out = fig_dir / "atari_17g_scaling.png"
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")
    return str(out)


def _render_ablations_figure(res_root: Path, fig_dir: Path) -> str | None:
    needed = [
        res_root / "breakout_pong",
        res_root / "ablation_layernorm",
        res_root / "ablation_multitask",
        res_root / "ablation_forward_transfer",
        res_root / "ablation_scratch_breakout",
        res_root / "ablation_scratch_pong",
        res_root / "ablation_sticky_s0",
        res_root / "ablation_sticky_s025",
        res_root / "ablation_sticky_s05",
        res_root / "ablation_clear_kl",
    ]
    if not all(p.is_dir() for p in needed):
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _setup_editorial_style(plt)
    bp = load_results(res_root / "breakout_pong")
    ln = load_results(res_root / "ablation_layernorm")
    mt = load_results(res_root / "ablation_multitask")
    ft = load_results(res_root / "ablation_forward_transfer")
    sb = load_results(res_root / "ablation_scratch_breakout")
    sp = load_results(res_root / "ablation_scratch_pong")
    kl = load_results(res_root / "ablation_clear_kl")

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.0))
    ax_a, ax_b, ax_c = axes[0, 0], axes[0, 1], axes[0, 2]
    ax_d, ax_e, ax_f = axes[1, 0], axes[1, 1], axes[1, 2]

    # Panel A: LayerNorm Asymmetry (PPO vs SAC, 5 seeds) — Norm AUC & Final Dormant %
    ln_items = [
        ("PPO\n(+LN)", bp["ppo"]),
        ("PPO\n(No LN)", ln["ppo(use_layernorm=False)"]),
        ("SAC\n(+LN)", bp["sac"]),
        ("SAC\n(No LN)", ln["sac(use_layernorm=False)"]),
    ]
    x = np.arange(len(ln_items))
    aucs = [mean_se([summarize_trace(t)["mean_norm_auc"] for t in trs]) for _, trs in ln_items]
    dorms = [
        mean_se([100.0 * float(max(t.eval_points, key=lambda e: e.step).diagnostics["dormant_frac"]) for t in trs])
        for _, trs in ln_items
    ]
    w = 0.36
    b1 = ax_a.bar(x - w / 2, [m for m, _ in aucs], yerr=[e for _, e in aucs], width=w, color="#1D4ED8", alpha=0.88, capsize=3)
    ax_a.set_ylabel("Normalized AUC", color="#1D4ED8")
    ax_a.set_ylim(0.0, 0.82)
    ax_a.set_xticks(x, [lbl for lbl, _ in ln_items])
    ax_a.set_title("A. LayerNorm Asymmetry (5 Seeds)")
    ax_a.grid(True, axis="y", alpha=0.45)
    ax_a.spines["top"].set_visible(False)

    ax_a2 = ax_a.twinx()
    b2 = ax_a2.bar(x + w / 2, [m for m, _ in dorms], yerr=[e for _, e in dorms], width=w, color="#DC2626", alpha=0.80, capsize=3)
    ax_a2.set_ylabel("Final Dormant Units (%)", color="#DC2626")
    ax_a2.set_ylim(0.0, 102.0)
    ax_a2.spines["top"].set_visible(False)
    for xi, (dm, dse) in enumerate(dorms):
        ax_a2.text(xi + w / 2, dm + dse + 2.0, f"{dm:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if xi == 3 else "normal", color="#991B1B")
    ax_a.legend([b1, b2], ["Norm AUC (left)", "Final Dormant % (right)"], loc="upper left", frameon=False, fontsize=8.0)

    # Panel B: Sequential Continual vs. 100-Round Multi-Task Oracle vs. SAC-CLEAR (40M frames)
    mt_algos = [
        ("PPO", bp["ppo"], mt["ppo"]),
        ("SOAP", bp["ppo(opt=hb:SOAP)"], mt["ppo(opt=hb:SOAP)"]),
        ("GRU", bp["ppo_gru"], mt["ppo_gru"]),
        ("SAC", bp["sac"], mt["sac"]),
        ("Rainbow", bp["rainbow"], mt["rainbow"]),
    ]
    xb = np.arange(len(mt_algos) + 1)
    seq_vals = [mean_se([summarize_trace(t)["mean_norm_auc"] for t in s]) for _, s, _ in mt_algos]
    mt_vals = [mean_se([summarize_trace(t)["mean_norm_auc"] for t in m]) for _, _, m in mt_algos]
    sc_m, sc_se = mean_se([summarize_trace(t)["mean_norm_auc"] for t in bp["sac_clear"]])

    ax_b.bar(xb[:-1] - w / 2, [m for m, _ in seq_vals], yerr=[e for _, e in seq_vals], width=w, color="#64748B", alpha=0.85, capsize=2.5, label="Continual (2 Rounds)")
    ax_b.bar(xb[:-1] + w / 2, [m for m, _ in mt_vals], yerr=[e for _, e in mt_vals], width=w, color="#059669", alpha=0.88, capsize=2.5, label="Multi-Task Oracle (100R)")
    ax_b.bar([xb[-1]], [sc_m], yerr=[sc_se], width=0.52, color="#1D4ED8", alpha=0.92, capsize=2.5, label="Continual SAC-CLEAR")
    ax_b.text(xb[-1], sc_m + sc_se + 0.02, f"{sc_m:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E3A8A")
    for idx_mt in (3, 4):
        m_v, se_v = mt_vals[idx_mt]
        ax_b.text(xb[idx_mt] + w / 2, m_v + se_v + 0.02, f"{m_v:.2f}", ha="center", va="bottom", fontsize=7.6, color="#065F46")
    ax_b.set_xticks(xb, [lbl for lbl, _, _ in mt_algos] + ["SAC-\nCLEAR"], fontsize=8.5)
    ax_b.set_ylabel("Normalized AUC (40M Frames)")
    ax_b.set_ylim(0.0, 1.18)
    ax_b.set_title("B. Capacity Oracle vs. Sequential Forgetting")
    ax_b.grid(True, axis="y", alpha=0.45)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper left", frameon=False, fontsize=7.8)

    # Panel C: Directional Forward Transfer (Normalized Δ vs 10M Scratch)
    ft_algos = [("Rainbow", "rainbow"), ("PPO-GRU", "ppo_gru"), ("PPO", "ppo"), ("SAC-CLEAR", "sac_clear"), ("SAC", "sac")]
    xc = np.arange(len(ft_algos))
    bo_deltas, pg_deltas = [], []
    for _, key in ft_algos:
        bo_scr = float(np.mean([normalize_score("breakout", _score_at_step(t.eval_points, 2500000, "breakout")) for t in sb[key]]))
        bo_aft = float(np.mean([normalize_score("breakout", _score_at_step(t.eval_points, 5000000, "breakout")) for t in ft[key]]))
        pg_scr = float(np.mean([normalize_score("pong", _score_at_step(t.eval_points, 2500000, "pong")) for t in sp[key]]))
        pg_aft = float(np.mean([normalize_score("pong", _score_at_step(t.eval_points, 5000000, "pong")) for t in bp[key]]))
        bo_deltas.append(bo_aft - bo_scr)
        pg_deltas.append(pg_aft - pg_scr)
    ax_c.bar(xc - w / 2, bo_deltas, width=w, color="#D97706", alpha=0.86, label="Pong → Breakout Δ")
    ax_c.bar(xc + w / 2, pg_deltas, width=w, color="#0891B2", alpha=0.86, label="Breakout → Pong Δ")
    ax_c.axhline(0.0, color="#475569", linewidth=0.9, linestyle="--")
    ax_c.set_xticks(xc, [lbl for lbl, _ in ft_algos], fontsize=8.3)
    ax_c.set_ylabel("Forward Transfer Δ (Normalized)")
    ax_c.set_title("C. Asymmetric Directional Forward Transfer")
    ax_c.grid(True, axis="y", alpha=0.55)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="lower left", frameon=False, fontsize=8.0)

    # Panel D: Sticky-Action Training-Regime Generalization (PPO-GRU s=0.25 > s=0.0 everywhere!)
    eval_xs = np.array([0.0, 0.1, 0.25, 0.5])
    eval_keys = ["breakout:s0", "breakout:s0.1", "breakout", "breakout:s0.5"]
    st_series = [
        ("GRU · Train s=0.0", "ablation_sticky_s0", "ppo_gru", "#94A3B8", "--", "o"),
        ("GRU · Train s=0.25", "ablation_sticky_s025", "ppo_gru", "#059669", "-", "s"),
        ("GRU · Train s=0.5", "ablation_sticky_s05", "ppo_gru", "#0891B2", ":", "^"),
        ("PPO · Train s=0.0", "ablation_sticky_s0", "ppo", "#D97706", "--", "o"),
        ("SAC · Train s=0.0", "ablation_sticky_s0", "sac", "#2563EB", "-", "D"),
        ("SAC · Train s=0.25", "ablation_sticky_s025", "sac", "#7C3AED", "-.", "v"),
    ]
    for lbl, folder, algo, col, ls, mk in st_series:
        trs = load_results(res_root / folder)[algo]
        ms, ses = [], []
        for ek in eval_keys:
            m, se = mean_se([_score_at_step(tr.eval_points, tr.phases[-1].end_step, ek) for tr in trs])
            ms.append(m)
            ses.append(se)
        ax_d.plot(eval_xs, ms, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=1.9, markersize=5.0)
        ax_d.fill_between(eval_xs, np.array(ms) - np.array(ses), np.array(ms) + np.array(ses), color=col, alpha=0.10)
    ax_d.set_xticks(eval_xs, ["0.0", "0.1\n(unseen)", "0.25", "0.5"])
    ax_d.set_xlabel("Evaluation Sticky Action Probability")
    ax_d.set_ylabel("20M-Frame Breakout Score")
    ax_d.set_title("D. Sticky Regime: GRU Beats s=0 When Trained at s=0.25")
    ax_d.grid(True, alpha=0.55)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(loc="lower left", frameon=False, fontsize=7.4, ncol=2)

    # Panel E: CLEAR KL Distillation Sweep — Early-Policy Crystallization Trade-off
    kl_vals = [0.0, 0.1, 0.5, 2.0]
    kl_names = [f"ppo_clear(kl_coef={v})" for v in kl_vals]
    bo_r0 = [mean_se([summarize_trace(t)["per_game"]["breakout"]["rounds"][0]["end_score"] for t in kl[n]]) for n in kl_names]
    pg_ret = [mean_se([summarize_trace(t)["per_game"]["pong"]["rounds"][1]["return_score"] for t in kl[n]]) for n in kl_names]
    xk = np.arange(len(kl_vals))
    l1 = ax_e.errorbar(xk, [m for m, _ in bo_r0], yerr=[e for _, e in bo_r0], color="#2563EB", marker="o", linewidth=2.1, capsize=3)
    ax_e.set_xticks(xk, [str(v) for v in kl_vals])
    ax_e.set_xlabel("On-Policy CLEAR KL Coefficient (kl_coef)")
    ax_e.set_ylabel("Breakout R0 End Return", color="#2563EB")
    ax_e.set_ylim(0.0, 320.0)
    ax_e.set_title("E. On-Policy CLEAR KL: Early Crystallization")
    ax_e.grid(True, alpha=0.55)
    ax_e.spines["top"].set_visible(False)

    ax_e2 = ax_e.twinx()
    l2 = ax_e2.errorbar(xk, [m for m, _ in pg_ret], yerr=[e for _, e in pg_ret], color="#059669", marker="s", linewidth=2.1, linestyle="--", capsize=3)
    ax_e2.set_ylabel("Pong Return After Breakout", color="#059669")
    ax_e2.set_ylim(-18.0, 4.0)
    ax_e2.spines["top"].set_visible(False)
    ax_e.legend([l1, l2], ["Breakout R0 End (left)", "Pong R1 Return (right)"], loc="center right", frameon=False, fontsize=8.0)

    # Panel F: Off-Policy ReDo vs. Hybrid Replay Dissociation on 17-Game Atari (Acq vs Dormancy %)
    g17 = load_results(res_root / "atari_17g")
    f_items = [("Rainbow", "rainbow"), ("Rainbow\n+ReDo", "rainbow_redo"), ("Rainbow\n+CLEAR", "rainbow_clear"), ("SAC\n+CLEAR", "sac_clear")]
    xf = np.arange(len(f_items))
    acqs_f, dorms_f = [], []
    for _, key in f_items:
        trs = g17[key]
        acqs_f.append(
            mean_se([
                float(np.mean([normalize_score(ph.game, _score_at_step(t.eval_points, ph.end_step, ph.key)) for ph in t.phases]))
                for t in trs
            ])
        )
        dorms_f.append(
            mean_se([
                100.0 * float(np.mean([ep.diagnostics["dormant_frac"] for ep in t.eval_points if "dormant_frac" in ep.diagnostics]))
                for t in trs
            ])
        )
    f1 = ax_f.bar(xf - w / 2, [m for m, _ in acqs_f], yerr=[e for _, e in acqs_f], width=w, color="#7C3AED", alpha=0.88, capsize=3)
    ax_f.set_xticks(xf, [lbl for lbl, _ in f_items], fontsize=8.5)
    ax_f.set_ylabel("17-Game Mean Acquisition", color="#7C3AED")
    ax_f.set_ylim(0.0, 1.82)
    ax_f.set_title("F. Off-Policy ReDo vs. Replay (17-Game Atari)")
    ax_f.grid(True, axis="y", alpha=0.45)
    ax_f.spines["top"].set_visible(False)

    ax_f2 = ax_f.twinx()
    f2 = ax_f2.bar(xf + w / 2, [m for m, _ in dorms_f], yerr=[e for _, e in dorms_f], width=w, color="#DC2626", alpha=0.80, capsize=3)
    ax_f2.set_ylabel("17-Game Mean Dormant (%)", color="#DC2626")
    ax_f2.set_ylim(0.0, 102.0)
    ax_f2.spines["top"].set_visible(False)
    for xi, (dm, dse) in enumerate(dorms_f):
        ax_f2.text(xi + w / 2, dm + dse + 2.0, f"{dm:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if xi == 1 else "normal", color="#991B1B")
    ax_f.text(1 - w / 2, acqs_f[1][0] + acqs_f[1][1] + 0.04, f"{acqs_f[1][0]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#5B21B6")
    ax_f.legend([f1, f2], ["On-Task Acq (left)", "Mean Dormant % (right)"], loc="upper right", frameon=False, fontsize=8.0)

    fig.suptitle("Cartridge Controlled Scientific Ablations (Multi-Seed GPU Evidence)", fontsize=14.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    out = fig_dir / "ablations_summary.png"
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")
    return str(out)


def _render_architecture_diagram(fig_dir: Path) -> str:
    """Render a crisp, publication-grade editorial diagram of Cartridge's boundary-free evaluation loop."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    fig, ax = plt.subplots(figsize=(16.0, 4.2), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(0.0, 4.2)
    ax.axis("off")

    # Title strip
    ax.text(
        8.0,
        3.90,
        "Cartridge Evaluation Architecture — Strictly Boundary-Free Visual Continual RL",
        ha="center",
        va="center",
        fontsize=12.8,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        8.0,
        3.56,
        "Zero PyTorch in core  ·  Zero oracle task IDs or phase-switch hooks  ·  Continuous frozen probes & rliable exports",
        ha="center",
        va="center",
        fontsize=9.0,
        color="#64748B",
    )

    def _card(
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        edge: str,
        fill: str,
        header_bg: str,
        step_tag: str,
        title: str,
        lines: list[str],
        pill: tuple[str, str, str] | None = None,
    ) -> None:
        # Subtle drop shadow
        ax.add_patch(
            FancyBboxPatch(
                (x + 0.05, y - 0.06),
                w,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.16",
                facecolor="#CBD5E1",
                edgecolor="none",
                alpha=0.45,
                zorder=1,
            )
        )
        # Main card body
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.16",
                facecolor=fill,
                edgecolor=edge,
                linewidth=1.6,
                zorder=2,
            )
        )
        # Header band: rounded top corners + crisp flat bottom edge
        hh = 0.54
        ax.add_patch(
            FancyBboxPatch(
                (x, y + h - hh),
                w,
                hh,
                boxstyle="round,pad=0.0,rounding_size=0.15",
                facecolor=header_bg,
                edgecolor="none",
                zorder=3,
            )
        )
        ax.add_patch(
            Rectangle(
                (x, y + h - hh),
                w,
                0.18,
                facecolor=header_bg,
                edgecolor="none",
                zorder=3,
            )
        )
        # Crisp outer border stroke over header so rounded top stays sharp
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.16",
                facecolor="none",
                edgecolor=edge,
                linewidth=1.6,
                zorder=4,
            )
        )
        ax.text(
            x + 0.18,
            y + h - hh / 2,
            f"{step_tag}  {title}",
            ha="left",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#FFFFFF",
            zorder=5,
        )
        # Body bullets
        body_top = y + h - hh - 0.24
        step_y = 0.31
        for idx, line in enumerate(lines):
            ax.text(
                x + 0.18,
                body_top - idx * step_y,
                line,
                ha="left",
                va="top",
                fontsize=8.35,
                color="#1E293B",
                zorder=5,
            )
        if pill is not None:
            p_txt, p_bg, p_fg = pill
            pw = w - 0.36
            ax.add_patch(
                FancyBboxPatch(
                    (x + 0.18, y + 0.16),
                    pw,
                    0.35,
                    boxstyle="round,pad=0.0,rounding_size=0.09",
                    facecolor=p_bg,
                    edgecolor="none",
                    zorder=5,
                )
            )
            ax.text(
                x + 0.18 + pw / 2,
                y + 0.335,
                p_txt,
                ha="center",
                va="center",
                fontsize=7.95,
                fontweight="bold",
                color=p_fg,
                zorder=6,
            )

    cy, ch = 0.42, 2.76
    _card(
        0.25,
        cy,
        3.05,
        ch,
        edge="#334155",
        fill="#F8FAFC",
        header_bg="#0F172A",
        step_tag="01",
        title="Schedule Algebra",
        lines=[
            "• Composable Phase + Schedule",
            "• +  concat · *  loop · reconfigure()",
            "• Sticky, episodic, theme, POMDP",
            "• 8 bundled canonical JSON tracks",
        ],
        pill=("cartridge/schedule.py", "#E2E8F0", "#0F172A"),
    )

    _card(
        4.10,
        cy,
        3.40,
        ch,
        edge="#1D4ED8",
        fill="#EFF6FF",
        header_bg="#1D4ED8",
        step_tag="02",
        title="Pure-C11 RGB Engine",
        lines=[
            "• 17 procedural Atari games in C11",
            "• Native 4-frame (12, 64, 64) RGB",
            "• ~700k FPS · zero-copy buffers",
            "• Hot-swaps games & shifts in place",
        ],
        pill=("STRICTLY ZERO TASK IDs", "#FEE2E2", "#991B1B"),
    )

    _card(
        8.75,
        cy,
        3.05,
        ch,
        edge="#059669",
        fill="#ECFDF5",
        header_bg="#059669",
        step_tag="03",
        title="Standalone Agent",
        lines=[
            "• Single-file Agent submission",
            "• Zero shared helper imports",
            "• Eval-isolated frozen policy hook",
            "• Disjoint HPO (tune ∉ eval seeds)",
        ],
        pill=("submissions/*.py (20 baselines)", "#D1FAE5", "#065F46"),
    )

    _card(
        12.65,
        cy,
        3.10,
        ch,
        edge="#7C3AED",
        fill="#F5F3FF",
        header_bg="#7C3AED",
        step_tag="04",
        title="Probes & Reports",
        lines=[
            "• Continuous frozen-policy curves",
            "• Forgetting Δ & Plasticity Δ",
            "• Dormant neuron % & eRank",
            "• rliable IQM · 95% CIs · LaTeX",
        ],
        pill=("cartridge report --suite", "#EDE9FE", "#5B21B6"),
    )

    # Arrow 1 -> 2: Schedule -> Engine
    ax.add_patch(
        FancyArrowPatch(
            (3.34, cy + ch * 0.50),
            (4.06, cy + ch * 0.50),
            arrowstyle="-|>,head_length=7,head_width=4.5",
            color="#334155",
            linewidth=1.9,
            zorder=5,
        )
    )
    ax.text(3.70, cy + ch * 0.50 + 0.16, "phases", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#475569")

    # Closed loop 2 <-> 3: (obs, rewards, dones) top, actions bottom
    ax.add_patch(
        FancyArrowPatch(
            (7.54, cy + ch * 0.63),
            (8.71, cy + ch * 0.63),
            arrowstyle="-|>,head_length=7,head_width=4.5",
            color="#1D4ED8",
            linewidth=2.0,
            zorder=5,
        )
    )
    ax.text(8.12, cy + ch * 0.63 + 0.14, "(obs, r, d)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#1E3A8A")

    ax.add_patch(
        FancyArrowPatch(
            (8.71, cy + ch * 0.35),
            (7.54, cy + ch * 0.35),
            arrowstyle="-|>,head_length=7,head_width=4.5",
            color="#059669",
            linewidth=2.0,
            zorder=5,
        )
    )
    ax.text(8.12, cy + ch * 0.35 - 0.14, "18 actions", ha="center", va="top", fontsize=8.1, fontweight="bold", color="#065F46")

    # Arrow 3 -> 4: Frozen policy & telemetry -> Reports
    ax.add_patch(
        FancyArrowPatch(
            (11.84, cy + ch * 0.50),
            (12.61, cy + ch * 0.50),
            arrowstyle="-|>,head_length=7,head_width=4.5",
            color="#7C3AED",
            linewidth=1.9,
            zorder=5,
        )
    )
    ax.text(12.22, cy + ch * 0.50 + 0.16, "probes", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#5B21B6")

    out = fig_dir / "cartridge_architecture.png"
    fig.savefig(out, dpi=200, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {out}")
    return str(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Render editorial figures and trained GIFs from Cartridge results")
    ap.add_argument("--results-root", default="results/campaign", help="Root directory containing per-benchmark folders")
    ap.add_argument("--fig-dir", default="figures", help="Destination directory for rendered figures and GIFs")
    ap.add_argument("--extras", action="store_true", help="Also render per-benchmark canary bar charts and extra GIFs")
    args = ap.parse_args()

    res_root = Path(args.results_root)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    g_out = save_gallery_figure(str(fig_dir / "cartridge_gallery.png"), scale=3, seed=7)
    print(f"Saved {g_out}")
    _render_architecture_diagram(fig_dir)

    suite = load_suite(res_root, benchmarks=CANONICAL_BENCHMARKS)
    if len(suite) == len(CANONICAL_BENCHMARKS):
        f_out = plot_suite_forest(
            suite,
            fig_dir / "suite_forest.png",
            compare="ppo",
            title="Cartridge Cross-Benchmark Aggregate (All 7 Core Schedules · 24 Full-Suite Neural Baselines)",
            min_benchmarks=len(CANONICAL_BENCHMARKS),
        )
        print(f"Saved {f_out}")

    for bench_name, title in [
        ("breakout_pong", "Breakout ↔ Pong (2 Rounds, 5 Seeds, 100% RGB, Boundary-Free)"),
        ("breakout_pong_loop", "Breakout ↔ Pong 6-Round Plasticity & Forgetting Loop (120M Frames)"),
        ("sticky_breakout", "Sticky-Action Generalization & Stochasticity Shift (s=0.0 → 0.25 → 0.5 → 0.0)"),
        ("delayed_breakout", "Delayed Episodic vs. Dense Credit Assignment on Breakout (Episodic ↔ Dense)"),
        ("atari_4g", "4-Game Continual Atari Loop (Breakout · Pong · Space Invaders · Ms. Pac-Man)"),
        ("reconfig_breakout", "Breakout Reconfiguration (Normal → Theme+1.25× → Partial → Normal)"),
        ("procedural_gen", "Procedural Memorization vs. Generalization (Berzerk · Kangaroo, 8 Train Seeds vs. Unseen)"),
    ]:
        bdir = res_root / bench_name
        if not bdir.is_dir():
            continue
        runs = load_results(bdir)
        inc = None if args.extras else SHOWCASE_SUBSETS.get(bench_name)
        c_out = plot_continuous_curves(runs, fig_dir / f"{bench_name}_curves.png", title=title, include=inc)
        print(f"Saved {c_out}")
        if bench_name == "breakout_pong_loop":
            d_out = plot_diagnostics(
                runs,
                fig_dir / "breakout_pong_loop_diagnostics.png",
                title="Representation Health Over 120M Continual Frames (Breakout ↔ Pong 6-Round Loop)",
                include=None if args.extras else DIAG_SUBSET,
            )
            print(f"Saved {d_out}")
        has_repeated = any(
            len(info["rounds"]) >= 2
            for trs in runs.values()
            for info in summarize_trace(trs[0])["per_game"].values()
        )
        if args.extras and has_repeated and any(k != "random" for k in runs):
            k_out = plot_canaries(runs, fig_dir / f"{bench_name}_canaries.png")
            print(f"Saved {k_out}")

    opt_dir = res_root / "breakout_pong_optimizers"
    if opt_dir.is_dir():
        opt_runs = load_results(opt_dir)
        base_fin = float(
            np.mean([summarize_trace(t)["per_game"]["breakout"]["eval_final"] for t in opt_runs.get("ppo", [])])
        ) if "ppo" in opt_runs else 1.0
        pretty_map = {
            "ppo(opt=hb:SOAP)": "hb:SOAP",
            "ppo": "AdamW",
            "ppo(opt=hb:Muon)": "hb:Muon",
            "ppo(opt=hb:LaProp)": "hb:LaProp",
            "ppo(opt=sgdm)": "SGDM",
        }
        labeled_opt: dict[str, list[Any]] = {}
        for k, trs in opt_runs.items():
            fin = float(np.mean([summarize_trace(t)["per_game"]["breakout"]["eval_final"] for t in trs]))
            ratio = fin / max(base_fin, 1e-6)
            short_k = pretty_map.get(k, k)
            labeled_opt[f"{short_k} ({fin:.0f} final · {ratio:.1f}×)"] = trs
        o_out = plot_continuous_curves(
            labeled_opt,
            fig_dir / "heavyball_optimizers.png",
            title="PPO Optimizer Geometry on Breakout ↔ Pong (5 Fairly PrismBO-Tuned Optimizers, 5 Seeds)",
        )
        print(f"Saved {o_out}")

    _render_atari_17g_figure(res_root, fig_dir)
    _render_ablations_figure(res_root, fig_dir)

    bp_dir = res_root / "breakout_pong"
    if bp_dir.is_dir():
        _render_transfer_gifs(bp_dir, fig_dir, extras=args.extras)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
