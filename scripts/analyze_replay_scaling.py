#!/usr/bin/env python3
"""Quantitative scaling-law analysis and editorial figure suite for Rainbow replay-buffer ablation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import linregress

from cartridge.games import GAME_LIST, normalize_score
from cartridge.metrics import (
    RunTrace,
    _score_at_step,
    bootstrap_iqm_ci,
    iqm,
    mean_se,
    paired_bootstrap_ci,
    probability_of_improvement,
    summarize_trace,
)
from cartridge.report import _setup_editorial_style

ROOT = Path(__file__).resolve().parent.parent
RES_ROOT = ROOT / "results" / "rainbow_replay_scaling"
HP_ROOT = ROOT / "submissions" / "tuned" / "rainbow_replay_scaling"
FIG_DIR = ROOT / "figures" / "replay_scaling"

BUF_ORDER: list[tuple[str, int, str]] = [
    ("rainbow_buf_2k", 2_048, "2k"),
    ("rainbow_buf_10k", 10_000, "10k"),
    ("rainbow_buf_50k", 50_000, "50k"),
    ("rainbow_buf_250k", 250_000, "250k"),
    ("rainbow_buf_1m", 1_000_000, "1M"),
    ("rainbow_buf_2p5m", 2_500_000, "2.5M"),
    ("rainbow_buf_3p5m", 3_500_000, "3.5M"),
    ("rainbow_buf_5m", 5_000_000, "5M"),
    ("rainbow_buf_10m", 10_000_000, "10M"),
]
BUF_SIZE_BY_NAME = {nm: sz for nm, sz, _ in BUF_ORDER}
BUF_LABEL_BY_NAME = {nm: lbl for nm, _, lbl in BUF_ORDER}

CORE_7_BENCHES = [
    "breakout_pong_tuned",
    "breakout_pong_loop",
    "sticky_breakout",
    "delayed_breakout",
    "procedural_gen",
    "reconfig_breakout",
    "atari_4g",
]
CORE_7_README_KEYS = {
    "breakout_pong_tuned": "breakout_pong",
    "breakout_pong_loop": "breakout_pong_loop",
    "sticky_breakout": "sticky_breakout",
    "delayed_breakout": "delayed_breakout",
    "procedural_gen": "procedural_gen",
    "reconfig_breakout": "reconfig_breakout",
    "atari_4g": "atari_4g",
}

# Published reference baselines from Cartridge README.md (mean Norm AUC)
README_REFS: dict[str, dict[str, float]] = {
    "sac_clear": {
        "breakout_pong": 1.002,
        "breakout_pong_loop": 1.009,
        "sticky_breakout": 1.606,
        "delayed_breakout": 1.984,
        "procedural_gen": 0.258,
        "reconfig_breakout": 0.789,
        "atari_4g": 0.684,
        "atari_17g": 0.125,
        "suite_iqm": 0.973,
    },
    "rainbow_clear": {
        "breakout_pong": 0.861,
        "breakout_pong_loop": 0.757,
        "sticky_breakout": 1.688,
        "delayed_breakout": 0.978,
        "procedural_gen": 0.789,
        "reconfig_breakout": 0.640,
        "atari_4g": 0.308,
        "atari_17g": 0.069,
        "suite_iqm": 0.811,
    },
    "rainbow": {
        "breakout_pong": 0.669,
        "breakout_pong_loop": 0.758,
        "sticky_breakout": 1.686,
        "delayed_breakout": 1.402,
        "procedural_gen": 0.632,
        "reconfig_breakout": 0.569,
        "atari_4g": 0.277,
        "atari_17g": 0.042,
        "suite_iqm": 0.729,
    },
    "ppo": {
        "breakout_pong": 0.560,
        "breakout_pong_loop": 0.805,
        "sticky_breakout": 1.172,
        "delayed_breakout": 0.396,
        "procedural_gen": 0.103,
        "reconfig_breakout": 0.500,
        "atari_4g": 0.251,
        "atari_17g": 0.018,
        "suite_iqm": 0.503,
    },
}

DIAG_KEYS = [
    "buf_active_game_frac",
    "buf_game_entropy",
    "buf_num_games",
    "sample_age_steps",
    "action_agree",
    "c51_loss",
    "td_abs_err",
    "q_mean",
    "q_std",
    "q_max",
    "q_dist_entropy",
    "q_target_gap",
    "grad_norm",
    "weight_norm",
    "dormant_frac",
    "conv_dormant_frac",
    "feature_rank",
    "effective_rr",
]

COLORS = {
    "cobalt": "#1D4ED8",
    "red": "#DC2626",
    "emerald": "#059669",
    "amber": "#D97706",
    "violet": "#7C3AED",
    "cyan": "#0891B2",
    "slate": "#334155",
    "muted": "#64748B",
    "rose": "#DB2777",
    "orange": "#EA580C",
}


def _load_bench(bench_dir: Path) -> dict[str, list[RunTrace]]:
    out: dict[str, list[RunTrace]] = {}
    if not bench_dir.is_dir():
        return out
    for sub_dir in sorted(bench_dir.iterdir()):
        if not sub_dir.is_dir():
            continue
        trs = [RunTrace.load(p) for p in sorted(sub_dir.glob("seed_*.json"))]
        if trs:
            trs.sort(key=lambda t: t.seed)
            out[sub_dir.name] = trs
    return out


def _logistic_log10(x: np.ndarray, lo: float, hi: float, log_b50: float, k: float) -> np.ndarray:
    return lo + (hi - lo) / (1.0 + np.power(10.0, -k * (np.log10(x) - log_b50)))


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _format_buf_axis(ax: plt.Axes, sizes: list[int] | None = None) -> None:
    ax.set_xscale("log")
    if sizes is None:
        sizes = [2_048, 10_000, 50_000, 250_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000]
    else:
        # Drop 3.5M tick label if both 2.5M and 5M are present to eliminate crowding while preserving exact log positions
        if 2_500_000 in sizes and 3_500_000 in sizes and 5_000_000 in sizes:
            sizes = [s for s in sizes if s != 3_500_000]
    lbl_map = {sz: lbl for _, sz, lbl in BUF_ORDER}
    labels = [lbl_map.get(s, f"{s // 1000}k" if s < 1_000_000 else f"{s / 1e6:g}M") for s in sizes]
    ax.set_xticks(sizes)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())


def _compute_bench_stats(data: dict[str, list[RunTrace]], ref_name: str = "rainbow_buf_50k") -> dict[str, Any]:
    ref_aucs: list[float] = []
    if ref_name in data:
        ref_aucs = [summarize_trace(t)["mean_norm_auc"] for t in data[ref_name]]

    out: dict[str, Any] = {}
    for nm, bsz, lbl in BUF_ORDER:
        if nm not in data:
            continue
        trs = data[nm]
        sums = [summarize_trace(t) for t in trs]
        aucs = [float(s["mean_norm_auc"]) for s in sums]
        fins = [float(s["mean_norm_final"]) for s in sums]
        am, ase = mean_se(aucs)
        fm, fse = mean_se(fins)
        iqm_pt, iqm_lo, iqm_hi = bootstrap_iqm_ci(aucs, seed=0)

        entry: dict[str, Any] = {
            "buffer_size": bsz,
            "label": lbl,
            "n_seeds": len(trs),
            "norm_auc_mean": am,
            "norm_auc_se": ase,
            "norm_auc_iqm": iqm_pt,
            "norm_auc_iqm_ci": [iqm_lo, iqm_hi],
            "norm_final_mean": fm,
            "norm_final_se": fse,
            "forgetting_norm_mean": float(np.nanmean([s["mean_norm_forgetting"] for s in sums]))
            if any(math.isfinite(s["mean_norm_forgetting"]) for s in sums)
            else None,
            "plasticity_norm_mean": float(np.nanmean([s["mean_norm_plasticity"] for s in sums]))
            if any(math.isfinite(s["mean_norm_plasticity"]) for s in sums)
            else None,
            "mean_sps": float(np.mean([t.sps for t in trs])),
            "mean_wall_s": float(np.mean([t.total_wall_seconds for t in trs])),
            "diagnostics": {},
            "end_diagnostics": {},
            "per_game": {},
        }

        if ref_aucs and len(ref_aucs) == len(aucs):
            dm, dlo, dhi = paired_bootstrap_ci(aucs, ref_aucs, seed=0)
            entry["delta_vs_50k"] = [dm, dlo, dhi]
            entry["p_gt_50k"] = float(probability_of_improvement(aucs, ref_aucs))
        elif ref_aucs:
            entry["delta_vs_50k"] = [am - float(np.mean(ref_aucs)), float("nan"), float("nan")]
            entry["p_gt_50k"] = float(probability_of_improvement(aucs, ref_aucs))

        for dk in DIAG_KEYS:
            vals = [float(s["diagnostics"][dk]) for s in sums if dk in s["diagnostics"] and math.isfinite(s["diagnostics"][dk])]
            if vals:
                dm, dse = mean_se(vals)
                entry["diagnostics"][dk] = {"mean": dm, "se": dse}
            end_vals = [
                float(t.eval_points[-1].diagnostics[dk])
                for t in trs
                if t.eval_points and dk in t.eval_points[-1].diagnostics and math.isfinite(t.eval_points[-1].diagnostics[dk])
            ]
            if end_vals:
                em, ese = mean_se(end_vals)
                entry["end_diagnostics"][dk] = {"mean": em, "se": ese}

        games = list(sums[0]["per_game"].keys())
        for g in games:
            g_aucs = [float(s["per_game"][g]["eval_auc"]) for s in sums]
            g_fins = [float(s["per_game"][g]["eval_final"]) for s in sums]
            g_peaks = [float(s["per_game"][g]["eval_peak"]) for s in sums]
            g_info: dict[str, Any] = {
                "eval_auc_mean": mean_se(g_aucs)[0],
                "eval_auc_se": mean_se(g_aucs)[1],
                "eval_final_mean": mean_se(g_fins)[0],
                "eval_final_se": mean_se(g_fins)[1],
                "eval_peak_mean": mean_se(g_peaks)[0],
                "norm_auc_mean": float(np.mean([s["per_game"][g]["norm_auc"] for s in sums])),
                "norm_final_mean": float(np.mean([s["per_game"][g]["norm_final"] for s in sums])),
            }
            rounds = sums[0]["per_game"][g]["rounds"]
            if rounds:
                g_info["rounds"] = []
                for r_idx in range(len(rounds)):
                    rm: dict[str, float] = {}
                    for k in ("return_score", "min_away", "end_score", "forgetting_canary", "plasticity_canary"):
                        rvals = [float(s["per_game"][g]["rounds"][r_idx][k]) for s in sums]
                        finite = [v for v in rvals if math.isfinite(v)]
                        rm[k] = float(np.mean(finite)) if finite else float("nan")
                    g_info["rounds"].append(rm)
            entry["per_game"][g] = g_info
        out[nm] = entry
    return out


def _compute_atari_17g_extras(data: dict[str, list[RunTrace]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for nm, _, lbl in BUF_ORDER:
        if nm not in data:
            continue
        trs = data[nm]
        acq_list, p16_list, ret10_list, mats = [], [], [], []
        for t in trs:
            end_ep = max(t.eval_points, key=lambda e: e.step)
            p_vals = [normalize_score(g, end_ep.scores[g]) for g in GAME_LIST[:-1]]
            p16_list.append(float(np.mean(p_vals)))
            ret10_list.append(float(sum(v >= 0.10 for v in p_vals)))
            acq_list.append(float(np.mean([normalize_score(ph.game, _score_at_step(t.eval_points, ph.end_step, ph.game)) for ph in t.phases])))
            mat = np.zeros((17, 17), dtype=np.float64)
            for r_i, ph in enumerate(t.phases):
                for c_j, g in enumerate(GAME_LIST):
                    mat[r_i, c_j] = normalize_score(g, _score_at_step(t.eval_points, ph.end_step, g))
            mats.append(mat)
        out[nm] = {
            "label": lbl,
            "acq_mean": mean_se(acq_list)[0],
            "acq_se": mean_se(acq_list)[1],
            "p16_mean": mean_se(p16_list)[0],
            "p16_se": mean_se(p16_list)[1],
            "games_ge_010_mean": mean_se(ret10_list)[0],
            "games_ge_010_se": mean_se(ret10_list)[1],
            "matrix": np.mean(mats, axis=0).tolist(),
        }
    return out


def _compute_hpo_summary() -> dict[str, Any]:
    out: dict[str, Any] = {"continual": {}, "stationary": {}}
    for mode, hp_dir, trial_dir in [
        ("continual", HP_ROOT, RES_ROOT / "hpo_breakout_pong"),
        ("stationary", HP_ROOT / "stationary", RES_ROOT / "hpo_stationary_breakout"),
    ]:
        for nm, bsz, lbl in BUF_ORDER:
            bp = hp_dir / f"{nm}.json"
            if not bp.is_file():
                continue
            d = json.loads(bp.read_text(encoding="utf-8"))
            trials = []
            jl = trial_dir / nm / "hpo_trials.jsonl"
            if jl.is_file():
                for line in jl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        trials.append({"trial_id": row["trial_id"], "score": row["score"], "params": row["params"]})
            out[mode][nm] = {
                "buffer_size": bsz,
                "label": lbl,
                "best_score": float(d["best_score"]),
                "best_trial_id": int(d["best_trial_id"]),
                "best_hparams": dict(d["best_hparams"]),
                "n_trials": int(d["n_trials"]),
                "trials": trials,
            }
    return out


def _compute_early_switch_drag(bp_data: dict[str, list[RunTrace]]) -> dict[str, Any]:
    offsets = [250_000, 500_000, 1_000_000, 2_500_000]
    out: dict[str, Any] = {"offsets": offsets, "series": {}}
    for nm, bsz, lbl in BUF_ORDER:
        if nm not in bp_data:
            continue
        trs = bp_data[nm]
        pong_m, pong_se, brk_m, brk_se = [], [], [], []
        for off in offsets:
            pv = [_score_at_step(t.eval_points, 2_500_000 + off, "pong") for t in trs]
            bv = [_score_at_step(t.eval_points, 2_500_000 + off, "breakout") for t in trs]
            pm, pse = mean_se(pv)
            bm, bse = mean_se(bv)
            pong_m.append(pm)
            pong_se.append(pse)
            brk_m.append(bm)
            brk_se.append(bse)
        out["series"][nm] = {
            "buffer_size": bsz,
            "label": lbl,
            "pong_mean": pong_m,
            "pong_se": pong_se,
            "breakout_mean": brk_m,
            "breakout_se": brk_se,
        }
    return out


def _compute_ablations() -> dict[str, Any]:
    # 1. RR x Buf (4 x 3)
    rr_out: dict[str, Any] = {}
    for nm in ("rainbow_buf_2k", "rainbow_buf_50k", "rainbow_buf_1m", "rainbow_buf_10m"):
        bsz = BUF_SIZE_BY_NAME[nm]
        rr_out[nm] = {"buffer_size": bsz, "label": BUF_LABEL_BY_NAME[nm], "levels": {}}
        for lv in (-2, 0, 2):
            key = f"{nm}_rr{lv}"
            d = RES_ROOT / "ablation_rr_x_buf" / key
            trs = [RunTrace.load(p) for p in sorted(d.glob("seed_*.json"))]
            sums = [summarize_trace(t) for t in trs]
            am, ase = mean_se([s["mean_norm_auc"] for s in sums])
            fm, fse = mean_se([s["per_game"]["breakout"]["eval_final"] for s in sums])
            dm, dse = mean_se([s["diagnostics"]["dormant_frac"] * 100.0 for s in sums])
            em, ese = mean_se([s["diagnostics"]["feature_rank"] for s in sums])
            agm, agse = mean_se([s["diagnostics"]["action_agree"] for s in sums])
            rr_out[nm]["levels"][str(lv)] = {
                "rr": float(2.0**lv),
                "auc_mean": am,
                "auc_se": ase,
                "final_raw_mean": fm,
                "final_raw_se": fse,
                "dorm_pct_mean": dm,
                "dorm_pct_se": dse,
                "erank_mean": em,
                "erank_se": ese,
                "action_agree_mean": agm,
                "action_agree_se": agse,
            }

    # 2. N-step x Buf (4 x 3 x 2)
    ns_out: dict[str, Any] = {}
    for btag in ("breakout_pong", "stationary_breakout"):
        ns_out[btag] = {}
        for nm in ("rainbow_buf_50k", "rainbow_buf_1m", "rainbow_buf_5m", "rainbow_buf_10m"):
            ns_out[btag][nm] = {"buffer_size": BUF_SIZE_BY_NAME[nm], "label": BUF_LABEL_BY_NAME[nm], "n_steps": {}}
            for n in (1, 3, 5):
                d = RES_ROOT / "ablation_nstep" / btag / f"{nm}_n{n}"
                trs = [RunTrace.load(p) for p in sorted(d.glob("seed_*.json"))]
                sums = [summarize_trace(t) for t in trs]
                am, ase = mean_se([s["mean_norm_auc"] for s in sums])
                fm, fse = mean_se([s["mean_norm_final"] for s in sums])
                dm, dse = mean_se([s["diagnostics"]["dormant_frac"] * 100.0 for s in sums])
                ns_out[btag][nm]["n_steps"][str(n)] = {
                    "auc_mean": am,
                    "auc_se": ase,
                    "final_mean": fm,
                    "final_se": fse,
                    "dorm_pct_mean": dm,
                    "dorm_pct_se": dse,
                }

    # 3. FIFO vs CLEAR at matched total capacity
    fvc_out: dict[str, Any] = {}
    for btag in ("breakout_pong", "atari_4g"):
        fvc_out[btag] = {}
        for cap_lbl, cap_val in (("100k", 100_000), ("1m", 1_000_000), ("5m", 5_000_000), ("10m", 10_000_000)):
            fvc_out[btag][cap_lbl] = {"total_cap": cap_val}
            for kind in ("fifo", "clear"):
                d = RES_ROOT / "ablation_fifo_vs_clear" / btag / f"{kind}_{cap_lbl}"
                trs = [RunTrace.load(p) for p in sorted(d.glob("seed_*.json"))]
                sums = [summarize_trace(t) for t in trs]
                am, ase = mean_se([s["mean_norm_auc"] for s in sums])
                fm, fse = mean_se([s["mean_norm_final"] for s in sums])
                dm, dse = mean_se([s["diagnostics"]["dormant_frac"] * 100.0 for s in sums])
                em, ese = mean_se([s["diagnostics"]["feature_rank"] for s in sums])
                fvc_out[btag][cap_lbl][kind] = {
                    "auc_mean": am,
                    "auc_se": ase,
                    "final_mean": fm,
                    "final_se": fse,
                    "dorm_pct_mean": dm,
                    "dorm_pct_se": dse,
                    "erank_mean": em,
                    "erank_se": ese,
                }
            f_auc = fvc_out[btag][cap_lbl]["fifo"]["auc_mean"]
            c_auc = fvc_out[btag][cap_lbl]["clear"]["auc_mean"]
            fvc_out[btag][cap_lbl]["delta_fifo_minus_clear"] = f_auc - c_auc
            fvc_out[btag][cap_lbl]["delta_dorm_pct"] = (
                fvc_out[btag][cap_lbl]["fifo"]["dorm_pct_mean"] - fvc_out[btag][cap_lbl]["clear"]["dorm_pct_mean"]
            )
    return {"rr_x_buf": rr_out, "nstep": ns_out, "fifo_vs_clear": fvc_out}


def _fit_scaling_laws(bench_stats: dict[str, dict[str, Any]], raw_data: dict[str, dict[str, list[RunTrace]]]) -> dict[str, Any]:
    fits: dict[str, Any] = {}

    # 1. Stationary Breakout (fixed HP): log10-linear scaling
    sb = bench_stats["stationary_breakout_fixed_hp"]
    xs = np.array([sb[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in sb], dtype=np.float64)
    ys = np.array([sb[nm]["norm_auc_mean"] for nm, _, _ in BUF_ORDER if nm in sb], dtype=np.float64)
    reg = linregress(np.log10(xs), ys)
    fits["stationary_breakout_fixed_hp_loglin"] = {
        "intercept": float(reg.intercept),
        "slope_per_decade": float(reg.slope),
        "r2": float(reg.rvalue**2),
        "p_value": float(reg.pvalue),
        "gain_2k_to_10m": float(ys[-1] - ys[0]),
    }

    # 2. Stationary Ms. Pac-Man (fixed HP): inverted-U quadratic in log10(B) + post-peak linear drop
    mp = bench_stats["stationary_ms_pacman_fixed_hp"]
    mx = np.array([mp[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in mp], dtype=np.float64)
    my = np.array([mp[nm]["norm_auc_mean"] for nm, _, _ in BUF_ORDER if nm in mp], dtype=np.float64)
    lx = np.log10(mx)
    coeffs = np.polyfit(lx, my, 2)
    y_quad = np.polyval(coeffs, lx)
    peak_lx = -coeffs[1] / (2.0 * coeffs[0]) if coeffs[0] < 0 else float(lx[int(np.argmax(my))])
    mask_post = mx >= 50_000
    reg_post = linregress(lx[mask_post], my[mask_post])
    fits["stationary_ms_pacman_fixed_hp_inv_u"] = {
        "quad_coeffs": [float(c) for c in coeffs],
        "r2_quad": _r2_score(my, y_quad),
        "fitted_peak_B": float(10.0**peak_lx),
        "empirical_peak_name": str([nm for nm, _, _ in BUF_ORDER if nm in mp][int(np.argmax(my))]),
        "empirical_peak_auc": float(np.max(my)),
        "post_50k_slope_per_decade": float(reg_post.slope),
        "post_50k_r2": float(reg_post.rvalue**2),
        "post_50k_p_value": float(reg_post.pvalue),
        "drop_50k_to_10m_pct": float(100.0 * (my[-1] - mp["rainbow_buf_50k"]["norm_auc_mean"]) / mp["rainbow_buf_50k"]["norm_auc_mean"]),
    }

    # 3. Continual phase-transition 4-param logistic fits in log10(B)
    phase_info = {
        "breakout_pong_tuned": (2_500_000, 2),
        "breakout_pong_fixed_hp": (2_500_000, 2),
        "atari_4g": (2_500_000, 4),
        "atari_17g": (1_250_000, 17),
    }
    fits["continual_logistics"] = {}
    for bname, (t_phase, k_games) in phase_info.items():
        st = bench_stats[bname]
        bx = np.array([st[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        by = np.array([st[nm]["norm_auc_mean"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        p0 = [float(np.min(by)), float(np.max(by)) * 1.1, float(np.log10(max(1e5, k_games * t_phase * 0.35))), 1.5]
        lo_b = [float(np.min(by)) - 0.5, float(np.max(by)) * 0.8, 3.0, 0.3]
        hi_b = [float(np.min(by)) + 0.3, float(np.max(by)) * 3.0, 8.5, 6.0]
        popt, _ = curve_fit(_logistic_log10, bx, by, p0=p0, bounds=(lo_b, hi_b), method="trf", maxfev=20000)
        yhat = _logistic_log10(bx, *popt)
        b50 = float(10.0 ** popt[2])
        fits["continual_logistics"][bname] = {
            "L_min": float(popt[0]),
            "L_max": float(popt[1]),
            "log10_B50": float(popt[2]),
            "B50": b50,
            "k_steepness": float(popt[3]),
            "t_phase": t_phase,
            "num_games": k_games,
            "B50_over_Tphase": float(b50 / t_phase),
            "B50_over_KTphase": float(b50 / (k_games * t_phase)),
            "r2": _r2_score(by, yhat),
        }

    # 4. Mechanistic correlations across all runs in breakout_pong_fixed_hp & breakout_pong_tuned
    fits["mechanistic_correlations"] = {}
    for bname in ("breakout_pong_fixed_hp", "breakout_pong_tuned", "stationary_breakout_fixed_hp"):
        aucs, dorms, eranks, agrees, c51s, tds, wnorms, ages = [], [], [], [], [], [], [], []
        for nm, _, _ in BUF_ORDER:
            for t in raw_data[bname].get(nm, []):
                s = summarize_trace(t)
                d = s["diagnostics"]
                aucs.append(s["mean_norm_auc"])
                dorms.append(d["dormant_frac"])
                eranks.append(d["feature_rank"])
                agrees.append(d["action_agree"])
                c51s.append(d["c51_loss"])
                tds.append(d["td_abs_err"])
                wnorms.append(d["weight_norm"])
                ages.append(math.log10(max(1.0, d["sample_age_steps"])))
        y = np.asarray(aucs, dtype=np.float64)
        fits["mechanistic_correlations"][bname] = {
            k: float(np.corrcoef(np.asarray(arr, dtype=np.float64), y)[0, 1])
            for k, arr in [
                ("dormant_frac", dorms),
                ("feature_rank", eranks),
                ("action_agree", agrees),
                ("c51_loss", c51s),
                ("td_abs_err", tds),
                ("weight_norm", wnorms),
                ("log10_sample_age", ages),
            ]
        }

    return fits


def _compute_suite_iqm(raw_data: dict[str, dict[str, list[RunTrace]]]) -> dict[str, Any]:
    # 7-core-schedule IQM for sizes present in breakout_pong_loop
    out: dict[str, Any] = {"core7": {}, "core6_no_loop": {}}
    for nm, bsz, lbl in BUF_ORDER:
        all_7_ok = all(nm in raw_data[b] for b in CORE_7_BENCHES)
        vals6: list[float] = []
        vals7: list[float] = []
        for b in CORE_7_BENCHES:
            if nm not in raw_data[b]:
                continue
            for t in raw_data[b][nm]:
                auc = summarize_trace(t)["mean_norm_auc"]
                vals7.append(auc)
                if b != "breakout_pong_loop":
                    vals6.append(auc)
        pt6, lo6, hi6 = bootstrap_iqm_ci(vals6, seed=0)
        out["core6_no_loop"][nm] = {"buffer_size": bsz, "label": lbl, "iqm": pt6, "ci95": [lo6, hi6]}
        if all_7_ok:
            # Also compute mean-per-benchmark IQM (matching README style closely)
            bm_means = [float(np.mean([summarize_trace(t)["mean_norm_auc"] for t in raw_data[b][nm]])) for b in CORE_7_BENCHES]
            pt7, lo7, hi7 = bootstrap_iqm_ci(vals7, seed=0)
            bm_iqm = iqm(bm_means)
            out["core7"][nm] = {
                "buffer_size": bsz,
                "label": lbl,
                "trace_iqm": pt7,
                "trace_ci95": [lo7, hi7],
                "bench_mean_iqm": bm_iqm,
                "per_bench_means": {CORE_7_README_KEYS[b]: m for b, m in zip(CORE_7_BENCHES, bm_means)},
            }
    return out


# ---------------------------- FIGURE RENDERERS ----------------------------


def _plot_fig1_overview(summary: dict[str, Any]) -> Path:
    _setup_editorial_style(plt)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    ax_a, ax_b, ax_c, ax_d = axes.flat
    fits = summary["scaling_laws"]
    bs = summary["benchmarks"]

    # Panel A: Continual breakout_pong (Tuned vs Fixed-HP + logistic fit + README refs)
    for bname, lbl, col, mk, ls in [
        ("breakout_pong_tuned", "Tuned HPs (5 seeds)", COLORS["cobalt"], "o", "-"),
        ("breakout_pong_fixed_hp", "Fixed Canonical HPs (3 seeds)", COLORS["cyan"], "s", "--"),
    ]:
        st = bs[bname]
        xs = np.array([st[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        ys = np.array([st[nm]["norm_auc_mean"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        es = np.array([st[nm]["norm_auc_se"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        ax_a.errorbar(xs, ys, yerr=es, fmt=mk + ls, color=col, capsize=3, linewidth=2.0, markersize=6, label=lbl, zorder=4)
    # Logistic fit on tuned
    lg = fits["continual_logistics"]["breakout_pong_tuned"]
    xgrid = np.logspace(np.log10(2048), np.log10(10_000_000), 200)
    ygrid = _logistic_log10(xgrid, lg["L_min"], lg["L_max"], lg["log10_B50"], lg["k_steepness"])
    ax_a.plot(xgrid, ygrid, color=COLORS["cobalt"], alpha=0.35, linewidth=3.5, label=f"Logistic fit ($B_{{50}}={lg['B50']/1e6:.2f}$M, $R^2={lg['r2']:.3f}$)")
    # Norm final overlay for tuned
    st_bp = bs["breakout_pong_tuned"]
    xf = np.array([st_bp[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in st_bp], dtype=np.float64)
    yf = np.array([st_bp[nm]["norm_final_mean"] for nm, _, _ in BUF_ORDER if nm in st_bp], dtype=np.float64)
    ef = np.array([st_bp[nm]["norm_final_se"] for nm, _, _ in BUF_ORDER if nm in st_bp], dtype=np.float64)
    ax_a.errorbar(xf, yf, yerr=ef, fmt="^:", color=COLORS["emerald"], capsize=2.5, linewidth=1.6, markersize=5, label="Tuned Norm Final (at 40M)")
    ax_a.axhline(README_REFS["sac_clear"]["breakout_pong"], color=COLORS["red"], linestyle="--", linewidth=1.2, alpha=0.85, label="SAC-CLEAR (1.002)")
    ax_a.axhline(README_REFS["rainbow_clear"]["breakout_pong"], color=COLORS["amber"], linestyle=":", linewidth=1.3, alpha=0.9, label="Rainbow-CLEAR (0.861)")
    ax_a.axvline(2_500_000, color=COLORS["muted"], linestyle="-.", linewidth=1.0, alpha=0.7)
    ax_a.text(2_500_000 * 0.88, 1.91, "$T_{\\mathrm{phase}}$\n2.5M", ha="right", va="top", fontsize=7.4, color=COLORS["muted"])
    ax_a.axvline(5_000_000, color=COLORS["muted"], linestyle="-.", linewidth=1.0, alpha=0.7)
    ax_a.text(5_000_000 * 1.12, 1.91, "$2T_{\\mathrm{phase}}$\n5M", ha="left", va="top", fontsize=7.4, color=COLORS["muted"])
    _format_buf_axis(ax_a)
    ax_a.set_ylim(0.42, 1.96)
    ax_a.set_ylabel("Normalized Score (0=random, 1=10M PPO)")
    ax_a.set_title("A. Continual Breakout↔Pong Scaling Law (40M Frames)")
    ax_a.grid(True, alpha=0.45)
    ax_a.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0")

    # Panel B: Stationary Scaling Divergence (Breakout vs Ms. Pac-Man, Fixed-HP + Tuned)
    for bname, lbl, col, mk, ls in [
        ("stationary_breakout_fixed_hp", "Breakout — Fixed HP", COLORS["cobalt"], "o", "-"),
        ("stationary_breakout", "Breakout — Continual HPs", COLORS["cobalt"], "o", ":"),
        ("stationary_ms_pacman_fixed_hp", "Ms. Pac-Man — Fixed HP", COLORS["red"], "s", "-"),
        ("stationary_ms_pacman", "Ms. Pac-Man — Continual HPs", COLORS["red"], "s", ":"),
    ]:
        st = bs[bname]
        xs = np.array([st[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        ys = np.array([st[nm]["norm_auc_mean"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        es = np.array([st[nm]["norm_auc_se"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        alpha = 1.0 if "fixed" in bname else 0.55
        ax_b.errorbar(xs, ys, yerr=es, fmt=mk + ls, color=col, alpha=alpha, capsize=2.8, linewidth=2.0 if "fixed" in bname else 1.4, markersize=5.5, label=lbl)
    # Add stationary-tuned anchor stars on Breakout
    sbt = bs["stationary_breakout_tuned"]
    xt = np.array([sbt[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in sbt], dtype=np.float64)
    yt = np.array([sbt[nm]["norm_auc_mean"] for nm, _, _ in BUF_ORDER if nm in sbt], dtype=np.float64)
    ax_b.scatter(xt, yt, marker="*", s=130, color=COLORS["amber"], edgecolor="#0F172A", linewidth=0.5, zorder=6, label="Breakout — Stationary-Tuned")
    reg_b = fits["stationary_breakout_fixed_hp_loglin"]
    yfit_b = reg_b["intercept"] + reg_b["slope_per_decade"] * np.log10(xgrid)
    ax_b.plot(xgrid, yfit_b, color=COLORS["cobalt"], alpha=0.25, linewidth=4.0)
    ax_b.text(
        10_000, 2.24,
        f"Breakout Fixed-HP:\n+{reg_b['slope_per_decade']:.3f}/dec ($R^2={reg_b['r2']:.3f}$)",
        fontsize=7.6, color=COLORS["cobalt"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#EFF6FF", "edgecolor": "#BFDBFE"},
    )
    reg_m = fits["stationary_ms_pacman_fixed_hp_inv_u"]
    ax_b.annotate(
        f"Peak 50k (1.172)\n{reg_m['drop_50k_to_10m_pct']:.1f}% by 10M",
        xy=(50_000, 1.172), xytext=(110_000, 1.40),
        fontsize=7.5, color=COLORS["red"], fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": COLORS["red"], "lw": 1.1},
    )
    _format_buf_axis(ax_b)
    ax_b.set_ylim(0.84, 2.40)
    ax_b.set_ylabel("Normalized Mean Eval AUC")
    ax_b.set_title("B. Stationary Divergence: Curriculum vs. Low-Drift Maze")
    ax_b.grid(True, alpha=0.45)
    ax_b.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0")

    # Panel C: Behavioral Canaries on breakout_pong_tuned
    st_bp = bs["breakout_pong_tuned"]
    xs = np.array([st_bp[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in st_bp], dtype=np.float64)
    b_r0 = [st_bp[nm]["per_game"]["breakout"]["rounds"][0]["end_score"] for nm, _, _ in BUF_ORDER if nm in st_bp]
    b_ret = [st_bp[nm]["per_game"]["breakout"]["rounds"][1]["return_score"] for nm, _, _ in BUF_ORDER if nm in st_bp]
    b_r1 = [st_bp[nm]["per_game"]["breakout"]["rounds"][1]["end_score"] for nm, _, _ in BUF_ORDER if nm in st_bp]
    b_fin = [st_bp[nm]["per_game"]["breakout"]["eval_final_mean"] for nm, _, _ in BUF_ORDER if nm in st_bp]
    p_ret = [st_bp[nm]["per_game"]["pong"]["rounds"][1]["return_score"] for nm, _, _ in BUF_ORDER if nm in st_bp]
    ax_c.plot(xs, b_r0, "o-", color=COLORS["slate"], linewidth=1.8, markersize=5, label="Breakout R0 End")
    ax_c.plot(xs, b_ret, "s-", color=COLORS["red"], linewidth=2.2, markersize=5.5, label="Breakout Return (after Pong)")
    ax_c.plot(xs, b_r1, "^--", color=COLORS["cobalt"], linewidth=1.8, markersize=5, label="Breakout R1 End")
    ax_c.plot(xs, b_fin, "d-", color=COLORS["emerald"], linewidth=2.0, markersize=5.5, label="Breakout Final (after Pong R1)")
    ax_c.set_ylabel("Breakout Raw Score")
    ax_c.set_ylim(-40, 1020)
    ax_c_r = ax_c.twinx()
    ax_c_r.plot(xs, p_ret, "v:", color=COLORS["amber"], linewidth=2.0, markersize=5.5, label="Pong Return (after Breakout R1)")
    ax_c_r.set_ylabel("Pong Raw Score", color=COLORS["amber"])
    ax_c_r.tick_params(axis="y", colors=COLORS["amber"])
    ax_c_r.set_ylim(-23, 24)
    ax_c_r.axhline(0.0, color=COLORS["amber"], linewidth=0.7, linestyle="--", alpha=0.4)
    _format_buf_axis(ax_c)
    ax_c.set_xlabel("Replay Buffer Capacity $B$ (transitions; 4 frames each)")
    ax_c.set_title("C. Forgetting Collapse & Positive Transfer (Breakout↔Pong)")
    ax_c.grid(True, alpha=0.45)
    l1, lb1 = ax_c.get_legend_handles_labels()
    l2, lb2 = ax_c_r.get_legend_handles_labels()
    ax_c.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0")

    # Panel D: Multi-Game Phase-Transition Shift vs B / T_phase
    for bname, lbl, col, mk, t_ph, k_g in [
        ("breakout_pong_tuned", "breakout_pong ($K=2$, $T=2.5$M)", COLORS["cobalt"], "o", 2_500_000, 2),
        ("atari_4g", "atari_4g ($K=4$, $T=2.5$M)", COLORS["violet"], "s", 2_500_000, 4),
        ("atari_17g", "atari_17g ($K=17$, $T=1.25$M)", COLORS["emerald"], "^", 1_250_000, 17),
    ]:
        st = bs[bname]
        rx = np.array([st[nm]["buffer_size"] / t_ph for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        ry = np.array([st[nm]["norm_auc_mean"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        # Scale [min, max] -> [0, 1] relative transition progress across each benchmark
        rn = (ry - ry.min()) / max(ry.max() - ry.min(), 1e-9)
        ax_d.plot(rx, rn, mk + "-", color=col, linewidth=2.2, markersize=6, label=lbl)
        b50_r = fits["continual_logistics"][bname]["B50_over_Tphase"]
        ax_d.axvline(b50_r, color=col, linestyle="--", linewidth=1.0, alpha=0.55)
    ax_d.axvline(1.0, color=COLORS["muted"], linestyle=":", linewidth=1.0, alpha=0.7)
    ax_d.text(1.0, 0.98, "$B = T_{\\mathrm{phase}}$", ha="center", va="top", fontsize=7.3, color=COLORS["muted"], rotation=90)
    ax_d.set_xscale("log")
    ax_d.set_xticks([1e-3, 1e-2, 1e-1, 0.4, 1.0, 2.0, 4.0, 8.0])
    ax_d.set_xticklabels(["0.001", "0.01", "0.1", "0.4", "1", "2", "4", "8"], fontsize=8.0)
    ax_d.set_xlabel("Buffer-to-Phase Ratio $B / T_{\\mathrm{phase}}$")
    ax_d.set_ylabel("Relative Scaling Progress (0=min, 1=max at 10M)")
    ax_d.set_title("D. Multi-Game Phase-Transition Shift ($B_{50}$ Grows with $K$)")
    ax_d.grid(True, alpha=0.45)
    ax_d.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0")

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        if ax is not ax_c:
            ax.spines["right"].set_visible(False)
    ax_c.spines["top"].set_visible(False)
    ax_c_r.spines["top"].set_visible(False)
    axes[1, 1].set_xlabel("Buffer-to-Phase Ratio $B / T_{\\mathrm{phase}}$")
    ax_a.set_xlabel("Replay Buffer Capacity $B$ (transitions)")
    ax_b.set_xlabel("Replay Buffer Capacity $B$ (transitions)")

    fig.suptitle(
        "Rainbow Replay Buffer Scaling Laws Across 3.7 Orders of Magnitude (2k → 10M Transitions)",
        fontsize=13.6, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = FIG_DIR / "fig1_scaling_laws_overview.png"
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    return out


def _plot_fig2_hpo(summary: dict[str, Any]) -> Path:
    _setup_editorial_style(plt)
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.6))
    hpo = summary["hpo"]

    cx = np.array([v["buffer_size"] for v in hpo["continual"].values()], dtype=np.float64)
    sx = np.array([v["buffer_size"] for v in hpo["stationary"].values()], dtype=np.float64)

    def _vals(mode: str, key: str, transform: Any = None) -> np.ndarray:
        arr = [v["best_hparams"][key] for v in hpo[mode].values()]
        if transform is not None:
            arr = [transform(a) for a in arr]
        return np.array(arr, dtype=np.float64)

    panels = [
        (axes[0, 0], "lr", "Optimal Learning Rate ($lr^*$)", (3e-5, 2.5e-3), True, None),
        (axes[0, 1], "tau", "Optimal Target Soft-Update ($\\tau^*$)", (0.001, 0.1), True, None),
        (axes[0, 2], "eps_end", "Optimal Exploration Floor ($\\epsilon_{\\mathrm{end}}^*$)", (0.005, 0.15), True, None),
        (axes[1, 0], "rr_level", "Optimal Replay Ratio ($RR^* = 2^{\\mathrm{level}}$)", (0.25, 4.0), True, lambda z: 2.0**z),
        (axes[1, 1], "n_step", "Optimal N-Step Horizon ($n^*$)", (1.0, 5.0), False, None),
    ]

    for ax, key, title, (lo, hi), is_log, xform in panels:
        cy = _vals("continual", key, xform)
        sy = _vals("stationary", key, xform)
        ax.plot(cx, cy, "o-", color=COLORS["cobalt"], linewidth=2.2, markersize=6, label="Continual breakout_pong (9 sizes)")
        ax.plot(sx, sy, "s--", color=COLORS["amber"], linewidth=2.0, markersize=6.5, label="Stationary breakout (4 anchors)")
        ax.axhline(lo, color=COLORS["muted"], linestyle=":", linewidth=0.9, alpha=0.8)
        ax.axhline(hi, color=COLORS["muted"], linestyle=":", linewidth=0.9, alpha=0.8)
        if is_log:
            ax.set_yscale("log")
        if key == "rr_level":
            ax.set_yticks([0.25, 0.5, 1.0, 2.0, 4.0])
            ax.set_yticklabels(["0.25", "0.5", "1.0", "2.0", "4.0"])
            ax.set_ylim(0.20, 4.8)
            ax.axvspan(200_000, 2_800_000, color="#FEF3C7", alpha=0.55, zorder=0)
            ax.text(800_000, 0.30, "Sub-phase\nthrottle\n(RR=1.0)", ha="center", va="bottom", fontsize=7.4, color="#92400E")
        elif key == "n_step":
            ax.set_yticks([1, 2, 3, 4, 5])
            ax.set_ylim(0.6, 5.4)
        else:
            ax.set_ylim(lo * 0.72, hi * 1.4)
        _format_buf_axis(ax)
        ax.set_title(title)
        ax.set_xlabel("Buffer Capacity $B$")
        ax.grid(True, alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if key == "lr":
            ax.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel F: Full 16-trial PrismBO score landscapes vs B
    ax_f = axes[1, 2]
    rng = np.random.default_rng(0)
    for mode, col, mk, lbl in [
        ("continual", COLORS["cobalt"], "o", "Continual breakout_pong"),
        ("stationary", COLORS["amber"], "s", "Stationary breakout"),
    ]:
        xs_all, ys_all, bx, by = [], [], [], []
        for entry in hpo[mode].values():
            b = entry["buffer_size"]
            bx.append(b)
            by.append(entry["best_score"])
            for tr in entry["trials"]:
                jitter = 10.0 ** rng.uniform(-0.06, 0.06)
                xs_all.append(b * jitter)
                ys_all.append(tr["score"])
        ax_f.scatter(xs_all, ys_all, s=16, color=col, alpha=0.30, edgecolor="none")
        ax_f.plot(bx, by, mk + "-", color=col, linewidth=2.2, markersize=5.5, label=f"{lbl} (best / 16)")
    _format_buf_axis(ax_f)
    ax_f.set_title("F. Full PrismBO Trial Landscapes (16 Trials/Size)")
    ax_f.set_xlabel("Buffer Capacity $B$")
    ax_f.set_ylabel("PrismBO Objective (0.6·AUC + 0.4·Final)")
    ax_f.grid(True, alpha=0.45)
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)
    ax_f.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.suptitle(
        "Full-Horizon PrismBO Hyperparameter Scaling Laws (step_scale=1.0, Disjoint tune_seed=0, 208 Trials)",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    out = FIG_DIR / "fig2_hpo_scaling_laws.png"
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    return out


def _plot_fig3_mechanistic(summary: dict[str, Any], raw_data: dict[str, dict[str, list[RunTrace]]]) -> Path:
    _setup_editorial_style(plt)
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.8))
    bs = summary["benchmarks"]

    # Panel A: Dormancy vs B
    ax = axes[0, 0]
    for bname, lbl, col, mk, use_end in [
        ("breakout_pong_fixed_hp", "B↔P Fixed HP (mean)", COLORS["cyan"], "s", False),
        ("breakout_pong_tuned", "B↔P Tuned (mean)", COLORS["cobalt"], "o", False),
        ("stationary_breakout_fixed_hp", "Stat. Breakout Fixed HP", COLORS["emerald"], "^", False),
        ("breakout_pong_loop", "120M Loop (end @120M)", COLORS["red"], "D", True),
    ]:
        st = bs[bname]
        dk = "end_diagnostics" if use_end else "diagnostics"
        xs = np.array([st[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        ys = np.array([st[nm][dk]["dormant_frac"]["mean"] * 100.0 for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        ax.plot(xs, ys, mk + "-", color=col, linewidth=2.0, markersize=5.5, label=lbl)
    _format_buf_axis(ax)
    ax.set_ylabel("Dormant FC Units (%)")
    ax.set_xlabel("Buffer Capacity $B$")
    ax.set_title("A. Penultimate Dormancy Collapse vs. $B$")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel B: Effective Rank vs B
    ax = axes[0, 1]
    for bname, lbl, col, mk, use_end in [
        ("breakout_pong_fixed_hp", "B↔P Fixed HP (mean)", COLORS["cyan"], "s", False),
        ("breakout_pong_tuned", "B↔P Tuned (mean)", COLORS["cobalt"], "o", False),
        ("stationary_breakout_fixed_hp", "Stat. Breakout Fixed HP", COLORS["emerald"], "^", False),
        ("breakout_pong_loop", "120M Loop (end @120M)", COLORS["red"], "D", True),
    ]:
        st = bs[bname]
        dk = "end_diagnostics" if use_end else "diagnostics"
        xs = np.array([st[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        ys = np.array([st[nm][dk]["feature_rank"]["mean"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        ax.plot(xs, ys, mk + "-", color=col, linewidth=2.0, markersize=5.5, label=lbl)
    _format_buf_axis(ax)
    ax.set_ylabel("Effective Feature Rank (eRank)")
    ax.set_xlabel("Buffer Capacity $B$")
    ax.set_title("B. Representation Rank Preservation vs. $B$")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel C: Off-policy staleness (action_agree & c51_loss) on fixed HP Breakout↔Pong vs Ms. Pac-Man
    ax = axes[0, 2]
    st_bp = bs["breakout_pong_fixed_hp"]
    st_mp = bs["stationary_ms_pacman_fixed_hp"]
    xs = np.array([st_bp[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in st_bp], dtype=np.float64)
    ag_bp = [st_bp[nm]["diagnostics"]["action_agree"]["mean"] for nm, _, _ in BUF_ORDER if nm in st_bp]
    ag_mp = [st_mp[nm]["diagnostics"]["action_agree"]["mean"] for nm, _, _ in BUF_ORDER if nm in st_mp]
    c51_bp = [st_bp[nm]["diagnostics"]["c51_loss"]["mean"] for nm, _, _ in BUF_ORDER if nm in st_bp]
    c51_mp = [st_mp[nm]["diagnostics"]["c51_loss"]["mean"] for nm, _, _ in BUF_ORDER if nm in st_mp]
    ax.plot(xs, ag_bp, "o-", color=COLORS["cobalt"], linewidth=2.0, markersize=5, label="action_agree (B↔P)")
    ax.plot(xs, ag_mp, "s-", color=COLORS["red"], linewidth=2.0, markersize=5, label="action_agree (Ms. Pac-Man)")
    ax.set_ylabel("Batch Greedy Action Agreement")
    ax.set_ylim(0.05, 0.99)
    ax_r = ax.twinx()
    ax_r.plot(xs, c51_bp, "o:", color=COLORS["cyan"], linewidth=1.8, markersize=4.5, label="c51_loss (B↔P)")
    ax_r.plot(xs, c51_mp, "s:", color=COLORS["amber"], linewidth=1.8, markersize=4.5, label="c51_loss (Ms. Pac-Man)")
    ax_r.set_ylabel("Mean C51 Cross-Entropy Loss", color=COLORS["muted"])
    ax_r.set_ylim(1.74, 2.66)
    ax_r.spines["top"].set_visible(False)
    _format_buf_axis(ax)
    ax.set_xlabel("Buffer Capacity $B$")
    ax.set_title("C. Off-Policy Staleness & Distributional Loss")
    ax.grid(True, alpha=0.45)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper center", ncol=2, fontsize=6.6, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel D: Live buffer active-game fraction time-series across 40M frames of breakout_pong_tuned
    ax = axes[1, 0]
    ts_cols = [COLORS["red"], COLORS["amber"], COLORS["emerald"], COLORS["violet"], COLORS["cobalt"]]
    for (nm, lbl), col in zip(
        [("rainbow_buf_50k", "50k"), ("rainbow_buf_1m", "1M"), ("rainbow_buf_2p5m", "2.5M"), ("rainbow_buf_5m", "5M"), ("rainbow_buf_10m", "10M")],
        ts_cols,
    ):
        trs = raw_data["breakout_pong_tuned"][nm]
        frames_m = np.array([ep.frames / 1e6 for ep in trs[0].eval_points])
        vals = np.mean([[ep.diagnostics.get("buf_active_game_frac", np.nan) for ep in t.eval_points] for t in trs], axis=0)
        ax.plot(frames_m, vals, "-", color=col, linewidth=2.0, label=lbl)
    for pf in (10, 20, 30):
        ax.axvline(pf, color=COLORS["muted"], linestyle="--", linewidth=0.9, alpha=0.55)
    ax.axhline(0.5, color=COLORS["muted"], linestyle=":", linewidth=0.9, alpha=0.6)
    ax.set_ylim(-0.02, 1.19)
    ax.set_xlabel("Total Atari Frames (M)")
    ax.set_ylabel("Active-Game Fraction in Buffer")
    ax.set_title("D. Live Replay Composition (Breakout↔Pong)")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper center", fontsize=7.0, ncol=5, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel E: Early-switch acquisition drag (+250k / +500k / +1M / +2.5M into Pong Phase 1)
    ax = axes[1, 1]
    drag = summary["early_switch_drag"]["series"]
    xs = np.array([drag[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in drag], dtype=np.float64)
    p_cols = [COLORS["red"], COLORS["amber"], COLORS["emerald"], COLORS["cobalt"]]
    for idx, (off_lbl, col) in enumerate(zip(["+0.25M steps", "+0.50M steps", "+1.00M steps", "+2.50M steps"], p_cols)):
        py = [drag[nm]["pong_mean"][idx] for nm, _, _ in BUF_ORDER if nm in drag]
        ax.plot(xs, py, "o-", color=col, linewidth=2.0, markersize=5, label=f"Pong ({off_lbl})")
    ax.axhline(0.0, color=COLORS["muted"], linestyle="--", linewidth=0.9, alpha=0.6)
    _format_buf_axis(ax)
    ax.set_ylim(-22, 23)
    ax.set_xlabel("Buffer Capacity $B$")
    ax.set_ylabel("Pong Eval Score Post-Switch")
    ax.set_title("E. Acquisition Drag After Breakout → Pong Switch")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel F: atari_17g Inverse Acquisition vs Retention Frontier
    ax = axes[1, 2]
    g17 = summary["atari_17g_extras"]
    gx = np.array([BUF_SIZE_BY_NAME[nm] for nm, _, _ in BUF_ORDER if nm in g17], dtype=np.float64)
    acq = [g17[nm]["acq_mean"] for nm, _, _ in BUF_ORDER if nm in g17]
    acq_se = [g17[nm]["acq_se"] for nm, _, _ in BUF_ORDER if nm in g17]
    p16 = [g17[nm]["p16_mean"] for nm, _, _ in BUF_ORDER if nm in g17]
    p16_se = [g17[nm]["p16_se"] for nm, _, _ in BUF_ORDER if nm in g17]
    nret = [g17[nm]["games_ge_010_mean"] for nm, _, _ in BUF_ORDER if nm in g17]
    ax.errorbar(gx, acq, yerr=acq_se, fmt="o-", color=COLORS["red"], linewidth=2.2, capsize=3, markersize=6, label="On-Task Acquisition (17g)")
    ax.errorbar(gx, p16, yerr=p16_se, fmt="s-", color=COLORS["emerald"], linewidth=2.2, capsize=3, markersize=6, label="16-Prior Retention (@85M)")
    ax.axhline(0.0, color=COLORS["muted"], linestyle="--", linewidth=0.9, alpha=0.6)
    for x_v, y_v, nr in zip(gx, p16, nret):
        ax.annotate(f"{nr:.1f}/16", xy=(x_v, y_v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.2, color=COLORS["emerald"], fontweight="bold")
    _format_buf_axis(ax, [int(v) for v in gx])
    ax.set_ylim(-0.12, 1.45)
    ax.set_xlabel("Buffer Capacity $B$")
    ax.set_ylabel("Normalized Score (0=random, 1=10M PPO)")
    ax.set_title("F. 17-Game Acquisition vs. Retention Frontier")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="center left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    for i, ax in enumerate(axes.flat):
        ax.spines["top"].set_visible(False)
        if i != 2:
            ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Mechanistic Diagnostics: How & Why Replay Buffer Scaling Alters Stability, Plasticity & Staleness",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    out = FIG_DIR / "fig3_mechanistic_diagnostics.png"
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    return out


def _plot_fig4_suite(summary: dict[str, Any]) -> Path:
    _setup_editorial_style(plt)
    fig, axes = plt.subplots(2, 5, figsize=(18.4, 7.6))
    bs = summary["benchmarks"]

    specs = [
        ("breakout_pong_tuned", "breakout_pong", "breakout_pong (40M)"),
        ("breakout_pong_loop", "breakout_pong_loop", "breakout_pong_loop (120M)"),
        ("sticky_breakout", "sticky_breakout", "sticky_breakout (40M)"),
        ("delayed_breakout", "delayed_breakout", "delayed_breakout (40M)"),
        ("reconfig_breakout", "reconfig_breakout", "reconfig_breakout (40M)"),
        ("procedural_gen", "procedural_gen", "procedural_gen (40M)"),
        ("atari_4g", "atari_4g", "atari_4g (80M)"),
        ("atari_17g", "atari_17g", "atari_17g (85M)"),
    ]
    for idx, (bname, ref_k, ttl) in enumerate(specs):
        ax = axes[idx // 5, idx % 5]
        st = bs[bname]
        xs = np.array([st[nm]["buffer_size"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        ys = np.array([st[nm]["norm_auc_mean"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        es = np.array([st[nm]["norm_auc_se"] for nm, _, _ in BUF_ORDER if nm in st], dtype=np.float64)
        ax.errorbar(xs, ys, yerr=es, fmt="o-", color=COLORS["cobalt"], linewidth=2.0, capsize=2.5, markersize=5, label="Rainbow FIFO")
        ax.axhline(README_REFS["sac_clear"][ref_k], color=COLORS["red"], linestyle="--", linewidth=1.2, label="SAC-CLEAR")
        ax.axhline(README_REFS["rainbow_clear"][ref_k], color=COLORS["amber"], linestyle=":", linewidth=1.3, label="Rainbow-CLEAR")
        ax.axhline(README_REFS["ppo"][ref_k], color=COLORS["muted"], linestyle="-.", linewidth=0.9, alpha=0.7, label="PPO")
        _format_buf_axis(ax, [int(v) for v in xs])
        ax.tick_params(axis="x", rotation=40, labelsize=7.0)
        ax.set_title(ttl, fontsize=10.0)
        if idx % 5 == 0:
            ax.set_ylabel("Mean Norm AUC")
        ax.grid(True, alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Last two panels: atari_17g 17x17 backward retention heatmaps (50k vs 10M)
    short_g = ["ami", "ast", "bnk", "bmr", "brz", "brk", "cnt", "dmn", "gph", "kng", "pac", "png", "qbr", "rdr", "sqt", "inv", "yar"]
    g17 = summary["atari_17g_extras"]
    im = None
    for ax, nm, ttl in [
        (axes[1, 3], "rainbow_buf_50k", "atari_17g Matrix: B=50k\n(P16=-0.023, 0.7/16 retained)"),
        (axes[1, 4], "rainbow_buf_10m", "atari_17g Matrix: B=10M\n(P16=+0.370, 9.7/16 retained)"),
    ]:
        mat = np.clip(np.asarray(g17[nm]["matrix"], dtype=np.float64), 0.0, 1.0)
        im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(17), short_g, rotation=60, ha="right", fontsize=6.3)
        ax.set_yticks(range(17), short_g, fontsize=6.3)
        ax.plot([-0.5, 16.5], [-0.5, 16.5], color="white", linestyle=":", linewidth=0.9, alpha=0.8)
        ax.set_title(ttl, fontsize=9.2)
    assert im is not None
    fig.subplots_adjust(left=0.045, right=0.945, top=0.88, bottom=0.11, wspace=0.29, hspace=0.38)
    cax = fig.add_axes([0.955, 0.11, 0.011, 0.34])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Norm Score [0,1]", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.0)
    fig.suptitle(
        "Complete 8-Benchmark Continual Scaling Suite vs. Cartridge README Leaders + 17×17 Retention Matrices",
        fontsize=13.2, fontweight="bold", y=0.96,
    )
    out = FIG_DIR / "fig4_multi_benchmark_suite.png"
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    return out


def _plot_fig5_ablations(summary: dict[str, Any]) -> Path:
    _setup_editorial_style(plt)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    abl = summary["ablations"]

    # Panel A: 2D (B x RR) heatmap of stationary_breakout AUC + Dorm% annotation
    ax = axes[0]
    b_names = ["rainbow_buf_2k", "rainbow_buf_50k", "rainbow_buf_1m", "rainbow_buf_10m"]
    b_lbls = ["2k", "50k", "1M", "10M"]
    rr_lvs = ["-2", "0", "2"]
    rr_lbls = ["0.25", "1.0", "4.0"]
    auc_mat = np.zeros((len(b_names), len(rr_lvs)))
    dorm_mat = np.zeros_like(auc_mat)
    for i, nm in enumerate(b_names):
        for j, lv in enumerate(rr_lvs):
            cell = abl["rr_x_buf"][nm]["levels"][lv]
            auc_mat[i, j] = cell["auc_mean"]
            dorm_mat[i, j] = cell["dorm_pct_mean"]
    im = ax.imshow(auc_mat, cmap="YlGnBu", aspect="auto", vmin=0.65, vmax=2.30)
    ax.set_xticks(range(3), rr_lbls)
    ax.set_yticks(range(4), b_lbls)
    ax.set_xlabel("Replay Ratio (grad steps / env tick)")
    ax.set_ylabel("Buffer Capacity $B$")
    ax.set_title("A. 2D $(B \\times RR)$ Scaling & Dormancy Surface\n(Stationary Breakout, Fixed lr/τ/ε/n)")
    for i in range(4):
        for j in range(3):
            v = auc_mat[i, j]
            dm = dorm_mat[i, j]
            tc = "white" if v > 1.55 else "#0F172A"
            note = " *" if (i == 1 and j == 2) else ""
            ax.text(j, i, f"{v:.3f}{note}\n({dm:.1f}% dorm)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=tc)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Norm AUC", fontsize=8.2)

    # Panel B: N-step bias interaction
    ax = axes[1]
    n_subs = ["rainbow_buf_50k", "rainbow_buf_1m", "rainbow_buf_5m", "rainbow_buf_10m"]
    nx = np.array([BUF_SIZE_BY_NAME[nm] for nm in n_subs], dtype=np.float64)
    for btag, sty, lbl_pfx in [("stationary_breakout", "-", "Stat. Brk"), ("breakout_pong", "--", "B↔P")]:
        for n_v, col, mk in [(1, COLORS["emerald"], "o"), (3, COLORS["cobalt"], "s"), (5, COLORS["red"], "^")]:
            ys = [abl["nstep"][btag][nm]["n_steps"][str(n_v)]["auc_mean"] for nm in n_subs]
            es = [abl["nstep"][btag][nm]["n_steps"][str(n_v)]["auc_se"] for nm in n_subs]
            ax.errorbar(nx, ys, yerr=es, fmt=mk + sty, color=col, linewidth=1.9, capsize=2.5, markersize=5, label=f"{lbl_pfx} n={n_v}")
    _format_buf_axis(ax, [int(v) for v in nx])
    ax.set_xlabel("Buffer Capacity $B$")
    ax.set_ylabel("Mean Norm AUC")
    ax.set_title("B. N-Step Off-Policy Bias vs. Buffer Size\n(n=5 Hurts Everywhere; n=2–3 Optimal at 10M)")
    ax.grid(True, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.0, ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel C: Matched-Capacity Pure FIFO vs Hybrid Reservoir (rainbow_clear)
    ax = axes[2]
    caps = ["100k", "1m", "5m", "10m"]
    cx = np.array([100_000, 1_000_000, 5_000_000, 10_000_000], dtype=np.float64)
    for btag, col, lbl in [("breakout_pong", COLORS["cobalt"], "breakout_pong ($K·T=5$M)"), ("atari_4g", COLORS["violet"], "atari_4g ($K·T=10$M)")]:
        deltas = [abl["fifo_vs_clear"][btag][c]["delta_fifo_minus_clear"] for c in caps]
        ax.plot(cx, deltas, "o-", color=col, linewidth=2.3, markersize=6.5, label=lbl)
        for xi, yi, c in zip(cx, deltas, caps):
            dd = abl["fifo_vs_clear"][btag][c]["delta_dorm_pct"]
            if c == "10m":
                va, dy = ("bottom", 8) if btag == "breakout_pong" else ("top", -10)
            else:
                va = "bottom" if yi >= 0 else "top"
                dy = 7 if yi >= 0 else -11
            ax.annotate(f"{yi:+.2f}\n({dd:+.0f}%d)", xy=(xi, yi), xytext=(0, dy), textcoords="offset points", ha="center", va=va, fontsize=6.7, color=col)
    ax.axhline(0.0, color="#0F172A", linestyle="--", linewidth=1.1)
    ax.axhspan(0.0, 0.22, color="#ECFDF5", alpha=0.65, zorder=0)
    ax.axhspan(-0.62, 0.0, color="#FEF2F2", alpha=0.55, zorder=0)
    ax.text(110_000, 0.18, "Pure FIFO wins", fontsize=7.6, color=COLORS["emerald"], fontweight="bold")
    ax.text(110_000, -0.58, "Hybrid CLEAR wins", fontsize=7.6, color=COLORS["red"], fontweight="bold")
    ax.set_xscale("log")
    ax.set_xticks(cx)
    ax.set_xticklabels(["100k", "1M", "5M", "10M"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylim(-0.62, 0.22)
    ax.set_xlabel("Matched Total Capacity $B_{\\mathrm{total}}$ (FIFO vs. $B/2$+$B/2$)")
    ax.set_ylabel("$\\Delta$ Norm AUC (FIFO − Rainbow-CLEAR)")
    ax.set_title("C. Matched-Capacity FIFO vs. CLEAR Crossover\n(Pure FIFO Overtakes Right at $B = K·T_{\\mathrm{phase}}$)")
    ax.grid(True, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.suptitle(
        "Causal Ablations: Dissociating Replay Ratio, N-Step Bias & Reservoir Eviction (156 Controlled Runs)",
        fontsize=13.0, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIG_DIR / "fig5_causal_ablations.png"
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    return out


def _plot_curve_band(
    ax: plt.Axes,
    trs: list[RunTrace],
    score_fn: Any,
    *,
    color: str,
    label: str,
    linestyle: str = "-",
) -> None:
    xs = np.array([ep.frames / 1e6 for ep in trs[0].eval_points], dtype=np.float64)
    mat = np.array([[score_fn(ep) for ep in t.eval_points] for t in trs], dtype=np.float64)
    m = np.nanmean(mat, axis=0)
    se = np.nanstd(mat, axis=0, ddof=1) / math.sqrt(len(trs)) if len(trs) > 1 else np.zeros_like(m)
    ax.plot(xs, m, linestyle=linestyle, color=color, linewidth=1.9, label=label)
    ax.fill_between(xs, m - se, m + se, color=color, alpha=0.14)


def _plot_fig6_continuous(raw_data: dict[str, dict[str, list[RunTrace]]]) -> Path:
    _setup_editorial_style(plt)
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.0))
    subset = [
        ("rainbow_buf_10k", "10k", COLORS["red"]),
        ("rainbow_buf_50k", "50k", COLORS["amber"]),
        ("rainbow_buf_1m", "1M", COLORS["emerald"]),
        ("rainbow_buf_5m", "5M", COLORS["violet"]),
        ("rainbow_buf_10m", "10M", COLORS["cobalt"]),
    ]

    # Panel A: breakout_pong_tuned mean norm score
    ax = axes[0, 0]
    for nm, lbl, col in subset:
        _plot_curve_band(
            ax, raw_data["breakout_pong_tuned"][nm],
            lambda ep: float(np.mean([normalize_score(g, v) for g, v in ep.scores.items()])),
            color=col, label=lbl,
        )
    for pf in (10, 20, 30):
        ax.axvline(pf, color=COLORS["muted"], linestyle="--", linewidth=0.85, alpha=0.5)
    ax.set_xlabel("Total Atari Frames (M)")
    ax.set_ylabel("Mean Normalized Score (Breakout & Pong)")
    ax.set_title("A. Continuous Trajectory: Breakout↔Pong (40M, 5 seeds)")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.6, ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel B: atari_4g mean norm score
    ax = axes[0, 1]
    for nm, lbl, col in subset:
        _plot_curve_band(
            ax, raw_data["atari_4g"][nm],
            lambda ep: float(np.mean([normalize_score(g, v) for g, v in ep.scores.items()])),
            color=col, label=lbl,
        )
    for pf in range(10, 80, 10):
        ax.axvline(pf, color=COLORS["muted"], linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_xlabel("Total Atari Frames (M)")
    ax.set_ylabel("Mean Normalized Score (4 Atari Games)")
    ax.set_title("B. Continuous Trajectory: atari_4g (80M, 4 Games × 2)")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.6, ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel C: breakout_pong_loop 120M (Norm Score + Dormancy %)
    ax = axes[1, 0]
    ax_r = ax.twinx()
    for nm, lbl, col in subset:
        _plot_curve_band(
            ax, raw_data["breakout_pong_loop"][nm],
            lambda ep: float(np.mean([normalize_score(g, v) for g, v in ep.scores.items()])),
            color=col, label=lbl,
        )
        xs = np.array([ep.frames / 1e6 for ep in raw_data["breakout_pong_loop"][nm][0].eval_points])
        dm = np.mean([[ep.diagnostics.get("dormant_frac", np.nan) * 100.0 for ep in t.eval_points] for t in raw_data["breakout_pong_loop"][nm]], axis=0)
        ax_r.plot(xs, dm, linestyle=":", color=col, linewidth=1.2, alpha=0.72)
    for pf in range(10, 120, 10):
        ax.axvline(pf, color=COLORS["muted"], linestyle="--", linewidth=0.65, alpha=0.35)
    ax.set_xlabel("Total Atari Frames (M)")
    ax.set_ylabel("Mean Normalized Score (solid)")
    ax_r.set_ylabel("Dormant FC Units % (dotted)", color=COLORS["muted"])
    ax_r.set_ylim(0, 90)
    ax_r.spines["top"].set_visible(False)
    ax.set_title("C. 120M Loop: Score Retention & Dormancy Evolution")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.5, ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel D: delayed_breakout (episodic -> dense -> episodic -> dense)
    ax = axes[1, 1]
    for nm, lbl, col in subset:
        _plot_curve_band(
            ax, raw_data["delayed_breakout"][nm],
            lambda ep: float(ep.scores["breakout"]),
            color=col, label=lbl,
        )
    for pf, lbl_p in [(5, "Dense"), (15, "Episodic"), (25, "Dense")]:
        pass
    for pf in (10, 20, 30):
        ax.axvline(pf, color=COLORS["muted"], linestyle="--", linewidth=0.85, alpha=0.5)
    ax.text(5, 1060, "Episodic", ha="center", va="top", fontsize=7.4, color=COLORS["muted"])
    ax.text(15, 1060, "Dense", ha="center", va="top", fontsize=7.4, color=COLORS["muted"])
    ax.text(25, 1060, "Episodic", ha="center", va="top", fontsize=7.4, color=COLORS["muted"])
    ax.text(35, 1060, "Dense", ha="center", va="top", fontsize=7.4, color=COLORS["muted"])
    ax.set_ylim(-20, 1110)
    ax.set_xlabel("Total Atari Frames (M)")
    ax.set_ylabel("Breakout Eval Raw Score")
    ax.set_title("D. Delayed Credit: Episodic ↔ Dense Breakout (40M)")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.5, ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    for i, ax in enumerate(axes.flat):
        ax.spines["top"].set_visible(False)
        if i != 2:
            ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Continuous Frozen-Policy Evaluation Curves & Long-Horizon Dormancy Across Buffer Scales",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    out = FIG_DIR / "fig6_continuous_curves.png"
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    return out


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    bench_names = [
        "breakout_pong_tuned",
        "breakout_pong_fixed_hp",
        "stationary_breakout",
        "stationary_breakout_tuned",
        "stationary_breakout_fixed_hp",
        "stationary_ms_pacman",
        "stationary_ms_pacman_fixed_hp",
        "sticky_breakout",
        "delayed_breakout",
        "reconfig_breakout",
        "procedural_gen",
        "atari_4g",
        "breakout_pong_loop",
        "atari_17g",
    ]
    raw_data = {b: _load_bench(RES_ROOT / b) for b in bench_names}
    bench_stats = {b: _compute_bench_stats(raw_data[b]) for b in bench_names}
    summary: dict[str, Any] = {
        "benchmarks": bench_stats,
        "atari_17g_extras": _compute_atari_17g_extras(raw_data["atari_17g"]),
        "hpo": _compute_hpo_summary(),
        "early_switch_drag": _compute_early_switch_drag(raw_data["breakout_pong_tuned"]),
        "ablations": _compute_ablations(),
        "suite_iqm": _compute_suite_iqm(raw_data),
        "readme_refs": README_REFS,
    }
    summary["scaling_laws"] = _fit_scaling_laws(bench_stats, raw_data)

    out_json = RES_ROOT / "analysis_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_json}")

    figs = [
        _plot_fig1_overview(summary),
        _plot_fig2_hpo(summary),
        _plot_fig3_mechanistic(summary, raw_data),
        _plot_fig4_suite(summary),
        _plot_fig5_ablations(summary),
        _plot_fig6_continuous(raw_data),
    ]
    for fp in figs:
        print(f"Saved {fp}")

    # Print crisp key findings to stdout
    sl = summary["scaling_laws"]
    print("\n=== SCALING-LAW REGRESSIONS ===")
    print("Stationary Breakout Fixed-HP:", json.dumps(sl["stationary_breakout_fixed_hp_loglin"], indent=2))
    print("Stationary Ms. Pac-Man Fixed-HP:", json.dumps(sl["stationary_ms_pacman_fixed_hp_inv_u"], indent=2))
    print("Continual Logistic Fits:", json.dumps(sl["continual_logistics"], indent=2))
    print("Mechanistic Correlations:", json.dumps(sl["mechanistic_correlations"], indent=2))
    print("\n=== 7-CORE-SCHEDULE SUITE IQM ===")
    for nm, info in summary["suite_iqm"]["core7"].items():
        print(f"  {nm:17s}: trace_IQM={info['trace_iqm']:.3f} [{info['trace_ci95'][0]:.3f}, {info['trace_ci95'][1]:.3f}] | bench_mean_IQM={info['bench_mean_iqm']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
