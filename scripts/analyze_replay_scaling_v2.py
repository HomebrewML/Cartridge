#!/usr/bin/env python3
"""Phase 2 quantitative scaling-law analysis, report generator, and 6-figure suite (4g x 4, 8g x 2, 16g x 2, 16g x 1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.optimize import least_squares

from cartridge.games import normalize_score
from cartridge.metrics import (
    RunTrace,
    bootstrap_iqm_ci,
    mean_se,
    paired_bootstrap_ci,
    summarize_trace,
)
from cartridge.report import _setup_editorial_style

ROOT = Path(__file__).resolve().parent.parent
RES_V1 = ROOT / "results" / "rainbow_replay_scaling"
RES_V2 = ROOT / "results" / "rainbow_replay_scaling_v2"
FIG_DIR = ROOT / "figures" / "replay_scaling_v2"

MEGA_ORDER: list[tuple[str, int, str]] = [
    ("rainbow_buf_50k", 50_000, "50k"),
    ("rainbow_buf_250k", 250_000, "250k"),
    ("rainbow_buf_1m", 1_000_000, "1M"),
    ("rainbow_buf_5m", 5_000_000, "5M"),
    ("rainbow_buf_10m", 10_000_000, "10M"),
    ("rainbow_buf_20m", 20_000_000, "20M"),
    ("rainbow_buf_40m", 40_000_000, "40M"),
]
BUF_SIZE_BY_NAME = {nm: sz for nm, sz, _ in MEGA_ORDER}
BUF_LABEL_BY_NAME = {nm: lbl for nm, _, lbl in MEGA_ORDER}

G4_GAMES = ["ms_pacman", "space_invaders", "kangaroo", "asterix"]
G8_GAMES = [*G4_GAMES, "seaquest", "qbert", "berzerk", "road_runner"]
G16_GAMES = [
    *G8_GAMES,
    "amidar",
    "bank_heist",
    "beam_rider",
    "centipede",
    "demon_attack",
    "gopher",
    "yars_revenge",
    "pong",
]
G15_NONPONG = [g for g in G16_GAMES if g != "pong"]

SCHEDULE_META: dict[str, dict[str, Any]] = {
    "atari_4g_r4": {"label": "4g x 4 Rounds (Hard)", "K": 4, "rounds": 4, "T_phase": 2_500_000, "KT": 10_000_000},
    "atari_8g_r2": {"label": "8g x 2 Rounds (Hard)", "K": 8, "rounds": 2, "T_phase": 2_500_000, "KT": 20_000_000},
    "atari_16g_r2": {"label": "16g x 2 Rounds (No Breakout)", "K": 16, "rounds": 2, "T_phase": 1_250_000, "KT": 20_000_000},
    "atari_16g_r1_10m": {"label": "16g x 1 Round (10M fr/game)", "K": 16, "rounds": 1, "T_phase": 2_500_000, "KT": 40_000_000},
}

PALETTE = {
    "blue": "#1F5AA6",
    "orange": "#D95F02",
    "teal": "#1B9E77",
    "purple": "#7570B3",
    "crimson": "#C0392B",
    "gold": "#C48B0E",
    "slate": "#4A5568",
    "gray": "#7F8C8D",
}


def _load_traces(dirpath: Path) -> list[RunTrace]:
    if not dirpath.is_dir():
        return []
    return [RunTrace.load(p) for p in sorted(dirpath.glob("seed_*.json"))]


def _subset_auc_and_final(tr: RunTrace, games: list[str]) -> tuple[float, float]:
    pts = tr.eval_points
    avail = [g for g in games if g in pts[0].scores]
    if not avail:
        return float("nan"), float("nan")
    steps = np.array([float(p.step) for p in pts], dtype=np.float64)
    per_pt = np.array(
        [float(np.mean([normalize_score(g, p.scores[g]) for g in avail])) for p in pts],
        dtype=np.float64,
    )
    span = float(steps[-1] - steps[0])
    auc = float(np.trapezoid(per_pt, steps) / span) if span > 0.0 else float(np.mean(per_pt))
    return auc, float(per_pt[-1])


def _nearest_eval_point(pts: list[Any], target_step: int) -> Any | None:
    if not pts:
        return None
    best = min(pts, key=lambda p: abs(int(p.step) - target_step))
    if abs(int(best.step) - target_step) > 250_000:
        return None
    return best


def _acq_and_prior_ret(tr: RunTrace) -> tuple[float, float]:
    """Compute mean on-task acquisition at end of each phase vs mean prior-game retention."""
    pts = tr.eval_points
    seen: list[str] = []
    acq_vals: list[float] = []
    ret_vals: list[float] = []
    for ph in tr.phases:
        ep = _nearest_eval_point(pts, int(ph.end_step))
        if ep is None:
            continue
        g = ph.game
        if g in ep.scores:
            acq_vals.append(normalize_score(g, ep.scores[g]))
        priors = [pg for pg in seen if pg != g and pg in ep.scores]
        if priors:
            ret_vals.append(float(np.mean([normalize_score(pg, ep.scores[pg]) for pg in priors])))
        if g not in seen:
            seen.append(g)
    acq = float(np.mean(acq_vals)) if acq_vals else float("nan")
    ret = float(np.mean(ret_vals)) if ret_vals else float("nan")
    return acq, ret


def _safe_nanmean(vals: Any) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    return float(np.mean(valid)) if valid.size > 0 else float("nan")


def _summarize_group(traces: list[RunTrace]) -> dict[str, Any]:
    if not traces:
        return {}
    sums = [summarize_trace(t) for t in traces]
    aucs = [float(s["mean_norm_auc"]) for s in sums]
    fins = [float(s["mean_norm_final"]) for s in sums]
    forgs = [float(s["mean_norm_forgetting"]) for s in sums]
    plasts = [float(s["mean_norm_plasticity"]) for s in sums]
    dorms = [float(s["diagnostics"].get("dormant_frac", float("nan"))) for s in sums]
    cdorms = [float(s["diagnostics"].get("conv_dormant_frac", float("nan"))) for s in sums]
    ranks = [float(s["diagnostics"].get("feature_rank", float("nan"))) for s in sums]
    ages = [float(s["diagnostics"].get("sample_age_steps", float("nan"))) for s in sums]
    afracs = [float(s["diagnostics"].get("buf_active_game_frac", float("nan"))) for s in sums]
    acqs, rets = zip(*[_acq_and_prior_ret(t) for t in traces])

    g4_aucs, g4_fins = zip(*[_subset_auc_and_final(t, G4_GAMES) for t in traces])
    g8_aucs, g8_fins = zip(*[_subset_auc_and_final(t, G8_GAMES) for t in traces])
    np_aucs, np_fins = zip(*[_subset_auc_and_final(t, G15_NONPONG) for t in traces])

    per_game_final: dict[str, float] = {}
    per_game_auc: dict[str, float] = {}
    for g in sums[0]["eval_games"]:
        per_game_final[g] = float(np.mean([s["per_game"][g]["norm_final"] for s in sums]))
        per_game_auc[g] = float(np.mean([s["per_game"][g]["norm_auc"] for s in sums]))

    auc_m, auc_se = mean_se(aucs)
    fin_m, fin_se = mean_se(fins)
    return {
        "n": len(traces),
        "seeds": [int(t.seed) for t in traces],
        "auc_values": aucs,
        "final_values": fins,
        "auc_mean": auc_m,
        "auc_se": auc_se,
        "auc_std": float(np.std(aucs)),
        "final_mean": fin_m,
        "final_se": fin_se,
        "forgetting_mean": _safe_nanmean(forgs),
        "plasticity_mean": _safe_nanmean(plasts),
        "acq_mean": _safe_nanmean(acqs),
        "prior_ret_mean": _safe_nanmean(rets),
        "dormant_mean": _safe_nanmean(dorms),
        "conv_dormant_mean": _safe_nanmean(cdorms),
        "feature_rank_mean": _safe_nanmean(ranks),
        "sample_age_mean": _safe_nanmean(ages),
        "active_game_frac_mean": _safe_nanmean(afracs),
        "g4_auc_mean": _safe_nanmean(g4_aucs),
        "g4_final_mean": _safe_nanmean(g4_fins),
        "g8_auc_mean": _safe_nanmean(g8_aucs),
        "g8_final_mean": _safe_nanmean(g8_fins),
        "nonpong_auc_mean": _safe_nanmean(np_aucs),
        "nonpong_final_mean": _safe_nanmean(np_fins),
        "per_game_auc": per_game_auc,
        "per_game_final": per_game_final,
    }


def _fit_logistic_log10(xs: np.ndarray, ys: np.ndarray) -> dict[str, float]:
    """Fit y = y_lo + (y_hi - y_lo) / (1 + exp(-k * (log10(B) - x50))) via bounded least_squares (no except)."""
    lx = np.log10(np.asarray(xs, dtype=np.float64))
    y = np.asarray(ys, dtype=np.float64)
    y_min, y_max = float(np.min(y)), float(np.max(y))
    span = max(1e-4, y_max - y_min)
    p0 = np.array([y_min, y_max + 0.05 * span, float(np.median(lx)), 3.0], dtype=np.float64)
    lo = np.array([y_min - 0.5 * span, y_min + 0.1 * span, float(np.min(lx)) - 1.0, 0.3], dtype=np.float64)
    hi = np.array([y_max, y_max + 1.5 * span, float(np.max(lx)) + 1.5, 15.0], dtype=np.float64)

    def _resid(p: np.ndarray) -> np.ndarray:
        yl, yh, x0, k = p
        pred = yl + (yh - yl) / (1.0 + np.exp(-k * (lx - x0)))
        return pred - y

    res = least_squares(_resid, p0, bounds=(lo, hi), max_nfev=4000)
    yl, yh, x0, k = [float(v) for v in res.x]
    pred = yl + (yh - yl) / (1.0 + np.exp(-k * (lx - x0)))
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return {"y_lo": yl, "y_hi": yh, "log10_B50": x0, "B50": float(10.0**x0), "slope_k": k, "r2": r2}


def _round_trajectory_4g(traces: list[RunTrace]) -> dict[str, list[float]]:
    """Compute per-round mean eval score across all 4 games at each round end (10M, 20M, 30M, 40M)."""
    round_ends = [10_000_000, 20_000_000, 30_000_000, 40_000_000]
    per_round_all: list[list[float]] = [[] for _ in round_ends]
    per_round_acq: list[list[float]] = [[] for _ in round_ends]
    for tr in traces:
        pts = tr.eval_points
        for r_idx, r_end in enumerate(round_ends):
            ep = _nearest_eval_point(pts, r_end)
            if ep is not None:
                per_round_all[r_idx].append(float(np.mean([normalize_score(g, ep.scores[g]) for g in G4_GAMES])))
            p_scores = []
            for ph in tr.phases[r_idx * 4 : (r_idx + 1) * 4]:
                pe = _nearest_eval_point(pts, int(ph.end_step))
                if pe is not None:
                    p_scores.append(normalize_score(ph.game, pe.scores[ph.game]))
            if p_scores:
                per_round_acq[r_idx].append(float(np.mean(p_scores)))
    return {
        "round_ends": [float(x) for x in round_ends],
        "all4_mean": [_safe_nanmean(v) for v in per_round_all],
        "all4_se": [mean_se(v)[1] if v else 0.0 for v in per_round_all],
        "ontask_mean": [_safe_nanmean(v) for v in per_round_acq],
        "ontask_se": [mean_se(v)[1] if v else 0.0 for v in per_round_acq],
    }


def _collect_all_data() -> dict[str, Any]:
    data: dict[str, Any] = {"hpo": {}, "eval_mega": {}, "ablations": {}, "v1_collapse": {}, "logistic_fits": {}}

    # 1. Load all 15 Phase 2 HPO configs (+ Phase 1 breakout_pong for K=2 comparison)
    for tag, hdir in (
        ("2g_bp", RES_V1 / "hpo_breakout_pong"),
        ("4g_hard", RES_V2 / "hpo_4g_hard"),
        ("8g", RES_V2 / "hpo_8g"),
        ("16g", RES_V2 / "hpo_16g"),
    ):
        data["hpo"][tag] = {}
        if not hdir.is_dir():
            continue
        for sub_dir in sorted(hdir.iterdir()):
            fp = sub_dir / "best_hparams.json"
            if fp.is_file():
                raw = json.loads(fp.read_text(encoding="utf-8"))
                hp = raw.get("best_hparams", raw)
                data["hpo"][tag][sub_dir.name] = {
                    "best_score": float(raw.get("best_score", float("nan"))),
                    "hparams": hp,
                }

    # 2. Load all eval_mega directories
    eval_dirs = [
        "atari_4g_r4",
        "atari_8g_r2",
        "atari_16g_r2",
        "atari_16g_r1_10m",
        "atari_8g_r2_native_hp",
        "atari_16g_r2_native_hp",
        "atari_16g_r1_10m_native_hp",
        "atari_4g_r4_fixed_hp",
        "atari_8g_r2_fixed_hp",
    ]
    for ed in eval_dirs:
        data["eval_mega"][ed] = {}
        base = RES_V2 / ed
        if not base.is_dir():
            continue
        for nm, _, _ in MEGA_ORDER:
            trs = _load_traces(base / nm)
            if trs:
                entry = _summarize_group(trs)
                if ed == "atari_4g_r4":
                    entry["round_traj"] = _round_trajectory_4g(trs)
                data["eval_mega"][ed][nm] = entry

    # 3. Load all ablations
    # A. width2x
    data["ablations"]["width2x"] = {}
    for bench in ("atari_4g_r4", "atari_8g_r2", "atari_16g_r2"):
        data["ablations"]["width2x"][bench] = {}
        for nm, _, _ in MEGA_ORDER:
            trs = _load_traces(RES_V2 / "ablation_width2x" / bench / nm)
            if trs:
                entry = _summarize_group(trs)
                if bench == "atari_4g_r4":
                    entry["round_traj"] = _round_trajectory_4g(trs)
                data["ablations"]["width2x"][bench][nm] = entry

    # B. fifo vs clear mega
    data["ablations"]["clear_mega"] = {}
    for bench in ("atari_4g_r4", "atari_8g_r2", "atari_16g_r2"):
        data["ablations"]["clear_mega"][bench] = {}
        for cap_lbl in ("1m", "10m", "20m", "40m"):
            trs = _load_traces(RES_V2 / "ablation_fifo_vs_clear_mega" / bench / f"clear_{cap_lbl}")
            if trs:
                data["ablations"]["clear_mega"][bench][f"rainbow_buf_{cap_lbl}"] = _summarize_group(trs)

    # C. dilution rescue
    data["ablations"]["dilution_rescue"] = {}
    for kind in ("rr8", "bs512", "recency50", "width2x_recency50"):
        data["ablations"]["dilution_rescue"][kind] = {}
        kdir = RES_V2 / "ablation_dilution_rescue" / kind
        if not kdir.is_dir():
            continue
        for bdir in sorted(kdir.iterdir()):
            if not bdir.is_dir():
                continue
            data["ablations"]["dilution_rescue"][kind][bdir.name] = {}
            for nm, _, _ in MEGA_ORDER:
                trs = _load_traces(bdir / nm)
                if trs:
                    entry = _summarize_group(trs)
                    if bdir.name == "atari_4g_r4":
                        entry["round_traj"] = _round_trajectory_4g(trs)
                    data["ablations"]["dilution_rescue"][kind][bdir.name][nm] = entry

    # 4. Load Phase 1 continual curves for universal collapse comparison
    v1_specs = [
        ("breakout_pong_tuned", 5_000_000, "2g x 2 (BP, K·T=5M)"),
        ("atari_4g", 10_000_000, "4g x 2 (V1, K·T=10M)"),
        ("atari_17g", 21_250_000, "17g x 1 (V1, K·T=21.25M)"),
    ]
    v1_order = [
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
    for bname, kt, lbl in v1_specs:
        pts_list = []
        for nm, sz in v1_order:
            trs = _load_traces(RES_V1 / bname / nm)
            if trs:
                g = _summarize_group(trs)
                pts_list.append({"sub": nm, "B": sz, "ratio": sz / kt, "auc": g["auc_mean"], "final": g["final_mean"], "prior_ret": g["prior_ret_mean"]})
        if pts_list:
            data["v1_collapse"][bname] = {"label": lbl, "KT": kt, "points": pts_list}

    # 5. Logistic phase-transition fits on all 4 Phase 2 schedules (using best available tuned HP per point for 8g/16g and 4g-HP)
    for bench, meta in SCHEDULE_META.items():
        # Primary 4g-HP curve (all 7 points)
        xs = np.array([BUF_SIZE_BY_NAME[nm] for nm, _, _ in MEGA_ORDER if nm in data["eval_mega"][bench]], dtype=np.float64)
        ys_auc = np.array([data["eval_mega"][bench][nm]["auc_mean"] for nm, _, _ in MEGA_ORDER if nm in data["eval_mega"][bench]], dtype=np.float64)
        ys_fin = np.array([data["eval_mega"][bench][nm]["final_mean"] for nm, _, _ in MEGA_ORDER if nm in data["eval_mega"][bench]], dtype=np.float64)
        fit_auc = _fit_logistic_log10(xs, ys_auc)
        fit_fin = _fit_logistic_log10(xs, ys_fin)
        fit_auc["B50_over_KT"] = fit_auc["B50"] / float(meta["KT"])
        fit_fin["B50_over_KT"] = fit_fin["B50"] / float(meta["KT"])
        # Also fit native-blended curve (native HP where available, 4g-HP otherwise)
        native_key = f"{bench}_native_hp"
        ys_nat_auc = []
        ys_nat_fin = []
        for nm, _, _ in MEGA_ORDER:
            if native_key in data["eval_mega"] and nm in data["eval_mega"][native_key]:
                ys_nat_auc.append(data["eval_mega"][native_key][nm]["auc_mean"])
                ys_nat_fin.append(data["eval_mega"][native_key][nm]["final_mean"])
            elif nm in data["eval_mega"][bench]:
                ys_nat_auc.append(data["eval_mega"][bench][nm]["auc_mean"])
                ys_nat_fin.append(data["eval_mega"][bench][nm]["final_mean"])
        fit_nat_auc = _fit_logistic_log10(xs, np.array(ys_nat_auc, dtype=np.float64))
        fit_nat_fin = _fit_logistic_log10(xs, np.array(ys_nat_fin, dtype=np.float64))
        fit_nat_auc["B50_over_KT"] = fit_nat_auc["B50"] / float(meta["KT"])
        fit_nat_fin["B50_over_KT"] = fit_nat_fin["B50"] / float(meta["KT"])
        data["logistic_fits"][bench] = {
            "4g_hp_auc": fit_auc,
            "4g_hp_final": fit_fin,
            "native_auc": fit_nat_auc,
            "native_final": fit_nat_fin,
        }

    # 6. Key paired bootstrap CIs & suite IQM
    ci_checks: dict[str, Any] = {}
    def _pair_ci(a_vals: list[float], b_vals: list[float]) -> dict[str, float]:
        est, lo, hi = paired_bootstrap_ci(a_vals, b_vals, seed=0)
        return {"delta": float(est), "ci_lo": float(lo), "ci_hi": float(hi)}

    ci_checks["16g_40m_native_vs_4ghp"] = _pair_ci(
        data["eval_mega"]["atari_16g_r2_native_hp"]["rainbow_buf_40m"]["auc_values"],
        data["eval_mega"]["atari_16g_r2"]["rainbow_buf_40m"]["auc_values"],
    )
    ci_checks["16g_40m_fifo_vs_clear"] = _pair_ci(
        data["eval_mega"]["atari_16g_r2_native_hp"]["rainbow_buf_40m"]["auc_values"],
        data["ablations"]["clear_mega"]["atari_16g_r2"]["rainbow_buf_40m"]["auc_values"],
    )
    ci_checks["16g_40m_w2rec50_vs_fifo"] = _pair_ci(
        data["ablations"]["dilution_rescue"]["width2x_recency50"]["atari_16g_r2"]["rainbow_buf_40m"]["auc_values"],
        data["eval_mega"]["atari_16g_r2_native_hp"]["rainbow_buf_40m"]["auc_values"],
    )
    ci_checks["8g_40m_w2_vs_fifo"] = _pair_ci(
        data["ablations"]["width2x"]["atari_8g_r2"]["rainbow_buf_40m"]["auc_values"],
        data["eval_mega"]["atari_8g_r2_native_hp"]["rainbow_buf_40m"]["auc_values"],
    )
    ci_checks["4g_20m_rec50_vs_fifo"] = _pair_ci(
        data["ablations"]["dilution_rescue"]["recency50"]["atari_4g_r4"]["rainbow_buf_20m"]["auc_values"],
        data["eval_mega"]["atari_4g_r4"]["rainbow_buf_20m"]["auc_values"],
    )
    ci_checks["4g_40m_w2_vs_fifo"] = _pair_ci(
        data["ablations"]["width2x"]["atari_4g_r4"]["rainbow_buf_40m"]["auc_values"],
        data["eval_mega"]["atari_4g_r4"]["rainbow_buf_40m"]["auc_values"],
    )
    # 4-schedule Phase 2 IQM per buffer size (using native HP where available)
    iqm_by_buf: dict[str, Any] = {}
    for nm, _, lbl in MEGA_ORDER:
        vals = []
        for bench in ("atari_4g_r4", "atari_8g_r2", "atari_16g_r2", "atari_16g_r1_10m"):
            nat = f"{bench}_native_hp"
            src = data["eval_mega"][nat][nm] if (nat in data["eval_mega"] and nm in data["eval_mega"][nat]) else data["eval_mega"][bench][nm]
            vals.extend(src["auc_values"])
        est, lo, hi = bootstrap_iqm_ci(vals, seed=0)
        iqm_by_buf[nm] = {"label": lbl, "iqm": float(est), "ci_lo": float(lo), "ci_hi": float(hi)}
    data["suite_iqm"] = iqm_by_buf
    data["paired_cis"] = ci_checks
    return data


def _format_buf_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ticks = [50_000, 250_000, 1_000_000, 5_000_000, 10_000_000, 20_000_000, 40_000_000]
    labels = ["50k", "250k", "1M", "5M", "10M", "20M", "40M"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.xaxis.set_minor_locator(mticker.NullLocator())


def _plot_fig1(data: dict[str, Any]) -> Path:
    _setup_editorial_style(plt)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=200)
    benches = ["atari_4g_r4", "atari_8g_r2", "atari_16g_r2", "atari_16g_r1_10m"]
    panel_tags = ["A", "B", "C", "D"]

    for ax, bench, ptag in zip(axes.flat, benches, panel_tags):
        meta = SCHEDULE_META[bench]
        xs = np.array([BUF_SIZE_BY_NAME[nm] for nm, _, _ in MEGA_ORDER], dtype=np.float64)
        ys_4g = np.array([data["eval_mega"][bench][nm]["auc_mean"] for nm, _, _ in MEGA_ORDER])
        se_4g = np.array([data["eval_mega"][bench][nm]["auc_se"] for nm, _, _ in MEGA_ORDER])
        ax.errorbar(xs, ys_4g, yerr=se_4g, fmt="-o", color=PALETTE["blue"], lw=2.2, ms=6.0, capsize=3, label="4g-tuned HP (AUC)")

        # Fixed-HP control if present
        fk = f"{bench}_fixed_hp"
        if fk in data["eval_mega"] and data["eval_mega"][fk]:
            f_nms = [nm for nm, _, _ in MEGA_ORDER if nm in data["eval_mega"][fk]]
            fx = np.array([BUF_SIZE_BY_NAME[nm] for nm in f_nms], dtype=np.float64)
            fy = np.array([data["eval_mega"][fk][nm]["auc_mean"] for nm in f_nms])
            fse = np.array([data["eval_mega"][fk][nm]["auc_se"] for nm in f_nms])
            ax.errorbar(fx, fy, yerr=fse, fmt="--s", color=PALETTE["gray"], lw=1.6, ms=5.0, capsize=2.5, label="Fixed canonical HP")

        # Native-K HPO curve if present
        nk = f"{bench}_native_hp"
        if nk in data["eval_mega"] and data["eval_mega"][nk]:
            n_nms = [nm for nm, _, _ in MEGA_ORDER if nm in data["eval_mega"][nk]]
            nx = np.array([BUF_SIZE_BY_NAME[nm] for nm in n_nms], dtype=np.float64)
            ny = np.array([data["eval_mega"][nk][nm]["auc_mean"] for nm in n_nms])
            nse = np.array([data["eval_mega"][nk][nm]["auc_se"] for nm in n_nms])
            ax.errorbar(nx, ny, yerr=nse, fmt="-D", color=PALETTE["crimson"], lw=2.2, ms=6.5, capsize=3, label=f"Native {meta['K']}g-tuned HP")

        # 15-game non-Pong overlay on 16g panels
        if "16g" in bench:
            np_y = np.array([data["eval_mega"][bench][nm]["nonpong_auc_mean"] for nm, _, _ in MEGA_ORDER])
            ax.plot(xs, np_y, ":^", color=PALETTE["teal"], lw=1.5, ms=4.5, alpha=0.85, label="15g excl. Pong (4g-HP)")

        # Final score dashed thin curve on secondary insight? Keep single clean AUC axis + annotate peak Final!
        kt = float(meta["KT"])
        ax.axvline(kt, color=PALETTE["orange"], ls=":", lw=1.6, alpha=0.9)
        ymax = max(float(np.max(ys_4g)), float(np.max(ny)) if (nk in data["eval_mega"] and data["eval_mega"][nk]) else 0.0)
        ax.set_ylim(0.0, ymax * 1.24)
        kt_lbl = f"$K\\cdot T = {int(kt // 1_000_000)}$M"
        ha_kt = "right" if kt >= 35_000_000 else "left"
        dx_kt = 0.88 if ha_kt == "right" else 1.12
        ax.text(kt * dx_kt, ymax * 1.13, kt_lbl, color=PALETTE["orange"], fontsize=8.5, fontweight="bold", ha=ha_kt, va="top")

        # Logistic fit annotation (native where available)
        fit_key = "native_auc" if (nk in data["eval_mega"] and data["eval_mega"][nk]) else "4g_hp_auc"
        fit = data["logistic_fits"][bench][fit_key]
        xgrid = np.logspace(np.log10(50_000), np.log10(40_000_000), 200)
        yfit = fit["y_lo"] + (fit["y_hi"] - fit["y_lo"]) / (1.0 + np.exp(-fit["slope_k"] * (np.log10(xgrid) - fit["log10_B50"])))
        ax.plot(xgrid, yfit, "-", color=PALETTE["purple"], lw=1.2, alpha=0.55, label=f"Logistic ($R^2={fit['r2']:.3f}$)")

        best_src = data["eval_mega"][nk]["rainbow_buf_40m"] if (nk in data["eval_mega"] and "rainbow_buf_40m" in data["eval_mega"][nk]) else data["eval_mega"][bench]["rainbow_buf_20m"]
        best_tag = "40M native" if (nk in data["eval_mega"] and "rainbow_buf_40m" in data["eval_mega"][nk]) else "20M peak"
        box_txt = f"$B_{{50}} = {fit['B50']/1e6:.1f}$M ({fit['B50_over_KT']:.2f}$\\,K\\cdot T$)\n{best_tag}: AUC {best_src['auc_mean']:.3f}, Final {best_src['final_mean']:.3f}"
        ax.text(
            0.03,
            0.95,
            box_txt,
            transform=ax.transAxes,
            fontsize=8.2,
            va="top",
            ha="left",
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.94},
        )

        _format_buf_axis(ax)
        ax.set_title(f"{ptag}. {meta['label']}", fontsize=11, fontweight="bold", loc="left", pad=6)
        ax.set_xlabel("Replay Buffer Capacity $B$ (transitions; 1M = 4M frames)", fontsize=9)
        ax.set_ylabel("Mean Normalized Score (AUC)", fontsize=9)
        ax.grid(True, which="major", alpha=0.25)
        ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle("Phase 2 Mega-Scale Replay Buffer Scaling Laws (All 160M-Frame Breakout-Free Schedules)", fontsize=13.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = FIG_DIR / "fig1_mega_scaling_laws.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _plot_fig2(data: dict[str, Any]) -> Path:
    _setup_editorial_style(plt)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=200)

    # Panel A: Universal dimensionless collapse vs B / (K*T) across Phase 1 + Phase 2
    ax = axes[0]
    curves_a = [
        ("v1", "breakout_pong_tuned", PALETTE["gray"], "--o", "V1: 2g x 2 (K·T=5M)"),
        ("v1", "atari_4g", PALETTE["slate"], "--s", "V1: 4g x 2 (K·T=10M)"),
        ("v1", "atari_17g", PALETTE["gold"], "--^", "V1: 17g x 1 (K·T=21.25M)"),
        ("v2", "atari_4g_r4", PALETTE["blue"], "-o", "V2: 4g x 4 (K·T=10M)"),
        ("v2", "atari_8g_r2", PALETTE["teal"], "-D", "V2: 8g x 2 (K·T=20M)"),
        ("v2", "atari_16g_r2", PALETTE["crimson"], "-s", "V2: 16g x 2 (K·T=20M)"),
        ("v2", "atari_16g_r1_10m", PALETTE["purple"], "-^", "V2: 16g x 1 (K·T=40M)"),
    ]
    for src, key, col, fmt, lbl in curves_a:
        if src == "v1":
            if key not in data["v1_collapse"]:
                continue
            pts = data["v1_collapse"][key]["points"]
            rx = np.array([p["ratio"] for p in pts], dtype=np.float64)
            ry = np.array([p["auc"] for p in pts], dtype=np.float64)
        else:
            kt = float(SCHEDULE_META[key]["KT"])
            nk = f"{key}_native_hp"
            rx_l, ry_l = [], []
            for nm, sz, _ in MEGA_ORDER:
                g = data["eval_mega"][nk][nm] if (nk in data["eval_mega"] and nm in data["eval_mega"][nk]) else data["eval_mega"][key][nm]
                rx_l.append(sz / kt)
                ry_l.append(g["auc_mean"])
            rx, ry = np.array(rx_l), np.array(ry_l)
        # Normalize each curve to [0, 1] range (min -> max) so phase-transition collapse is directly visible!
        ymin, ymax = float(np.min(ry)), float(np.max(ry))
        ynorm = (ry - ymin) / max(1e-6, ymax - ymin)
        ax.plot(rx, ynorm, fmt, color=col, lw=1.8 if src == "v2" else 1.2, ms=4.8, alpha=0.92 if src == "v2" else 0.65, label=lbl)

    ax.axvline(1.0, color=PALETTE["orange"], ls=":", lw=1.8)
    ax.text(1.08, 0.08, "$B = K\\cdot T$", color=PALETTE["orange"], fontsize=9, fontweight="bold", ha="left")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 5.5)
    ax.set_ylim(-0.05, 1.12)
    ax.set_title("A. Dimensionless Phase-Transition Collapse", fontsize=10.8, fontweight="bold", loc="left")
    ax.set_xlabel("Normalized Buffer Horizon $B / (K \\cdot T_{\\mathrm{phase}})$", fontsize=9)
    ax.set_ylabel("Normalized Scaling Progress $(S(B)-S_{\\min})/(S_{\\max}-S_{\\min})$", fontsize=8.5)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)

    # Panel B: Strict Nesting Interference (exact G4 subset across K=4, 8, 16; exact G8 across K=8, 16)
    ax = axes[1]
    bufs_b = ["rainbow_buf_1m", "rainbow_buf_10m", "rainbow_buf_20m", "rainbow_buf_40m"]
    x_pos = np.arange(len(bufs_b))
    w = 0.24
    g4_in_4 = [data["eval_mega"]["atari_4g_r4"][nm]["g4_auc_mean"] for nm in bufs_b]
    g4_in_8 = [data["eval_mega"]["atari_8g_r2_native_hp"][nm]["g4_auc_mean"] for nm in bufs_b]
    g4_in_16 = [
        (data["eval_mega"]["atari_16g_r2_native_hp"][nm] if nm in data["eval_mega"]["atari_16g_r2_native_hp"] else data["eval_mega"]["atari_16g_r2"][nm])["g4_auc_mean"]
        for nm in bufs_b
    ]
    b1 = ax.bar(x_pos - w, g4_in_4, width=w, color=PALETTE["blue"], label="G4 inside 4g x 4 ($K=4$)")
    b2 = ax.bar(x_pos, g4_in_8, width=w, color=PALETTE["teal"], label="G4 inside 8g x 2 ($K=8$)")
    b3 = ax.bar(x_pos + w, g4_in_16, width=w, color=PALETTE["crimson"], label="G4 inside 16g x 2 ($K=16$)")
    # Overlay G4 inside 16g with 2x wide + recency50 at 20M and 40M as stars!
    star_max = 0.0
    for i, nm in enumerate(bufs_b):
        if nm in data["ablations"]["dilution_rescue"]["width2x_recency50"]["atari_16g_r2"]:
            v = data["ablations"]["dilution_rescue"]["width2x_recency50"]["atari_16g_r2"][nm]["g4_auc_mean"]
            star_max = max(star_max, v)
            ax.plot(x_pos[i] + w, v, "*", color=PALETTE["gold"], ms=12, mec="#1A202C", mew=0.8, zorder=6, label="G4 in 16g (2x Wide + Rec50)" if i == 2 else None)
            ax.text(x_pos[i] + w, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9A6B00")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([BUF_LABEL_BY_NAME[nm] for nm in bufs_b], fontsize=9)
    ax.set_ylim(0.0, max(max(g4_in_4), star_max) * 1.24)
    ax.set_title("B. Strict Nesting Interference on Core G4 Games", fontsize=10.8, fontweight="bold", loc="left")
    ax.set_xlabel("Replay Buffer Capacity $B$", fontsize=9)
    ax.set_ylabel("Mean AUC on Same 4 Core Games (G4)", fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel C: Round-by-Round Dynamics on atari_4g_r4 (Rounds 1-4): 10M vs 20M vs 40M vs 40M+Rec50 vs 40M+2xWide
    ax = axes[2]
    rounds = np.array([1, 2, 3, 4], dtype=np.float64)
    trajs = [
        (data["eval_mega"]["atari_4g_r4"]["rainbow_buf_1m"]["round_traj"], PALETTE["gray"], ":o", "1M FIFO (0.1 cycle)"),
        (data["eval_mega"]["atari_4g_r4"]["rainbow_buf_10m"]["round_traj"], PALETTE["teal"], "-s", "10M FIFO (1-cycle rolling)"),
        (data["eval_mega"]["atari_4g_r4"]["rainbow_buf_20m"]["round_traj"], PALETTE["blue"], "-D", "20M FIFO (2-cycle)"),
        (data["eval_mega"]["atari_4g_r4"]["rainbow_buf_40m"]["round_traj"], PALETTE["crimson"], "--^", "40M FIFO (no eviction)"),
        (data["ablations"]["dilution_rescue"]["recency50"]["atari_4g_r4"]["rainbow_buf_20m"]["round_traj"], PALETTE["orange"], "-P", "20M + Recency 50%"),
        (data["ablations"]["width2x"]["atari_4g_r4"]["rainbow_buf_40m"]["round_traj"], PALETTE["purple"], "-*", "40M + 2x Wide CNN"),
    ]
    for tj, col, fmt, lbl in trajs:
        ax.errorbar(rounds, tj["all4_mean"], yerr=tj["all4_se"], fmt=fmt, color=col, lw=2.0, ms=6.0, capsize=2.8, label=lbl)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["R1\n(10M)", "R2\n(20M)", "R3\n(30M)", "R4\n(40M)"], fontsize=8.8)
    ax.set_ylim(0.0, 2.75)
    ax.set_title("C. Round-by-Round 4g x 4 Dynamics (All-4 Eval)", fontsize=10.8, fontweight="bold", loc="left")
    ax.set_xlabel("Cycle End (Cumulative Env Steps)", fontsize=9)
    ax.set_ylabel("Mean 4-Game Normalized Score", fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)

    fig.suptitle("Universal Dimensionless Collapse, Cross-Task Interference ($K: 4\\to 8\\to 16$), and Multi-Round Plasticity", fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIG_DIR / "fig2_universal_collapse_and_nesting.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _plot_fig3(data: dict[str, Any]) -> Path:
    _setup_editorial_style(plt)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=200)
    rr_vals = {-2: 0.25, -1: 0.5, 0: 1.0, 1: 2.0, 2: 4.0, 3: 8.0}
    suites = [
        ("2g_bp", PALETTE["gray"], "--o", "K=2 (breakout_pong, V1)"),
        ("4g_hard", PALETTE["blue"], "-o", "K=4 (atari_4g_hard_r2)"),
        ("8g", PALETTE["teal"], "-D", "K=8 (atari_8g_r1)"),
        ("16g", PALETTE["crimson"], "-s", "K=16 (atari_16g_r1_5m)"),
    ]

    # Panel A: lr*(B, K)
    ax = axes[0, 0]
    for stag, col, fmt, lbl in suites:
        items = [(BUF_SIZE_BY_NAME[nm], v["hparams"]["lr"]) for nm, v in data["hpo"].get(stag, {}).items() if nm in BUF_SIZE_BY_NAME]
        items.sort()
        if items:
            ax.plot([x for x, _ in items], [y for _, y in items], fmt, color=col, lw=2.0, ms=6.0, label=lbl)
    _format_buf_axis(ax)
    ax.set_yscale("log")
    ax.set_title("A. Optimal Learning Rate $lr^*(B, K)$", fontsize=11, fontweight="bold", loc="left")
    ax.set_xlabel("Replay Buffer Capacity $B$", fontsize=9)
    ax.set_ylabel("Tuned Learning Rate (log)", fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # Panel B: tau*(B, K)
    ax = axes[0, 1]
    for stag, col, fmt, lbl in suites:
        items = [(BUF_SIZE_BY_NAME[nm], v["hparams"]["tau"]) for nm, v in data["hpo"].get(stag, {}).items() if nm in BUF_SIZE_BY_NAME]
        items.sort()
        if items:
            ax.plot([x for x, _ in items], [y for _, y in items], fmt, color=col, lw=2.0, ms=6.0, label=lbl)
    _format_buf_axis(ax)
    ax.set_yscale("log")
    ax.set_title("B. Optimal Target Polyak Rate $\\tau^*(B, K)$", fontsize=11, fontweight="bold", loc="left")
    ax.set_xlabel("Replay Buffer Capacity $B$", fontsize=9)
    ax.set_ylabel("Tuned Target $\\tau$ (log)", fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True)

    # Panel C: RR*(B, K) & n_step*(B, K) (plot RR* with n_step annotated!)
    ax = axes[1, 0]
    for stag, col, fmt, lbl in suites:
        items = [(BUF_SIZE_BY_NAME[nm], rr_vals[int(v["hparams"]["rr_level"])]) for nm, v in data["hpo"].get(stag, {}).items() if nm in BUF_SIZE_BY_NAME]
        items.sort()
        if items:
            jitter = {"2g_bp": 0.94, "4g_hard": 0.98, "8g": 1.02, "16g": 1.06}[stag]
            ax.plot([x for x, _ in items], [y * jitter for _, y in items], fmt, color=col, lw=2.0, ms=6.0, label=lbl)
    _format_buf_axis(ax)
    ax.set_yscale("log", base=2)
    ax.set_yticks([0.5, 1.0, 2.0, 4.0])
    ax.set_yticklabels(["0.5", "1.0", "2.0", "4.0"])
    ax.set_ylim(0.35, 5.5)
    ax.set_title("C. Optimal Replay Ratio $RR^*(B, K)$ (All Large $B$ Pick $n=2$)", fontsize=11, fontweight="bold", loc="left")
    ax.set_xlabel("Replay Buffer Capacity $B$", fontsize=9)
    ax.set_ylabel("Tuned Effective Replay Ratio $RR$", fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True)

    # Panel D: Native K-HPO vs 4g-Transferred HP Delta (% AUC gain)
    ax = axes[1, 1]
    bars_lbls = []
    deltas_pct = []
    bar_cols = []
    for bench, nat_key, col, short in (
        ("atari_8g_r2", "atari_8g_r2_native_hp", PALETTE["teal"], "8g x 2"),
        ("atari_16g_r2", "atari_16g_r2_native_hp", PALETTE["crimson"], "16g x 2"),
        ("atari_16g_r1_10m", "atari_16g_r1_10m_native_hp", PALETTE["purple"], "16g x 1"),
    ):
        for nm in ("rainbow_buf_10m", "rainbow_buf_20m", "rainbow_buf_40m"):
            if nm in data["eval_mega"][nat_key] and nm in data["eval_mega"][bench]:
                a_nat = data["eval_mega"][nat_key][nm]["auc_mean"]
                a_4g = data["eval_mega"][bench][nm]["auc_mean"]
                pct = 100.0 * (a_nat - a_4g) / max(1e-6, a_4g)
                bars_lbls.append(f"{short}\n{BUF_LABEL_BY_NAME[nm]}")
                deltas_pct.append(pct)
                bar_cols.append(col)
    xp = np.arange(len(bars_lbls))
    rects = ax.bar(xp, deltas_pct, color=bar_cols, width=0.62, alpha=0.9)
    ax.axhline(0.0, color="#2D3748", lw=1.0)
    for rect, val in zip(rects, deltas_pct):
        va = "bottom" if val >= 0 else "top"
        dy = 1.2 if val >= 0 else -1.5
        ax.text(rect.get_x() + rect.get_width() / 2, val + dy, f"{val:+.1f}%", ha="center", va=va, fontsize=8.3, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(bars_lbls, fontsize=8.2)
    ax.set_ylim(min(deltas_pct) - 10.0, max(deltas_pct) + 10.0)
    ax.set_title("D. Native-$K$ HPO Gain Over 4g-Transferred HPs", fontsize=11, fontweight="bold", loc="left")
    ax.set_ylabel("AUC Gain from Native-$K$ Tuning (%)", fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Multi-Game Hyperparameter Scaling Laws Across Buffer Capacity $B$ and Task Count $K$", fontsize=13.2, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out = FIG_DIR / "fig3_multigame_hpo_scaling.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _plot_fig4(data: dict[str, Any]) -> Path:
    _setup_editorial_style(plt)
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.6), dpi=200)
    benches = [
        ("atari_4g_r4", "atari_4g_r4", "4g x 4 Rounds ($K=4$)", ["rainbow_buf_10m", "rainbow_buf_40m"]),
        ("atari_8g_r2", "atari_8g_r2_native_hp", "8g x 2 Rounds ($K=8$)", ["rainbow_buf_1m", "rainbow_buf_10m", "rainbow_buf_20m", "rainbow_buf_40m"]),
        ("atari_16g_r2", "atari_16g_r2_native_hp", "16g x 2 Rounds ($K=16$)", ["rainbow_buf_1m", "rainbow_buf_10m", "rainbow_buf_20m", "rainbow_buf_40m"]),
    ]

    for col_i, (bench, base_key, title, nms) in enumerate(benches):
        xs = np.array([BUF_SIZE_BY_NAME[nm] for nm in nms], dtype=np.float64)
        base_entries = [
            data["eval_mega"][base_key][nm] if nm in data["eval_mega"][base_key] else data["eval_mega"][bench][nm]
            for nm in nms
        ]
        w2_entries = [data["ablations"]["width2x"][bench][nm] for nm in nms]

        # Top row: AUC & Final (1x vs 2x wide)
        ax = axes[0, col_i]
        y1 = np.array([e["auc_mean"] for e in base_entries])
        e1 = np.array([e["auc_se"] for e in base_entries])
        y2 = np.array([e["auc_mean"] for e in w2_entries])
        e2 = np.array([e["auc_se"] for e in w2_entries])
        ax.errorbar(xs, y1, yerr=e1, fmt="--o", color=PALETTE["slate"], lw=2.0, ms=6.0, capsize=3, label="1x CNN (360k params) AUC")
        ax.errorbar(xs, y2, yerr=e2, fmt="-s", color=PALETTE["purple"], lw=2.4, ms=6.5, capsize=3, label="2x Wide CNN (1.42M params) AUC")
        for x, v1, v2 in zip(xs, y1, y2):
            pct = 100.0 * (v2 - v1) / max(1e-6, v1)
            ax.annotate(f"+{pct:.0f}%", (x, v2), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["purple"])
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([BUF_LABEL_BY_NAME[nm] for nm in nms], fontsize=8.8)
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_ylim(0.0, float(np.max(y2)) * 1.25)
        ax.set_title(f"{['A','B','C'][col_i]}. {title} — Score", fontsize=10.8, fontweight="bold", loc="left")
        ax.set_ylabel("Mean Normalized AUC", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", fontsize=7.6, frameon=True)

        # Bottom row: Dormant Fraction & Feature Effective Rank (twin axis)
        ax2 = axes[1, col_i]
        d1 = np.array([e["dormant_mean"] * 100.0 for e in base_entries])
        d2 = np.array([e["dormant_mean"] * 100.0 for e in w2_entries])
        r1 = np.array([e["feature_rank_mean"] for e in base_entries])
        r2 = np.array([e["feature_rank_mean"] for e in w2_entries])
        l1 = ax2.plot(xs, d1, "--o", color=PALETTE["crimson"], lw=1.8, ms=5.5, label="1x Dormant (%)")
        l2 = ax2.plot(xs, d2, "-s", color=PALETTE["orange"], lw=2.0, ms=5.8, label="2x Dormant (%)")
        ax2.set_xscale("log")
        ax2.set_xticks(xs)
        ax2.set_xticklabels([BUF_LABEL_BY_NAME[nm] for nm in nms], fontsize=8.8)
        ax2.xaxis.set_minor_locator(mticker.NullLocator())
        ax2.set_ylim(25.0, 92.0)
        ax2.set_xlabel("Replay Buffer Capacity $B$", fontsize=9)
        ax2.set_ylabel("Penultimate Dormancy (%)", fontsize=9, color=PALETTE["crimson"])
        ax2.grid(True, alpha=0.25)

        axr = ax2.twinx()
        l3 = axr.plot(xs, r1, ":^", color=PALETTE["blue"], lw=1.8, ms=5.5, label="1x Eff. Rank")
        l4 = axr.plot(xs, r2, "-^", color=PALETTE["teal"], lw=2.2, ms=6.0, label="2x Eff. Rank")
        axr.set_ylabel("Feature Effective Rank", fontsize=9, color=PALETTE["teal"])
        axr.set_ylim(0.0, max(float(np.max(r2)), float(np.max(r1))) * 1.32)
        lines = l1 + l2 + l3 + l4
        ax2.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=7.2, ncol=2, frameon=True, framealpha=0.92)
        ax2.set_title(f"{['D','E','F'][col_i]}. {title} — Plasticity & Rank", fontsize=10.8, fontweight="bold", loc="left")

    fig.suptitle("Network Capacity $\\times$ Replay Buffer Size: Scaling Width $2\\times$ ($4\\times$ Params) Unlocks Large-Buffer Multi-Game Scaling", fontsize=13.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out = FIG_DIR / "fig4_capacity_x_buffer.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _plot_fig5(data: dict[str, Any]) -> Path:
    _setup_editorial_style(plt)
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.1), dpi=200)
    caps = ["rainbow_buf_1m", "rainbow_buf_10m", "rainbow_buf_20m", "rainbow_buf_40m"]
    xs = np.array([BUF_SIZE_BY_NAME[nm] for nm in caps], dtype=np.float64)
    specs = [
        ("atari_4g_r4", "atari_4g_r4", "A. 4g x 4 ($K\\cdot T = 10$M)", 10_000_000),
        ("atari_8g_r2", "atari_8g_r2_native_hp", "B. 8g x 2 ($K\\cdot T = 20$M)", 20_000_000),
        ("atari_16g_r2", "atari_16g_r2_native_hp", "C. 16g x 2 ($K\\cdot T = 20$M)", 20_000_000),
    ]

    for ax, (bench, fifo_key, title, kt) in zip(axes, specs):
        f_entries = [
            data["eval_mega"][fifo_key][nm] if nm in data["eval_mega"][fifo_key] else data["eval_mega"][bench][nm]
            for nm in caps
        ]
        c_entries = [data["ablations"]["clear_mega"][bench][nm] for nm in caps]
        fy = np.array([e["auc_mean"] for e in f_entries])
        fe = np.array([e["auc_se"] for e in f_entries])
        cy = np.array([e["auc_mean"] for e in c_entries])
        ce = np.array([e["auc_se"] for e in c_entries])

        ax.errorbar(xs, fy, yerr=fe, fmt="-o", color=PALETTE["blue"], lw=2.3, ms=6.5, capsize=3, label="Pure FIFO Rainbow (B)")
        ax.errorbar(xs, cy, yerr=ce, fmt="--s", color=PALETTE["orange"], lw=2.1, ms=6.0, capsize=3, label="Hybrid rainbow_clear (B/2 + B/2)")
        ax.fill_between(xs, fy, cy, where=(cy >= fy), color=PALETTE["orange"], alpha=0.10, interpolate=True)
        ax.fill_between(xs, fy, cy, where=(fy >= cy), color=PALETTE["blue"], alpha=0.12, interpolate=True)

        # Also plot Recency-Stratified 50% FIFO where available on the same matched capacity!
        rec_dict = data["ablations"]["dilution_rescue"]["recency50"].get(bench, {})
        rec_nms = [nm for nm in caps if nm in rec_dict]
        if rec_nms:
            rx = np.array([BUF_SIZE_BY_NAME[nm] for nm in rec_nms], dtype=np.float64)
            ry = np.array([rec_dict[nm]["auc_mean"] for nm in rec_nms])
            re = np.array([rec_dict[nm]["auc_se"] for nm in rec_nms])
            ax.errorbar(rx, ry, yerr=re, fmt="-D", color=PALETTE["teal"], lw=2.0, ms=6.0, capsize=3, label="Recency-50% FIFO (B, 0 extra mem)")

        ax.axvline(kt, color=PALETTE["crimson"], ls=":", lw=1.6)
        ymax = max(float(np.max(fy)), float(np.max(cy)), float(np.max(ry)) if rec_nms else 0.0)
        ax.set_ylim(0.0, ymax * 1.24)
        ax.text(kt * 0.90, ymax * 1.15, "$B = K\\cdot T$", color=PALETTE["crimson"], fontsize=8.4, fontweight="bold", ha="right", va="top")

        # Annotate 40M FIFO advantage over CLEAR in clean whitespace
        delta40 = 100.0 * (fy[-1] - cy[-1]) / max(1e-6, cy[-1])
        xy_off = (-62, -36) if bench == "atari_4g_r4" else ((-58, 20) if bench == "atari_8g_r2" else (-70, -28))
        ax.annotate(
            f"FIFO +{delta40:.0f}%\nvs CLEAR",
            (xs[-1], fy[-1]),
            textcoords="offset points",
            xytext=xy_off,
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["blue"],
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.9},
            arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
        )

        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(["1M", "10M", "20M", "40M"], fontsize=9)
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_title(title, fontsize=10.8, fontweight="bold", loc="left")
        ax.set_xlabel("Matched Total Replay Capacity $B$", fontsize=9)
        ax.set_ylabel("Mean Normalized Score (AUC)", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.92)

    fig.suptitle("Matched-Capacity Pure FIFO vs. Hybrid Reservoir (rainbow_clear) Crossover Law Up to 40M Transitions", fontsize=13.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIG_DIR / "fig5_fifo_vs_clear_40m.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _plot_fig6(data: dict[str, Any]) -> Path:
    _setup_editorial_style(plt)
    fig = plt.figure(figsize=(16.0, 9.2), dpi=200)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.34, wspace=0.25)

    # Panel A: 16g x 2 Intervention Ladder at 40M (and 20M paired bars)
    ax_a = fig.add_subplot(gs[0, 0])
    methods = [
        ("CLEAR\n(20M+20M)", data["ablations"]["clear_mega"]["atari_16g_r2"].get("rainbow_buf_20m"), data["ablations"]["clear_mega"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["gray"]),
        ("Uniform FIFO\n(4g-HP)", data["eval_mega"]["atari_16g_r2"]["rainbow_buf_20m"], data["eval_mega"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["slate"]),
        ("Uniform FIFO\n(16g-HP)", data["eval_mega"]["atari_16g_r2_native_hp"]["rainbow_buf_20m"], data["eval_mega"]["atari_16g_r2_native_hp"]["rainbow_buf_40m"], PALETTE["blue"]),
        ("+ bs=512", data["ablations"]["dilution_rescue"]["bs512"]["atari_16g_r2"]["rainbow_buf_20m"], data["ablations"]["dilution_rescue"]["bs512"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["gold"]),
        ("+ RR=8", data["ablations"]["dilution_rescue"]["rr8"]["atari_16g_r2"]["rainbow_buf_20m"], data["ablations"]["dilution_rescue"]["rr8"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["orange"]),
        ("+ Rec50%\n(0 cost)", data["ablations"]["dilution_rescue"]["recency50"]["atari_16g_r2"]["rainbow_buf_20m"], data["ablations"]["dilution_rescue"]["recency50"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["teal"]),
        ("+ 2x Wide\n(1.42M)", data["ablations"]["width2x"]["atari_16g_r2"]["rainbow_buf_20m"], data["ablations"]["width2x"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["purple"]),
        ("2x Wide +\nRec50%", data["ablations"]["dilution_rescue"]["width2x_recency50"]["atari_16g_r2"]["rainbow_buf_20m"], data["ablations"]["dilution_rescue"]["width2x_recency50"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["crimson"]),
    ]
    xp = np.arange(len(methods))
    w = 0.37
    y20 = [m[1]["auc_mean"] for m in methods]
    e20 = [m[1]["auc_se"] for m in methods]
    y40 = [m[2]["auc_mean"] for m in methods]
    e40 = [m[2]["auc_se"] for m in methods]
    ax_a.bar(xp - w / 2, y20, width=w, yerr=e20, capsize=2.5, color="#94A3B8", edgecolor="#475569", lw=0.7, label="B = 20M (AUC)")
    b40 = ax_a.bar(xp + w / 2, y40, width=w, yerr=e40, capsize=2.5, color=[m[3] for m in methods], edgecolor="#1A202C", lw=0.7, label="B = 40M (AUC)")
    for rect, v in zip(b40, y40):
        ax_a.text(rect.get_x() + rect.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_a.set_xticks(xp)
    ax_a.set_xticklabels([m[0] for m in methods], fontsize=7.8)
    ax_a.set_ylim(0.0, 1.16)
    ax_a.set_title("A. Breaking the 16-Game Bottleneck (atari_16g_r2)", fontsize=11, fontweight="bold", loc="left")
    ax_a.set_ylabel("Mean 16-Game Normalized AUC", fontsize=9)
    ax_a.grid(True, axis="y", alpha=0.25)
    ax_a.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel B: Acquisition vs Prior-Game Retention Decomposition at 40M on 16g_r2
    ax_b = fig.add_subplot(gs[0, 1])
    scatter_items = [
        ("50k FIFO", data["eval_mega"]["atari_16g_r2"]["rainbow_buf_50k"], PALETTE["gray"], "o", (8, -4)),
        ("1M FIFO", data["eval_mega"]["atari_16g_r2_native_hp"]["rainbow_buf_1m"], PALETTE["slate"], "o", (8, -4)),
        ("CLEAR 40M", data["ablations"]["clear_mega"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["orange"], "s", (8, -10)),
        ("40M FIFO", data["eval_mega"]["atari_16g_r2_native_hp"]["rainbow_buf_40m"], PALETTE["blue"], "o", (-64, -12)),
        ("+bs512", data["ablations"]["dilution_rescue"]["bs512"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["gold"], "^", (8, -10)),
        ("+RR=8", data["ablations"]["dilution_rescue"]["rr8"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["orange"], "v", (-50, 8)),
        ("+Rec50%", data["ablations"]["dilution_rescue"]["recency50"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["teal"], "D", (9, -4)),
        ("+2x Wide", data["ablations"]["width2x"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["purple"], "P", (9, -4)),
        ("2x Wide + Rec50%", data["ablations"]["dilution_rescue"]["width2x_recency50"]["atari_16g_r2"]["rainbow_buf_40m"], PALETTE["crimson"], "*", (-116, -4)),
    ]
    all_ax_x = [ent["acq_mean"] for _, ent, *_ in scatter_items]
    all_ax_y = [ent["prior_ret_mean"] for _, ent, *_ in scatter_items]
    for lbl, ent, col, mk, offset in scatter_items:
        x_acq = ent["acq_mean"]
        y_ret = ent["prior_ret_mean"]
        sz = 220 if mk == "*" else 85
        ax_b.scatter([x_acq], [y_ret], s=sz, color=col, marker=mk, edgecolors="#1A202C", linewidths=0.8, zorder=5)
        ax_b.annotate(lbl, (x_acq, y_ret), textcoords="offset points", xytext=offset, fontsize=8.0, fontweight="bold" if mk == "*" else "normal", color=col)
    ax_b.set_xlim(min(0.25, min(all_ax_x) - 0.12), max(all_ax_x) * 1.14)
    ax_b.set_ylim(-0.08, max(all_ax_y) * 1.14)
    ax_b.set_title("B. Stability–Plasticity Frontier on atari_16g_r2 (40M)", fontsize=11, fontweight="bold", loc="left")
    ax_b.set_xlabel("On-Task Acquisition (Mean End-of-Phase Score on Active Game)", fontsize=9)
    ax_b.set_ylabel("Prior-Game Retention (Mean Score on All Prior Games)", fontsize=9)
    ax_b.grid(True, alpha=0.25)

    # Panel C (bottom full-width): Per-Game Final Score Heatmap across all 16 games!
    ax_c = fig.add_subplot(gs[1, :])
    row_specs = [
        ("50k FIFO", data["eval_mega"]["atari_16g_r2"]["rainbow_buf_50k"]["per_game_final"]),
        ("10M FIFO", data["eval_mega"]["atari_16g_r2"]["rainbow_buf_10m"]["per_game_final"]),
        ("40M CLEAR", data["ablations"]["clear_mega"]["atari_16g_r2"]["rainbow_buf_40m"]["per_game_final"]),
        ("40M FIFO (16g-HP)", data["eval_mega"]["atari_16g_r2_native_hp"]["rainbow_buf_40m"]["per_game_final"]),
        ("40M + Recency 50%", data["ablations"]["dilution_rescue"]["recency50"]["atari_16g_r2"]["rainbow_buf_40m"]["per_game_final"]),
        ("40M + 2x Wide", data["ablations"]["width2x"]["atari_16g_r2"]["rainbow_buf_40m"]["per_game_final"]),
        ("40M + 2x Wide + Rec50%", data["ablations"]["dilution_rescue"]["width2x_recency50"]["atari_16g_r2"]["rainbow_buf_40m"]["per_game_final"]),
    ]
    mat = np.array([[row[1][g] for g in G16_GAMES] for row in row_specs], dtype=np.float64)
    im = ax_c.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=2.4)
    ax_c.set_yticks(np.arange(len(row_specs)))
    ax_c.set_yticklabels([r[0] for r in row_specs], fontsize=8.6, fontweight="bold")
    short_names = [g.replace("_", "\n") for g in G16_GAMES]
    ax_c.set_xticks(np.arange(len(G16_GAMES)))
    ax_c.set_xticklabels(short_names, fontsize=7.8)
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            val = mat[r_i, c_i]
            txt_col = "white" if val > 1.35 else "#111827"
            ax_c.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", fontsize=7.3, color=txt_col, fontweight="bold" if r_i == mat.shape[0] - 1 else "normal")
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.018, pad=0.015)
    cbar.set_label("Final Normalized Score (t = 40M steps)", fontsize=8.5)
    ax_c.set_title("C. Per-Game Final Retention Across All 16 Non-Breakout Games (End of Round 2, 160M Frames)", fontsize=11, fontweight="bold", loc="left")

    fig.suptitle("Causal Dissection of the 16-Game Bottleneck: Capacity + Boundary-Free Recency Stratification Shatter the Ceiling", fontsize=13.2, fontweight="bold", y=0.985)
    out = FIG_DIR / "fig6_breaking_16g_bottleneck.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def _write_report(data: dict[str, Any]) -> Path:
    rr_vals = {-2: 0.25, -1: 0.5, 0: 1.0, 1: 2.0, 2: 4.0, 3: 8.0}
    lines: list[str] = []
    lines.append("# Phase 2 Mega-Scale Rainbow Replay Buffer Scaling Laws (4g×4, 8g×2, 16g×2, 16g×1 — Up to 40M / 160M Frames)\n")
    lines.append("## 1. Executive Summary\n")
    lines.append(
        "To stress-test replay buffer scaling laws well beyond Breakout and Pong, we extended our standalone GPU-resident "
        "Distributional Rainbow suite up to **40,000,000 transitions (160M Atari frames on GPU)** across a strictly nested, "
        "**100% Breakout-free** hierarchy (`G4 ⊂ G8 ⊂ G16`) evaluated at a constant **160M-frame (40M-step) iso-horizon** "
        "(495 completed GPU runs on `8× RTX PRO 5000 72GB Blackwell`: 15 full-horizon multi-game PrismBO HPOs = 240 trials, "
        "147 mega-scale evaluations, and 108 causal ablations; 0 errors).\n"
    )
    lines.append(
        "- **Core Scaling Law Generalizes to 40M & 16 Games:** Pure uniform FIFO scales monotonically across the phase-transition "
        "boundary $B \\approx K \\cdot T_{\\text{phase}}$ on every multi-game scale (`atari_4g_r4`: `0.476 → 1.207` AUC; "
        "`atari_8g_r2`: `0.197 → 0.651` AUC / `1.302` Final; `atari_16g_r2`: `0.042 → 0.545` AUC / `1.004` Final; "
        "`atari_16g_r1_10m`: `0.053 → 0.403` AUC / `0.735` Final). Excluding Pong on 16 games *increases* mean AUC.\n"
    )
    lines.append(
        "- **Two Distinct Failure Walls Above $B = K \\cdot T_{\\text{phase}}$:**\n"
        "  1. **Stale-Cycle Dilution (`4g×4`):** Because `atari_4g_r4` has cycle length $K\\cdot T = 10\\text{M}$, retaining all "
        "4 rounds without eviction (`40M`) dips slightly below `20M` (`1.124` vs `1.207` AUC) as low-skill Round-0 transitions "
        "dilute Rounds 3–4. Adding **50% boundary-free recency-stratified FIFO** (`recent_frac=0.5, recent_window=250k`, zero extra "
        "VRAM, zero task boundaries) completely eliminates stale-cycle drag (`20M`: `1.207 → 1.574` AUC / `2.248` Final; `40M`: `1.124 → 1.419` AUC).\n"
        "  2. **Coupled $1/K$ Dilution + CNN Capacity Wall (`8g×2`, `16g×2`):** At $K=16$ and $B=40\\text{M}$, uniform FIFO gives the active game "
        "only $1/16 = 6.25\\%$ of each minibatch while 16 visually diverse games compete for a 360k-parameter Nature CNN (`62–75%` dormancy).\n"
    )
    lines.append(
        "- **Pure FIFO vs. `rainbow_clear` Crossover Holds at 20M & 40M:** Matched-capacity `rainbow_clear` (`B/2+B/2`) wins strictly "
        "when $B < K \\cdot T_{\\text{phase}}$ (`1M` on 4g/8g/16g; `10M` on 8g/16g) but **plateaus permanently above 10M** due to "
        "early-round reservoir/KL anchoring. Pure FIFO overtakes right at $B = K \\cdot T$ (`20M` on 8g & 16g) and wins decisively at `40M` "
        "(`+21.2%` AUC / `+32.5%` Final on `8g×2`; `+38.3%` AUC / `+36.0%` Final on `16g×2`).\n"
    )
    lines.append(
        "- **Super-Additive Breakthrough (`2× Wide + 50% Recency-Stratified 40M FIFO`):** On `atari_16g_r2`, combining $2\\times$ CNN width "
        "(`1.42M` params, `0.545 → 0.792`, `+0.247`) with zero-overhead 50% recency stratification (`0.545 → 0.672`, `+0.127`) yields "
        "**`0.999 ± 0.017` AUC / `1.487` Final** (`+0.454 > 0.247 + 0.127` — strictly super-additive, **`+83.3%` over uniform `1×` FIFO**, "
        "**`2.54×` `rainbow_clear`**, dropping dormancy `62.4% → 52.8%`, and achieving strong simultaneous mastery across all 16 non-Breakout games).\n"
    )

    lines.append("\n## 2. Main 160M-Frame Scaling Matrix (3 Held-Out Seeds)\n")
    lines.append("| Schedule ($K$, $K\\cdot T$) | Metric | 50k | 250k | 1M | 5M | 10M | 20M | 40M | Logistic $B_{50}/(K\\cdot T)$ ($R^2$) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bench in ("atari_4g_r4", "atari_8g_r2", "atari_16g_r2", "atari_16g_r1_10m"):
        meta = SCHEDULE_META[bench]
        nk = f"{bench}_native_hp"
        row_auc = []
        row_fin = []
        for nm, _, _ in MEGA_ORDER:
            e = data["eval_mega"][nk][nm] if (nk in data["eval_mega"] and nm in data["eval_mega"][nk]) else data["eval_mega"][bench][nm]
            star = "*" if (nk in data["eval_mega"] and nm in data["eval_mega"][nk]) else ""
            row_auc.append(f"{e['auc_mean']:.3f}{star}")
            row_fin.append(f"{e['final_mean']:.3f}{star}")
        fit = data["logistic_fits"][bench]["native_auc" if nk in data["eval_mega"] else "4g_hp_auc"]
        fit_s = f"{fit['B50_over_KT']:.2f} ({fit['r2']:.3f})"
        lines.append(f"| **{bench}** ($K={meta['K']}$, {meta['KT']//1_000_000}M) | AUC | " + " | ".join(row_auc) + f" | {fit_s} |")
        lines.append("| | Final | " + " | ".join(row_fin) + " | — |")
    lines.append("\n*Asterisk (`*`) indicates native-$K$ PrismBO-tuned HPs; other cells use `hpo_4g_hard` HPs.*\n")

    lines.append("\n### 4-Schedule Mega-Suite `rliable` IQM (95% Stratified Bootstrap CI)\n")
    lines.append("| Buffer $B$ | Mega-Suite IQM | 95% CI |")
    lines.append("|---|---:|---|")
    for nm, _, lbl in MEGA_ORDER:
        q = data["suite_iqm"][nm]
        lines.append(f"| **{lbl}** | **{q['iqm']:.3f}** | [{q['ci_lo']:.3f}, {q['ci_hi']:.3f}] |")

    lines.append("\n## 3. Multi-Game Hyperparameter Co-Scaling $(B, K)$\n")
    lines.append("| HPO Benchmark | Buffer | Best HPO AUC | `lr` | `tau` | `eps_end` | `RR` (`rr_level`) | `n_step` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for stag, slbl in (("4g_hard", "4g×2 Hard"), ("8g", "8g×1 Hard"), ("16g", "16g×1 Hard")):
        for nm, _, lbl in MEGA_ORDER:
            if nm in data["hpo"].get(stag, {}):
                v = data["hpo"][stag][nm]
                hp = v["hparams"]
                lv = int(hp["rr_level"])
                lines.append(
                    f"| {slbl} | {lbl} | {v['best_score']:.3f} | `{hp['lr']:.2e}` | `{hp['tau']:.4f}` | `{hp['eps_end']:.4f}` | {rr_vals[lv]:g} (`{lv:+d}`) | {int(hp['n_step'])} |"
                )
    c_nat = data["paired_cis"]["16g_40m_native_vs_4ghp"]
    lines.append(
        f"\n- **Why native-$K$ HPO matters (`atari_16g_r2` at 40M):** Native 16g HPO chooses a **2.1× lower `lr`** (`5.87e-4` vs `1.23e-3`), "
        f"slower `tau` (`0.032` vs `0.056`), and **2× higher `RR`** (`4.0` vs `2.0`), lifting 40M AUC by **`{c_nat['delta']:+.3f}`** "
        f"(95% paired CI `[{c_nat['ci_lo']:+.3f}, {c_nat['ci_hi']:+.3f}]`, `+28.8%`).\n"
    )

    lines.append("\n## 4. Causal Mechanism Ablations (108 Runs × 160M Frames)\n")
    lines.append("### 4.1 Network Capacity × Buffer Size (`1×` 360k vs `2×` 1.42M CNN)\n")
    lines.append("| Schedule | Buffer | 1× AUC / Final | 2× Wide AUC / Final | AUC Gain | 1× → 2× Dormancy | 1× → 2× Eff. Rank |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for bench, base_k in (("atari_4g_r4", "atari_4g_r4"), ("atari_8g_r2", "atari_8g_r2_native_hp"), ("atari_16g_r2", "atari_16g_r2_native_hp")):
        for nm, _, lbl in MEGA_ORDER:
            if nm not in data["ablations"]["width2x"][bench]:
                continue
            b = data["eval_mega"][base_k][nm] if nm in data["eval_mega"][base_k] else data["eval_mega"][bench][nm]
            w = data["ablations"]["width2x"][bench][nm]
            pct = 100.0 * (w["auc_mean"] - b["auc_mean"]) / max(1e-6, b["auc_mean"])
            lines.append(
                f"| {bench} | {lbl} | {b['auc_mean']:.3f} / {b['final_mean']:.3f} | **{w['auc_mean']:.3f} / {w['final_mean']:.3f}** | **{pct:+.1f}%** | "
                f"{b['dormant_mean']*100:.1f}% → {w['dormant_mean']*100:.1f}% | {b['feature_rank_mean']:.1f} → {w['feature_rank_mean']:.1f} |"
            )

    lines.append("\n### 4.2 Matched-Capacity Pure FIFO vs. Hybrid `rainbow_clear` (`1M → 40M`)\n")
    lines.append("| Schedule ($K\\cdot T$) | Total Cap $B$ | Pure FIFO AUC / Final | `rainbow_clear` AUC / Final | Winner (AUC $\\Delta$) |")
    lines.append("|---|---|---:|---:|---|")
    for bench, base_k in (("atari_4g_r4", "atari_4g_r4"), ("atari_8g_r2", "atari_8g_r2_native_hp"), ("atari_16g_r2", "atari_16g_r2_native_hp")):
        kt_m = SCHEDULE_META[bench]["KT"] // 1_000_000
        for nm in ("rainbow_buf_1m", "rainbow_buf_10m", "rainbow_buf_20m", "rainbow_buf_40m"):
            b = data["eval_mega"][base_k][nm] if nm in data["eval_mega"][base_k] else data["eval_mega"][bench][nm]
            c = data["ablations"]["clear_mega"][bench][nm]
            d = b["auc_mean"] - c["auc_mean"]
            win = f"**FIFO ({d:+.3f})**" if d >= 0 else f"CLEAR ({-d:+.3f})"
            lines.append(
                f"| {bench} ({kt_m}M) | {BUF_LABEL_BY_NAME[nm]} | {b['auc_mean']:.3f} / {b['final_mean']:.3f} | {c['auc_mean']:.3f} / {c['final_mean']:.3f} | {win} |"
            )

    lines.append("\n### 4.3 Breaking the 16-Game `1/K` Bottleneck (`atari_16g_r2` at `B=20M` & `40M`)\n")
    lines.append("| Method | 20M AUC / Final | 40M AUC / Final | 40M On-Task Acq | 40M Prior Ret | 40M Dormancy |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    ladder = [
        ("`rainbow_clear` (B/2 + B/2)", data["ablations"]["clear_mega"]["atari_16g_r2"]["rainbow_buf_20m"], data["ablations"]["clear_mega"]["atari_16g_r2"]["rainbow_buf_40m"]),
        ("Uniform FIFO (4g-HP)", data["eval_mega"]["atari_16g_r2"]["rainbow_buf_20m"], data["eval_mega"]["atari_16g_r2"]["rainbow_buf_40m"]),
        ("Uniform FIFO (16g-HP)", data["eval_mega"]["atari_16g_r2_native_hp"]["rainbow_buf_20m"], data["eval_mega"]["atari_16g_r2_native_hp"]["rainbow_buf_40m"]),
        ("Uniform FIFO + `batch_size=512`", data["ablations"]["dilution_rescue"]["bs512"]["atari_16g_r2"]["rainbow_buf_20m"], data["ablations"]["dilution_rescue"]["bs512"]["atari_16g_r2"]["rainbow_buf_40m"]),
        ("Uniform FIFO + `RR=8`", data["ablations"]["dilution_rescue"]["rr8"]["atari_16g_r2"]["rainbow_buf_20m"], data["ablations"]["dilution_rescue"]["rr8"]["atari_16g_r2"]["rainbow_buf_40m"]),
        ("Recency-Stratified 50% FIFO (0 extra cost)", data["ablations"]["dilution_rescue"]["recency50"]["atari_16g_r2"]["rainbow_buf_20m"], data["ablations"]["dilution_rescue"]["recency50"]["atari_16g_r2"]["rainbow_buf_40m"]),
        ("2× Wide CNN (1.42M) Uniform FIFO", data["ablations"]["width2x"]["atari_16g_r2"]["rainbow_buf_20m"], data["ablations"]["width2x"]["atari_16g_r2"]["rainbow_buf_40m"]),
        ("**2× Wide + Recency-Stratified 50% FIFO**", data["ablations"]["dilution_rescue"]["width2x_recency50"]["atari_16g_r2"]["rainbow_buf_20m"], data["ablations"]["dilution_rescue"]["width2x_recency50"]["atari_16g_r2"]["rainbow_buf_40m"]),
    ]
    for lbl, e20, e40 in ladder:
        lines.append(
            f"| {lbl} | {e20['auc_mean']:.3f} / {e20['final_mean']:.3f} | {e40['auc_mean']:.3f} / {e40['final_mean']:.3f} | "
            f"{e40['acq_mean']:.3f} | {e40['prior_ret_mean']:.3f} | {e40['dormant_mean']*100:.1f}% |"
        )
    c_w2r = data["paired_cis"]["16g_40m_w2rec50_vs_fifo"]
    lines.append(
        f"\n- Paired bootstrap CI for **2× Wide + Recency-50% FIFO vs 1× Uniform FIFO** at 40M on `atari_16g_r2`: "
        f"**`{c_w2r['delta']:+.3f}`** `[{c_w2r['ci_lo']:+.3f}, {c_w2r['ci_hi']:+.3f}]`.\n"
    )

    lines.append("\n## 5. Practical Prescription for Boundary-Free Continual Off-Policy RL\n")
    lines.append(
        "1. **Size the FIFO buffer to $B \\in [1.5, 2.0] \\times K \\cdot T_{\\text{phase}}$:** Below $K\\cdot T$, catastrophic forgetting "
        "dominates (use `rainbow_clear` if VRAM-constrained). Beyond $2 K\\cdot T$ on multi-round loops (`4g×4`), pure uniform FIFO suffers mild Round-0 dilution.\n"
        "2. **Replace pure uniform sampling with boundary-free 50% Recency-Stratified FIFO (`recent_frac=0.5, recent_window=250k`):** "
        "Zero task boundaries, zero extra VRAM, zero extra compute; cures both `1/K` active-game dilution (`+23–55%` on 8g/16g) and stale-cycle drag (`+26–30%` on `4g×4`), while lowering neuron dormancy.\n"
        "3. **Co-scale network width with buffer capacity:** Wider CNNs (`width_mult=2.0`, 1.42M params) yield modest gains when replay-starved (`1M`) "
        "but unlock `+45–96%` gains once $B \\ge 0.5 K\\cdot T$ — and act **super-additively** with recency stratification (`0.999` AUC / `1.487` Final across 16 games).\n"
        "4. **Co-tune `(lr, tau, RR)` for $(B, K)$:** Higher $K$ demands lower `lr` (curbing cross-game gradient interference) and higher `RR` (offsetting `1/K` active-game dilution), with `n_step=2` optimal across all large-buffer regimes.\n"
    )

    lines.append("\n## 6. Generated Figures\n")
    for fn in (
        "fig1_mega_scaling_laws.png",
        "fig2_universal_collapse_and_nesting.png",
        "fig3_multigame_hpo_scaling.png",
        "fig4_capacity_x_buffer.png",
        "fig5_fifo_vs_clear_40m.png",
        "fig6_breaking_16g_bottleneck.png",
    ):
        lines.append(f"- `figures/replay_scaling_v2/{fn}`")
    lines.append("")

    out_path = RES_V2 / "REPORT.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = _collect_all_data()
    summary_path = RES_V2 / "analysis_summary_v2.json"
    summary_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")

    figs = [
        _plot_fig1(data),
        _plot_fig2(data),
        _plot_fig3(data),
        _plot_fig4(data),
        _plot_fig5(data),
        _plot_fig6(data),
    ]
    for fp in figs:
        print(f"Saved {fp}")

    rep = _write_report(data)
    print(f"Wrote {rep}")
    # Also copy compact report alongside figures so PR can include it cleanly
    fig_rep = FIG_DIR / "REPORT.md"
    fig_rep.write_text(rep.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Wrote {fig_rep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
