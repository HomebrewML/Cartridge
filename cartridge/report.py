"""Publication-grade behavioral canary tables, representation diagnostics, exports, and editorial figures."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from cartridge.metrics import (
    RunTrace,
    bootstrap_iqm_ci,
    iqm,
    mean_se,
    paired_bootstrap_ci,
    probability_of_improvement,
    summarize_trace,
)

PALETTE = [
    "#1D4ED8",  # deep cobalt
    "#DC2626",  # vermilion
    "#059669",  # emerald
    "#D97706",  # warm amber
    "#7C3AED",  # vivid violet
    "#DB2777",  # magenta rose
    "#0891B2",  # ocean cyan
    "#334155",  # dark slate
    "#65A30D",  # olive lime
    "#EA580C",  # burnt orange
    "#4F46E5",  # indigo
    "#BE123C",  # crimson rose
    "#0D9488",  # teal
    "#B45309",  # ochre
    "#0369A1",  # cerulean
    "#9333EA",  # purple
    "#15803D",  # forest
    "#64748B",  # cool gray
]


def load_results(results_dir: str | Path) -> dict[str, list[RunTrace]]:
    """Load all `seed_*.json` traces grouped by submission name."""
    root = Path(results_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Results directory not found: {root}")
    grouped: dict[str, list[RunTrace]] = {}
    for p in sorted(root.rglob("seed_*.json")):
        if "trial_traces" in p.parts:
            continue
        tr = RunTrace.load(p)
        grouped.setdefault(tr.name, []).append(tr)
    if not grouped:
        raise FileNotFoundError(f"No seed_*.json run traces found under {root}")
    for trs in grouped.values():
        trs.sort(key=lambda t: t.seed)
    return grouped


def load_suite(results_root: str | Path, *, benchmarks: list[str] | None = None) -> dict[str, dict[str, list[RunTrace]]]:
    """Load multiple benchmark folders (each containing `schedule.json` and `seed_*.json`) under `results_root`."""
    root = Path(results_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Results root not found: {root}")
    suite: dict[str, dict[str, list[RunTrace]]] = {}
    cand_dirs = [root / b for b in benchmarks] if benchmarks else sorted(p for p in root.iterdir() if p.is_dir())
    for bdir in cand_dirs:
        if not bdir.is_dir() or not (bdir / "schedule.json").is_file():
            continue
        seeds = [p for p in bdir.rglob("seed_*.json") if "trial_traces" not in p.parts]
        if seeds:
            suite[bdir.name] = load_results(bdir)
    if not suite:
        raise FileNotFoundError(f"No benchmark folders with schedule.json + seed_*.json found under {root}")
    return suite


def _fmt_pm(mean: float, se: float, *, signed: bool = False, decimals: int = 1) -> str:
    if not math.isfinite(mean):
        return "—"
    prefix = "+" if (signed and mean >= 0.0) else ""
    mag = f"{mean:.{decimals}f}"
    if math.isfinite(se) and se > 0.0:
        return f"{prefix}{mag}±{se:.{decimals}f}"
    return f"{prefix}{mag}"


def _escape_latex(cell: str) -> str:
    rep = (
        ("\\", r"\textbackslash{}"),
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
        ("±", r"$\pm$"),
        ("Δ", r"$\Delta$"),
        ("—", "---"),
    )
    out = str(cell)
    for k, v in rep:
        out = out.replace(k, v)
    return out


def render_table(cols: list[str], rows: list[list[str]], *, fmt: str = "markdown") -> str:
    """Render a tabular summary as Markdown, LaTeX booktabs, CSV, or JSON."""
    key = fmt.strip().lower()
    if key == "markdown":
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] + ["---:"] * (len(cols) - 1)) + " |"
        return "\n".join([header, sep] + ["| " + " | ".join(r) + " |" for r in rows])
    if key == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(cols)
        w.writerows(rows)
        return buf.getvalue().rstrip("\n")
    if key == "json":
        return json.dumps([dict(zip(cols, r)) for r in rows], indent=2)
    if key == "latex":
        align = "l" + "r" * (len(cols) - 1)
        lines = [
            f"\\begin{{tabular}}{{{align}}}",
            "\\toprule",
            " & ".join(_escape_latex(c) for c in cols) + r" \\",
            "\\midrule",
        ]
        for r in rows:
            lines.append(" & ".join(_escape_latex(c) for c in r) + r" \\")
        lines.extend(["\\bottomrule", "\\end{tabular}"])
        return "\n".join(lines)
    raise ValueError(f"Unknown format={fmt!r}; expected markdown|latex|csv|json")


def format_summary(
    runs_by_sub: dict[str, list[RunTrace]],
    *,
    compare: str | None = None,
    fmt: str = "markdown",
) -> str:
    """Format per-game raw Atari returns, Norm AUC, IQM, and optional paired bootstrap 95% CIs + P(>base)."""
    summaries = {name: [summarize_trace(tr) for tr in trs] for name, trs in runs_by_sub.items()}
    eval_games: list[str] = []
    for slist in summaries.values():
        for g in slist[0]["eval_games"]:
            if g not in eval_games:
                eval_games.append(g)

    show_iqm = any(len(slist) >= 4 for slist in summaries.values())
    ref_by_seed: dict[int, float] = {}
    ref_vals: list[float] = []
    if compare is not None and compare in summaries:
        ref_by_seed = {int(s["seed"]): float(s["mean_norm_auc"]) for s in summaries[compare]}
        ref_vals = [float(s["mean_norm_auc"]) for s in summaries[compare]]

    cols = ["Submission", "Seeds"]
    for g in eval_games:
        cols.extend([f"{g} AUC", f"{g} Final"])
    cols.append("Norm AUC")
    if show_iqm:
        cols.append("IQM")
    if ref_by_seed:
        cols.extend([f"Δ vs {compare} (95% CI)", f"P(>{compare})"])
    cols.append("SPS")

    rows: list[tuple[tuple[int, int, float], list[str]]] = []
    under_seeded: list[str] = []
    for name, slist in summaries.items():
        if len(slist) < 3 and name != "random":
            under_seeded.append(f"{name} ({len(slist)})")
        norm_vals = [float(s["mean_norm_auc"]) for s in slist]
        n_auc_m, n_auc_se = mean_se(norm_vals)
        sps_m, _ = mean_se([s["sps"] for s in slist])
        row = [name, str(len(slist))]
        for g in eval_games:
            am, ase = mean_se([s["per_game"][g]["eval_auc"] for s in slist if g in s["per_game"]])
            fm, fse = mean_se([s["per_game"][g]["eval_final"] for s in slist if g in s["per_game"]])
            row.append(_fmt_pm(am, ase))
            row.append(_fmt_pm(fm, fse))
        if math.isfinite(n_auc_m):
            row.append(f"{n_auc_m:.3f}±{n_auc_se:.3f}" if (math.isfinite(n_auc_se) and n_auc_se > 0.0) else f"{n_auc_m:.3f}")
        else:
            row.append("—")
        if show_iqm:
            q_val = iqm(norm_vals)
            row.append(f"{q_val:.3f}" if math.isfinite(q_val) else "—")
        if ref_by_seed:
            if name == compare:
                row.extend(["baseline", "0.50"])
            else:
                shared = sorted(set(ref_by_seed) & {int(s["seed"]) for s in slist})
                if len(shared) >= 2:
                    s_map = {int(s["seed"]): float(s["mean_norm_auc"]) for s in slist}
                    a_vals = [s_map[sd] for sd in shared]
                    b_vals = [ref_by_seed[sd] for sd in shared]
                    dm, lo, hi = paired_bootstrap_ci(a_vals, b_vals)
                    row.append(f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                else:
                    row.append("—")
                poi = probability_of_improvement(norm_vals, ref_vals)
                row.append(f"{poi:.2f}" if math.isfinite(poi) else "—")
        row.append(f"{sps_m / 1000.0:.1f}k" if math.isfinite(sps_m) else "—")
        rows.append((n_auc_m if math.isfinite(n_auc_m) else -1e9, row))

    rows.sort(key=lambda item: item[0], reverse=True)
    rendered = render_table(cols, [r for _, r in rows], fmt=fmt)
    if under_seeded and fmt.strip().lower() == "markdown":
        rendered += (
            f"\n\n_Note: {', '.join(under_seeded)} have <3 seeds; report ≥3 held-out seeds for statistically valid comparisons._"
        )
    return rendered


def format_diagnostics(runs_by_sub: dict[str, list[RunTrace]], *, fmt: str = "markdown") -> str:
    """Format representation health (`dormant_frac`, `feature_rank`) and compute efficiency across seeds."""
    cols = ["Submission", "Seeds", "Dormant % (Mean)", "Dormant % (Final)", "eRank (Mean)", "eRank (Final)", "Wall (s)", "SPS"]
    rows: list[tuple[tuple[int, int, float], list[str]]] = []
    for name, trs in runs_by_sub.items():
        d_means: list[float] = []
        d_fins: list[float] = []
        r_means: list[float] = []
        r_fins: list[float] = []
        for tr in trs:
            pts = sorted(tr.eval_points, key=lambda e: e.step)
            dv = [100.0 * float(ep.diagnostics["dormant_frac"]) for ep in pts if "dormant_frac" in ep.diagnostics]
            rv = [float(ep.diagnostics["feature_rank"]) for ep in pts if "feature_rank" in ep.diagnostics]
            if dv:
                d_means.append(float(np.mean(dv)))
                d_fins.append(float(dv[-1]))
            if rv:
                r_means.append(float(np.mean(rv)))
                r_fins.append(float(rv[-1]))
        dm, dse = mean_se(d_means)
        df, dfse = mean_se(d_fins)
        rm, rse = mean_se(r_means)
        rf, rfse = mean_se(r_fins)
        wm, _ = mean_se([tr.total_wall_seconds for tr in trs])
        sm, _ = mean_se([tr.sps for tr in trs])
        row = [
            name,
            str(len(trs)),
            _fmt_pm(dm, dse, decimals=1),
            _fmt_pm(df, dfse, decimals=1),
            _fmt_pm(rm, rse, decimals=1),
            _fmt_pm(rf, rfse, decimals=1),
            f"{wm:.0f}" if math.isfinite(wm) else "—",
            f"{sm / 1000.0:.1f}k" if math.isfinite(sm) else "—",
        ]
        rows.append((rf if math.isfinite(rf) else -1e9, row))
    rows.sort(key=lambda item: item[0], reverse=True)
    return render_table(cols, [r for _, r in rows], fmt=fmt)


def format_suite_summary(
    suite_runs: dict[str, dict[str, list[RunTrace]]],
    *,
    compare: str | None = None,
    fmt: str = "markdown",
) -> str:
    """Aggregate normalized AUC, rliable IQM (95% CI), P(>base), and representation health across benchmarks."""
    benches = list(suite_runs.keys())
    all_subs = sorted({sub for runs in suite_runs.values() for sub in runs})

    # Precompute per-(benchmark, sub) trace summaries.
    per_bs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for b, runs in suite_runs.items():
        for sub, trs in runs.items():
            per_bs[(b, sub)] = [summarize_trace(t) for t in trs]

    cols = ["Submission", "Bench"] + benches + ["Suite IQM (95% CI)", "Suite Mean"]
    if compare is not None:
        cols.extend([f"Δ vs {compare} (95% CI)", f"P(>{compare})"])
    cols.extend(["Dormant %", "eRank"])

    rows: list[tuple[tuple[int, int, float], list[str]]] = []
    for sub in all_subs:
        present = [b for b in benches if (b, sub) in per_bs]
        all_norm_scores: list[float] = []
        bench_means: list[float] = []
        paired_a: list[float] = []
        paired_b: list[float] = []
        poi_per_bench: list[float] = []
        dormants: list[float] = []
        eranks: list[float] = []

        row = [sub, f"{len(present)}/{len(benches)}"]
        for b in benches:
            slist = per_bs.get((b, sub))
            if not slist:
                row.append("—")
                continue
            vals = [float(s["mean_norm_auc"]) for s in slist]
            bm, bse = mean_se(vals)
            if not math.isfinite(bm):
                row.append("—")
            else:
                row.append(f"{bm:.3f}±{bse:.3f}" if (math.isfinite(bse) and bse > 0.0) else f"{bm:.3f}")
            all_norm_scores.extend(vals)
            if math.isfinite(bm):
                bench_means.append(bm)
            for s in slist:
                d = s["diagnostics"]
                if "dormant_frac" in d:
                    dormants.append(100.0 * float(d["dormant_frac"]))
                if "feature_rank" in d:
                    eranks.append(float(d["feature_rank"]))
            if compare is not None and (b, compare) in per_bs:
                ref_list = per_bs[(b, compare)]
                ref_map = {int(s["seed"]): float(s["mean_norm_auc"]) for s in ref_list}
                sub_map = {int(s["seed"]): float(s["mean_norm_auc"]) for s in slist}
                for sd in sorted(set(ref_map) & set(sub_map)):
                    paired_a.append(sub_map[sd])
                    paired_b.append(ref_map[sd])
                poi_b = probability_of_improvement(vals, [float(s["mean_norm_auc"]) for s in ref_list])
                if math.isfinite(poi_b):
                    poi_per_bench.append(poi_b)

        iqm_m, iqm_lo, iqm_hi = bootstrap_iqm_ci(all_norm_scores)
        mean_m = float(np.mean(bench_means)) if bench_means else float("nan")
        row.append(f"{iqm_m:.3f} [{iqm_lo:.3f}, {iqm_hi:.3f}]" if math.isfinite(iqm_m) else "—")
        row.append(f"{mean_m:.3f}" if math.isfinite(mean_m) else "—")
        if compare is not None:
            if sub == compare:
                row.extend(["baseline", "0.50"])
            else:
                if len(paired_a) >= 2:
                    dm, lo, hi = paired_bootstrap_ci(paired_a, paired_b)
                    row.append(f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                else:
                    row.append("—")
                row.append(f"{float(np.mean(poi_per_bench)):.2f}" if poi_per_bench else "—")
        row.append(f"{float(np.mean(dormants)):.1f}%" if dormants else "—")
        row.append(f"{float(np.mean(eranks)):.1f}" if eranks else "—")
        sort_key = (1 if len(present) == len(benches) else 0, len(present), iqm_m if math.isfinite(iqm_m) else -1e9)
        rows.append((sort_key, row))

    rows.sort(key=lambda item: item[0], reverse=True)
    return render_table(cols, [r for _, r in rows], fmt=fmt)


def format_canaries(runs_by_sub: dict[str, list[RunTrace]], *, fmt: str = "markdown") -> str:
    """Format raw Atari behavioral canaries: Forgetting Δ (Return − PrevEnd) and Plasticity Δ (End − PrevEnd)."""
    summaries = {name: [summarize_trace(tr) for tr in trs] for name, trs in runs_by_sub.items()}
    repeated_games: list[str] = []
    for slist in summaries.values():
        for g, info in slist[0]["per_game"].items():
            if len(info["rounds"]) >= 2 and g not in repeated_games:
                repeated_games.append(g)
    if not repeated_games:
        key = fmt.strip().lower()
        if key == "json":
            return "[]"
        if key == "csv":
            return ""
        if key == "latex":
            return "% No repeated games in this schedule (behavioral canaries require >= 2 rounds)."
        return "_No repeated games in this schedule (behavioral canaries require >= 2 rounds)._"

    fmt_key = fmt.strip().lower()
    blocks: list[str] = []
    json_blocks: dict[str, list[dict[str, str]]] = {}
    for g in repeated_games:
        n_rounds = max(len(slist[0]["per_game"].get(g, {}).get("rounds", [])) for slist in summaries.values())
        cols = ["Submission", "R0 End"]
        for r in range(1, n_rounds):
            cols.extend([f"R{r} Ret", f"R{r} MinAway", f"R{r} End", f"R{r} Forgot Δ", f"R{r} Plast Δ"])
        rows: list[tuple[tuple[int, int, float], list[str]]] = []
        for name, slist in summaries.items():
            r0_m, r0_se = mean_se([s["per_game"][g]["rounds"][0]["end_score"] for s in slist if g in s["per_game"]])
            row = [name, _fmt_pm(r0_m, r0_se)]
            last_end = r0_m
            for r in range(1, n_rounds):
                ret_m, ret_se = mean_se(
                    [s["per_game"][g]["rounds"][r]["return_score"] for s in slist if len(s["per_game"].get(g, {}).get("rounds", [])) > r]
                )
                min_m, min_se = mean_se(
                    [s["per_game"][g]["rounds"][r]["min_away"] for s in slist if len(s["per_game"].get(g, {}).get("rounds", [])) > r]
                )
                end_m, end_se = mean_se(
                    [s["per_game"][g]["rounds"][r]["end_score"] for s in slist if len(s["per_game"].get(g, {}).get("rounds", [])) > r]
                )
                fgt_m, fgt_se = mean_se(
                    [s["per_game"][g]["rounds"][r]["forgetting_canary"] for s in slist if len(s["per_game"].get(g, {}).get("rounds", [])) > r]
                )
                pls_m, pls_se = mean_se(
                    [s["per_game"][g]["rounds"][r]["plasticity_canary"] for s in slist if len(s["per_game"].get(g, {}).get("rounds", [])) > r]
                )
                row.extend(
                    [
                        _fmt_pm(ret_m, ret_se),
                        _fmt_pm(min_m, min_se),
                        _fmt_pm(end_m, end_se),
                        _fmt_pm(fgt_m, fgt_se, signed=True),
                        _fmt_pm(pls_m, pls_se, signed=True),
                    ]
                )
                if math.isfinite(end_m):
                    last_end = end_m
            rows.append((last_end if math.isfinite(last_end) else -1e9, row))
        rows.sort(key=lambda item: item[0], reverse=True)
        sorted_rows = [r for _, r in rows]
        if fmt_key == "json":
            json_blocks[g] = [dict(zip(cols, r)) for r in sorted_rows]
        else:
            tbl = render_table(cols, sorted_rows, fmt=fmt)
            blocks.append(f"### {g}\n{tbl}" if fmt_key == "markdown" else tbl)
    if fmt_key == "json":
        return json.dumps(json_blocks, indent=2)
    return "\n\n".join(blocks)


def _setup_editorial_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "font.size": 9.5,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
        }
    )


def _phase_frame_spans(trace: RunTrace) -> list[tuple[str, float, float]]:
    """Return `(phase_key, start_frames_M, end_frames_M)` respecting per-phase frameskip."""
    sched_phases = trace.schedule.get("phases", [])
    spans: list[tuple[str, float, float]] = []
    cur_f = 0
    for idx, ph in enumerate(trace.phases):
        fs = int(sched_phases[idx].get("frameskip", 4)) if idx < len(sched_phases) else 4
        next_f = cur_f + int(ph.steps) * fs
        spans.append((ph.key, cur_f / 1e6, next_f / 1e6))
        cur_f = next_f
    return spans


def _submission_family(name: str, compare: str) -> tuple[str, str]:
    """Map submission name to a paradigm family label and editorial accent hex color."""
    if name == compare:
        return ("Reference Baseline", "#0F172A")
    if "clear" in name:
        return ("Hybrid Replay + Distillation", "#059669")
    if name.startswith(("rainbow", "sac", "dqn")):
        return ("Off-Policy / Value-Based", "#2563EB")
    if name == "ppo_gru" or "opt=" in name:
        return ("On-Policy (Optimizer / GRU)", "#7C3AED")
    return ("On-Policy Regularizers & IMPALA", "#64748B")


def plot_continuous_curves(
    runs_by_sub: dict[str, list[RunTrace]],
    output_path: str | Path,
    *,
    title: str | None = None,
    include: list[str] | None = None,
) -> str:
    """Plot continuous per-game evaluation curves over Atari frames with shaded active-phase bands."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _setup_editorial_style(plt)
    if include is not None:
        filtered = {k: v for k, v in runs_by_sub.items() if k in include}
        if not filtered:
            raise ValueError(f"include={include!r} matched 0 submissions")
        runs_by_sub = filtered
    sample_trace = next(iter(runs_by_sub.values()))[0]
    eval_games = list(dict.fromkeys(k for ep in sample_trace.eval_points for k in ep.scores))
    n_games = len(eval_games)
    ncols = 3 if n_games == 3 else (2 if n_games >= 2 else 1)
    nrows = math.ceil(n_games / ncols)
    fig_w = 10.2 if n_games == 1 else ((5.2 * ncols) if ncols == 3 else (6.6 * ncols))
    n_subs = len(runs_by_sub)
    ncol = min(n_subs, 6) if n_subs > 10 else (3 if n_subs in (5, 6) else (min(n_subs, 4) if n_subs <= 8 else min(n_subs, 5)))
    legend_rows = math.ceil(n_subs / max(1, ncol))
    header_in = 0.84 + 0.27 * legend_rows
    fig_h = 3.8 * nrows + header_in + 0.18

    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)
    flat_axes = [ax for row in axes for ax in row]

    order = sorted(
        runs_by_sub.keys(),
        key=lambda n: (
            -1 if n == "random" else 0,
            float(np.nanmean([summarize_trace(t)["mean_norm_auc"] for t in runs_by_sub[n]])),
        ),
        reverse=True,
    )

    color_map = {name: ("#94A3B8" if name == "random" else PALETTE[idx % len(PALETTE)]) for idx, name in enumerate(order)}
    phase_spans = _phase_frame_spans(sample_trace)

    for g_idx, g in enumerate(eval_games):
        ax = flat_axes[g_idx]
        for ph_key, x0, x1 in phase_spans:
            if ph_key == g:
                ax.axvspan(x0, x1, color="#DBEAFE", alpha=0.52, zorder=0)
            ax.axvline(x1, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)

        for rank_i, name in enumerate(order):
            trs = runs_by_sub[name]
            step_grid = sorted({ep.frames for tr in trs for ep in tr.eval_points if g in ep.scores})
            xs = np.asarray(step_grid, dtype=np.float64) / 1e6
            ys_mat = []
            for tr in trs:
                by_f = {ep.frames: ep.scores[g] for ep in tr.eval_points if g in ep.scores}
                if by_f:
                    tf = np.asarray(sorted(by_f.keys()), dtype=np.float64)
                    tv = np.asarray([by_f[int(f)] for f in tf], dtype=np.float64)
                    ys_mat.append(np.interp(step_grid, tf, tv))
            if not ys_mat:
                continue
            arr = np.asarray(ys_mat, dtype=np.float64)
            mean = arr.mean(axis=0)
            se = arr.std(axis=0, ddof=1) / math.sqrt(arr.shape[0]) if arr.shape[0] > 1 else np.zeros_like(mean)
            ls = "--" if name == "random" else "-"
            lw = 1.5 if name == "random" else (2.4 if rank_i < 2 else 2.0)
            z = 4 if rank_i < 2 else 3
            ax.plot(xs, mean, label=name, color=color_map[name], linestyle=ls, linewidth=lw, zorder=z)
            if arr.shape[0] > 1:
                ax.fill_between(xs, mean - se, mean + se, color=color_map[name], alpha=0.12, zorder=2)

        ax.set_title(g, pad=8)
        ax.set_xlabel("Total Atari Frames (M)")
        ax.set_ylabel("Eval Return (raw)")
        ax.grid(True, alpha=0.50)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for extra_ax in flat_axes[n_games:]:
        extra_ax.set_visible(False)

    handles, labels = flat_axes[0].get_legend_handles_labels()
    sched_name = sample_trace.schedule.get("name", "continual")
    fig.suptitle(
        title or f"Cartridge Continuous Evaluation — {sched_name}",
        fontsize=13.5,
        fontweight="bold",
        y=1.0 - 0.11 / fig_h,
        va="top",
    )
    fig.text(
        0.5,
        1.0 - 0.44 / fig_h,
        "Blue shading marks active training on each panel's game · mean ± SE across seeds",
        ha="center",
        va="top",
        fontsize=8.8,
        color="#64748B",
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0 - 0.72 / fig_h),
        ncol=max(1, ncol),
        frameon=False,
        columnspacing=1.6,
        handlelength=2.2,
        fontsize=8.4 if len(labels) > 15 else (8.8 if len(labels) > 10 else 9.3),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - header_in / fig_h))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out)


def plot_diagnostics(
    runs_by_sub: dict[str, list[RunTrace]],
    output_path: str | Path,
    *,
    title: str | None = None,
    include: list[str] | None = None,
) -> str:
    """Plot continuous representation health trajectories: Dormant Neuron Fraction (%) and Effective Feature Rank."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _setup_editorial_style(plt)
    if include is not None:
        filtered = {k: v for k, v in runs_by_sub.items() if k in include}
        if not filtered:
            raise ValueError(f"include={include!r} matched 0 submissions")
        runs_by_sub = filtered
    neural = {
        k: trs
        for k, trs in runs_by_sub.items()
        if k != "random" and any("dormant_frac" in ep.diagnostics for tr in trs for ep in tr.eval_points)
    }
    if not neural:
        raise ValueError("No representation diagnostics (dormant_frac / feature_rank) found in traces")

    sample_trace = next(iter(neural.values()))[0]
    order = sorted(
        neural.keys(),
        key=lambda n: float(np.nanmean([summarize_trace(t)["mean_norm_auc"] for t in neural[n]])),
        reverse=True,
    )
    color_map = {name: PALETTE[idx % len(PALETTE)] for idx, name in enumerate(order)}
    phase_spans = _phase_frame_spans(sample_trace)

    n_subs = len(order)
    ncol = min(n_subs, 6) if n_subs > 10 else (min(n_subs, 4) if n_subs <= 8 else min(n_subs, 5))
    legend_rows = math.ceil(n_subs / max(1, ncol))
    header_in = 0.84 + 0.27 * legend_rows
    fig_h = 3.9 + header_in + 0.18

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, fig_h))
    metrics_spec = [
        (ax1, "dormant_frac", 100.0, "Dormant Neuron Fraction (%)", "Dormant Units (%) · lower = healthier"),
        (ax2, "feature_rank", 1.0, "Effective Feature Rank (eRank)", "Effective Rank · higher = richer"),
    ]
    for ax, key, scale, ax_title, ylabel in metrics_spec:
        for _, _, x1 in phase_spans:
            ax.axvline(x1, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
        for name in order:
            trs = neural[name]
            step_grid = sorted({ep.frames for tr in trs for ep in tr.eval_points if key in ep.diagnostics})
            xs = np.asarray(step_grid, dtype=np.float64) / 1e6
            ys_mat = []
            for tr in trs:
                by_f = {ep.frames: scale * float(ep.diagnostics[key]) for ep in tr.eval_points if key in ep.diagnostics}
                if by_f:
                    tf = np.asarray(sorted(by_f.keys()), dtype=np.float64)
                    tv = np.asarray([by_f[int(f)] for f in tf], dtype=np.float64)
                    ys_mat.append(np.interp(step_grid, tf, tv))
            if not ys_mat:
                continue
            arr = np.asarray(ys_mat, dtype=np.float64)
            mean = arr.mean(axis=0)
            se = arr.std(axis=0, ddof=1) / math.sqrt(arr.shape[0]) if arr.shape[0] > 1 else np.zeros_like(mean)
            ax.plot(xs, mean, label=name, color=color_map[name], linewidth=2.2, zorder=3)
            if arr.shape[0] > 1:
                ax.fill_between(xs, mean - se, mean + se, color=color_map[name], alpha=0.12, zorder=2)
        ax.set_title(ax_title, pad=8)
        ax.set_xlabel("Total Atari Frames (M)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.50)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    sched_name = sample_trace.schedule.get("name", "continual")
    fig.suptitle(
        title or f"Representation Health Over Continual Training — {sched_name}",
        fontsize=13.5,
        fontweight="bold",
        y=1.0 - 0.11 / fig_h,
        va="top",
    )
    fig.text(
        0.5,
        1.0 - 0.44 / fig_h,
        "Dotted lines mark boundary-free phase switches · mean ± SE across seeds",
        ha="center",
        va="top",
        fontsize=8.8,
        color="#64748B",
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0 - 0.72 / fig_h),
        ncol=max(1, ncol),
        frameon=False,
        columnspacing=1.6,
        handlelength=2.2,
        fontsize=8.4 if len(labels) > 15 else 9.3,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - header_in / fig_h))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out)


def plot_suite_forest(
    suite_runs: dict[str, dict[str, list[RunTrace]]],
    output_path: str | Path,
    *,
    compare: str | None = None,
    title: str | None = None,
    min_benchmarks: int = 1,
) -> str:
    """Plot rliable-style Aggregate IQM (95% CI) and Probability of Improvement vs. baseline across benchmarks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _setup_editorial_style(plt)
    benches = list(suite_runs.keys())
    all_subs = sorted({s for runs in suite_runs.values() for s in runs if s != "random"})
    if compare is None:
        eff_compare = "ppo" if "ppo" in all_subs else (all_subs[0] if all_subs else "")
    else:
        eff_compare = compare
    per_bs = {(b, s): [summarize_trace(t) for t in trs] for b, runs in suite_runs.items() for s, trs in runs.items()}

    rows: list[tuple[str, float, float, float, float, int]] = []
    for sub in all_subs:
        scores: list[float] = []
        pois: list[float] = []
        n_b = 0
        for b in benches:
            if (b, sub) not in per_bs:
                continue
            n_b += 1
            vals = [float(s["mean_norm_auc"]) for s in per_bs[(b, sub)]]
            scores.extend(vals)
            if eff_compare and (b, eff_compare) in per_bs:
                ref_vals = [float(s["mean_norm_auc"]) for s in per_bs[(b, eff_compare)]]
                p = probability_of_improvement(vals, ref_vals)
                if math.isfinite(p):
                    pois.append(p)
        if not scores or n_b < int(min_benchmarks):
            continue
        iqm_m, iqm_lo, iqm_hi = bootstrap_iqm_ci(scores)
        poi_m = 0.5 if (eff_compare and sub == eff_compare) else (float(np.mean(pois)) if pois else float("nan"))
        rows.append((sub, iqm_m, iqm_lo, iqm_hi, poi_m, n_b))

    rows.sort(key=lambda r: r[1])
    names = [f"{r[0]} ({r[5]}/{len(benches)})" if r[5] < len(benches) else r[0] for r in rows]
    y = np.arange(len(rows))
    iqm_m = np.asarray([r[1] for r in rows], dtype=np.float64)
    iqm_err = np.vstack((iqm_m - np.asarray([r[2] for r in rows]), np.asarray([r[3] for r in rows]) - iqm_m))
    pois = np.asarray([r[4] for r in rows], dtype=np.float64)

    fig_h = max(4.8, 0.42 * len(rows) + 1.9)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, fig_h), sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0]})

    from matplotlib.patches import Patch

    fam_info = [_submission_family(r[0], eff_compare) for r in rows]
    colors1 = [col for _, col in fam_info]
    # Subtle reference row band for the baseline submission across both panels.
    for row_i, r in enumerate(rows):
        if eff_compare and r[0] == eff_compare:
            ax1.axhspan(row_i - 0.45, row_i + 0.45, color="#F1F5F9", zorder=0)
            ax2.axhspan(row_i - 0.45, row_i + 0.45, color="#F1F5F9", zorder=0)

    ax1.barh(y, iqm_m, color=colors1, alpha=0.88, height=0.62, zorder=2)
    ax1.errorbar(iqm_m, y, xerr=iqm_err, fmt="none", ecolor="#0F172A", elinewidth=1.25, capsize=2.8, zorder=3)
    if rows:
        lo_raw = float(np.nanmin([r[2] for r in rows]))
        hi_raw = float(np.nanmax([r[3] for r in rows]))
        lo_min = min(0.0, lo_raw * 1.15) if math.isfinite(lo_raw) else 0.0
        hi_max = max(0.0, hi_raw) if math.isfinite(hi_raw) else 1.0
        if hi_max <= lo_min:
            hi_max = lo_min + 1.0
    else:
        lo_min, hi_max = 0.0, 1.0
    ax1.set_xlim(lo_min, hi_max * 1.15 if hi_max > 0.0 else max(0.1, hi_max + 0.1))
    if lo_min < 0.0:
        ax1.axvline(0.0, color="#334155", linestyle="-", linewidth=0.9, zorder=1)
    span = max(hi_max - lo_min, 1e-6)
    for row_i, r in enumerate(rows):
        x_txt = max(r[1], r[3]) + span * 0.022
        fw = "bold" if (row_i >= len(rows) - 2 or (eff_compare and r[0] == eff_compare)) else "normal"
        ax1.text(x_txt, row_i, f"{r[1]:.3f}", va="center", ha="left", fontsize=8.3, fontweight=fw, color="#1E293B")
    ax1.set_yticks(y, names)
    ax1.set_title("Aggregate Normalized AUC (IQM, 95% Bootstrap CI)", pad=10)
    ax1.set_xlabel("Interquartile Mean Normalized Score (0 = random, 1 = 10M RGB PPO)")
    ax1.grid(True, axis="x", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    colors2 = [
        "#64748B" if (eff_compare and r[0] == eff_compare) else ("#059669" if r[4] >= 0.5 else "#DC2626") for r in rows
    ]
    ax2.barh(y, pois, color=colors2, alpha=0.86, height=0.62, zorder=2)
    ax2.axvline(0.5, color="#334155", linestyle="--", linewidth=1.1, zorder=3)
    ax2.set_xlim(0.0, 1.14)
    for row_i, r in enumerate(rows):
        if math.isfinite(r[4]):
            fw = "bold" if (r[4] >= 0.8 or (eff_compare and r[0] == eff_compare)) else "normal"
            ax2.text(r[4] + 0.02, row_i, f"{r[4]:.2f}", va="center", ha="left", fontsize=8.3, fontweight=fw, color="#1E293B")
    if eff_compare:
        ax2.set_title(f"Probability of Improvement vs. {eff_compare}", pad=10)
        ax2.set_xlabel(f"P(Submission > {eff_compare}) · >0.5 favors submission")
    else:
        ax2.set_title("Probability of Improvement", pad=10)
        ax2.set_xlabel("P(Submission > baseline) · >0.5 favors submission")
    ax2.grid(True, axis="x", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    legend_order = [
        ("Hybrid Replay + Distillation", "#059669"),
        ("Off-Policy / Value-Based", "#2563EB"),
        ("On-Policy (Optimizer / GRU)", "#7C3AED"),
        ("On-Policy Regularizers & IMPALA", "#64748B"),
        ("Reference Baseline", "#0F172A"),
    ]
    present_fams = {lbl for lbl, _ in fam_info}
    patches = [Patch(facecolor=c, alpha=0.88, label=lbl) for lbl, c in legend_order if lbl in present_fams]
    fig.suptitle(
        title or f"Cartridge Cross-Benchmark Aggregate ({len(benches)} Canonical Schedules)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    if patches:
        fig.legend(
            handles=patches,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=len(patches),
            frameon=False,
            fontsize=8.6,
            columnspacing=1.3,
        )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.905))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out)


def plot_canaries(runs_by_sub: dict[str, list[RunTrace]], output_path: str | Path) -> str:
    """Plot diverging bars of mean normalized Forgetting Δ and Plasticity Δ across submissions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _setup_editorial_style(plt)
    rows: list[tuple[str, float, float, float, float]] = []
    for name, trs in runs_by_sub.items():
        if name == "random":
            continue
        slist = [summarize_trace(t) for t in trs]
        fm, fse = mean_se([s["mean_norm_forgetting"] for s in slist])
        pm, pse = mean_se([s["mean_norm_plasticity"] for s in slist])
        if math.isfinite(fm) or math.isfinite(pm):
            rows.append((name, fm, fse, pm, pse))
    if not rows:
        raise ValueError("No repeated-round canary data available to plot")

    rows.sort(key=lambda r: (r[1] if math.isfinite(r[1]) else -9.0) + (r[3] if math.isfinite(r[3]) else -9.0))
    names = [r[0] for r in rows]
    y = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, max(3.4, 0.50 * len(names) + 1.6)), sharey=True)
    f_vals = [r[1] for r in rows]
    f_err = [r[2] for r in rows]
    p_vals = [r[3] for r in rows]
    p_err = [r[4] for r in rows]

    ax1.barh(y, f_vals, xerr=f_err, color=["#DC2626" if v < 0 else "#059669" for v in f_vals], alpha=0.85, height=0.58)
    ax1.axvline(0.0, color="#334155", linewidth=1.0)
    ax1.set_yticks(y, names)
    ax1.set_title("Forgetting Canary  (Return − PrevEnd)")
    ax1.set_xlabel("Normalized Δ  (< 0 = forgot while away)")
    ax1.grid(True, axis="x", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.barh(y, p_vals, xerr=p_err, color=["#D97706" if v < 0 else "#2563EB" for v in p_vals], alpha=0.85, height=0.58)
    ax2.axvline(0.0, color="#334155", linewidth=1.0)
    ax2.set_title("Plasticity Canary  (RoundEnd − PrevEnd)")
    ax2.set_xlabel("Normalized Δ  (< 0 = plasticity loss)")
    ax2.grid(True, axis="x", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Cartridge Behavioral Canaries — Forgetting & Plasticity", fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out)
