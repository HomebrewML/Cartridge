<div align="center">

# Cartridge

**Principled visual continual reinforcement learning — at 700,000 FPS in pure C11.**

[![Engine](https://img.shields.io/badge/Engine-Pure_C11_%C2%B7_~700k_FPS-0F172A?style=flat-square)](#the-engine-17-procedural-atari-games) [![Games](https://img.shields.io/badge/Games-17_Atari_%C2%B7_64%C3%9764_RGB-1D4ED8?style=flat-square)](#the-engine-17-procedural-atari-games) [![Baselines](https://img.shields.io/badge/Baselines-25_Tuned_%C2%B7_751_Traces-059669?style=flat-square)](#cross-benchmark-aggregate) [![Core](https://img.shields.io/badge/Core-Zero_PyTorch-7C3AED?style=flat-square)](#quickstart) [![License](https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square)](LICENSE)

<br>

![Trained Breakout transfer: SAC vs boundary-free SAC-CLEAR](figures/transfer_breakout_sac_vs_sac_clear.gif)

<sub><b>Real checkpoints from <code>breakout_pong</code> (10M RGB frames/phase, zero task-boundary notifications).</b><br>After playing 10M frames of Pong, standard SAC collapses from score <b>641 → 1</b> on Breakout, while boundary-free <b>SAC-CLEAR</b> holds <b>513 → 538</b> and keeps tunneling through the brick wall.</sub>

<br>

| `~700,000 FPS` | `17` Games · `8` Schedules | `25 × 7` + `17g` | `751` GPU Traces |
| :---: | :---: | :---: | :---: |
| Pure-C11 RGB engine, zero-copy buffers | Composed from one `Schedule` algebra | 100% symmetric multi-seed suite | Open release archive + 25 HPOs |

<br>

[17 Games](#the-engine-17-procedural-atari-games) · [Schedules](#eight-canonical-schedules) · [Cross-Suite Leaderboard](#cross-benchmark-aggregate) · [17-Game Scaling](#1-17-game-continual-atari-scaling) · [Ablations](#5-six-controlled-scientific-ablations) · [Quickstart](#quickstart)

</div>

---

## The Engine: 17 Procedural Atari Games

![17 procedural pure-C11 visual Atari games](figures/cartridge_gallery.png)

Cartridge is neither an RL library nor a single-seed leaderboard. It is a fast, general evaluation harness that enforces **how** visual continual RL algorithms are tested, diagnosed, and reported:

- **One visual interface, zero track sprawl** — Every game emits native 4-frame `(12, 64, 64)` `uint8` RGB stacks across 18 unified Atari actions with zero-copy PufferLib-compatible buffers, calibrated to 10M pure-RGB frames (`0.0 = random`, `1.0 = 10M-frame RGB PPO`). A 120M-frame continual visual RL run finishes in ~20 minutes on a single GPU.
- **Principled evaluation enforced in code** — Strictly boundary-free streams (zero oracle task IDs or phase-switch hooks), disjoint HPO vs. held-out evaluation seeds (`tune_seed ∉ eval_seeds`), optimizer-aware search spaces (`search_space_for`), continuous frozen-policy curves, raw-point behavioral canaries, `rliable`-style IQM with 95% bootstrap CIs, Mann-Whitney `P(X > Y)`, dormant-unit and effective-rank telemetry, and one-command LaTeX/CSV/JSON exports.
- **General benchmark, exposed algorithm limits** — `cartridge/` contains **zero PyTorch** and zero agent logic. Twenty completely standalone single-file baselines in [`submissions/`](submissions) (**25 PrismBO-tuned configurations**, **751 multi-seed GPU traces**) expose sharp, orthogonal failure modes across every continual stress axis.

![Cartridge boundary-free evaluation architecture](figures/cartridge_architecture.png)

---

## Eight Canonical Schedules

Every protocol in [`cartridge/benchmarks/`](cartridge/benchmarks) is a compact JSON instance of the same `Phase` + `Schedule` primitive:

| Schedule | Horizon | Protocol | Stress Axis |
|---|---:|---|---|
| `breakout_pong` | 40M | `Breakout ↔ Pong` × 2 (5 seeds) | Catastrophic forgetting, replay vs. regularization & optimizer geometry |
| `breakout_pong_loop` | 120M | `Breakout ↔ Pong` × 6 | Long-horizon plasticity, dormant collapse & emergent retention |
| `sticky_breakout` | 40M | `s=0.0 → 0.25 → 0.5 → 0.0` (eval `0.0, 0.1, 0.25, 0.5`) | Open-loop memorization vs. reactive control & stochasticity shift |
| `delayed_breakout` | 40M | `Episodic → Dense → Episodic → Dense` | Purely episodic credit assignment & reward-shaping removal |
| `procedural_gen` | 40M | `Berzerk(pool=8) ↔ Kangaroo(pool=8)` × 2 vs. unseen | Procedural memorization, generalization & cross-genre plasticity |
| `reconfig_breakout` | 40M | `Normal → Theme+1.25× → POMDP Fog → Normal` | Visual, speed & partial-observability shift (zero-shot & recovery) |
| `atari_4g` | 80M | `Breakout → Pong → Space Invaders → Ms. Pac-Man` × 2 | Multi-genre continual interference across 4 Atari genres |
| `atari_17g` | 85M | All 17 procedural Atari games sequentially (5M/game) | 17-game scaling frontier & 17×17 backward-retention matrix |

> [!TIP]
> **Two raw-point behavioral canaries** accompany every continuous evaluation curve on revisited regimes:
> - **Forgetting Δ** (`Return − PrevEnd`) — `< 0` means the agent forgot while playing other regimes.
> - **Plasticity Δ** (`RoundEnd − PrevEnd`) — `< 0` means the agent finished a revisit worse than the previous round on that regime.

---

## Cross-Benchmark Aggregate

All **25 neural configurations** were tuned independently with **PrismBO** (`HomebrewML/LightBench@feat/prismbo-v5`, 16 trials each on disjoint `tune_seed=0`; saved under [`submissions/tuned/breakout_pong/`](submissions/tuned/breakout_pong)) and evaluated across **100% of all 7 core schedules** (`25/25 × 7/7`, zero missing cells; 5 held-out seeds on `breakout_pong`, 3 held-out seeds on all other schedules) with continuous frozen-policy probes every 1M Atari frames.

![Cross-benchmark rliable IQM and Probability of Improvement across all 7 core schedules](figures/suite_forest.png)

### Paradigm Leaders & Reference Anchor

| Submission | Family | **Suite IQM (95% CI)** | **Δ vs `ppo` (95% CI)** | **P(>ppo)** | **Dorm%** | **eRank** | Best Tracks |
|---|---|---:|---:|---:|---:|---:|---|
| **`sac_clear`** | Hybrid Replay | **0.973 [0.808, 1.261]** | **+0.501 [+0.343, +0.703]** | **1.00** | `5.9%` | `19.1` | `#1` on 5/7 tracks + `atari_17g` |
| **`rainbow_clear`** | Hybrid Replay | **0.811 [0.722, 0.946]** | **+0.317 [+0.216, +0.422]** | **0.86** | `41.4%` | `11.0` | `#1` `sticky` (`1.688`) & `procgen` (`0.789`) |
| **`rainbow`** | Off-Policy C51 | **0.729 [0.614, 0.993]** | **+0.297 [+0.163, +0.452]** | **0.86** | `37.7%` | `10.0` | `#2` `sticky` (`1.686`) & `delayed` (`1.402`) |
| **`rainbow_redo`** | Off-Policy + ReDo | **0.671 [0.577, 0.933]** | **+0.250 [+0.113, +0.405]** | **0.81** | `19.1%` | `11.5` | `#1` 17g acquisition (`+1.436`), 2–5× less dorm |
| `sac` | Off-Policy | `0.599 [0.439, 0.852]` | `+0.128 [+0.012, +0.269]` | `0.60` | `11.5%` | `14.2` | Fast acquisition, vertical forgetting |
| `ppo(hb:Muon)` | On-Policy Opt | `0.508 [0.401, 0.621]` | `-0.012 [-0.060, +0.033]` | `0.31` | `4.5%` | `19.2` | `#1` on-policy `delayed` (`0.523`, `11.6×` PPO) |
| `ppo(hb:SOAP)` | On-Policy Opt | `0.503 [0.408, 0.641]` | `+0.029 [-0.006, +0.066]` | `0.49` | `5.7%` | `18.8` | `#1` on-policy `procgen` & `5.2×` retention |
| `ppo_gru` | On-Policy RNN | `0.503 [0.391, 0.645]` | `+0.013 [-0.005, +0.032]` | `0.62` | `0.0%` | `9.7` | `#1` POMDP fog (`>2.2×` all off-policy) |
| **`ppo`** *(baseline)* | On-Policy | `0.503 [0.385, 0.645]` | `baseline` | `0.50` | `7.3%` | `15.5` | Reference AdamW PPO anchor |

- **Hybrid FIFO+Reservoir replay reshapes continual RL**: `sac_clear` wins 5 of 7 core schedules (`Suite IQM 0.973`, `P(>ppo) = 1.00`, `5.9%` dormant), while **`rainbow_clear`** claims `#2` overall (`0.811`) and wins both **`sticky_breakout` (`1.688`)** and **`procedural_gen` (`0.789`)**.
- **Representation health separates `sac_clear` from `rainbow_clear`**: `rainbow_clear` climbs to `41.4%` mean dormancy (`83.2%` at 120M, `81.7%` across 17 games) vs. `sac_clear`'s `5.9%` (`eRank 19.1`), exposing why maximum-entropy actor-critic bootstrapping resists representation collapse far better than pure C51 value learning.
- **No single paradigm dominates every axis**: Off-policy replay leads delayed credit and multi-game retention, recurrent `ppo_gru` leads circular POMDP fog (`>2.2×` every off-policy agent), and matrix-structured optimizers (`hb:SOAP`, `hb:Muon`) lead zero-replay retention and effective feature rank (`eRank 25–27`).

<details>
<summary><b>View complete 25-baseline × 7-benchmark reference table (all 25 baselines, exact mean ± SE & 95% CIs)</b></summary>

| Submission | `breakout_pong` (5s) | `loop` (120M) | `sticky` | `delayed` | `procgen` | `reconfig` | `atari_4g` | **Suite IQM (95% CI)** | **Δ vs `ppo` (95% CI)** | **P(>ppo)** | **Dorm%** | **eRank** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sac_clear`** | **1.002±0.034** | **1.009±0.031** | 1.606±0.034 | **1.984±0.020** | 0.258±0.016 | **0.789±0.019** | **0.684±0.005** | **0.973 [0.808, 1.261]** | **+0.501 [+0.343, +0.703]** | **1.00** | 5.9% | 19.1 |
| **`rainbow_clear`** | 0.861±0.008 | 0.757±0.013 | **1.688±0.004** | 0.978±0.016 | **0.789±0.039** | 0.640±0.007 | 0.308±0.011 | **0.811 [0.722, 0.946]** | **+0.317 [+0.216, +0.422]** | **0.86** | 41.4% | 11.0 |
| **`rainbow`** | 0.669±0.013 | 0.758±0.004 | 1.686±0.013 | 1.402±0.018 | 0.632±0.020 | 0.569±0.014 | 0.277±0.004 | **0.729 [0.614, 0.993]** | **+0.297 [+0.163, +0.452]** | **0.86** | 37.7% | 10.0 |
| **`rainbow_redo`** | 0.588±0.001 | 0.659±0.006 | 1.625±0.034 | 1.329±0.005 | 0.627±0.005 | 0.554±0.033 | 0.303±0.009 | **0.671 [0.577, 0.933]** | **+0.250 [+0.113, +0.405]** | **0.81** | 19.1% | 11.5 |
| `sac` | 0.538±0.008 | 0.643±0.026 | 1.362±0.033 | 1.257±0.022 | 0.215±0.043 | 0.545±0.009 | 0.223±0.005 | 0.599 [0.439, 0.852] | +0.128 [+0.012, +0.269] | 0.60 | 11.5% | 14.2 |
| `ppo_crelu` | 0.532±0.012 | 0.768±0.011 | 1.046±0.013 | 0.495±0.021 | 0.261±0.059 | 0.458±0.012 | 0.227±0.001 | 0.511 [0.412, 0.623] | -0.002 [-0.041, +0.037] | 0.33 | 9.7% | 13.7 |
| `ppo(hb:Muon)` | 0.532±0.011 | 0.770±0.006 | 1.003±0.039 | 0.523±0.007 | 0.258±0.038 | 0.433±0.002 | 0.192±0.004 | 0.508 [0.401, 0.621] | -0.012 [-0.060, +0.033] | 0.31 | 4.5% | 19.2 |
| `ppo_ewc` | 0.589±0.008 | 0.789±0.015 | 0.966±0.009 | 0.382±0.009 | 0.168±0.045 | 0.470±0.025 | 0.272±0.010 | 0.504 [0.394, 0.635] | -0.017 [-0.055, +0.015] | 0.49 | 7.2% | 15.8 |
| `ppo(hb:SOAP)` | 0.566±0.015 | 0.783±0.003 | 1.240±0.010 | 0.450±0.019 | 0.319±0.019 | 0.414±0.033 | 0.230±0.012 | 0.503 [0.408, 0.641] | +0.029 [-0.006, +0.066] | 0.49 | 5.7% | 18.8 |
| `ppo` | 0.560±0.010 | 0.805±0.008 | 1.172±0.033 | 0.396±0.023 | 0.103±0.007 | 0.500±0.016 | 0.251±0.009 | 0.503 [0.385, 0.645] | baseline | 0.50 | 7.3% | 15.5 |
| `ppo_gru` | 0.538±0.017 | 0.807±0.013 | 1.238±0.052 | 0.429±0.011 | 0.142±0.025 | 0.504±0.014 | 0.245±0.013 | 0.503 [0.391, 0.645] | +0.013 [-0.005, +0.032] | 0.62 | 0.0% | 9.7 |
| `ppo_cbp` | 0.558±0.009 | 0.768±0.013 | 1.018±0.012 | 0.385±0.017 | 0.264±0.054 | 0.444±0.021 | 0.254±0.010 | 0.489 [0.396, 0.614] | -0.013 [-0.051, +0.025] | 0.35 | 7.2% | 15.7 |
| `ppo_redo` | 0.520±0.010 | 0.781±0.004 | 1.152±0.009 | 0.363±0.019 | 0.238±0.061 | 0.506±0.012 | 0.184±0.010 | 0.484 [0.380, 0.625] | -0.009 [-0.037, +0.022] | 0.34 | 5.0% | 16.2 |
| `ppo_ewc_redo` | 0.527±0.010 | 0.743±0.002 | 1.012±0.023 | 0.349±0.002 | 0.262±0.024 | 0.524±0.010 | 0.228±0.003 | 0.484 [0.385, 0.606] | -0.021 [-0.057, +0.016] | 0.28 | 5.5% | 16.2 |
| `ppo_shrink_perturb` | 0.520±0.010 | 0.621±0.005 | 0.976±0.017 | 0.368±0.003 | 0.245±0.097 | 0.445±0.009 | 0.233±0.003 | 0.468 [0.380, 0.557] | -0.053 [-0.097, -0.004] | 0.19 | 7.3% | 15.6 |
| `ppo(sgdm)` | 0.503±0.008 | 0.757±0.007 | 0.943±0.013 | 0.429±0.007 | 0.184±0.020 | 0.401±0.012 | 0.240±0.003 | 0.461 [0.365, 0.586] | -0.048 [-0.088, -0.012] | 0.30 | 8.0% | 17.3 |
| `ppo_ewc(hb:SOAP)` | 0.566±0.022 | 0.741±0.010 | 0.967±0.017 | 0.233±0.020 | 0.284±0.012 | 0.359±0.014 | 0.245±0.006 | 0.443 [0.325, 0.588] | -0.051 [-0.099, +0.001] | 0.24 | 4.4% | 19.4 |
| `ppo_l2_init` | 0.482±0.013 | 0.589±0.005 | 0.971±0.022 | 0.357±0.007 | 0.160±0.043 | 0.473±0.009 | 0.206±0.007 | 0.441 [0.352, 0.535] | -0.078 [-0.116, -0.041] | 0.19 | 6.7% | 16.5 |
| `dqn` | 0.412±0.009 | 0.470±0.001 | 0.707±0.021 | 0.445±0.003 | 0.224±0.014 | 0.260±0.016 | 0.161±0.003 | 0.376 [0.303, 0.446] | -0.157 [-0.234, -0.082] | 0.29 | 38.0% | 8.1 |
| `ppo_clear(hb:SOAP)` | 0.418±0.016 | 0.672±0.025 | 0.687±0.030 | 0.242±0.027 | 0.279±0.004 | 0.287±0.015 | 0.296±0.010 | 0.368 [0.302, 0.480] | -0.130 [-0.210, -0.056] | 0.29 | 4.7% | **19.8** |
| `ppo_clear` | 0.434±0.014 | 0.682±0.012 | 0.604±0.035 | 0.261±0.006 | 0.172±0.033 | 0.280±0.017 | 0.293±0.008 | 0.362 [0.293, 0.470] | -0.149 [-0.235, -0.077] | 0.29 | 8.6% | 15.3 |
| `sac_reset` | 0.261±0.005 | 0.292±0.004 | 0.622±0.026 | 0.404±0.009 | 0.176±0.015 | 0.242±0.012 | 0.155±0.004 | 0.269 [0.228, 0.333] | -0.239 [-0.326, -0.151] | 0.22 | 4.2% | 15.5 |
| `impala` | 0.218±0.014 | 0.566±0.075 | 0.472±0.029 | 0.165±0.020 | 0.043±0.018 | 0.122±0.002 | 0.078±0.006 | 0.190 [0.128, 0.295] | -0.307 [-0.390, -0.234] | 0.00 | 22.1% | 8.6 |
| `dqn_reservoir` | 0.144±0.005 | 0.084±0.031 | 0.235±0.004 | 0.176±0.003 | 0.054±0.003 | 0.117±0.003 | 0.047±0.019 | 0.123 [0.091, 0.154] | -0.418 [-0.532, -0.307] | 0.00 | 17.3% | 16.7 |
| `random` | 0.002 | 0.001 | 0.003 | 0.003 | 0.001 | 0.003 | 0.003 | 0.002 | -0.540 | 0.00 | — | — |

</details>

---

## Visual Deep Dives

### 1. 17-Game Continual Atari Scaling

Playing **all 17 procedural C11 games sequentially** (`atari_17g`, 85M frames, 5M/game) while probing all 17 games every phase exposes the clearest plasticity-vs-stability frontier in visual RL:

![17-game sequential continual Atari scaling and 17x17 backward-retention matrices](figures/atari_17g_scaling.png)

| Submission | 17g Norm AUC | On-Task Acquisition (17g) | 16-Prior Retention (85M) | Games `≥0.10` | Dorm% | eRank |
|---|---:|---:|---:|---:|---:|---:|
| **`sac_clear`** | **+0.125±0.005** | `+0.317±0.019` | **+0.139±0.016** | **5.0 / 16** | `28.7%` | `13.7` |
| **`rainbow_clear`** | `+0.069±0.003` | `+0.551±0.039` | `+0.030±0.002` | `3.0 / 16` | `81.7%` | `6.2` |
| `rainbow_redo` | `+0.045±0.003` | **`+1.436±0.070`** | `-0.018±0.005` | `0.7 / 16` | **`9.5%`** | `14.9` |
| `rainbow` | `+0.042±0.003` | `+1.331±0.040` | `-0.019±0.007` | `1.3 / 16` | `51.7%` | `10.6` |
| `ppo(hb:SOAP)` | `+0.020±0.001` | `+0.568±0.061` | `+0.013±0.004` | `2.7 / 16` | `10.0%` | `16.9` |
| `ppo` | `+0.018±0.002` | `+0.544±0.072` | `+0.008±0.005` | `1.3 / 16` | `18.2%` | `12.2` |

- **Total amnesia vs. vertical memory trails**: `rainbow` (Panel B) blasts through every active game (`+1.331` acquisition) yet immediately erases every prior game (`-0.019` across 16 prior games at 85M); `sac` (`+0.001`) and `dqn` (`-0.014`) collapse to or below random. `sac_clear` (Panel C) is the sole method retaining persistent multi-game memory at 85M (`+0.139`, `5.0/16` games) — while leaving ~87% headroom for future continual algorithms.
- **ReDo rescues acquisition, not memory**: Full-network ReDo (`rainbow_redo`) cuts 17-game dormancy **5.4×** (`51.7% → 9.5%`, `eRank 10.6 → 14.9`) and achieves the **highest acquisition of all 13 algorithms (`+1.436`)**, yet still erases prior games (`-0.018`) — cleanly dissociating plasticity from memory.

<details>
<summary><b>View all 13 methods on <code>atari_17g</code> (3 seeds each, 85M frames)</b></summary>

| Submission | 17g Norm AUC | Mean On-Task Acquisition (17g) | 16-Prior Retention (at 85M) | Games Retained `≥0.10` | Mean Dorm% | Mean eRank |
|---|---:|---:|---:|---:|---:|---:|
| **`sac_clear`** | **+0.125±0.005** | `+0.317±0.019` | **+0.139±0.016** | **5.0 / 16** | `28.7%` | `13.7` |
| **`rainbow_clear`** | `+0.069±0.003` | `+0.551±0.039` | `+0.030±0.002` | `3.0 / 16` | `81.7%` | `6.2` |
| `rainbow_redo` | `+0.045±0.003` | **`+1.436±0.070`** | `-0.018±0.005` | `0.7 / 16` | **`9.5%`** | `14.9` |
| `rainbow` | `+0.042±0.003` | `+1.331±0.040` | `-0.019±0.007` | `1.3 / 16` | `51.7%` | `10.6` |
| `ppo(hb:SOAP)` | `+0.020±0.001` | `+0.568±0.061` | `+0.013±0.004` | `2.7 / 16` | `10.0%` | `16.9` |
| `ppo` | `+0.018±0.002` | `+0.544±0.072` | `+0.008±0.005` | `1.3 / 16` | `18.2%` | `12.2` |
| `ppo_ewc` | `+0.012±0.001` | `+0.446±0.010` | `+0.008±0.004` | `2.0 / 16` | `14.8%` | `12.6` |
| `ppo_crelu` | `+0.011±0.001` | `+0.487±0.022` | `-0.005±0.009` | `1.0 / 16` | `17.2%` | `11.5` |
| `ppo_gru` | `+0.007±0.003` | `+0.388±0.005` | `-0.007±0.004` | `1.0 / 16` | `0.1%` | `7.7` |
| `ppo(hb:Muon)` | `+0.004±0.004` | `+0.475±0.003` | `-0.013±0.005` | `0.3 / 16` | `7.1%` | **17.9** |
| `sac` | `+0.001±0.005` | `+0.569±0.062` | `-0.006±0.004` | `0.7 / 16` | `27.0%` | `11.6` |
| `random` | `+0.000±0.000` | `-0.006±0.001` | `+0.001±0.003` | `0.0 / 16` | — | — |
| `dqn` | `-0.014±0.004` | `+0.500±0.029` | `-0.027±0.010` | `1.0 / 16` | `44.8%` | `6.4` |

</details>

---

### 2. Catastrophic Forgetting: Replay Distillation vs. Regularization (`breakout_pong`, 5 Seeds)

![Continuous evaluation on Breakout and Pong](figures/breakout_pong_curves.png)

| Submission | Breakout R0 → Ret → R1 → Final | Forgot Δ | Plast Δ | Pong R0 → Ret → R1 | Norm AUC | Δ vs `ppo` (95% CI) | P(>ppo) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`sac_clear`** | `561.4 →` **`539.3`** `→ 660.4 →` **`589.5`** | **`-22.1`** | `+98.9` | `+16.0 →` **`+7.4`** `→ +4.7` | **1.002±0.034** | **`+0.442 [+0.376, +0.507]`** | **1.00** |
| **`rainbow_clear`** | **`641.4`** `→ 95.1 → 580.9 → 40.2` | `-546.2` | `-60.4` | `+18.3 →` **`+3.9`** `→ +18.1` | `0.861±0.008` | **`+0.301 [+0.271, +0.322]`** | **1.00** |
| `rainbow` | `598.5 → 6.3 →` **`694.2`** `→ 6.1` | `-592.2` | `+95.7` | `+18.9 → -19.6 → +18.4` | `0.669±0.013` | **`+0.109 [+0.077, +0.133]`** | **1.00** |
| `ppo_ewc` | `336.9 → 17.4 → 393.0 → 46.6` | `-319.5` | `+56.1` | `+16.8 → -4.9 → +17.3` | `0.589±0.008` | **`+0.029 [+0.009, +0.050]`** | `0.88` |
| `ppo_ewc(hb:SOAP)` | `323.4 → 88.3 → 346.2 →` **`179.6`** | `-235.0` | `+22.8` | `+14.4 → -3.5 → +16.1` | `0.566±0.022` | `+0.006 [-0.048, +0.063]` | `0.44` |
| `ppo` *(baseline)* | `366.1 → 4.4 → 409.0 → 18.4` | `-361.7` | `+43.0` | `+17.3 → -6.4 → +18.1` | `0.560±0.010` | `baseline` | `0.50` |
| `sac` | `628.7 → 3.0 → 393.9 → 5.9` | `-625.7` | **`-234.7`** | `+20.1 → -18.9 → +19.7` | `0.538±0.008` | `-0.022 [-0.048, +0.005]` | `0.20` |
| `dqn_reservoir` | `161.9 → 95.9 → 55.3 → 24.7` | `-66.0` | **`-106.6`** | `-17.7 → -17.5 → -16.7` | `0.144±0.005` | `-0.415 [-0.435, -0.402]` | `0.00` |

- **Hybrid replay eliminates vertical collapse**: `sac_clear` holds `561 → 539 → 660 → 590` on Breakout, while `rainbow_clear` is the only other method with positive Pong return (`+3.9`) AND finishes at `+18.1` Final Pong.
- **Pure reservoir locks up; second-order EWC holds without replay**: Pure reservoir replay (`dqn_reservoir`) loses plasticity (`Plast Δ = -106.6`) and fails Pong (`-16.7`), whereas zero-replay `ppo_ewc(opt=hb:SOAP)` retains **`179.6`** Final Breakout (**`9.8×`** AdamW PPO).

<details>
<summary><b>View complete 25-baseline behavioral canary table on <code>breakout_pong</code> (5 seeds each)</b></summary>

| Submission | Breakout R0 → Ret → R1 → Final | Forgot Δ | Plast Δ | Pong R0 → Ret → R1 | Norm AUC | IQM | Δ vs `ppo` (95% CI) | P(>ppo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sac_clear`** | `561.4 →` **`539.3`** `→ 660.4 →` **`589.5`** | **`-22.1`** | `+98.9` | `+16.0 →` **`+7.4`** `→ +4.7` | **1.002±0.034** | **1.001** | **`+0.442 [+0.376, +0.507]`** | **1.00** |
| **`rainbow_clear`** | **`641.4`** `→ 95.1 → 580.9 → 40.2` | `-546.2` | `-60.4` | `+18.3 →` **`+3.9`** `→ +18.1` | `0.861±0.008` | `0.864` | **`+0.301 [+0.271, +0.322]`** | **1.00** |
| `rainbow` | `598.5 → 6.3 →` **`694.2`** `→ 6.1` | `-592.2` | `+95.7` | `+18.9 → -19.6 → +18.4` | `0.669±0.013` | `0.669` | **`+0.109 [+0.077, +0.133]`** | **1.00** |
| `ppo_ewc` | `336.9 → 17.4 → 393.0 → 46.6` | `-319.5` | `+56.1` | `+16.8 → -4.9 → +17.3` | `0.589±0.008` | `0.587` | **`+0.029 [+0.009, +0.050]`** | `0.88` |
| `rainbow_redo` | `605.3 → 2.1 → 584.2 → 3.0` | `-603.1` | `-21.1` | `+18.8 → -19.9 → +19.1` | `0.588±0.001` | `0.588` | **`+0.028 [+0.010, +0.047]`** | `0.88` |
| `ppo(hb:SOAP)` | `353.8 → 77.8 → 458.6 → 95.9` | `-276.0` | `+104.8` | `+17.4 → -14.3 → +18.4` | `0.566±0.015` | `0.567` | `+0.006 [-0.021, +0.038]` | `0.56` |
| `ppo_ewc(hb:SOAP)` | `323.4 → 88.3 → 346.2 →` **`179.6`** | `-235.0` | `+22.8` | `+14.4 → -3.5 → +16.1` | `0.566±0.022` | `0.561` | `+0.006 [-0.048, +0.063]` | `0.44` |
| `ppo` (AdamW) | `366.1 → 4.4 → 409.0 → 18.4` | `-361.7` | `+43.0` | `+17.3 → -6.4 → +18.1` | `0.560±0.010` | `0.560` | baseline | `0.50` |
| `ppo_cbp` | `339.8 → 7.1 → 399.5 → 26.1` | `-332.7` | `+59.7` | `+16.9 → -7.4 → +17.9` | `0.558±0.009` | `0.554` | `-0.002 [-0.025, +0.029]` | `0.44` |
| `ppo_gru` | `345.8 → 5.8 → 413.8 → 21.2` | `-340.0` | `+68.0` | `+17.6 → -3.3 → +18.5` | `0.538±0.017` | `0.536` | `-0.022 [-0.061, +0.014]` | `0.32` |
| `sac` | `628.7 → 3.0 → 393.9 → 5.9` | `-625.7` | **`-234.7`** | `+20.1 → -18.9 → +19.7` | `0.538±0.008` | `0.539` | `-0.022 [-0.048, +0.005]` | `0.20` |
| `ppo(hb:Muon)` | `313.1 → 36.8 → 376.0 → 68.5` | `-276.3` | `+62.9` | `+16.8 → -11.6 → +18.0` | `0.532±0.011` | `0.540` | `-0.028 [-0.054, -0.004]` | `0.16` |
| `ppo_crelu` | `348.7 → 4.1 → 391.2 → 18.7` | `-344.7` | `+42.4` | `+18.0 → -12.3 → +18.4` | `0.532±0.012` | `0.534` | `-0.028 [-0.059, +0.003]` | `0.20` |
| `ppo_ewc_redo` | `355.2 → 12.5 → 371.6 → 14.2` | `-342.7` | `+16.4` | `+15.2 → -8.7 → +16.9` | `0.527±0.010` | `0.523` | `-0.033 [-0.051, -0.017]` | `0.16` |
| `ppo_shrink_perturb` | `344.4 → 6.6 → 387.8 → 7.7` | `-337.9` | `+43.4` | `+15.7 → -11.4 → +16.4` | `0.520±0.010` | `0.522` | `-0.040 [-0.057, -0.021]` | `0.08` |
| `ppo_redo` | `350.7 → 9.9 → 409.1 → 25.0` | `-340.9` | `+58.4` | `+16.1 → -15.6 → +17.7` | `0.520±0.010` | `0.519` | `-0.040 [-0.056, -0.025]` | `0.08` |
| `ppo(sgdm)` | `335.6 → 8.8 → 372.5 → 15.5` | `-326.8` | `+36.9` | `+17.3 → -12.0 → +18.4` | `0.503±0.008` | `0.501` | `-0.057 [-0.084, -0.032]` | `0.00` |
| `ppo_l2_init` | `349.7 → 7.1 → 356.9 → 4.2` | `-342.6` | `+7.2` | `+15.3 → -15.5 → +16.7` | `0.482±0.013` | `0.491` | `-0.078 [-0.120, -0.049]` | `0.00` |
| `ppo_clear` | `189.8 → 11.6 → 292.9 → 52.6` | `-178.2` | `+103.1` | `+14.7 → -5.3 → +16.7` | `0.434±0.014` | `0.433` | `-0.126 [-0.159, -0.089]` | `0.00` |
| `ppo_clear(hb:SOAP)` | `228.8 → 30.8 → 303.5 → 70.4` | `-198.0` | `+74.8` | `+13.7 → -7.6 → +15.6` | `0.418±0.016` | `0.419` | `-0.142 [-0.182, -0.100]` | `0.00` |
| `dqn` | `251.3 → 2.8 → 280.1 → 7.7` | `-248.4` | `+28.9` | `+17.9 → -19.4 → +18.0` | `0.412±0.009` | `0.409` | `-0.148 [-0.174, -0.117]` | `0.00` |
| `sac_reset` | `494.1 → 1.5 → 297.6 → 3.9` | `-492.6` | `-196.5` | `+13.6 → -19.3 → +15.7` | `0.261±0.005` | `0.260` | `-0.299 [-0.313, -0.281]` | `0.00` |
| `impala` | `10.9 → 3.6 → 196.9 → 18.2` | `-7.3` | `+185.9` | `+8.5 → -14.4 → +17.1` | `0.218±0.014` | `0.220` | `-0.342 [-0.383, -0.303]` | `0.00` |
| `dqn_reservoir` | `161.9 → 95.9 → 55.3 → 24.7` | `-66.0` | **`-106.6`** | `-17.7 → -17.5 → -16.7` | `0.144±0.005` | `0.145` | `-0.415 [-0.435, -0.402]` | `0.00` |
| `random` | `3.1 → 1.6 → 1.7 → 5.1` | `-1.4` | `-1.4` | `-19.5 → -19.5 → -19.2` | `0.002±0.000` | `0.002` | `-0.558 [-0.576, -0.540]` | `0.00` |

</details>

---

### 3. Representation Health Over 120M Continual Frames (`breakout_pong_loop`)

Every evaluation checkpoint automatically logs penultimate **dormant neuron fraction** (`τ = 0.025`) and **effective feature rank** (`eRank`) directly inside the trace:

![Dormant neuron fraction and effective feature rank over 120M frames](figures/breakout_pong_loop_diagnostics.png)

![6-round continual loop](figures/breakout_pong_loop_curves.png)

- **Three distinct representation regimes**: Value-based methods collapse to extreme dormancy by 120M (`rainbow_clear 83.2%`, `dqn 78.8%`, `rainbow 77.1%`; `eRank 3.4–9.6`), full-network ReDo (`rainbow_redo`) cuts dormancy more than in half (`35.2%`), while `ppo_ewc(opt=hb:SOAP)` (`1.8%`, `eRank 26.5`), `ppo(opt=hb:Muon)` (`2.2%`, `eRank 26.3`), and `sac_clear` (`4.6%`, flat `eRank 22.2`) preserve full-rank networks across all 12 phases.
- **Long-horizon winners**: `sac_clear` leads overall (`1.009 ± 0.031`, `381.2` Final Breakout), while on-policy `ppo_gru` (`0.807`, `666.7` R5 peak, `12.3` Pong AUC) and `ppo_ewc(opt=hb:SOAP)` (`242.3` Final Breakout, `+24.2` R5 Plast Δ) lead zero-replay continual performance.

---

### 4. Fair Optimizer Geometry (`breakout_pong_optimizers`, 5 Seeds)

Swapping **only the optimizer** on identical PPO — each tuned independently with PrismBO using fair optimizer-appropriate learning-rate bounds via `search_space_for` — shows that matrix-structured and orthogonalized updates (`hb:SOAP`, `hb:Muon`) retain **`3.7×–5.2×`** more post-shift Breakout skill and higher feature rank (`eRank 24.9–26.7`) than diagonal adaptive or first-order optimizers:

![PPO optimizer geometry on Breakout and Pong](figures/heavyball_optimizers.png)

| PPO Optimizer (Fair PrismBO-Tuned) | Tuned `lr` | Breakout R0 → Ret → R1 | Breakout Final (after Pong R2) | Forgot Δ | Final Dorm% | Final eRank | Norm AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`hb:SOAP`** *(Kronecker 2nd-order)* | `3.50e-4` | `353.8 → 77.8 → 458.6` | **`95.9 ± 22.5` (5.2×)** | **`-276.0`** | `3.5%` | `24.9` | **0.566±0.015** |
| **`AdamW`** *(diagonal adaptive)* | `4.39e-4` | `366.1 → 4.4 → 409.0` | `18.4 ± 8.7` (`1.0×`) | `-361.7` | `8.0%` | `22.1` | `0.560±0.010` |
| **`hb:Muon`** *(orthogonalized)* | `4.05e-3` | `313.1 → 36.8 → 376.0` | **`68.5 ± 19.1` (3.7×)** | `-276.3` | `2.5%` | **26.7** | `0.532±0.011` |
| `hb:LaProp` *(diagonal adaptive)* | `3.63e-4` | `360.0 → 8.0 → 405.7` | `13.8 ± 6.0` (`0.7×`) | `-351.9` | **1.9%** | `22.5` | `0.509±0.010` |
| `SGDM` *(first-order momentum)* | `8.40e-2` | `335.6 → 8.8 → 372.5` | `15.5 ± 6.1` (`0.8×`) | `-326.8` | `6.2%` | `23.2` | `0.503±0.008` |

---

### 5. Six Controlled Scientific Ablations

![Cartridge controlled scientific ablations](figures/ablations_summary.png)

| Panel | Controlled Experiment | Visual Takeaway & Exact Numbers |
|---|---|---|
| **A** | **LayerNorm Asymmetry** *(5 seeds)* | Removing LN wrecks off-policy `sac` (`-31%` AUC, `8.4×` dormancy `8.9% → 75.0%`, Pong `+19.7 → +0.7`), yet **helps** continual on-policy `ppo` (`0.560 → 0.599`, Final Breakout `18.4 → 84.5`, Pong Ret `-6.4 → +2.6`). |
| **B** | **Multi-Task Oracle** *(100 rounds, 40M)* | Interleaving every 400k frames reaches `0.850` (`sac`), `0.839` (`rainbow`), `0.605` (`ppo`), proving the 360k CNN has full multi-game capacity — while continual `sac_clear` (`1.002`) beats every oracle. |
| **C** | **Directional Transfer** *(vs. 20M scratch)* | `Breakout → Pong` transfers positively for 4/5 methods (`ppo +2.1`, `gru +1.4`, `sac +1.1`, `rainbow +0.4`), whereas `Pong → Breakout` severely hurts `sac` (`-286`) and `sac_clear` (`-210`); only **`rainbow`** is positive both ways (`+14.3` / `+0.4`). |
| **D** | **Sticky 3×3 Matrix** *(20M)* | Feedforward `ppo`/`sac` generalize best trained at `s=0.0`, but **recurrent `ppo_gru` reverses the rule**: training at `s=0.25` beats `s=0.0` at **every** eval level including deterministic `s=0.0` (`541.1` vs. `506.1`). |
| **E** | **CLEAR KL Sweep** *(`kl_coef ∈ {0..2}`)* | On-policy KL distillation shrinks forgetting (`-266 → -8`) at the direct cost of acquisition (`277 → 12`) via **early-policy crystallization**, explaining why critic-bootstrapping `sac_clear` (`1.002`) crushes `ppo_clear` (`0.434`). |
| **F** | **Off-Policy ReDo vs. Replay** *(17 games)* | Full-network ReDo (`rainbow_redo`) cuts 17-game dormancy **5.4×** (`51.7% → 9.5%`) and wins acquisition (`+1.436`), while hybrid replay (`rainbow_clear`, `sac_clear`) governs backward retention (`+0.030`, `+0.139`). |

---

### 6. Five Orthogonal Continual Stress Axes

#### Stochasticity Shift (`sticky_breakout`)
![Sticky-action generalization and stochasticity shift on Breakout](figures/sticky_breakout_curves.png)
> **`rainbow_clear` (`1.688`), `rainbow` (`1.686`), `rainbow_redo` (`1.625`, `#1` at `s=0.5` = `545.0`), and `sac_clear` (`1.606`)** dominate across all four sticky levels (including unseen `s=0.1`). On-policy, `ppo_gru` reaches **`888.3`** final at `s=0.0`, while `sac_reset`'s blind periodic head resets plunge return to `~1` every 5M frames (`MinAway 1.6`).

#### Delayed Episodic Credit Assignment (`delayed_breakout`)
![Delayed episodic vs dense credit assignment on Breakout](figures/delayed_breakout_curves.png)
> Under purely episodic Phase 0 rewards, **every on-policy baseline and `dqn` stay flat at random (`1.4–9.2`)**, while **`sac_clear` (`760.9 → 844.6`, `1.984`)** and **`rainbow` (`511.8 → 748.9`, `1.402`)** solve Breakout purely from terminal returns. When dense shaping disappears in Phase 2, untethered **`ppo(hb:Muon)` leads all on-policy methods (`0.523`)** by holding `285.8` (**`11.6×`** AdamW PPO's `24.7`).

#### Procedural Memorization vs. Generalization (`procedural_gen`)
![Procedural generalization and plasticity on Berzerk and Kangaroo](figures/procedural_gen_curves.png)
> **`rainbow_clear` (`0.789`, `+25%` over `rainbow`, `3×` `sac_clear`)** is the only baseline that both retains **`10,078`** Berzerk across Kangaroo (`17,138 → 10,078 → 21,447`) and solves unseen Kangaroo (`21,299`). On-policy, `ppo(hb:SOAP)` (`0.319`) shrinks AdamW PPO's Berzerk memorization gap **4.6×**, while `sac_reset` rescues `sac`'s `-8,468` Berzerk revisit collapse.

#### Visual, Speed & POMDP Reconfiguration (`reconfig_breakout`)
![Breakout visual, speed, and POMDP reconfiguration](figures/reconfig_breakout_curves.png)
> **`sac_clear` (`0.789`)** and **`rainbow_clear` (`0.640`)** lead overall AUC across visual theme and `1.25×` speed shifts, yet inside circular **POMDP fog (`breakout:partial`)**, recurrent **`ppo_gru` is undisputed `#1` (`66.5 ± 7.8` AUC, `215+` peak, `>2.2×` every off-policy method)** by tracking ball velocity across occlusions.

#### 4-Game Continual Atari Loop (`atari_4g`, 80M Frames)
![4-game continual Atari loop](figures/atari_4g_curves.png)
> Replay distillation sweeps the podium: **`sac_clear` (`0.684`, `2.2×` `#2`)** simultaneously retains all four genres at 80M (`326.8` Breakout, `+7.4` Pong, `1,514` Space Invaders, `1,710` Ms. Pac-Man), ahead of `rainbow_clear` (`0.308`), `rainbow_redo` (`0.303`, `4,200+` peak Space Invaders), and `ppo_clear(hb:SOAP)` (`0.296`).

---

## Quickstart

```bash
# 1. Core single-source C11 (+ optional CUDA) benchmark engine (NumPy + Gymnasium, zero PyTorch):
CARTRIDGE_NATIVE=1 pip install -e .
cartridge doctor

# 2. Optional PyTorch (2.7+) + HeavyBall extras for the 21 standalone submissions (including compute_dqn):
CARTRIDGE_NATIVE=1 pip install -e ".[submissions]"

# 3. Run PrismBO-tuned standalone submissions or JSON presets on any of the 8 bundled schedules:
cartridge run random ppo ppo_gru ppo_ewc rainbow rainbow_redo rainbow_clear sac_clear \
  --benchmark breakout_pong --hparams-dir submissions/tuned/breakout_pong \
  --device cuda:0 --out-dir results/breakout_pong

# Off-policy submissions expose general replay/scaling knobs (replay_mode, width_mult, rr_level)
# directly, and reusable configurations load cleanly as first-class JSON presets:
cartridge run submissions/tuned/presets/rainbow_recency.json \
  --benchmark breakout_pong --device cuda:0 --out-dir results/rainbow_recency
# Or override inline on top of a base submission or preset:
cartridge run rainbow:replay_mode=recency,width_mult=2.0,buffer_size=10000000,rr_level=2 \
  --benchmark breakout_pong --device cuda:0 --out-dir results/rainbow_wide_recency

# 4. Generate publication tables (Markdown / LaTeX / CSV / JSON), canaries, diagnostics & figures:
cartridge report results/breakout_pong --compare ppo --canaries --diagnostics \
  --plot figures/curves.png --diag-plot figures/diagnostics.png --format latex

# 5. Aggregate across multiple schedules (rliable IQM, 95% bootstrap CIs, P(>ppo), forest plot):
cartridge report --suite results/ --compare ppo --forest-plot figures/suite_forest.png

# 6. Tune any standalone submission's SEARCH_SPACE (VRAM-aware JobPool packing across GPUs) with PrismBO:
pip install -e ".[hpo]" && pip install 'git+https://github.com/HomebrewML/LightBench.git@feat/prismbo-v5'
cartridge tune submissions/rainbow_clear.py --benchmark breakout_pong --step-scale 0.25 \
  --trials 16 --batch-size 4 --device cuda:0,cuda:1 --workers 4 --out-dir results/hpo/rainbow_clear
```

### Compose Custom Continual Protocols in Python

```python
from cartridge import Phase, Schedule, run_benchmark

base = Schedule.from_games(["breakout", "pong"], steps=2_500_000, eval_every=250_000)
loop6 = base * 6

sticky = Schedule(
    phases=(Phase("breakout", sticky=0.0), Phase("breakout", sticky=0.25), Phase("breakout", sticky=0.5), Phase("breakout", sticky=0.0)),
    eval_games=(Phase("breakout", sticky=0.0), Phase("breakout", sticky=0.1), Phase("breakout", sticky=0.25), Phase("breakout", sticky=0.5)),
)

delayed = Schedule(
    phases=(Phase("breakout", reward_mode="episodic"), Phase("breakout", reward_mode="dense")) * 2,
    eval_games=(Phase("breakout"),),
)

run_benchmark(["ppo", "ppo_gru", "rainbow_clear", "sac_clear", "submissions/my_method.py"], sticky, out_dir="results/custom")
```

---

## Repository Structure & Open Dataset

```text
csrc/                 Single-source C11 + optional CUDA 17-game procedural Atari engine + 64×64 RGB rasterizer
cartridge/            Zero-PyTorch core (AtariCEnv, AtariCUDAEnv, Schedule, Agent, VRAM-aware JobPool, metrics, CLI, PrismBO hook)
cartridge/benchmarks/ Eight canonical Schedule JSON benchmarks (breakout_pong … atari_17g)
submissions/          21 standalone single-file baselines (incl. compute_dqn) + 25 PrismBO-tuned configs & JSON presets
```

All **751** held-out multi-seed evaluation traces, 17-game calibration runs, and **25** PrismBO HPO histories are published in the `v1.0.0` release archive (`cartridge-v1.0.0-results.tar.gz`). See [CONTRIBUTING.md](CONTRIBUTING.md) to submit a standalone algorithm. Licensed under **Apache-2.0**.
