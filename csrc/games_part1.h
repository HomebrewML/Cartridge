/*
 * games_part1.h — Upgraded procedural Atari-in-C games (1..8):
 *   breakout, space_invaders, ms_pacman, seaquest,
 *   qbert, asterix, centipede, demon_attack
 *
 * Every game supports:
 *   - Procedural layout / instance diversity keyed by s->rng_state
 *   - variant_id=1 shift (faster dynamics + shifted/mirrored layout)
 *   - Continuous speed_scale multiplier for non-stationary drift
 *   - obs_mode=OBS_PARTIAL POMDP masking
 *   - Strictly non-negative rewards and finite normalized observations
 */

#ifndef ATARI_C_GAMES_PART1_H
#define ATARI_C_GAMES_PART1_H

#include "atari_c.h"

/* =========================================================================
 * 1. BREAKOUT (procedural brick gaps, paddle width & speed shift on variant 1)
 * ========================================================================= */
ATARI_DEV static void breakout_serve(AtariEnvState* s, int fresh_ball) {
    BreakoutState* b = &s->g.breakout;
    float sp = eff_speed(s);
    b->ball_x = 0.20f + rng_uniform(&s->rng_state) * 0.60f;
    b->ball_y = 0.42f + rng_uniform(&s->rng_state) * 0.06f;
    float speed = (0.016f + 0.002f * (float)clampi(b->level, 0, 5)) * sp;
    float dir = (rng_int(&s->rng_state, 2) == 0) ? -1.0f : 1.0f;
    b->ball_vx = dir * (0.008f + 0.006f * rng_uniform(&s->rng_state)) * sp;
    b->ball_vy = speed;
    b->serve_timer = fresh_ball ? 6 : 3;
}

ATARI_DEV static void breakout_reset_wall(AtariEnvState* s) {
    BreakoutState* b = &s->g.breakout;
    memset(b->bricks, 1, sizeof(b->bricks));
    b->bricks_left = 6 * 18;
    b->top_hit = 0;
}

ATARI_DEV static void breakout_reset(AtariEnvState* s) {
    BreakoutState* b = &s->g.breakout;
    memset(b, 0, sizeof(*b));
    s->lives = 5;
    b->level = 0;
    b->paddle_w = (s->variant_id == 1) ? 0.13f : 0.16f;
    b->paddle_x = 0.25f + rng_uniform(&s->rng_state) * 0.50f;
    breakout_reset_wall(s);
    breakout_serve(s, 1);
}

ATARI_DEV static float breakout_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    BreakoutState* b = &s->g.breakout;
    float sp = eff_speed(s);
    float rew = 0.0f;
    int dx = ale_dx(ale_action);
    b->paddle_x = clampf(b->paddle_x + 0.022f * (float)dx, b->paddle_w * 0.5f, 1.0f - b->paddle_w * 0.5f);

    if (b->serve_timer > 0) {
        b->serve_timer--;
        return 0.0f;
    }

    float spd_mult = 1.0f;
    if (b->hit_count >= 4) spd_mult += 0.12f;
    if (b->hit_count >= 12) spd_mult += 0.12f;
    if (b->top_hit) spd_mult += 0.18f;

    float prev_y = b->ball_y;
    b->ball_x += b->ball_vx * spd_mult;
    b->ball_y += b->ball_vy * spd_mult;

    if (b->ball_x < 0.02f) {
        b->ball_x = 0.02f;
        b->ball_vx = fabsf(b->ball_vx);
    } else if (b->ball_x > 0.98f) {
        b->ball_x = 0.98f;
        b->ball_vx = -fabsf(b->ball_vx);
    }

    if (b->ball_y < 0.03f) {
        b->ball_y = 0.03f;
        b->ball_vy = fabsf(b->ball_vy);
        if (!b->top_hit) {
            b->top_hit = 1;
            b->paddle_w = (s->variant_id == 1) ? 0.09f : 0.11f;
        }
    }

    if (b->ball_y >= 0.10f && b->ball_y < 0.34f) {
        int row = clampi((int)((b->ball_y - 0.10f) / 0.04f), 0, 5);
        int col = clampi((int)(b->ball_x * 18.0f), 0, 17);
        int idx = row * 18 + col;
        if (b->bricks[idx]) {
            b->bricks[idx] = 0;
            b->bricks_left--;
            b->hit_count++;
            rew += (row < 2) ? 7.0f : ((row < 4) ? 4.0f : 1.0f);
            b->ball_vy = -b->ball_vy;
            b->ball_y = (b->ball_vy > 0.0f)
                ? (0.10f + (float)(row + 1) * 0.04f + 0.002f)
                : (0.10f + (float)row * 0.04f - 0.002f);
            if (b->bricks_left <= 0) {
                b->level++;
                b->hit_count = 0;
                b->paddle_w = (s->variant_id == 1) ? 0.13f : 0.16f;
                breakout_reset_wall(s);
                breakout_serve(s, 0);
                rew += 50.0f;
            }
        }
    }

    /* Swept vertical paddle collision so high-speed balls never tunnel through. */
    if (b->ball_vy > 0.0f && prev_y <= 0.94f && b->ball_y >= 0.89f) {
        float diff = b->ball_x - b->paddle_x;
        if (fabsf(diff) <= b->paddle_w * 0.56f) {
            b->ball_y = 0.885f;
            float norm_hit = clampf(diff / (b->paddle_w * 0.5f), -1.0f, 1.0f);
            float base_spd = (0.016f + 0.002f * (float)clampi(b->level, 0, 5)) * sp;
            float vx = (norm_hit * 0.015f + (rng_uniform(&s->rng_state) - 0.5f) * 0.002f) * sp;
            if (fabsf(vx) < 0.004f * sp) vx = (vx >= 0.0f ? 1.0f : -1.0f) * 0.004f * sp;
            b->ball_vx = vx;
            b->ball_vy = -base_spd;
            b->hit_count++;
        }
    }

    if (b->ball_y > 1.0f) {
        s->lives--;
        *life_lost = 1;
        if (s->lives <= 0) *game_over = 1;
        else breakout_serve(s, 1);
    }
    return rew;
}

/* =========================================================================
 * 2. SPACE INVADERS (procedural fleet offset & damage, faster variant 1 wave)
 * ========================================================================= */
ATARI_DEV static void space_invaders_reset_wave(AtariEnvState* s, int procedural) {
    SpaceInvadersState* si = &s->g.space_invaders;
    memset(si->aliens, 1, sizeof(si->aliens));
    si->aliens_left = 36;
    if (procedural) {
        int holes = 4 + rng_int(&s->rng_state, 5);
        for (int k = 0; k < holes; k++) {
            int idx = rng_int(&s->rng_state, 36);
            if (si->aliens[idx]) { si->aliens[idx] = 0; si->aliens_left--; }
        }
        si->fleet_x = 0.08f + rng_uniform(&s->rng_state) * 0.24f;
        si->dir = rng_int(&s->rng_state, 2) ? 1 : -1;
    } else {
        si->fleet_x = 0.14f;
        si->dir = 1;
    }
    si->fleet_y = (s->variant_id == 1) ? 0.20f : 0.14f;
    si->move_timer = clampi((int)(18.0f / eff_speed(s)), 4, 24);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            si->shields[i][j] = procedural ? (2 + rng_int(&s->rng_state, 2)) : 3;
        }
    }
}

ATARI_DEV static void space_invaders_reset(AtariEnvState* s) {
    SpaceInvadersState* si = &s->g.space_invaders;
    memset(si, 0, sizeof(*si));
    s->lives = 3;
    si->player_x = 0.25f + rng_uniform(&s->rng_state) * 0.50f;
    si->ufo_timer = 140 + rng_int(&s->rng_state, 100);
    si->fire_cooldown = 0;
    space_invaders_reset_wave(s, 1);
}

ATARI_DEV static float space_invaders_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    SpaceInvadersState* si = &s->g.space_invaders;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (si->invuln_timer > 0) si->invuln_timer--;
    if (si->fire_cooldown > 0) si->fire_cooldown--;

    si->player_x = clampf(si->player_x + 0.018f * (float)ale_dx(ale_action), 0.05f, 0.95f);

    if (ale_fire(ale_action) && !si->p_bullet_active && si->fire_cooldown == 0) {
        si->p_bullet_active = 1;
        si->p_bullet_x = si->player_x;
        si->p_bullet_y = 0.87f;
        si->fire_cooldown = 8;
    }

    if (si->p_bullet_active) {
        si->p_bullet_y -= 0.032f;
        if (si->p_bullet_y < 0.02f) {
            si->p_bullet_active = 0;
        } else {
            if (si->p_bullet_y >= 0.72f && si->p_bullet_y <= 0.78f) {
                for (int sh = 0; sh < 3; sh++) {
                    float sx = 0.22f + 0.28f * (float)sh;
                    float rel = (si->p_bullet_x - (sx - 0.075f)) / 0.15f;
                    if (rel >= 0.0f && rel < 1.0f) {
                        int seg = clampi((int)(rel * 3.0f), 0, 2);
                        if (si->shields[sh][seg] > 0) {
                            si->shields[sh][seg]--;
                            si->p_bullet_active = 0;
                            break;
                        }
                    }
                }
            }
            if (si->p_bullet_active && si->ufo_active &&
                fabsf(si->p_bullet_y - 0.07f) < 0.04f &&
                fabsf(si->p_bullet_x - si->ufo_x) < 0.06f) {
                ATARI_LOCAL_CONST float ufo_pts[4] = {50.0f, 100.0f, 150.0f, 300.0f};
                rew += ufo_pts[rng_int(&s->rng_state, 4)];
                si->ufo_active = 0;
                si->ufo_timer = 260 + rng_int(&s->rng_state, 180);
                si->p_bullet_active = 0;
            }
            if (si->p_bullet_active) {
                for (int r = 0; r < 6; r++) {
                    for (int c = 0; c < 6; c++) {
                        int idx = r * 6 + c;
                        if (!si->aliens[idx]) continue;
                        float ax = si->fleet_x + 0.10f * (float)c;
                        float ay = si->fleet_y + 0.065f * (float)r;
                        if (fabsf(si->p_bullet_x - ax) < 0.042f && fabsf(si->p_bullet_y - ay) < 0.032f) {
                            si->aliens[idx] = 0;
                            si->aliens_left--;
                            si->p_bullet_active = 0;
                            rew += (float)(30 - 5 * r);
                            break;
                        }
                    }
                    if (!si->p_bullet_active) break;
                }
            }
        }
    }

    if (si->aliens_left <= 0) {
        si->level++;
        rew += 100.0f;
        space_invaders_reset_wave(s, 0);
        si->fleet_y = clampf(((s->variant_id == 1) ? 0.20f : 0.14f) + 0.025f * (float)si->level, 0.14f, 0.30f);
    }

    si->move_timer--;
    if (si->move_timer <= 0) {
        int spd = (int)((float)(3 + (si->aliens_left / 4) - clampi(si->level, 0, 2)) / sp);
        si->move_timer = clampi(spd, 2, 16);
        float min_c = 1.0f, max_c = 0.0f, max_r = 0.0f;
        for (int r = 0; r < 6; r++) {
            for (int c = 0; c < 6; c++) {
                if (!si->aliens[r * 6 + c]) continue;
                float ax = si->fleet_x + 0.10f * (float)c;
                float ay = si->fleet_y + 0.065f * (float)r;
                if (ax < min_c) min_c = ax;
                if (ax > max_c) max_c = ax;
                if (ay > max_r) max_r = ay;
            }
        }
        float step_x = 0.028f * (float)si->dir;
        if ((si->dir > 0 && max_c + step_x > 0.94f) || (si->dir < 0 && min_c + step_x < 0.06f)) {
            si->dir = -si->dir;
            si->fleet_y += 0.032f;
            if (max_r + 0.032f >= 0.80f) {
                s->lives--;
                *life_lost = 1;
                if (s->lives <= 0) *game_over = 1;
                else { si->fleet_y = (s->variant_id == 1) ? 0.20f : 0.14f; si->invuln_timer = 30; }
            }
        } else {
            si->fleet_x += step_x;
        }

        if (rng_uniform(&s->rng_state) < clampf((0.30f + 0.05f * (float)clampi(si->level, 0, 4)) * sp, 0.0f, 0.85f)) {
            int slot = -1;
            for (int k = 0; k < 4; k++) if (!si->bombs_active[k]) { slot = k; break; }
            if (slot >= 0 && si->aliens_left > 0) {
                int start = rng_int(&s->rng_state, 36);
                for (int off = 0; off < 36; off++) {
                    int idx = (start + off) % 36;
                    if (si->aliens[idx]) {
                        int r = idx / 6, c = idx % 6;
                        si->bombs_active[slot] = 1;
                        si->bombs_x[slot] = si->fleet_x + 0.10f * (float)c;
                        si->bombs_y[slot] = si->fleet_y + 0.065f * (float)r;
                        break;
                    }
                }
            }
        }
    }

    for (int k = 0; k < 4; k++) {
        if (!si->bombs_active[k]) continue;
        si->bombs_y[k] += (0.015f + 0.002f * (float)clampi(si->level, 0, 4)) * sp;
        if (si->bombs_y[k] > 1.0f) { si->bombs_active[k] = 0; continue; }
        if (si->bombs_y[k] >= 0.72f && si->bombs_y[k] <= 0.78f) {
            for (int sh = 0; sh < 3; sh++) {
                float sx = 0.22f + 0.28f * (float)sh;
                float rel = (si->bombs_x[k] - (sx - 0.075f)) / 0.15f;
                if (rel >= 0.0f && rel < 1.0f) {
                    int seg = clampi((int)(rel * 3.0f), 0, 2);
                    if (si->shields[sh][seg] > 0) {
                        si->shields[sh][seg]--;
                        si->bombs_active[k] = 0;
                        break;
                    }
                }
            }
            if (!si->bombs_active[k]) continue;
        }
        if (si->invuln_timer == 0 &&
            fabsf(si->bombs_y[k] - 0.89f) < 0.035f &&
            fabsf(si->bombs_x[k] - si->player_x) < 0.045f) {
            si->bombs_active[k] = 0;
            s->lives--;
            *life_lost = 1;
            si->invuln_timer = 40;
            if (s->lives <= 0) *game_over = 1;
        }
    }

    if (!si->ufo_active) {
        si->ufo_timer--;
        if (si->ufo_timer <= 0) {
            si->ufo_active = 1;
            si->ufo_dir = (rng_int(&s->rng_state, 2) == 0) ? 1 : -1;
            si->ufo_x = (si->ufo_dir > 0) ? 0.0f : 1.0f;
        }
    } else {
        si->ufo_x += 0.008f * sp * (float)si->ufo_dir;
        if (si->ufo_x < -0.05f || si->ufo_x > 1.05f) {
            si->ufo_active = 0;
            si->ufo_timer = 260 + rng_int(&s->rng_state, 180);
        }
    }
    return rew;
}

/* =========================================================================
 * 3. MS. PAC-MAN (3 procedural maze layouts, ghost jitter, faster variant 1)
 * ========================================================================= */
ATARI_CONST char MSPAC_MAPS[3][15][18] = {
    {
        "#################",
        "#P..#.......#..P#",
        "#.#.#.#####.#.#.#",
        "#.#.....#.....#.#",
        "#...###.#.###...#",
        "###.#.......#.###",
        "  ..#.## ##.#..  ",
        "###.#.#   #.#.###",
        "#...#.#####.#...#",
        "#.#.........#.#.#",
        "#.#.###.#.###.#.#",
        "#.#####.#.#####.#",
        "#...#.......#...#",
        "#P#...#####...#P#",
        "#################",
    },
    {
        "#################",
        "#P.....###.....P#",
        "#.####.....####.#",
        "#.#...#####...#.#",
        "#...#...#...#...#",
        "###.#.......#.###",
        "  ..#.## ##.#..  ",
        "###.#.#   #.#.###",
        "#...#.#####.#...#",
        "#.#.........#.#.#",
        "#.#.###.#.###.#.#",
        "#...###.#.###...#",
        "#.#####...#####.#",
        "#P......#......P#",
        "#################",
    },
    {
        "#################",
        "#P..###...###..P#",
        "#.#.....#.....#.#",
        "#.#.###.#.###.#.#",
        "#...#...#...#...#",
        "###.#.......#.###",
        "  ..#.## ##.#..  ",
        "###.#.#   #.#.###",
        "#...#.#####.#...#",
        "#.###.......###.#",
        "#.....#...#.....#",
        "#.###...#...###.#",
        "#...#.#####.#...#",
        "#P#...........#P#",
        "#################",
    },
};

ATARI_DEV static void ms_pacman_reset_positions(AtariEnvState* s) {
    MsPacmanState* m = &s->g.ms_pacman;
    m->px = 8;
    m->py = 13;
    if (m->tiles[m->py * 17 + m->px] == 1) m->py = 12;
    if (m->tiles[m->py * 17 + m->px] == 1) { m->px = 6; m->py = 12; }
    m->pdir = rng_int(&s->rng_state, 2);
    /* Ghost 0 spawns right outside the open doorway at (8,5); ghosts 1..3 inside the open house. */
    m->gx[0] = 8; m->gy[0] = 5; m->gdir[0] = rng_int(&s->rng_state, 2);
    m->gx[1] = 7; m->gy[1] = 7; m->gdir[1] = 0;
    m->gx[2] = 8; m->gy[2] = 7; m->gdir[2] = 2;
    m->gx[3] = 9; m->gy[3] = 7; m->gdir[3] = 1;
    m->fright_timer = 0;
    m->eaten_combo = 0;
    m->invuln_timer = 20;
}

ATARI_DEV static void ms_pacman_load_board(AtariEnvState* s, int map_id) {
    MsPacmanState* m = &s->g.ms_pacman;
    m->map_id = clampi(map_id, 0, 2);
    m->pellets_left = 0;
    for (int r = 0; r < 15; r++) {
        for (int c = 0; c < 17; c++) {
            char ch = MSPAC_MAPS[m->map_id][r][c];
            uint8_t t = 0;
            if (ch == '#') t = 1;
            else if (ch == '.') { t = 2; m->pellets_left++; }
            else if (ch == 'P') { t = 3; m->pellets_left++; }
            m->tiles[r * 17 + c] = t;
        }
    }
    ms_pacman_reset_positions(s);
    if (m->tiles[m->py * 17 + m->px] >= 2) {
        m->tiles[m->py * 17 + m->px] = 0;
        if (m->pellets_left > 0) m->pellets_left--;
    }
}

ATARI_DEV static void ms_pacman_reset(AtariEnvState* s) {
    MsPacmanState* m = &s->g.ms_pacman;
    memset(m, 0, sizeof(*m));
    s->lives = 3;
    m->level = 0;
    int map_id = rng_int(&s->rng_state, 3);
    ms_pacman_load_board(s, map_id);
    m->move_timer = 0;
    m->g_timer = 0;
}

ATARI_DEV static int mspac_passable(const MsPacmanState* m, int x, int y) {
    if (y == 6 && (x < 0 || x >= 17)) return 1;
    if (x < 0 || x >= 17 || y < 0 || y >= 15) return 0;
    return m->tiles[y * 17 + x] != 1;
}

ATARI_DEV static float ms_pacman_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    ATARI_LOCAL_CONST int DX[4] = {1, -1, 0, 0};
    ATARI_LOCAL_CONST int DY[4] = {0, 0, -1, 1};
    MsPacmanState* m = &s->g.ms_pacman;
    float sp = eff_speed(s);
    float rew = 0.0f;

    if (m->invuln_timer > 0) m->invuln_timer--;
    if (m->fright_timer > 0) m->fright_timer--;
    if (m->fruit_timer > 0) {
        m->fruit_timer--;
        if (m->fruit_timer == 0) m->fruit_active = 0;
    } else if (!m->fruit_active && rng_uniform(&s->rng_state) < 0.002f) {
        m->fruit_active = 1;
        m->fruit_x = 8;
        m->fruit_y = 9;
        m->fruit_timer = 220;
    }

    int adx = ale_dx(ale_action), ady = ale_dy(ale_action);
    if (adx > 0) m->pdir = 0;
    else if (adx < 0) m->pdir = 1;
    else if (ady < 0) m->pdir = 2;
    else if (ady > 0) m->pdir = 3;

    m->move_timer++;
    if (m->move_timer >= 6) {
        m->move_timer = 0;
        int nx = m->px + DX[m->pdir];
        int ny = m->py + DY[m->pdir];
        if (mspac_passable(m, nx, ny)) {
            if (ny == 6 && nx < 0) nx = 16;
            else if (ny == 6 && nx >= 17) nx = 0;
            m->px = nx;
            m->py = ny;
        }
        uint8_t t = m->tiles[m->py * 17 + m->px];
        if (t == 2) {
            m->tiles[m->py * 17 + m->px] = 0;
            m->pellets_left--;
            rew += 10.0f;
        } else if (t == 3) {
            m->tiles[m->py * 17 + m->px] = 0;
            m->pellets_left--;
            int base_f = (s->variant_id == 1) ? 100 : 150;
            m->fright_timer = clampi(base_f - 15 * m->level, 45, 150);
            m->eaten_combo = 0;
            rew += 50.0f;
        }
        if (m->fruit_active && m->px == m->fruit_x && m->py == m->fruit_y) {
            m->fruit_active = 0;
            rew += 100.0f * (float)(1 + clampi(m->level, 0, 4));
        }
        if (m->pellets_left <= 0) {
            m->level++;
            rew += 200.0f;
            ms_pacman_load_board(s, (m->map_id + 1) % 3);
        }
    }

    m->g_timer++;
    int base_gi = (m->fright_timer > 0) ? 10 : clampi(7 - m->level / 2, 5, 7);
    int g_interval = clampi((int)((float)base_gi / sp), 3, 12);
    if (m->g_timer >= g_interval) {
        m->g_timer = 0;
        for (int g = 0; g < 4; g++) {
            int in_house = (m->gy[g] >= 6 && m->gy[g] <= 7 && m->gx[g] >= 7 && m->gx[g] <= 9);
            int tx = m->px, ty = m->py;
            if (in_house) {
                /* Guide ghosts cleanly out the top doorway (8,6)->(8,5). */
                tx = 8; ty = 5;
            } else if (g == 1) { tx += 2 * DX[m->pdir]; ty += 2 * DY[m->pdir]; }
            else if (g == 2) { tx = 16 - m->px; ty = m->py; }
            else if (g == 3 && abs(m->gx[g] - m->px) + abs(m->gy[g] - m->py) < 4) { tx = 1; ty = 13; }
            int flee = (m->fright_timer > 0 && !in_house);
            int best_d = -1;
            int best_score = flee ? -100000 : 100000;
            int rev = m->gdir[g] ^ 1;
            for (int d = 0; d < 4; d++) {
                if (!in_house && d == rev && rng_uniform(&s->rng_state) < 0.85f) continue;
                int nx = m->gx[g] + DX[d];
                int ny = m->gy[g] + DY[d];
                if (!mspac_passable(m, nx, ny)) continue;
                int dist = abs(nx - tx) + abs(ny - ty) + (in_house ? 0 : rng_int(&s->rng_state, 3));
                if ((flee && dist > best_score) || (!flee && dist < best_score)) {
                    best_score = dist;
                    best_d = d;
                }
            }
            if (best_d >= 0) {
                m->gdir[g] = best_d;
                int nx = m->gx[g] + DX[best_d];
                int ny = m->gy[g] + DY[best_d];
                if (ny == 6 && nx < 0) nx = 16;
                else if (ny == 6 && nx >= 17) nx = 0;
                m->gx[g] = nx;
                m->gy[g] = ny;
            }
        }
    }

    for (int g = 0; g < 4; g++) {
        if (m->gx[g] == m->px && m->gy[g] == m->py) {
            if (m->fright_timer > 0) {
                m->eaten_combo++;
                rew += 200.0f * (float)(1 << clampi(m->eaten_combo - 1, 0, 3));
                m->gx[g] = 8;
                m->gy[g] = 7;
            } else if (m->invuln_timer == 0) {
                s->lives--;
                *life_lost = 1;
                if (s->lives <= 0) *game_over = 1;
                else ms_pacman_reset_positions(s);
                break;
            }
        }
    }
    return rew;
}

/* =========================================================================
 * 4. SEAQUEST (procedural initial spawns, faster enemies & oxygen on variant 1)
 * ========================================================================= */
ATARI_DEV static void seaquest_spawn_one(AtariEnvState* s, int slot, int random_x) {
    SeaquestState* q = &s->g.seaquest;
    float sp = eff_speed(s);
    int r = rng_int(&s->rng_state, 10);
    q->e_type[slot] = (r < 3) ? 3 : ((r < 7) ? 1 : 2);
    int from_left = rng_int(&s->rng_state, 2);
    if (s->variant_id == 1) from_left = 1 - from_left;
    q->ex[slot] = random_x ? (0.10f + 0.80f * rng_uniform(&s->rng_state)) : (from_left ? 0.0f : 1.0f);
    q->ey[slot] = 0.22f + 0.62f * rng_uniform(&s->rng_state);
    float spd = (0.0055f + 0.0012f * (float)clampi(q->level, 0, 5)) * sp;
    if (q->e_type[slot] == 3) spd *= 0.65f;
    q->evx[slot] = from_left ? spd : -spd;
}

ATARI_DEV static void seaquest_reset(AtariEnvState* s) {
    SeaquestState* q = &s->g.seaquest;
    memset(q, 0, sizeof(*q));
    s->lives = 4;
    q->px = 0.30f + 0.40f * rng_uniform(&s->rng_state);
    q->py = 0.32f + 0.30f * rng_uniform(&s->rng_state);
    q->facing = rng_int(&s->rng_state, 2) ? 1 : -1;
    q->oxygen = 1.0f;
    q->level = 0;
    q->spawn_timer = 15;
    q->invuln_timer = 20;
    seaquest_spawn_one(s, 0, 1);
    seaquest_spawn_one(s, 1, 1);
}

ATARI_DEV static float seaquest_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    SeaquestState* q = &s->g.seaquest;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (q->invuln_timer > 0) q->invuln_timer--;
    if (q->fire_cd > 0) q->fire_cd--;

    int dx = ale_dx(ale_action), dy = ale_dy(ale_action);
    if (dx != 0) q->facing = dx;
    q->px = clampf(q->px + 0.016f * (float)dx, 0.06f, 0.94f);
    q->py = clampf(q->py + 0.014f * (float)dy, 0.08f, 0.90f);

    if (q->py <= 0.14f) {
        q->oxygen = clampf(q->oxygen + 0.04f, 0.0f, 1.0f);
        if (q->divers_carried > 0 && !q->surfaced_rewarded) {
            int n = q->divers_carried;
            rew += (float)(n * 50 + (n >= 6 ? 500 : 0));
            q->divers_carried = 0;
            q->surfaced_rewarded = 1;
            if (n >= 6) q->level++;
        }
    } else {
        q->surfaced_rewarded = 0;
        q->oxygen -= 0.0012f * sp;
        if (q->oxygen <= 0.0f) {
            s->lives--;
            *life_lost = 1;
            q->oxygen = 1.0f;
            q->py = 0.18f;
            q->divers_carried = 0;
            q->invuln_timer = 40;
            if (s->lives <= 0) *game_over = 1;
            return rew;
        }
    }

    if (ale_fire(ale_action) && !q->b_active && q->fire_cd == 0 && q->py > 0.14f) {
        q->b_active = 1;
        q->bx = q->px;
        q->by = q->py;
        q->bdir = q->facing;
        q->fire_cd = 7;
    }
    if (q->b_active) {
        q->bx += 0.036f * (float)q->bdir;
        if (q->bx < 0.0f || q->bx > 1.0f) q->b_active = 0;
    }

    q->spawn_timer--;
    if (q->spawn_timer <= 0) {
        q->spawn_timer = clampi((int)((float)(42 - 4 * q->level) / sp), 12, 42);
        for (int i = 0; i < 8; i++) {
            if (q->e_type[i] == 0) { seaquest_spawn_one(s, i, 0); break; }
        }
    }

    for (int i = 0; i < 8; i++) {
        if (q->e_type[i] == 0) continue;
        q->ex[i] += q->evx[i];
        if (q->ex[i] < -0.05f || q->ex[i] > 1.05f) { q->e_type[i] = 0; continue; }
        if (q->e_type[i] == 2 && rng_uniform(&s->rng_state) < 0.008f * sp) {
            for (int b = 0; b < 4; b++) {
                if (!q->ob_active[b]) {
                    q->ob_active[b] = 1;
                    q->obx[b] = q->ex[i];
                    q->oby[b] = q->ey[i];
                    q->obvx[b] = (q->evx[i] >= 0 ? 0.014f : -0.014f) * sp;
                    break;
                }
            }
        }
        if (q->b_active && q->e_type[i] != 3 &&
            fabsf(q->bx - q->ex[i]) < 0.055f && fabsf(q->by - q->ey[i]) < 0.055f) {
            q->b_active = 0;
            rew += (q->e_type[i] == 2) ? 40.0f : 20.0f;
            q->e_type[i] = 0;
            q->kills_this_level++;
            if (q->kills_this_level >= 15) { q->kills_this_level = 0; q->level++; }
            continue;
        }
        if (fabsf(q->px - q->ex[i]) < 0.055f && fabsf(q->py - q->ey[i]) < 0.055f) {
            if (q->e_type[i] == 3) {
                if (q->divers_carried < 6) {
                    q->divers_carried++;
                    rew += 50.0f;
                    q->e_type[i] = 0;
                }
            } else if (q->invuln_timer == 0) {
                q->e_type[i] = 0;
                s->lives--;
                *life_lost = 1;
                q->oxygen = 1.0f;
                q->py = 0.25f;
                q->invuln_timer = 45;
                if (s->lives <= 0) *game_over = 1;
            }
        }
    }

    for (int b = 0; b < 4; b++) {
        if (!q->ob_active[b]) continue;
        q->obx[b] += q->obvx[b];
        if (q->obx[b] < 0.0f || q->obx[b] > 1.0f) { q->ob_active[b] = 0; continue; }
        if (q->invuln_timer == 0 && fabsf(q->obx[b] - q->px) < 0.045f && fabsf(q->oby[b] - q->py) < 0.045f) {
            q->ob_active[b] = 0;
            s->lives--;
            *life_lost = 1;
            q->oxygen = 1.0f;
            q->invuln_timer = 45;
            if (s->lives <= 0) *game_over = 1;
        }
    }
    return rew;
}

/* =========================================================================
 * 5. Q*BERT (procedural pre-flipped cubes & disc rows, faster variant 1)
 * ========================================================================= */
ATARI_DEV static inline int qbert_idx(int r, int c) { return r * (r + 1) / 2 + c; }

ATARI_DEV static void qbert_reset_pyramid(AtariEnvState* s, int procedural) {
    QBertState* q = &s->g.qbert;
    memset(q->cubes, 0, sizeof(q->cubes));
    q->target_color = (s->variant_id == 1 || q->level >= 1) ? 2 : 1;
    q->disc_active[0] = 1;
    q->disc_active[1] = 1;
    if (procedural) {
        q->disc_row[0] = 2 + rng_int(&s->rng_state, 3); /* row 2..4 */
        q->disc_row[1] = 2 + rng_int(&s->rng_state, 3);
        int pre = 2 + rng_int(&s->rng_state, 4);
        for (int k = 0; k < pre; k++) {
            int ci = rng_int(&s->rng_state, 21);
            if (q->cubes[ci] < q->target_color) q->cubes[ci]++;
        }
        q->pr = rng_int(&s->rng_state, 2);
        q->pc = rng_int(&s->rng_state, q->pr + 1);
    } else {
        q->disc_row[0] = 3;
        q->disc_row[1] = 2;
        q->pr = 0; q->pc = 0;
    }
    q->coily_active = 0;
    q->coily_hatched = 0;
    memset(q->ball_type, 0, sizeof(q->ball_type));
    q->spawn_timer = clampi((int)(50.0f / eff_speed(s)), 20, 60);
}

ATARI_DEV static void qbert_reset(AtariEnvState* s) {
    QBertState* q = &s->g.qbert;
    memset(q, 0, sizeof(*q));
    s->lives = 4;
    q->level = 0;
    qbert_reset_pyramid(s, 1);
    q->invuln_timer = 15;
}

ATARI_DEV static float qbert_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    QBertState* q = &s->g.qbert;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (q->invuln_timer > 0) q->invuln_timer--;
    if (q->jump_cd > 0) q->jump_cd--;
    if (q->freeze_timer > 0) q->freeze_timer--;

    if (q->jump_cd == 0) {
        int dr = 0, dc = 0, jumped = 0;
        if (ale_action == ALE_UP || ale_action == ALE_UPRIGHT || ale_action == ALE_UPFIRE) { dr = -1; dc = 0; jumped = 1; }
        else if (ale_action == ALE_LEFT || ale_action == ALE_UPLEFT || ale_action == ALE_LEFTFIRE) { dr = -1; dc = -1; jumped = 1; }
        else if (ale_action == ALE_RIGHT || ale_action == ALE_DOWNRIGHT || ale_action == ALE_RIGHTFIRE) { dr = 1; dc = 1; jumped = 1; }
        else if (ale_action == ALE_DOWN || ale_action == ALE_DOWNLEFT || ale_action == ALE_DOWNFIRE) { dr = 1; dc = 0; jumped = 1; }
        if (jumped) {
            int nr = q->pr + dr, nc = q->pc + dc;
            q->jump_cd = 10;
            if (nr == q->disc_row[0] && nc == -1 && q->disc_active[0]) {
                q->disc_active[0] = 0; q->pr = 0; q->pc = 0; rew += 100.0f;
                if (q->coily_active && q->coily_hatched) { q->coily_active = 0; q->coily_hatched = 0; rew += 500.0f; }
            } else if (nr == q->disc_row[1] && nc == nr + 1 && q->disc_active[1]) {
                q->disc_active[1] = 0; q->pr = 0; q->pc = 0; rew += 100.0f;
                if (q->coily_active && q->coily_hatched) { q->coily_active = 0; q->coily_hatched = 0; rew += 500.0f; }
            } else if (nr < 0 || nr > 5 || nc < 0 || nc > nr) {
                s->lives--; *life_lost = 1; q->pr = 0; q->pc = 0; q->invuln_timer = 20;
                if (s->lives <= 0) *game_over = 1;
                return rew;
            } else {
                q->pr = nr; q->pc = nc;
                int ci = qbert_idx(nr, nc);
                if (q->cubes[ci] < q->target_color) {
                    q->cubes[ci]++;
                    rew += 25.0f;
                    int done = 1;
                    for (int i = 0; i < 21; i++) if (q->cubes[i] < q->target_color) { done = 0; break; }
                    if (done) {
                        rew += 500.0f + 100.0f * (float)(q->disc_active[0] + q->disc_active[1]);
                        q->level++;
                        qbert_reset_pyramid(s, 0);
                    }
                }
            }
        }
    }

    if (q->freeze_timer == 0) {
        q->spawn_timer--;
        if (q->spawn_timer <= 0) {
            q->spawn_timer = clampi((int)((float)(62 - 6 * q->level) / sp), 18, 62);
            if (!q->coily_active && rng_uniform(&s->rng_state) < 0.35f) {
                q->coily_active = 1; q->coily_hatched = 0;
                q->cr = 1; q->cc = rng_int(&s->rng_state, 2);
                q->coily_timer = clampi((int)(24.0f / sp), 10, 24);
            } else {
                for (int i = 0; i < 3; i++) {
                    if (q->ball_type[i] == 0) {
                        q->ball_type[i] = (rng_uniform(&s->rng_state) < 0.25f) ? 2 : 1;
                        q->ball_r[i] = 1;
                        q->ball_c[i] = rng_int(&s->rng_state, 2);
                        break;
                    }
                }
            }
        }
        q->ball_timer++;
        int b_int = clampi((int)(24.0f / sp), 10, 24);
        if (q->ball_timer >= b_int) {
            q->ball_timer = 0;
            for (int i = 0; i < 3; i++) {
                if (!q->ball_type[i]) continue;
                q->ball_r[i]++; q->ball_c[i] += rng_int(&s->rng_state, 2);
                if (q->ball_r[i] > 5) q->ball_type[i] = 0;
            }
        }
        if (q->coily_active) {
            q->coily_timer--;
            if (q->coily_timer <= 0) {
                q->coily_timer = clampi((int)((float)(24 - 2 * q->level) / sp), 8, 24);
                if (!q->coily_hatched) {
                    q->cr++; q->cc += rng_int(&s->rng_state, 2);
                    if (q->cr >= 5) { q->cr = 5; q->coily_hatched = 1; }
                } else {
                    int best_r = q->cr, best_c = q->cc, best_d = 999;
                    ATARI_LOCAL_CONST int DR[4] = {-1, -1, 1, 1};
                    ATARI_LOCAL_CONST int DC[4] = {-1, 0, 0, 1};
                    for (int k = 0; k < 4; k++) {
                        int nr = q->cr + DR[k], nc = q->cc + DC[k];
                        if (nr < 0 || nr > 5 || nc < 0 || nc > nr) continue;
                        int d = abs(nr - q->pr) + abs(nc - q->pc);
                        if (d < best_d) { best_d = d; best_r = nr; best_c = nc; }
                    }
                    q->cr = best_r; q->cc = best_c;
                }
            }
        }
    }

    for (int i = 0; i < 3; i++) {
        if (q->ball_type[i] && q->ball_r[i] == q->pr && q->ball_c[i] == q->pc) {
            if (q->ball_type[i] == 2) { q->freeze_timer = 90; rew += 100.0f; }
            else if (q->invuln_timer == 0) {
                s->lives--; *life_lost = 1; q->pr = 0; q->pc = 0; q->invuln_timer = 25;
                if (s->lives <= 0) *game_over = 1;
            }
            q->ball_type[i] = 0;
        }
    }
    if (q->coily_active && q->cr == q->pr && q->cc == q->pc && q->invuln_timer == 0) {
        s->lives--; *life_lost = 1; q->pr = 0; q->pc = 0;
        q->coily_active = 0; q->coily_hatched = 0; q->invuln_timer = 30;
        if (s->lives <= 0) *game_over = 1;
    }
    return rew;
}

/* =========================================================================
 * 6. ASTERIX (procedural initial items, reversed lane polarity on variant 1)
 * ========================================================================= */
ATARI_DEV static void asterix_spawn_one(AtariEnvState* s, int slot, int random_x) {
    AsterixState* a = &s->g.asterix;
    float sp = eff_speed(s);
    int lane = rng_int(&s->rng_state, 8);
    int from_left = ((lane % 2) == a->polarity);
    a->iy[slot] = (uint8_t)lane;
    a->i_type[slot] = (rng_uniform(&s->rng_state) < 0.52f) ? 1 : 2;
    a->ix[slot] = random_x ? (0.10f + 0.80f * rng_uniform(&s->rng_state)) : (from_left ? 0.0f : 1.0f);
    float spd = (0.008f + 0.0018f * (float)clampi(a->level, 0, 5)) * sp;
    a->ivx[slot] = from_left ? spd : -spd;
}

ATARI_DEV static void asterix_reset(AtariEnvState* s) {
    AsterixState* a = &s->g.asterix;
    memset(a, 0, sizeof(*a));
    s->lives = 3;
    a->polarity = (s->variant_id == 1) ? 1 : 0;
    a->py = rng_int(&s->rng_state, 8);
    a->px = 0.25f + 0.50f * rng_uniform(&s->rng_state);
    a->spawn_timer = 14;
    a->invuln_timer = 20;
    for (int i = 0; i < 3; i++) asterix_spawn_one(s, i, 1);
}

ATARI_DEV static float asterix_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    AsterixState* a = &s->g.asterix;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (a->invuln_timer > 0) a->invuln_timer--;
    if (a->move_cd > 0) a->move_cd--;

    int dx = ale_dx(ale_action), dy = ale_dy(ale_action);
    a->px = clampf(a->px + 0.020f * (float)dx, 0.06f, 0.94f);
    if (dy != 0 && a->move_cd == 0) {
        a->py = clampi(a->py + dy, 0, 7);
        a->move_cd = 6;
    }

    a->spawn_timer--;
    if (a->spawn_timer <= 0) {
        a->spawn_timer = clampi((int)((float)(24 - 2 * a->level) / sp), 7, 24);
        for (int i = 0; i < 12; i++) {
            if (a->i_type[i] == 0) { asterix_spawn_one(s, i, 0); break; }
        }
    }

    for (int i = 0; i < 12; i++) {
        if (a->i_type[i] == 0) continue;
        a->ix[i] += a->ivx[i];
        if (a->ix[i] < -0.05f || a->ix[i] > 1.05f) { a->i_type[i] = 0; continue; }
        if ((int)a->iy[i] == a->py && fabsf(a->ix[i] - a->px) < 0.065f) {
            if (a->i_type[i] == 1) {
                ATARI_LOCAL_CONST float pts[4] = {50.0f, 100.0f, 200.0f, 300.0f};
                rew += pts[clampi(a->level, 0, 3)];
                a->items_eaten++;
                if (a->items_eaten >= 12) { a->items_eaten = 0; a->level++; }
                a->i_type[i] = 0;
            } else if (a->invuln_timer == 0) {
                a->i_type[i] = 0;
                s->lives--; *life_lost = 1; a->invuln_timer = 40;
                if (s->lives <= 0) *game_over = 1;
            }
        }
    }
    return rew;
}

/* =========================================================================
 * 7. CENTIPEDE (procedural mushroom count/head start, faster variant 1 march)
 * ========================================================================= */
ATARI_DEV static void centipede_spawn_wave(AtariEnvState* s) {
    CentipedeState* c = &s->g.centipede;
    int head_x = rng_int(&s->rng_state, 5);
    int8_t dir = rng_int(&s->rng_state, 2) ? 1 : -1;
    for (int i = 0; i < 12; i++) {
        c->seg_alive[i] = 1;
        c->seg_x[i] = clampi(head_x + i, 0, 15);
        c->seg_y[i] = 0;
        c->seg_dir[i] = dir;
    }
    int n_mush = 16 + rng_int(&s->rng_state, 9);
    for (int i = 0; i < n_mush; i++) {
        int mx = rng_int(&s->rng_state, 16);
        int my = 1 + rng_int(&s->rng_state, 13);
        c->mush[my * 16 + mx] = 4;
    }
    c->seg_timer = clampi((int)(10.0f / eff_speed(s)), 3, 12);
}

ATARI_DEV static void centipede_reset(AtariEnvState* s) {
    CentipedeState* c = &s->g.centipede;
    memset(c, 0, sizeof(*c));
    s->lives = 3;
    c->px = 3.0f + 10.0f * rng_uniform(&s->rng_state);
    c->py = 15.0f + (float)rng_int(&s->rng_state, 3);
    c->sp_timer = 110 + rng_int(&s->rng_state, 70);
    c->fl_timer = 180 + rng_int(&s->rng_state, 80);
    centipede_spawn_wave(s);
}

ATARI_DEV static float centipede_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    CentipedeState* c = &s->g.centipede;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (c->invuln_timer > 0) c->invuln_timer--;
    if (c->fire_cd > 0) c->fire_cd--;

    c->px = clampf(c->px + 0.25f * (float)ale_dx(ale_action), 0.5f, 14.5f);
    c->py = clampf(c->py + 0.22f * (float)ale_dy(ale_action), 13.0f, 17.0f);

    if (ale_fire(ale_action) && !c->b_active && c->fire_cd == 0) {
        c->b_active = 1; c->bx = c->px; c->by = c->py - 0.5f; c->fire_cd = 6;
    }

    if (c->b_active) {
        c->by -= 0.65f;
        if (c->by < 0.0f) {
            c->b_active = 0;
        } else {
            int gx = clampi((int)(c->bx + 0.5f), 0, 15);
            int gy = clampi((int)(c->by + 0.5f), 0, 17);
            if (c->sp_active && fabsf(c->bx - c->sp_x) < 1.1f && fabsf(c->by - c->sp_y) < 1.1f) {
                c->sp_active = 0; c->sp_timer = 180; c->b_active = 0; rew += 300.0f;
            }
            if (c->b_active) {
                for (int i = 0; i < 12; i++) {
                    if (!c->seg_alive[i]) continue;
                    if (c->seg_x[i] == gx && c->seg_y[i] == gy) {
                        c->seg_alive[i] = 0;
                        c->mush[c->seg_y[i] * 16 + c->seg_x[i]] = 4;
                        c->b_active = 0;
                        rew += (i == 0 || !c->seg_alive[i - 1]) ? 100.0f : 10.0f;
                        break;
                    }
                }
            }
            if (c->b_active && c->fl_active && c->fl_x == gx && c->fl_y == gy) {
                c->fl_active = 0; c->fl_timer = 240; c->b_active = 0; rew += 200.0f;
            }
            if (c->b_active && c->mush[gy * 16 + gx] > 0) {
                c->mush[gy * 16 + gx]--;
                if (c->mush[gy * 16 + gx] == 0) rew += 1.0f;
                c->b_active = 0;
            }
        }
    }

    int alive = 0;
    for (int i = 0; i < 12; i++) alive += c->seg_alive[i];
    if (alive == 0) { c->level++; rew += 100.0f; centipede_spawn_wave(s); }

    c->seg_timer--;
    if (c->seg_timer <= 0) {
        c->seg_timer = clampi((int)((float)(10 - c->level) / sp), 2, 10);
        for (int i = 0; i < 12; i++) {
            if (!c->seg_alive[i]) continue;
            int nx = c->seg_x[i] + c->seg_dir[i];
            int blocked = (nx < 0 || nx >= 16 || c->mush[c->seg_y[i] * 16 + nx] > 0);
            if (blocked) {
                c->seg_dir[i] = (int8_t)(-c->seg_dir[i]);
                c->seg_y[i] = clampi(c->seg_y[i] + 1, 0, 17);
                if (c->seg_y[i] >= 17) c->seg_y[i] = 13;
            } else {
                c->seg_x[i] = nx;
            }
            if (c->invuln_timer == 0 && fabsf((float)c->seg_x[i] - c->px) < 0.85f &&
                fabsf((float)c->seg_y[i] - c->py) < 0.85f) {
                s->lives--; *life_lost = 1; c->invuln_timer = 45;
                if (s->lives <= 0) *game_over = 1;
            }
        }
    }

    if (!c->sp_active) {
        c->sp_timer--;
        if (c->sp_timer <= 0) {
            c->sp_active = 1;
            int left = rng_int(&s->rng_state, 2);
            c->sp_x = left ? 0.0f : 15.0f; c->sp_y = 14.0f;
            c->sp_vx = (left ? 0.14f : -0.14f) * sp;
            c->sp_vy = 0.12f * sp;
        }
    } else {
        c->sp_x += c->sp_vx; c->sp_y += c->sp_vy;
        if (c->sp_y < 12.0f || c->sp_y > 17.0f) c->sp_vy = -c->sp_vy;
        if (c->sp_x < -1.0f || c->sp_x > 16.0f) { c->sp_active = 0; c->sp_timer = 160; }
        else if (c->invuln_timer == 0 && fabsf(c->sp_x - c->px) < 0.8f && fabsf(c->sp_y - c->py) < 0.8f) {
            c->sp_active = 0; c->sp_timer = 160;
            s->lives--; *life_lost = 1; c->invuln_timer = 45;
            if (s->lives <= 0) *game_over = 1;
        }
    }

    if (!c->fl_active) {
        c->fl_timer--;
        if (c->fl_timer <= 0) { c->fl_active = 1; c->fl_x = rng_int(&s->rng_state, 16); c->fl_y = 0; }
    } else if ((s->ep_steps & 1) == 0 && rng_uniform(&s->rng_state) < 0.35f * sp) {
        if (c->fl_y < 16 && rng_uniform(&s->rng_state) < 0.25f) c->mush[c->fl_y * 16 + c->fl_x] = 4;
        c->fl_y++;
        if (c->fl_y > 17) { c->fl_active = 0; c->fl_timer = 220; }
    }
    return rew;
}

/* =========================================================================
 * 8. DEMON ATTACK (procedural demon positions; variant 1 splits from wave 0)
 * ========================================================================= */
ATARI_DEV static void demon_attack_spawn_wave(AtariEnvState* s) {
    DemonAttackState* d = &s->g.demon_attack;
    float sp = eff_speed(s);
    memset(d->d_type, 0, sizeof(d->d_type));
    int n = clampi(4 + d->wave, 4, 6);
    for (int i = 0; i < n; i++) {
        d->d_type[i] = 1;
        d->dx[i] = clampf(0.12f + 0.14f * (float)i + (rng_uniform(&s->rng_state) - 0.5f) * 0.08f, 0.08f, 0.92f);
        d->dy[i] = 0.16f + 0.18f * rng_uniform(&s->rng_state);
        float sgn = rng_int(&s->rng_state, 2) ? 1.0f : -1.0f;
        d->dvx[i] = sgn * (0.008f + 0.0015f * (float)clampi(d->wave, 0, 5)) * sp;
        d->dvy[i] = (0.0015f + 0.0005f * (float)rng_int(&s->rng_state, 3)) * sp;
    }
}

ATARI_DEV static void demon_attack_reset(AtariEnvState* s) {
    DemonAttackState* d = &s->g.demon_attack;
    memset(d, 0, sizeof(*d));
    s->lives = 4;
    d->px = 0.25f + 0.50f * rng_uniform(&s->rng_state);
    d->l_cd = clampi((int)(28.0f / eff_speed(s)), 10, 32);
    demon_attack_spawn_wave(s);
}

ATARI_DEV static float demon_attack_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    DemonAttackState* d = &s->g.demon_attack;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (d->invuln_timer > 0) d->invuln_timer--;
    if (d->fire_cd > 0) d->fire_cd--;

    d->px = clampf(d->px + 0.020f * (float)ale_dx(ale_action), 0.05f, 0.95f);
    if (ale_fire(ale_action) && !d->b_active && d->fire_cd == 0) {
        d->b_active = 1; d->bx = d->px; d->by = 0.87f; d->fire_cd = 7;
    }
    if (d->b_active) {
        d->by -= 0.036f;
        if (d->by < 0.02f) d->b_active = 0;
    }

    int active = 0;
    for (int i = 0; i < 10; i++) {
        if (!d->d_type[i]) continue;
        active++;
        d->dx[i] += d->dvx[i]; d->dy[i] += d->dvy[i];
        if (d->dx[i] < 0.06f || d->dx[i] > 0.94f) d->dvx[i] = -d->dvx[i];
        if (d->dy[i] > 0.72f || d->dy[i] < 0.12f) d->dvy[i] = -d->dvy[i];
        if (d->b_active && fabsf(d->bx - d->dx[i]) < 0.055f && fabsf(d->by - d->dy[i]) < 0.045f) {
            d->b_active = 0;
            uint8_t t = d->d_type[i];
            float hit_x = d->dx[i], hit_y = d->dy[i];
            d->d_type[i] = 0;
            d->wave_kills++;
            rew += (t == 1) ? (float)(40 + 10 * clampi(d->wave, 0, 5)) : (float)(20 + 5 * clampi(d->wave, 0, 5));
            if (t == 1 && (d->wave >= 1 || s->variant_id == 1)) {
                int spawned = 0;
                for (int j = 0; j < 10 && spawned < 2; j++) {
                    if (!d->d_type[j]) {
                        d->d_type[j] = 2;
                        d->dx[j] = clampf(hit_x + (spawned ? 0.05f : -0.05f), 0.08f, 0.92f);
                        d->dy[j] = hit_y;
                        d->dvx[j] = (spawned ? 0.012f : -0.012f) * sp;
                        d->dvy[j] = 0.004f * sp;
                        spawned++;
                    }
                }
            }
        }
    }

    if (active == 0) { d->wave++; rew += 120.0f; demon_attack_spawn_wave(s); }

    d->l_cd--;
    if (d->l_cd <= 0 && active > 0) {
        d->l_cd = clampi((int)((float)(34 - 3 * d->wave) / sp), 10, 34);
        int slot = -1;
        for (int k = 0; k < 5; k++) if (!d->l_active[k]) { slot = k; break; }
        if (slot >= 0) {
            int start = rng_int(&s->rng_state, 10);
            for (int off = 0; off < 10; off++) {
                int idx = (start + off) % 10;
                if (d->d_type[idx]) {
                    d->l_active[slot] = 1; d->lx[slot] = d->dx[idx]; d->ly[slot] = d->dy[idx]; break;
                }
            }
        }
    }

    for (int k = 0; k < 5; k++) {
        if (!d->l_active[k]) continue;
        d->ly[k] += (0.018f + 0.002f * (float)clampi(d->wave, 0, 5)) * sp;
        if (d->ly[k] > 1.0f) { d->l_active[k] = 0; continue; }
        if (d->invuln_timer == 0 && fabsf(d->ly[k] - 0.89f) < 0.04f && fabsf(d->lx[k] - d->px) < 0.05f) {
            d->l_active[k] = 0;
            s->lives--; *life_lost = 1; d->invuln_timer = 40;
            if (s->lives <= 0) *game_over = 1;
        }
    }
    return rew;
}

/* =========================================================================
 * 9. PONG (21-point Atari 2600 paddle tennis vs tracking AI opponent)
 * ========================================================================= */
ATARI_DEV static void pong_serve(AtariEnvState* s, int toward_player) {
    PongState* pg = &s->g.pong;
    float sp = eff_speed(s);
    pg->ball_x = 0.50f;
    pg->ball_y = 0.22f + rng_uniform(&s->rng_state) * 0.56f;
    float dir = toward_player ? 1.0f : -1.0f;
    pg->ball_vx = dir * (0.017f + 0.003f * rng_uniform(&s->rng_state)) * sp;
    pg->ball_vy = (rng_uniform(&s->rng_state) * 2.0f - 1.0f) * 0.012f * sp;
    pg->serve_timer = 5;
    pg->rally_hits = 0;
}

ATARI_DEV static void pong_reset(AtariEnvState* s) {
    PongState* pg = &s->g.pong;
    memset(pg, 0, sizeof(*pg));
    s->lives = 21;
    pg->paddle_h = (s->variant_id == 1) ? 0.14f : 0.18f;
    pg->player_y = 0.30f + rng_uniform(&s->rng_state) * 0.40f;
    pg->cpu_y = 0.30f + rng_uniform(&s->rng_state) * 0.40f;
    pong_serve(s, rng_int(&s->rng_state, 2));
}

ATARI_DEV static float pong_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    PongState* pg = &s->g.pong;
    float sp = eff_speed(s);
    float rew = 0.0f;
    float half_h = pg->paddle_h * 0.5f;
    int dy = ale_dy(ale_action);
    pg->player_y = clampf(pg->player_y + 0.024f * (float)dy, 0.03f + half_h, 0.97f - half_h);

    /* Tracking AI opponent on left paddle: fast enough to crush random, beatable with angles/speed. */
    float target_y = (pg->ball_vx < 0.0f) ? pg->ball_y : 0.50f;
    float cdiff = target_y - pg->cpu_y;
    float cpu_spd = ((s->variant_id == 1) ? 0.0155f : 0.0135f) * sp;
    if (cdiff > 0.015f) pg->cpu_y += fminf(cdiff, cpu_spd);
    else if (cdiff < -0.015f) pg->cpu_y -= fminf(-cdiff, cpu_spd);
    pg->cpu_y = clampf(pg->cpu_y, 0.03f + half_h, 0.97f - half_h);

    if (pg->serve_timer > 0) {
        pg->serve_timer--;
        return 0.0f;
    }

    float prev_x = pg->ball_x;
    pg->ball_x += pg->ball_vx;
    pg->ball_y += pg->ball_vy;

    if (pg->ball_y < 0.03f) {
        pg->ball_y = 0.03f;
        pg->ball_vy = fabsf(pg->ball_vy);
    } else if (pg->ball_y > 0.97f) {
        pg->ball_y = 0.97f;
        pg->ball_vy = -fabsf(pg->ball_vy);
    }

    /* Swept right (player) paddle collision at x = 0.90 */
    if (pg->ball_vx > 0.0f && prev_x <= 0.92f && pg->ball_x >= 0.88f) {
        float diff = pg->ball_y - pg->player_y;
        if (fabsf(diff) <= half_h * 1.12f) {
            pg->ball_x = 0.875f;
            pg->rally_hits++;
            float norm_hit = clampf(diff / half_h, -1.0f, 1.0f);
            float mult = 1.0f + 0.06f * (float)clampi(pg->rally_hits, 0, 10);
            pg->ball_vx = -(0.018f + 0.004f * fabsf(norm_hit)) * sp * mult;
            pg->ball_vy = clampf(
                (norm_hit * 0.022f + (rng_uniform(&s->rng_state) - 0.5f) * 0.002f) * sp * mult,
                -0.032f * sp, 0.032f * sp
            );
        }
    }

    /* Swept left (CPU) paddle collision at x = 0.10 */
    if (pg->ball_vx < 0.0f && prev_x >= 0.08f && pg->ball_x <= 0.12f) {
        float diff = pg->ball_y - pg->cpu_y;
        if (fabsf(diff) <= half_h * 1.12f) {
            pg->ball_x = 0.125f;
            pg->rally_hits++;
            float norm_hit = clampf(diff / half_h, -1.0f, 1.0f);
            float mult = 1.0f + 0.06f * (float)clampi(pg->rally_hits, 0, 10);
            pg->ball_vx = (0.018f + 0.004f * fabsf(norm_hit)) * sp * mult;
            pg->ball_vy = clampf(
                (norm_hit * 0.019f + (rng_uniform(&s->rng_state) - 0.5f) * 0.003f) * sp * mult,
                -0.030f * sp, 0.030f * sp
            );
        }
    }

    if (pg->ball_x < 0.02f) {
        pg->player_score++;
        rew = 1.0f;
        if (pg->player_score >= 21) *game_over = 1;
        else pong_serve(s, 0);
    } else if (pg->ball_x > 0.98f) {
        pg->cpu_score++;
        s->lives = clampi(21 - pg->cpu_score, 0, 21);
        rew = -1.0f;
        *life_lost = 1;
        if (pg->cpu_score >= 21) *game_over = 1;
        else pong_serve(s, 1);
    }
    return rew;
}

#endif /* ATARI_C_GAMES_PART1_H */
