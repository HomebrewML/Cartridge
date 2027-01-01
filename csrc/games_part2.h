/*
 * games_part2.h — Upgraded procedural Atari-in-C games (9..16):
 *   berzerk, bank_heist, amidar, beam_rider,
 *   gopher, kangaroo, road_runner, yars_revenge
 */

#ifndef ATARI_C_GAMES_PART2_H
#define ATARI_C_GAMES_PART2_H

#include "atari_c.h"

/* =========================================================================
 * 10. BERZERK (procedural pillars & robot spawns, faster variant 1 & earlier Otto)
 * ========================================================================= */
ATARI_DEV static void berzerk_build_room(AtariEnvState* s) {
    BerzerkState* b = &s->g.berzerk;
    float sp = eff_speed(s);
    memset(b->walls, 0, sizeof(b->walls));
    for (int x = 0; x < 11; x++) { b->walls[x] = 1; b->walls[8 * 11 + x] = 1; }
    for (int y = 0; y < 9; y++) { b->walls[y * 11] = 1; b->walls[y * 11 + 10] = 1; }
    b->walls[4] = 0; b->walls[5] = 0; b->walls[6] = 0;
    b->walls[8 * 11 + 4] = 0; b->walls[8 * 11 + 5] = 0; b->walls[8 * 11 + 6] = 0;
    b->walls[4 * 11] = 0; b->walls[4 * 11 + 10] = 0;
    b->exit_dir = rng_int(&s->rng_state, 4);

    int n_pil = 4 + rng_int(&s->rng_state, 4);
    for (int k = 0; k < n_pil; k++) {
        int wx = 2 + rng_int(&s->rng_state, 7);
        int wy = 2 + rng_int(&s->rng_state, 5);
        if ((abs(wx - 5) <= 1 && abs(wy - 4) <= 1) || (wx <= 2 && wy == 4)) continue;
        b->walls[wy * 11 + wx] = 1;
    }

    b->px = 1.5f;
    b->py = 3.0f + 2.0f * rng_uniform(&s->rng_state);
    b->pdir_x = 1; b->pdir_y = 0;
    b->pb_active = 0;
    memset(b->rb_active, 0, sizeof(b->rb_active));
    b->otto_active = 0;
    int base_otto = (s->variant_id == 1) ? 200 : 360;
    b->otto_timer = clampi((int)((float)(base_otto - 20 * b->room) / sp), 90, 360);
    int n_rob = clampi(4 + (b->room % 3), 4, 6);
    b->robots_left = n_rob;
    memset(b->r_alive, 0, sizeof(b->r_alive));
    for (int i = 0; i < n_rob; i++) {
        int rx = 3 + rng_int(&s->rng_state, 6);
        int ry = 1 + rng_int(&s->rng_state, 7);
        if (b->walls[ry * 11 + rx]) { rx = 7; ry = 1 + (i % 6); }
        b->rx[i] = (float)rx; b->ry[i] = (float)ry;
        b->r_alive[i] = 1;
        b->r_fire_cd[i] = clampi((int)((float)(45 + rng_int(&s->rng_state, 70)) / sp), 20, 115);
    }
    b->invuln_timer = 20;
}

ATARI_DEV static void berzerk_reset(AtariEnvState* s) {
    BerzerkState* b = &s->g.berzerk;
    memset(b, 0, sizeof(*b));
    s->lives = 3;
    b->room = 0;
    berzerk_build_room(s);
}

ATARI_DEV static float berzerk_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    BerzerkState* b = &s->g.berzerk;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (b->invuln_timer > 0) b->invuln_timer--;
    if (b->fire_cd > 0) b->fire_cd--;

    int dx = ale_dx(ale_action), dy = ale_dy(ale_action);
    if (dx != 0 || dy != 0) { b->pdir_x = dx; b->pdir_y = dy; }
    b->px += 0.14f * (float)dx;
    b->py += 0.14f * (float)dy;

    if (b->px < 0.2f || b->px > 9.8f || b->py < 0.2f || b->py > 7.8f) {
        b->room++;
        if (b->robots_left == 0) rew += 150.0f;
        berzerk_build_room(s);
        return rew;
    }

    int gx = clampi((int)(b->px + 0.5f), 0, 10);
    int gy = clampi((int)(b->py + 0.5f), 0, 8);
    if (b->walls[gy * 11 + gx]) {
        if (b->invuln_timer == 0) {
            s->lives--; *life_lost = 1;
            if (s->lives <= 0) *game_over = 1;
            else berzerk_build_room(s);
            return rew;
        }
        b->px -= 0.14f * (float)dx;
        b->py -= 0.14f * (float)dy;
    }

    if (ale_fire(ale_action) && !b->pb_active && b->fire_cd == 0) {
        b->pb_active = 1; b->pbx = b->px; b->pby = b->py;
        b->pbvx = 0.34f * (float)b->pdir_x; b->pbvy = 0.34f * (float)b->pdir_y;
        b->fire_cd = 10;
    }
    if (b->pb_active) {
        b->pbx += b->pbvx; b->pby += b->pbvy;
        int bx = (int)(b->pbx + 0.5f), by = (int)(b->pby + 0.5f);
        if (bx < 0 || bx > 10 || by < 0 || by > 8 || b->walls[by * 11 + bx]) b->pb_active = 0;
        else {
            for (int i = 0; i < 6; i++) {
                if (!b->r_alive[i]) continue;
                if (fabsf(b->pbx - b->rx[i]) < 0.65f && fabsf(b->pby - b->ry[i]) < 0.65f) {
                    b->r_alive[i] = 0; b->robots_left--; b->pb_active = 0; rew += 50.0f; break;
                }
            }
        }
    }

    float rspd = (0.025f + 0.004f * (float)clampi(b->room, 0, 6)) * sp;
    for (int i = 0; i < 6; i++) {
        if (!b->r_alive[i]) continue;
        float vx = (b->px > b->rx[i]) ? rspd : ((b->px < b->rx[i]) ? -rspd : 0.0f);
        float vy = (b->py > b->ry[i]) ? rspd : ((b->py < b->ry[i]) ? -rspd : 0.0f);
        float nx = b->rx[i] + vx, ny = b->ry[i] + vy;
        int wx = clampi((int)(nx + 0.5f), 0, 10), wy = clampi((int)(ny + 0.5f), 0, 8);
        if (b->walls[wy * 11 + wx]) { b->r_alive[i] = 0; b->robots_left--; rew += 50.0f; continue; }
        b->rx[i] = nx; b->ry[i] = ny;
        if (b->invuln_timer == 0 && fabsf(b->rx[i] - b->px) < 0.55f && fabsf(b->ry[i] - b->py) < 0.55f) {
            s->lives--; *life_lost = 1;
            if (s->lives <= 0) *game_over = 1;
            else berzerk_build_room(s);
            return rew;
        }
        b->r_fire_cd[i]--;
        if (b->r_fire_cd[i] <= 0) {
            b->r_fire_cd[i] = clampi((int)((float)(80 - 6 * b->room + rng_int(&s->rng_state, 40)) / sp), 25, 120);
            for (int k = 0; k < 4; k++) {
                if (!b->rb_active[k]) {
                    float ddx = b->px - b->rx[i], ddy = b->py - b->ry[i];
                    float len = sqrtf(ddx * ddx + ddy * ddy) + 1e-5f;
                    b->rb_active[k] = 1; b->rbx[k] = b->rx[i]; b->rby[k] = b->ry[i];
                    b->rbvx[k] = 0.14f * sp * (ddx / len); b->rbvy[k] = 0.14f * sp * (ddy / len);
                    break;
                }
            }
        }
    }

    for (int k = 0; k < 4; k++) {
        if (!b->rb_active[k]) continue;
        b->rbx[k] += b->rbvx[k]; b->rby[k] += b->rbvy[k];
        int bx = (int)(b->rbx[k] + 0.5f), by = (int)(b->rby[k] + 0.5f);
        if (bx < 0 || bx > 10 || by < 0 || by > 8 || b->walls[by * 11 + bx]) { b->rb_active[k] = 0; continue; }
        if (b->invuln_timer == 0 && fabsf(b->rbx[k] - b->px) < 0.45f && fabsf(b->rby[k] - b->py) < 0.45f) {
            b->rb_active[k] = 0; s->lives--; *life_lost = 1;
            if (s->lives <= 0) *game_over = 1;
            else berzerk_build_room(s);
            return rew;
        }
    }

    if (!b->otto_active) {
        b->otto_timer--;
        if (b->otto_timer <= 0) { b->otto_active = 1; b->otto_x = 1.0f; b->otto_y = 4.0f; }
    } else {
        float ddx = b->px - b->otto_x, ddy = b->py - b->otto_y;
        float len = sqrtf(ddx * ddx + ddy * ddy) + 1e-5f;
        float ospd = (0.06f + 0.008f * (float)clampi(b->room, 0, 5)) * sp;
        b->otto_x += ospd * (ddx / len); b->otto_y += ospd * (ddy / len);
        if (b->invuln_timer == 0 && fabsf(b->otto_x - b->px) < 0.5f && fabsf(b->otto_y - b->py) < 0.5f) {
            s->lives--; *life_lost = 1;
            if (s->lives <= 0) *game_over = 1;
            else berzerk_build_room(s);
        }
    }
    return rew;
}

/* =========================================================================
 * 11. BANK HEIST (2 procedural wrapping maps, faster police/fuel on variant 1)
 * ========================================================================= */
ATARI_CONST char BANK_MAPS[2][10][13] = {
    {
        "####  ######",
        "#....#.....#",
        "#.####.###.#",
        " .......... ",
        "#.#.####.#.#",
        "#.#......#.#",
        " .#.####.#. ",
        "#.#......#.#",
        "#..........#",
        "####  ######",
    },
    {
        "#####  #####",
        "#....##....#",
        "#.##....##.#",
        " ...####... ",
        "#.#......#.#",
        "#...####...#",
        " .#......#. ",
        "#.###..###.#",
        "#..........#",
        "#####  #####",
    },
};

ATARI_DEV static void bank_heist_spawn_banks(AtariEnvState* s) {
    BankHeistState* b = &s->g.bank_heist;
    for (int i = 0; i < 3; i++) {
        for (int tries = 0; tries < 40; tries++) {
            int x = rng_int(&s->rng_state, 12), y = rng_int(&s->rng_state, 10);
            if (b->walls[y * 12 + x] == 0 && (x != b->px || y != b->py)) {
                b->bx[i] = x; b->by[i] = y; b->b_active[i] = 1; break;
            }
        }
    }
}

ATARI_DEV static void bank_heist_reset(AtariEnvState* s) {
    BankHeistState* b = &s->g.bank_heist;
    memset(b, 0, sizeof(*b));
    s->lives = 3;
    b->map_id = rng_int(&s->rng_state, 2);
    for (int r = 0; r < 10; r++)
        for (int c = 0; c < 12; c++)
            b->walls[r * 12 + c] = (BANK_MAPS[b->map_id][r][c] == '#') ? 1 : 0;
    b->px = 5; b->py = 5;
    if (b->walls[b->py * 12 + b->px]) { b->px = 4; b->py = 8; }
    b->pdir = rng_int(&s->rng_state, 4);
    b->max_fuel = (s->variant_id == 1) ? 420 : 550;
    b->fuel = b->max_fuel;
    b->city = 0;
    bank_heist_spawn_banks(s);
    b->cx[0] = 1 + rng_int(&s->rng_state, 3);
    b->cy[0] = 1;
    if (b->walls[b->cy[0] * 12 + b->cx[0]]) { b->cx[0] = 1; b->cy[0] = 1; }
    b->c_active[0] = 1;
    b->invuln_timer = 20;
}

ATARI_DEV static float bank_heist_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    ATARI_LOCAL_CONST int DX[4] = {1, -1, 0, 0};
    ATARI_LOCAL_CONST int DY[4] = {0, 0, -1, 1};
    BankHeistState* b = &s->g.bank_heist;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (b->invuln_timer > 0) b->invuln_timer--;
    if (b->move_cd > 0) b->move_cd--;

    b->fuel -= (sp > 1.15f) ? 2 : 1;
    if (b->fuel <= 0) {
        s->lives--; *life_lost = 1; b->fuel = b->max_fuel; b->invuln_timer = 30;
        if (s->lives <= 0) *game_over = 1;
        return rew;
    }

    int adx = ale_dx(ale_action), ady = ale_dy(ale_action);
    if (adx > 0) b->pdir = 0;
    else if (adx < 0) b->pdir = 1;
    else if (ady < 0) b->pdir = 2;
    else if (ady > 0) b->pdir = 3;

    if ((adx != 0 || ady != 0) && b->move_cd == 0) {
        int nx = (b->px + DX[b->pdir] + 12) % 12;
        int ny = (b->py + DY[b->pdir] + 10) % 10;
        if (!b->walls[ny * 12 + nx]) { b->px = nx; b->py = ny; b->move_cd = 6; }
    }

    if (ale_fire(ale_action) && !b->dyn_active) {
        b->dyn_active = 1; b->dyn_x = b->px; b->dyn_y = b->py; b->dyn_timer = 45;
    }
    if (b->dyn_active) {
        b->dyn_timer--;
        for (int i = 0; i < 3; i++) {
            if (b->c_active[i] && abs(b->cx[i] - b->dyn_x) <= 1 && abs(b->cy[i] - b->dyn_y) <= 1) {
                b->c_active[i] = 0; rew += 200.0f;
            }
        }
        if (b->dyn_timer <= 0) b->dyn_active = 0;
    }

    int banks_left = 0;
    for (int i = 0; i < 3; i++) {
        if (!b->b_active[i]) continue;
        if (b->px == b->bx[i] && b->py == b->by[i]) {
            b->b_active[i] = 0; b->banks_robbed++;
            b->fuel = clampi(b->fuel + 180, 0, b->max_fuel);
            rew += 100.0f * (float)(1 + clampi(b->city, 0, 4));
            for (int c = 0; c < 3; c++) {
                if (!b->c_active[c]) {
                    b->c_active[c] = 1;
                    b->cx[c] = (b->bx[i] + 5) % 12; b->cy[c] = (b->by[i] + 4) % 10;
                    if (b->walls[b->cy[c] * 12 + b->cx[c]]) { b->cx[c] = 1; b->cy[c] = 1; }
                    break;
                }
            }
        } else banks_left++;
    }
    if (banks_left == 0) { b->city++; rew += 300.0f; bank_heist_spawn_banks(s); }

    b->c_cd++;
    int c_int = clampi((int)((float)(11 - b->city) / sp), 4, 11);
    if (b->c_cd >= c_int) {
        b->c_cd = 0;
        for (int c = 0; c < 3; c++) {
            if (!b->c_active[c]) continue;
            int best_x = b->cx[c], best_y = b->cy[c], best_d = 999;
            for (int d = 0; d < 4; d++) {
                int nx = (b->cx[c] + DX[d] + 12) % 12;
                int ny = (b->cy[c] + DY[d] + 10) % 10;
                if (b->walls[ny * 12 + nx]) continue;
                int dist = abs(nx - b->px) + abs(ny - b->py) + rng_int(&s->rng_state, 2);
                if (dist < best_d) { best_d = dist; best_x = nx; best_y = ny; }
            }
            b->cx[c] = best_x; b->cy[c] = best_y;
        }
    }

    for (int c = 0; c < 3; c++) {
        if (b->c_active[c] && b->cx[c] == b->px && b->cy[c] == b->py && b->invuln_timer == 0) {
            s->lives--; *life_lost = 1; b->px = 4; b->py = 8; b->fuel = b->max_fuel; b->invuln_timer = 40;
            if (s->lives <= 0) *game_over = 1;
        }
    }
    return rew;
}

/* =========================================================================
 * 12. AMIDAR (procedural pre-painted edges & tracer spawns/roles, faster variant 1)
 * ========================================================================= */
ATARI_DEV static void amidar_reset_board(AtariEnvState* s, int procedural) {
    AmidarState* a = &s->g.amidar;
    memset(a->h_edge, 0, sizeof(a->h_edge));
    memset(a->v_edge, 0, sizeof(a->v_edge));
    memset(a->box_done, 0, sizeof(a->box_done));
    a->edges_left = 5 * 6 + 4 * 7;
    if (procedural) {
        int pre = 2 + rng_int(&s->rng_state, 4);
        for (int k = 0; k < pre; k++) {
            if (rng_int(&s->rng_state, 2)) {
                int ei = rng_int(&s->rng_state, 30);
                if (!a->h_edge[ei]) { a->h_edge[ei] = 1; a->edges_left--; }
            } else {
                int ei = rng_int(&s->rng_state, 28);
                if (!a->v_edge[ei]) { a->v_edge[ei] = 1; a->edges_left--; }
            }
        }
        a->px = 1 + rng_int(&s->rng_state, 5);
        a->py = 3 + rng_int(&s->rng_state, 2);
    } else {
        a->px = 3; a->py = 4;
    }
    a->pdir = 0;
    a->jumps_left = (s->variant_id == 1) ? 2 : 4;
    a->freeze_timer = 0;
    for (int i = 0; i < 5; i++) {
        a->ex[i] = procedural ? rng_int(&s->rng_state, 7) : (i % 7);
        a->ey[i] = procedural ? rng_int(&s->rng_state, 3) : (i % 3);
        a->edir[i] = rng_int(&s->rng_state, 4);
        a->e_role[i] = procedural ? (rng_int(&s->rng_state, 5) < 2) : (i < 2);
    }
    a->invuln_timer = 20;
}

ATARI_DEV static void amidar_reset(AtariEnvState* s) {
    AmidarState* a = &s->g.amidar;
    memset(a, 0, sizeof(*a));
    s->lives = 3;
    a->level = 0;
    amidar_reset_board(s, 1);
}

ATARI_DEV static float amidar_check_boxes(AmidarState* a) {
    float bonus = 0.0f;
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 6; c++) {
            if (a->box_done[r * 6 + c]) continue;
            if (a->h_edge[r * 6 + c] && a->h_edge[(r + 1) * 6 + c] &&
                a->v_edge[r * 7 + c] && a->v_edge[r * 7 + (c + 1)]) {
                a->box_done[r * 6 + c] = 1; bonus += 100.0f;
            }
        }
    }
    return bonus;
}

ATARI_DEV static float amidar_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    ATARI_LOCAL_CONST int DX[4] = {1, -1, 0, 0};
    ATARI_LOCAL_CONST int DY[4] = {0, 0, -1, 1};
    AmidarState* a = &s->g.amidar;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (a->invuln_timer > 0) a->invuln_timer--;
    if (a->move_cd > 0) a->move_cd--;
    if (a->freeze_timer > 0) a->freeze_timer--;

    if (ale_fire(ale_action) && a->jumps_left > 0 && a->freeze_timer == 0) {
        a->jumps_left--; a->freeze_timer = 65;
    }

    int adx = ale_dx(ale_action), ady = ale_dy(ale_action);
    if (adx > 0) a->pdir = 0;
    else if (adx < 0) a->pdir = 1;
    else if (ady < 0) a->pdir = 2;
    else if (ady > 0) a->pdir = 3;

    if (a->move_cd == 0) {
        int nx = a->px + DX[a->pdir], ny = a->py + DY[a->pdir];
        if (nx >= 0 && nx <= 6 && ny >= 0 && ny <= 4) {
            if (ny == a->py) {
                int c = (nx < a->px) ? nx : a->px;
                if (!a->h_edge[a->py * 6 + c]) { a->h_edge[a->py * 6 + c] = 1; a->edges_left--; rew += 10.0f; }
            } else {
                int r = (ny < a->py) ? ny : a->py;
                if (!a->v_edge[r * 7 + a->px]) { a->v_edge[r * 7 + a->px] = 1; a->edges_left--; rew += 10.0f; }
            }
            a->px = nx; a->py = ny; a->move_cd = 6;
            rew += amidar_check_boxes(a);
            if (a->edges_left <= 0) { a->level++; rew += 500.0f; amidar_reset_board(s, 0); }
        }
    }

    if (a->freeze_timer == 0) {
        a->e_cd++;
        int e_int = clampi((int)((float)(11 - a->level) / sp), 4, 11);
        if (a->e_cd >= e_int) {
            a->e_cd = 0;
            for (int i = 0; i < 5; i++) {
                int best_d = -1, best_sc = -100;
                for (int d = 0; d < 4; d++) {
                    int nx = a->ex[i] + DX[d], ny = a->ey[i] + DY[d];
                    if (nx < 0 || nx > 6 || ny < 0 || ny > 4) continue;
                    int sc = rng_int(&s->rng_state, 5);
                    if (d == a->edir[i]) sc += 3;
                    if (d == (a->edir[i] ^ 1)) sc -= 4;
                    if (a->e_role[i]) sc -= abs(nx - a->px) + abs(ny - a->py);
                    if (sc > best_sc) { best_sc = sc; best_d = d; }
                }
                if (best_d >= 0) { a->edir[i] = best_d; a->ex[i] += DX[best_d]; a->ey[i] += DY[best_d]; }
            }
        }
    }

    for (int i = 0; i < 5; i++) {
        if (a->ex[i] == a->px && a->ey[i] == a->py && a->invuln_timer == 0 && a->freeze_timer == 0) {
            s->lives--; *life_lost = 1; a->px = 3; a->py = 4; a->invuln_timer = 40;
            if (s->lives <= 0) *game_over = 1;
            break;
        }
    }
    return rew;
}

/* =========================================================================
 * 13. BEAM RIDER (procedural starting sector & wave, faster variant 1)
 * ========================================================================= */
ATARI_DEV static void beam_rider_reset(AtariEnvState* s) {
    BeamRiderState* br = &s->g.beam_rider;
    memset(br, 0, sizeof(*br));
    s->lives = 3;
    br->sector = rng_int(&s->rng_state, 5);
    br->torpedoes = 3;
    br->sector_num = 1;
    br->kills_left = 12;
    br->spawn_timer = 14 + rng_int(&s->rng_state, 10);
    br->invuln_timer = 20;
    for (int i = 0; i < 2; i++) {
        br->e_type[i] = (uint8_t)(1 + rng_int(&s->rng_state, 2));
        br->e_sector[i] = rng_int(&s->rng_state, 5);
        br->e_z[i] = 0.55f + 0.35f * rng_uniform(&s->rng_state);
        br->e_zig_cd[i] = 20;
    }
}

ATARI_DEV static float beam_rider_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    BeamRiderState* br = &s->g.beam_rider;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (br->invuln_timer > 0) br->invuln_timer--;
    if (br->move_cd > 0) br->move_cd--;
    if (br->fire_cd > 0) br->fire_cd--;

    int dx = ale_dx(ale_action);
    if (dx != 0 && br->move_cd == 0) { br->sector = clampi(br->sector + dx, 0, 4); br->move_cd = 6; }

    if (ale_dy(ale_action) > 0 && br->torpedoes > 0 && !br->torp_active) {
        br->torpedoes--; br->torp_active = 1; br->torp_sector = br->sector; br->torp_z = 0.05f;
    } else if (ale_fire(ale_action) && br->fire_cd == 0) {
        for (int k = 0; k < 4; k++) {
            if (!br->l_active[k]) {
                br->l_active[k] = 1; br->l_sector[k] = br->sector; br->l_z[k] = 0.06f; br->fire_cd = 8; break;
            }
        }
    }

    for (int k = 0; k < 4; k++) {
        if (!br->l_active[k]) continue;
        br->l_z[k] += 0.055f;
        if (br->l_z[k] > 1.0f) { br->l_active[k] = 0; continue; }
        for (int i = 0; i < 8; i++) {
            if (br->e_type[i] && br->e_type[i] != 3 && br->e_sector[i] == br->l_sector[k] &&
                fabsf(br->e_z[i] - br->l_z[k]) < 0.12f) {
                rew += (br->e_type[i] == 2) ? 100.0f : 50.0f;
                br->e_type[i] = 0; br->l_active[k] = 0;
                if (br->kills_left > 0) br->kills_left--;
                break;
            }
        }
    }

    if (br->torp_active) {
        br->torp_z += 0.045f;
        if (br->sentinel_active && br->torp_z >= 0.85f && br->torp_sector == br->sentinel_sector) {
            br->torp_active = 0; br->sentinel_hp--; rew += 250.0f;
            if (br->sentinel_hp <= 0) {
                br->sentinel_active = 0; br->sector_num++; br->kills_left = 12 + 2 * br->sector_num;
                br->torpedoes = 3; rew += 500.0f;
            }
        } else if (br->torp_z > 1.0f) br->torp_active = 0;
    }

    if (br->kills_left <= 0 && !br->sentinel_active) {
        br->sentinel_active = 1; br->sentinel_sector = 2; br->sentinel_hp = 1; br->sentinel_dir = 1;
    }
    if (br->sentinel_active) {
        if ((s->ep_steps % 16) == 0) {
            br->sentinel_sector += br->sentinel_dir;
            if (br->sentinel_sector <= 0 || br->sentinel_sector >= 4) br->sentinel_dir = -br->sentinel_dir;
        }
        for (int k = 0; k < 4; k++) {
            if (br->l_active[k] && br->l_z[k] >= 0.86f && br->l_sector[k] == br->sentinel_sector) {
                br->l_active[k] = 0; br->sentinel_active = 0; br->sector_num++;
                br->kills_left = 12 + 2 * br->sector_num; br->torpedoes = 3; rew += 300.0f; break;
            }
        }
    }

    br->spawn_timer--;
    if (br->spawn_timer <= 0) {
        br->spawn_timer = clampi((int)((float)(32 - 3 * br->sector_num) / sp), 9, 32);
        for (int i = 0; i < 8; i++) {
            if (!br->e_type[i]) {
                br->e_type[i] = (uint8_t)(1 + rng_int(&s->rng_state, 2));
                br->e_sector[i] = rng_int(&s->rng_state, 5);
                br->e_z[i] = 1.0f;
                br->e_zig_cd[i] = clampi((int)(20.0f / sp), 8, 22);
                break;
            }
        }
    }

    float espd = (0.014f + 0.002f * (float)clampi(br->sector_num, 1, 5)) * sp;
    for (int i = 0; i < 8; i++) {
        if (!br->e_type[i]) continue;
        br->e_z[i] -= espd;
        if (br->e_type[i] == 2) {
            br->e_zig_cd[i]--;
            if (br->e_zig_cd[i] <= 0) {
                br->e_zig_cd[i] = clampi((int)(22.0f / sp), 8, 22);
                br->e_sector[i] = clampi(br->e_sector[i] + (rng_int(&s->rng_state, 2) ? 1 : -1), 0, 4);
            }
        }
        if (br->e_z[i] <= 0.08f) {
            if (br->e_sector[i] == br->sector && br->invuln_timer == 0) {
                s->lives--; *life_lost = 1; br->invuln_timer = 40;
                if (s->lives <= 0) *game_over = 1;
            }
            br->e_type[i] = 0;
        }
    }
    return rew;
}

/* =========================================================================
 * 14. GOPHER (procedural carrot slots out of 6, faster variant 1 dig/pop)
 * ========================================================================= */
ATARI_DEV static void gopher_reset(AtariEnvState* s) {
    GopherState* g = &s->g.gopher;
    memset(g, 0, sizeof(*g));
    s->lives = 3;
    /* Pick 3 distinct carrot slots out of 6 */
    int perm[6] = {0, 1, 2, 3, 4, 5};
    for (int i = 5; i > 0; i--) {
        int j = rng_int(&s->rng_state, i + 1);
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    for (int i = 0; i < 3; i++) {
        g->carrot_slots[i] = (uint8_t)perm[i];
        g->carrots[i] = 1;
    }
    g->px = rng_int(&s->rng_state, 6);
    g->g_pos = rng_int(&s->rng_state, 6);
    g->g_dir = 1;
    g->g_mode = 1;
    g->g_timer = clampi((int)(45.0f / eff_speed(s)), 16, 45);
}

ATARI_DEV static float gopher_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    GopherState* g = &s->g.gopher;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (g->move_cd > 0) g->move_cd--;
    if (g->act_cd > 0) g->act_cd--;

    int dx = ale_dx(ale_action);
    if (dx != 0 && g->move_cd == 0) { g->px = clampi(g->px + dx, 0, 5); g->move_cd = 6; }

    if ((ale_fire(ale_action) || ale_dy(ale_action) > 0) && g->act_cd == 0) {
        g->act_cd = 8;
        if (g->hole_state[g->px] == 2 || (g->g_mode == 2 && g->g_pos == g->px)) {
            rew += 100.0f + 25.0f * (float)clampi(g->level, 0, 4);
            g->hole_state[g->px] = 0;
            g->g_mode = 0;
            g->g_timer = clampi((int)((float)(45 - 4 * g->level) / sp), 12, 45);
            g->gophers_hit++;
            if (g->gophers_hit >= 8) { g->gophers_hit = 0; g->level++; rew += 200.0f; }
        } else if (g->hole_state[g->px] == 1) {
            g->hole_state[g->px] = 0;
            rew += 25.0f;
        }
    }

    g->g_timer--;
    if (g->g_timer <= 0) {
        if (g->g_mode == 0) {
            g->g_pos = rng_int(&s->rng_state, 6);
            g->g_mode = 1;
            g->g_timer = clampi((int)((float)(34 - 3 * g->level) / sp), 10, 34);
        } else if (g->g_mode == 1) {
            g->hole_state[g->g_pos] = 2;
            g->g_mode = 2;
            g->g_timer = clampi((int)((float)(55 - 4 * g->level) / sp), 18, 55);
        } else {
            g->hole_state[g->g_pos] = 1;
            int stole = 0;
            for (int k = 0; k < 3; k++) {
                if (g->carrots[k] && (int)g->carrot_slots[k] == g->g_pos) {
                    g->carrots[k] = 0; s->lives--; *life_lost = 1; stole = 1; break;
                }
            }
            if (!stole) {
                for (int k = 0; k < 3; k++) {
                    if (g->carrots[k]) { g->carrots[k] = 0; s->lives--; *life_lost = 1; break; }
                }
            }
            if (s->lives <= 0) *game_over = 1;
            g->g_mode = 0;
            g->g_timer = clampi((int)(35.0f / sp), 14, 35);
        }
    }
    return rew;
}

/* =========================================================================
 * 15. KANGAROO (procedural ladders & baby x, faster monkeys/apples on variant 1)
 * ========================================================================= */
ATARI_DEV static void kangaroo_reset_floor(AtariEnvState* s, int procedural) {
    KangarooState* k = &s->g.kangaroo;
    float sp = eff_speed(s);
    k->px = 0.08f + 0.14f * rng_uniform(&s->rng_state);
    k->py = 0.0f; k->pvy = 0.0f; k->on_ground = 1; k->facing = 1;
    k->timer = 1400;
    if (procedural) {
        k->ladder0_x = 0.64f + 0.22f * rng_uniform(&s->rng_state);
        k->ladder1_x = 0.14f + 0.22f * rng_uniform(&s->rng_state);
        k->baby_x = (s->variant_id == 1)
            ? (0.18f + 0.16f * rng_uniform(&s->rng_state))
            : (0.72f + 0.18f * rng_uniform(&s->rng_state));
    } else {
        k->ladder0_x = 0.82f;
        k->ladder1_x = 0.18f;
        k->baby_x = (s->variant_id == 1) ? 0.20f : 0.82f;
    }
    for (int i = 0; i < 3; i++) {
        k->m_active[i] = 1;
        k->mx[i] = 0.35f + 0.45f * rng_uniform(&s->rng_state);
        k->my[i] = (float)i;
        k->mvx[i] = (rng_int(&s->rng_state, 2) ? 1.0f : -1.0f) *
                    (0.006f + 0.001f * (float)clampi(k->level, 0, 5)) * sp;
    }
    k->m_active[3] = 0;
    memset(k->a_active, 0, sizeof(k->a_active));
    for (int i = 0; i < 3; i++) {
        k->f_active[i] = 1;
        k->fx[i] = 0.20f + 0.60f * rng_uniform(&s->rng_state);
        k->fy[i] = (float)i + 0.35f;
    }
    k->apple_cd = clampi((int)(50.0f / sp), 18, 55);
    k->invuln_timer = 20;
}

ATARI_DEV static void kangaroo_reset(AtariEnvState* s) {
    KangarooState* k = &s->g.kangaroo;
    memset(k, 0, sizeof(*k));
    s->lives = 3;
    k->level = 0;
    kangaroo_reset_floor(s, 1);
}

ATARI_DEV static float kangaroo_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    KangarooState* k = &s->g.kangaroo;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (k->invuln_timer > 0) k->invuln_timer--;
    if (k->punch_timer > 0) k->punch_timer--;
    if (k->punch_cd > 0) k->punch_cd--;

    k->timer--;
    if (k->timer <= 0) {
        s->lives--; *life_lost = 1;
        if (s->lives <= 0) *game_over = 1;
        else kangaroo_reset_floor(s, 1);
        return rew;
    }

    int dx = ale_dx(ale_action), dy = ale_dy(ale_action);
    if (dx != 0) k->facing = dx;
    k->px = clampf(k->px + 0.015f * (float)dx, 0.06f, 0.94f);

    if (dy < 0 && k->py < 2.0f) {
        int on_l0 = (fabsf(k->px - k->ladder0_x) < 0.095f) && (k->py < 0.95f);
        int on_l1 = (fabsf(k->px - k->ladder1_x) < 0.095f) && (k->py >= 0.95f && k->py < 1.95f);
        if (on_l0 || on_l1) {
            k->py = clampf(k->py + 0.045f, 0.0f, 2.0f);
            if (fabsf(k->py - 1.0f) < 0.05f) { k->py = 1.0f; rew += 50.0f; }
            if (fabsf(k->py - 2.0f) < 0.05f) { k->py = 2.0f; rew += 100.0f; }
        }
    }

    if (ale_fire(ale_action) && k->punch_cd == 0) { k->punch_timer = 10; k->punch_cd = 18; }

    for (int i = 0; i < 3; i++) {
        if (k->f_active[i] && fabsf(k->px - k->fx[i]) < 0.07f && fabsf(k->py - (float)i) < 0.35f) {
            k->f_active[i] = 0; rew += (float)(100 * (i + 1));
        }
    }

    if (k->py >= 1.95f && fabsf(k->px - k->baby_x) < 0.10f) {
        k->level++; rew += 1000.0f; kangaroo_reset_floor(s, 0); return rew;
    }

    for (int i = 0; i < 4; i++) {
        if (!k->m_active[i]) continue;
        k->mx[i] += k->mvx[i];
        if (k->mx[i] < 0.08f || k->mx[i] > 0.92f) k->mvx[i] = -k->mvx[i];
        if (k->punch_timer > 0 && fabsf(k->my[i] - k->py) < 0.35f &&
            (k->mx[i] - k->px) * (float)k->facing > 0.0f && fabsf(k->mx[i] - k->px) < 0.14f) {
            k->m_active[i] = 0; rew += 200.0f; continue;
        }
        if (k->invuln_timer == 0 && fabsf(k->my[i] - k->py) < 0.30f && fabsf(k->mx[i] - k->px) < 0.055f) {
            s->lives--; *life_lost = 1;
            if (s->lives <= 0) *game_over = 1;
            else kangaroo_reset_floor(s, 0);
            return rew;
        }
    }

    k->apple_cd--;
    if (k->apple_cd <= 0) {
        k->apple_cd = clampi((int)((float)(58 - 5 * k->level) / sp), 16, 58);
        for (int a = 0; a < 4; a++) {
            if (!k->a_active[a]) {
                int src = rng_int(&s->rng_state, 3);
                k->a_active[a] = 1;
                k->ax[a] = k->m_active[src] ? k->mx[src] : 0.7f;
                k->ay[a] = (float)src;
                k->avx[a] = ((k->ax[a] > k->px) ? -0.011f : 0.011f) * sp;
                k->avy[a] = (src > 0 && rng_int(&s->rng_state, 2)) ? (-0.012f * sp) : 0.0f;
                break;
            }
        }
    }
    for (int a = 0; a < 4; a++) {
        if (!k->a_active[a]) continue;
        k->ax[a] += k->avx[a]; k->ay[a] += k->avy[a];
        if (k->ax[a] < 0.0f || k->ax[a] > 1.0f || k->ay[a] < 0.0f) { k->a_active[a] = 0; continue; }
        if (k->invuln_timer == 0 && fabsf(k->ax[a] - k->px) < 0.05f && fabsf(k->ay[a] - k->py) < 0.30f) {
            k->a_active[a] = 0; s->lives--; *life_lost = 1;
            if (s->lives <= 0) *game_over = 1;
            else kangaroo_reset_floor(s, 0);
            return rew;
        }
    }
    return rew;
}

/* =========================================================================
 * 16. ROAD RUNNER (procedural lane/seeds/hazard start, faster variant 1 traffic)
 * ========================================================================= */
ATARI_DEV static void road_runner_reset(AtariEnvState* s) {
    RoadRunnerState* rr = &s->g.road_runner;
    float sp = eff_speed(s);
    memset(rr, 0, sizeof(*rr));
    s->lives = 3;
    rr->lane = rng_int(&s->rng_state, 4);
    rr->px = 0.22f + 0.20f * rng_uniform(&s->rng_state);
    rr->coyote_x = 0.08f;
    rr->coyote_lane = rr->lane;
    rr->spawn_timer = 12 + rng_int(&s->rng_state, 10);
    rr->invuln_timer = 20;
    for (int i = 0; i < 2; i++) {
        rr->seed_active[i] = 1;
        rr->seed_x[i] = 0.45f + 0.45f * rng_uniform(&s->rng_state);
        rr->seed_lane[i] = (uint8_t)rng_int(&s->rng_state, 4);
    }
    rr->haz_type[0] = (uint8_t)(1 + rng_int(&s->rng_state, 2));
    rr->haz_x[0] = 0.72f + 0.25f * rng_uniform(&s->rng_state);
    rr->haz_lane[0] = (uint8_t)rng_int(&s->rng_state, 4);
    rr->haz_vx[0] = ((rr->haz_type[0] == 1) ? -0.017f : -0.010f) * sp;
}

ATARI_DEV static float road_runner_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    RoadRunnerState* rr = &s->g.road_runner;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (rr->invuln_timer > 0) rr->invuln_timer--;
    if (rr->move_cd > 0) rr->move_cd--;
    rr->distance++;
    if (rr->distance >= 1200) { rr->distance = 0; rr->level++; rew += 300.0f; }

    int dx = ale_dx(ale_action), dy = ale_dy(ale_action);
    rr->px = clampf(rr->px + 0.016f * (float)dx, 0.14f, 0.72f);
    if (dy != 0 && rr->move_cd == 0) { rr->lane = clampi(rr->lane + dy, 0, 3); rr->move_cd = 6; }

    rr->spawn_timer--;
    if (rr->spawn_timer <= 0) {
        rr->spawn_timer = clampi((int)((float)(22 - 2 * rr->level) / sp), 7, 22);
        if (rng_uniform(&s->rng_state) < 0.55f) {
            for (int i = 0; i < 8; i++) {
                if (!rr->seed_active[i]) {
                    rr->seed_active[i] = 1; rr->seed_x[i] = 1.0f;
                    rr->seed_lane[i] = (uint8_t)rng_int(&s->rng_state, 4); break;
                }
            }
        } else {
            for (int i = 0; i < 6; i++) {
                if (!rr->haz_type[i]) {
                    rr->haz_type[i] = (uint8_t)(1 + rng_int(&s->rng_state, 2));
                    rr->haz_x[i] = 1.0f; rr->haz_lane[i] = (uint8_t)rng_int(&s->rng_state, 4);
                    rr->haz_vx[i] = ((rr->haz_type[i] == 1)
                        ? -(0.017f + 0.002f * (float)clampi(rr->level, 0, 5))
                        : -0.010f) * sp;
                    break;
                }
            }
        }
    }

    for (int i = 0; i < 8; i++) {
        if (!rr->seed_active[i]) continue;
        rr->seed_x[i] -= 0.010f * sp;
        if (rr->seed_x[i] < -0.05f) { rr->seed_active[i] = 0; rr->combo = 0; continue; }
        if ((int)rr->seed_lane[i] == rr->lane && fabsf(rr->seed_x[i] - rr->px) < 0.065f) {
            rr->seed_active[i] = 0;
            rr->combo = clampi(rr->combo + 1, 1, 4);
            rew += 50.0f * (float)(1 << (rr->combo - 1));
        }
    }

    rr->coyote_cd++;
    if (rr->coyote_cd >= clampi((int)(22.0f / sp), 10, 22)) {
        rr->coyote_cd = 0;
        if (rr->coyote_lane < rr->lane) rr->coyote_lane++;
        else if (rr->coyote_lane > rr->lane) rr->coyote_lane--;
    }
    rr->coyote_x = clampf(rr->coyote_x + (rr->px - 0.14f - rr->coyote_x) * 0.025f, 0.05f, 0.70f);

    for (int i = 0; i < 6; i++) {
        if (!rr->haz_type[i]) continue;
        rr->haz_x[i] += rr->haz_vx[i];
        if (rr->haz_x[i] < -0.05f) { rr->haz_type[i] = 0; continue; }
        if ((int)rr->haz_lane[i] == rr->coyote_lane && fabsf(rr->haz_x[i] - rr->coyote_x) < 0.055f) {
            rr->haz_type[i] = 0; rr->coyote_x = 0.04f; rew += 500.0f; continue;
        }
        if (rr->invuln_timer == 0 && (int)rr->haz_lane[i] == rr->lane && fabsf(rr->haz_x[i] - rr->px) < 0.055f) {
            rr->haz_type[i] = 0; rr->combo = 0; s->lives--; *life_lost = 1; rr->invuln_timer = 40;
            if (s->lives <= 0) *game_over = 1;
        }
    }
    return rew;
}

/* =========================================================================
 * 17. YARS' REVENGE (procedural neutral zone & barrier gaps, faster variant 1)
 * ========================================================================= */
ATARI_DEV static void yars_reset_barrier(AtariEnvState* s, int procedural) {
    YarsRevengeState* y = &s->g.yars_revenge;
    float sp = eff_speed(s);
    memset(y->shield, 1, sizeof(y->shield));
    if (procedural) {
        y->nz_x = 0.24f + 0.16f * rng_uniform(&s->rng_state);
        int holes = 4 + rng_int(&s->rng_state, 5);
        for (int k = 0; k < holes; k++) y->shield[rng_int(&s->rng_state, 32)] = 0;
        y->qotile_y = 0.25f + 0.50f * rng_uniform(&s->rng_state);
        y->qotile_dir = rng_int(&s->rng_state, 2) ? 1 : -1;
    } else {
        y->nz_x = 0.30f;
        y->qotile_y = 0.5f;
        y->qotile_dir = 1;
    }
    y->swirl_active = 0;
    y->swirl_charge = 0;
    y->swirl_cd = clampi((int)(160.0f / sp), 60, 160);
    y->cannon_charge = 0;
    y->c_active = 0;
    y->mx = 0.85f; y->my = 0.5f;
}

ATARI_DEV static void yars_revenge_reset(AtariEnvState* s) {
    YarsRevengeState* y = &s->g.yars_revenge;
    memset(y, 0, sizeof(*y));
    s->lives = 4;
    y->px = 0.14f;
    y->py = 0.25f + 0.50f * rng_uniform(&s->rng_state);
    yars_reset_barrier(s, 1);
    y->invuln_timer = 20;
}

ATARI_DEV static float yars_revenge_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    YarsRevengeState* y = &s->g.yars_revenge;
    float sp = eff_speed(s);
    float rew = 0.0f;
    if (y->invuln_timer > 0) y->invuln_timer--;
    if (y->fire_cd > 0) y->fire_cd--;

    y->px = clampf(y->px + 0.018f * (float)ale_dx(ale_action), 0.05f, 0.90f);
    y->py = clampf(y->py + 0.018f * (float)ale_dy(ale_action), 0.08f, 0.92f);
    int in_neutral = (y->px >= y->nz_x && y->px <= y->nz_x + 0.14f);

    y->qotile_y += 0.006f * sp * (float)y->qotile_dir;
    if (y->qotile_y < 0.16f || y->qotile_y > 0.84f) y->qotile_dir = -y->qotile_dir;

    if (ale_fire(ale_action) && y->fire_cd == 0) {
        if (y->cannon_charge >= 4 && !y->c_active && y->px < y->nz_x) {
            y->c_active = 1; y->cx = 0.05f; y->cy = y->py; y->cannon_charge = 0; y->fire_cd = 16;
        } else if (!in_neutral && !y->b_active) {
            y->b_active = 1; y->bx = y->px + 0.03f; y->by = y->py; y->fire_cd = 8;
        }
    }

    if (y->b_active) {
        y->bx += 0.038f;
        if (y->bx > 0.98f) y->b_active = 0;
        else if (y->bx >= 0.62f && y->bx <= 0.82f) {
            int col = clampi((int)((y->bx - 0.62f) / 0.05f), 0, 3);
            int row = clampi((int)((y->by - 0.10f) / 0.10f), 0, 7);
            if (y->shield[col * 8 + row]) {
                y->shield[col * 8 + row] = 0; y->b_active = 0;
                y->cannon_charge = clampi(y->cannon_charge + 1, 0, 4); rew += 169.0f;
            }
        }
    }

    if (y->px >= 0.60f && y->px <= 0.84f) {
        int col = clampi((int)((y->px - 0.62f) / 0.05f), 0, 3);
        int row = clampi((int)((y->py - 0.10f) / 0.10f), 0, 7);
        if (y->shield[col * 8 + row]) {
            y->shield[col * 8 + row] = 0;
            y->cannon_charge = clampi(y->cannon_charge + 1, 0, 4); rew += 69.0f;
        }
    }

    if (y->c_active) {
        y->cx += 0.045f;
        if (y->cx > 1.0f) y->c_active = 0;
        else if (y->cx >= 0.82f && fabsf(y->cy - y->qotile_y) < 0.14f) {
            y->c_active = 0; y->level++; rew += 1000.0f; yars_reset_barrier(s, 0);
        } else if (y->swirl_active && fabsf(y->cx - y->swirl_x) < 0.08f && fabsf(y->cy - y->swirl_y) < 0.08f) {
            y->c_active = 0; y->swirl_active = 0; y->level++; rew += 2000.0f; yars_reset_barrier(s, 0);
        } else if (y->cx >= 0.62f && y->cx <= 0.82f) {
            int col = clampi((int)((y->cx - 0.62f) / 0.05f), 0, 3);
            int row = clampi((int)((y->cy - 0.10f) / 0.10f), 0, 7);
            if (y->shield[col * 8 + row]) { y->shield[col * 8 + row] = 0; y->c_active = 0; rew += 169.0f; }
        }
    }

    float mspd = (0.0045f + 0.0008f * (float)clampi(y->level, 0, 5)) * sp;
    float ddx = y->px - y->mx, ddy = y->py - y->my;
    float len = sqrtf(ddx * ddx + ddy * ddy) + 1e-5f;
    y->mx += mspd * (ddx / len); y->my += mspd * (ddy / len);
    if (!in_neutral && y->invuln_timer == 0 && fabsf(y->mx - y->px) < 0.045f && fabsf(y->my - y->py) < 0.045f) {
        s->lives--; *life_lost = 1; y->mx = 0.85f; y->my = 0.5f; y->px = 0.14f; y->py = 0.5f; y->invuln_timer = 45;
        if (s->lives <= 0) *game_over = 1;
    }

    if (!y->swirl_active) {
        y->swirl_cd--;
        if (y->swirl_cd <= 0) {
            y->swirl_active = 1; y->swirl_x = 0.88f; y->swirl_y = y->qotile_y;
            float sdx = y->px - y->swirl_x, sdy = y->py - y->swirl_y;
            float slen = sqrtf(sdx * sdx + sdy * sdy) + 1e-5f;
            y->swirl_vx = 0.022f * sp * (sdx / slen);
            y->swirl_vy = 0.022f * sp * (sdy / slen);
        }
    } else {
        y->swirl_x += y->swirl_vx; y->swirl_y += y->swirl_vy;
        if (y->swirl_x < -0.05f || y->swirl_x > 1.05f || y->swirl_y < -0.05f || y->swirl_y > 1.05f) {
            y->swirl_active = 0; y->swirl_cd = clampi((int)((float)(180 - 15 * y->level) / sp), 55, 180);
        } else if (y->invuln_timer == 0 && fabsf(y->swirl_x - y->px) < 0.055f && fabsf(y->swirl_y - y->py) < 0.055f) {
            s->lives--; *life_lost = 1; y->swirl_active = 0; y->swirl_cd = 140;
            y->px = 0.14f; y->py = 0.5f; y->invuln_timer = 45;
            if (s->lives <= 0) *game_over = 1;
        }
    }
    return rew;
}

#endif /* ATARI_C_GAMES_PART2_H */
