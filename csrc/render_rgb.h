/*
 * render_rgb.h — Fast pure-C11 64x64x3 semantic retro-arcade rasterizer.
 *
 * Renders every Cartridge game's live state into a crisp 64x64 RGB frame with:
 *   - Unified semantic color grammar across all 17 games
 *   - Two high-contrast themes: Classic Arcade (variant 0) & Solar Amber (variant 1)
 *   - Consistent top HUD strip (y = 0..4): lives pips (left) & progress/resource bar (right)
 *   - Visual POMDP circular fog-of-war occlusion outside radius 20 px when obs_mode == OBS_PARTIAL
 */

#ifndef ATARI_C_RENDER_RGB_H
#define ATARI_C_RENDER_RGB_H

#include "atari_c.h"

typedef struct RgbColor {
    uint8_t r, g, b;
} RgbColor;

typedef struct ThemePalette {
    RgbColor bg;
    RgbColor bg_alt;
    RgbColor wall;
    RgbColor wall_hi;
    RgbColor player;
    RgbColor player_core;
    RgbColor enemy;
    RgbColor enemy2;
    RgbColor collectible;
    RgbColor friendly;
    RgbColor bullet_p;
    RgbColor bullet_e;
    RgbColor hud_bg;
    RgbColor hud_fg;
    RgbColor hud_accent;
    RgbColor fog;
} ThemePalette;

ATARI_CONST ThemePalette PALETTE_CLASSIC = {
    {  8,  10,  22}, /* bg */
    { 16,  22,  42}, /* bg_alt */
    { 54,  84, 152}, /* wall */
    {104, 152, 232}, /* wall_hi */
    { 46, 224, 255}, /* player */
    {230, 255, 255}, /* player_core */
    {255,  72,  92}, /* enemy */
    {255, 138,  48}, /* enemy2 */
    {255, 214,  64}, /* collectible */
    { 56, 232, 136}, /* friendly */
    {238, 255, 180}, /* bullet_p */
    {255,  88, 216}, /* bullet_e */
    { 18,  20,  36}, /* hud_bg */
    {220, 235, 255}, /* hud_fg */
    { 72, 212, 168}, /* hud_accent */
    {  4,   5,  10}  /* fog */
};

ATARI_CONST ThemePalette PALETTE_SOLAR = {
    { 24,  10,  16}, /* bg */
    { 42,  18,  26}, /* bg_alt */
    {166,  92,  44}, /* wall */
    {238, 164,  76}, /* wall_hi */
    { 96, 248, 210}, /* player */
    {240, 255, 244}, /* player_core */
    {255,  56, 176}, /* enemy */
    {255, 196,  42}, /* enemy2 */
    {255, 244, 112}, /* collectible */
    {112, 188, 255}, /* friendly */
    {255, 255, 200}, /* bullet_p */
    {255,  72,  72}, /* bullet_e */
    { 36,  14,  22}, /* hud_bg */
    {255, 232, 200}, /* hud_fg */
    {255, 164,  64}, /* hud_accent */
    { 10,   4,   8}  /* fog */
};

ATARI_DEV static inline RgbColor make_rgb(uint8_t r, uint8_t g, uint8_t b) {
    RgbColor c = {r, g, b};
    return c;
}

ATARI_DEV static inline void rgb_px(uint8_t* fb, int x, int y, RgbColor c) {
    if ((unsigned)x >= RGB_W || (unsigned)y >= RGB_H) return;
    size_t idx = ((size_t)y * RGB_W + (size_t)x) * 3u;
    fb[idx + 0] = c.r;
    fb[idx + 1] = c.g;
    fb[idx + 2] = c.b;
}

ATARI_DEV static inline void rgb_rect(uint8_t* fb, int x, int y, int w, int h, RgbColor c) {
    if (w <= 0 || h <= 0) return;
    int x0 = clampi(x, 0, RGB_W);
    int y0 = clampi(y, 0, RGB_H);
    int x1 = clampi(x + w, 0, RGB_W);
    int y1 = clampi(y + h, 0, RGB_H);
    for (int py = y0; py < y1; py++) {
        size_t row = (size_t)py * RGB_W * 3u;
        for (int px = x0; px < x1; px++) {
            size_t idx = row + (size_t)px * 3u;
            fb[idx + 0] = c.r;
            fb[idx + 1] = c.g;
            fb[idx + 2] = c.b;
        }
    }
}

ATARI_DEV static inline void rgb_rect_outline(uint8_t* fb, int x, int y, int w, int h, RgbColor c) {
    if (w <= 0 || h <= 0) return;
    rgb_rect(fb, x, y, w, 1, c);
    rgb_rect(fb, x, y + h - 1, w, 1, c);
    rgb_rect(fb, x, y, 1, h, c);
    rgb_rect(fb, x + w - 1, y, 1, h, c);
}

ATARI_DEV static inline void rgb_hline(uint8_t* fb, int x0, int x1, int y, RgbColor c) {
    if (x0 > x1) { int t = x0; x0 = x1; x1 = t; }
    rgb_rect(fb, x0, y, x1 - x0 + 1, 1, c);
}

ATARI_DEV static inline void rgb_vline(uint8_t* fb, int x, int y0, int y1, RgbColor c) {
    if (y0 > y1) { int t = y0; y0 = y1; y1 = t; }
    rgb_rect(fb, x, y0, 1, y1 - y0 + 1, c);
}

/* Draw a 5x5 sprite centered at (cx, cy); bit 24 is top-left, bit 0 is bottom-right. */
ATARI_DEV static inline void rgb_sprite5x5(uint8_t* fb, int cx, int cy, uint32_t mask, RgbColor c) {
    int x0 = cx - 2;
    int y0 = cy - 2;
    for (int r = 0; r < 5; r++) {
        for (int col = 0; col < 5; col++) {
            if ((mask >> (24 - (r * 5 + col))) & 1u) {
                rgb_px(fb, x0 + col, y0 + r, c);
            }
        }
    }
}

ATARI_DEV static inline RgbColor rgb_lerp(RgbColor a, RgbColor b, float t) {
    t = clampf(t, 0.0f, 1.0f);
    return make_rgb(
        (uint8_t)(a.r + (b.r - a.r) * t),
        (uint8_t)(a.g + (b.g - a.g) * t),
        (uint8_t)(a.b + (b.b - a.b) * t)
    );
}

ATARI_DEV static inline RgbColor rgb_scale(RgbColor c, float s) {
    return make_rgb(
        (uint8_t)clampi((int)(c.r * s), 0, 255),
        (uint8_t)clampi((int)(c.g * s), 0, 255),
        (uint8_t)clampi((int)(c.b * s), 0, 255)
    );
}

ATARI_DEV static void rgb_draw_hud(uint8_t* fb, const AtariEnvState* s, const ThemePalette* p, float bar_frac, RgbColor bar_col) {
    rgb_rect(fb, 0, 0, RGB_W, 5, p->hud_bg);
    rgb_hline(fb, 0, RGB_W - 1, 4, p->wall);
    int lives = clampi(s->lives, 0, 6);
    for (int i = 0; i < lives; i++) {
        rgb_rect(fb, 2 + i * 4, 1, 3, 2, p->player);
    }
    int bx = 34;
    int bw = 28;
    rgb_rect(fb, bx, 1, bw, 2, p->bg);
    int fill = clampi((int)(clampf(bar_frac, 0.0f, 1.0f) * (float)bw), 0, bw);
    if (fill > 0) rgb_rect(fb, bx, 1, fill, 2, bar_col);
}

/* Single-source POMDP circular fog-of-war pixel blender (shared by CPU and CUDA). */
ATARI_DEV static inline void fog_pixel(
    int x,
    int y,
    int cx,
    int cy,
    const ThemePalette* p,
    uint8_t* r,
    uint8_t* g,
    uint8_t* b
) {
    if (y < 5) return;
    int dx = x - cx;
    int dy = y - cy;
    int d2 = dx * dx + dy * dy;
    if (d2 >= 441) {
        *r = p->fog.r;
        *g = p->fog.g;
        *b = p->fog.b;
    } else if (d2 > 256) {
        float t = (float)(d2 - 256) * (1.0f / 185.0f);
        float keep = 1.0f - 0.85f * t;
        float inv_k = 1.0f - keep;
        *r = (uint8_t)(*r * keep + p->fog.r * inv_k);
        *g = (uint8_t)(*g * keep + p->fog.g * inv_k);
        *b = (uint8_t)(*b * keep + p->fog.b * inv_k);
    }
}

ATARI_DEV static void rgb_apply_fog(uint8_t* fb, int cx, int cy, const ThemePalette* p) {
    for (int y = 5; y < RGB_H; y++) {
        size_t row = (size_t)y * RGB_W * 3u;
        for (int x = 0; x < RGB_W; x++) {
            size_t idx = row + (size_t)x * 3u;
            fog_pixel(x, y, cx, cy, p, &fb[idx + 0], &fb[idx + 1], &fb[idx + 2]);
        }
    }
}

ATARI_DEV static inline int px_norm_x(float x) { return clampi((int)(x * 62.0f) + 1, 1, 62); }
ATARI_DEV static inline int px_norm_y(float y) { return clampi(5 + (int)(y * 57.0f), 5, 62); }

/* Pack 5 rows of 5-bit pixel masks (MSB = top-left pixel). */
#define S5(a,b,c,d,e) (((uint32_t)(a)<<20)|((uint32_t)(b)<<15)|((uint32_t)(c)<<10)|((uint32_t)(d)<<5)|(uint32_t)(e))

ATARI_DEV static void render_breakout(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const BreakoutState* b = &s->g.breakout;
    rgb_draw_hud(fb, s, p, (float)b->bricks_left / 108.0f, p->collectible);
    /* Side walls */
    rgb_vline(fb, 0, 5, 63, p->wall);
    rgb_vline(fb, 63, 5, 63, p->wall);
    rgb_hline(fb, 0, 63, 5, p->wall_hi);
    ATARI_LOCAL_CONST RgbColor row_c0[6] = {
        {255, 72, 92}, {255, 132, 48}, {255, 198, 48},
        {96, 224, 96}, {56, 188, 255}, {148, 112, 255},
    };
    ATARI_LOCAL_CONST RgbColor row_c1[6] = {
        {255, 64, 176}, {255, 112, 96}, {255, 224, 80},
        {112, 232, 200}, {84, 168, 255}, {212, 128, 255},
    };
    const RgbColor* rc = (s->variant_id == 1) ? row_c1 : row_c0;
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c < 18; c++) {
            if (!b->bricks[r * 18 + c]) continue;
            int bx = 2 + (c * 60) / 18;
            int bw = ((c + 1) * 60) / 18 - (c * 60) / 18;
            rgb_rect(fb, bx, 10 + r * 3, bw > 1 ? bw - 1 : 1, 2, rc[r]);
        }
    }
    int px = px_norm_x(b->paddle_x);
    int pw = clampi((int)(b->paddle_w * 60.0f), 6, 20);
    rgb_rect(fb, px - pw / 2, 57, pw, 3, p->player);
    rgb_rect(fb, px - pw / 4, 57, pw / 2 > 1 ? pw / 2 : 1, 1, p->player_core);
    int bx = px_norm_x(b->ball_x);
    int by = px_norm_y(b->ball_y);
    rgb_rect(fb, bx - 1, by - 1, 3, 3, p->bullet_p);
    *out_px = px;
    *out_py = 56;
}

ATARI_DEV static void render_space_invaders(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const SpaceInvadersState* si = &s->g.space_invaders;
    rgb_draw_hud(fb, s, p, (float)si->aliens_left / 36.0f, p->enemy2);
    /* Starfield dots */
    for (int k = 0; k < 12; k++) {
        rgb_px(fb, (k * 17 + 7) % 62 + 1, 7 + (k * 23) % 52, p->bg_alt);
    }
    if (si->ufo_active) {
        int ux = px_norm_x(si->ufo_x);
        rgb_rect(fb, ux - 3, 8, 7, 2, p->collectible);
        rgb_rect(fb, ux - 2, 7, 5, 1, p->enemy2);
    }
    uint32_t inv_m = S5(0x0A, 0x0E, 0x1F, 0x15, 0x11);
    for (int r = 0; r < 6; r++) {
        RgbColor ac = (r < 2) ? p->enemy : ((r < 4) ? p->enemy2 : p->collectible);
        for (int c = 0; c < 6; c++) {
            if (!si->aliens[r * 6 + c]) continue;
            int ax = px_norm_x(si->fleet_x + 0.10f * (float)c);
            int ay = px_norm_y(si->fleet_y + 0.065f * (float)r);
            rgb_sprite5x5(fb, ax, ay, inv_m, ac);
        }
    }
    for (int sh = 0; sh < 3; sh++) {
        float sx = 0.22f + 0.28f * (float)sh;
        for (int seg = 0; seg < 3; seg++) {
            int hp = si->shields[sh][seg];
            if (hp <= 0) continue;
            int x0 = px_norm_x(sx - 0.065f + 0.05f * (float)seg);
            rgb_rect(fb, x0, 48, 3, hp + 1, rgb_scale(p->friendly, 0.45f + 0.18f * (float)hp));
        }
    }
    if (si->p_bullet_active) {
        rgb_rect(fb, px_norm_x(si->p_bullet_x), px_norm_y(si->p_bullet_y) - 2, 1, 4, p->bullet_p);
    }
    for (int k = 0; k < 4; k++) {
        if (!si->bombs_active[k]) continue;
        rgb_rect(fb, px_norm_x(si->bombs_x[k]), px_norm_y(si->bombs_y[k]) - 1, 2, 3, p->bullet_e);
    }
    int px = px_norm_x(si->player_x);
    rgb_sprite5x5(fb, px, 56, S5(0x04, 0x04, 0x0E, 0x1F, 0x1F), p->player);
    rgb_px(fb, px, 54, p->player_core);
    *out_px = px;
    *out_py = 56;
}

ATARI_DEV static void render_ms_pacman(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const MsPacmanState* m = &s->g.ms_pacman;
    rgb_draw_hud(fb, s, p, (float)m->pellets_left / 120.0f, p->collectible);
    int ox = 6, oy = 8;
    for (int r = 0; r < 15; r++) {
        for (int c = 0; c < 17; c++) {
            uint8_t t = m->tiles[r * 17 + c];
            int tx = ox + c * 3;
            int ty = oy + r * 3;
            if (t == 1) {
                rgb_rect(fb, tx, ty, 3, 3, p->wall);
                rgb_px(fb, tx, ty, p->wall_hi);
            } else if (t == 2) {
                rgb_px(fb, tx + 1, ty + 1, p->collectible);
            } else if (t == 3) {
                rgb_rect(fb, tx, ty, 2, 2, p->player_core);
            }
        }
    }
    if (m->fruit_active) {
        rgb_rect(fb, ox + m->fruit_x * 3, oy + m->fruit_y * 3, 3, 3, p->friendly);
    }
    for (int g = 0; g < 4; g++) {
        int gx = ox + m->gx[g] * 3 + 1;
        int gy = oy + m->gy[g] * 3 + 1;
        RgbColor gc = (m->fright_timer > 0) ? p->friendly : ((g < 2) ? p->enemy : p->enemy2);
        rgb_rect(fb, gx - 1, gy - 1, 3, 3, gc);
        rgb_px(fb, gx, gy - 1, p->player_core);
    }
    int px = ox + m->px * 3 + 1;
    int py = oy + m->py * 3 + 1;
    rgb_sprite5x5(fb, px, py, S5(0x0E, 0x1F, 0x1C, 0x1F, 0x0E), p->collectible);
    rgb_px(fb, px, py, p->player_core);
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void render_seaquest(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const SeaquestState* q = &s->g.seaquest;
    for (int y = 5; y < 64; y++) {
        float t = (float)(y - 5) / 59.0f;
        RgbColor row_c = (y < 13) ? rgb_lerp(p->wall_hi, p->bg_alt, (float)(y - 5) / 8.0f)
                                  : rgb_lerp(p->bg_alt, p->bg, t);
        rgb_hline(fb, 0, 63, y, row_c);
    }
    rgb_hline(fb, 0, 63, 13, p->player_core);
    rgb_draw_hud(fb, s, p, q->oxygen, q->oxygen > 0.3f ? p->friendly : p->enemy);
    for (int d = 0; d < clampi(q->divers_carried, 0, 6); d++) {
        rgb_rect(fb, 26 + d, 1, 1, 2, p->collectible);
    }
    for (int i = 0; i < 8; i++) {
        if (q->e_type[i] == 0) continue;
        int ex = px_norm_x(q->ex[i]);
        int ey = px_norm_y(q->ey[i]);
        if (q->e_type[i] == 3) {
            rgb_sprite5x5(fb, ex, ey, S5(0x06, 0x0E, 0x0E, 0x12, 0x0A), p->friendly);
        } else if (q->e_type[i] == 2) {
            rgb_rect(fb, ex - 3, ey - 1, 7, 3, p->enemy2);
            rgb_rect(fb, ex - 1, ey - 2, 3, 1, p->enemy2);
        } else {
            rgb_rect(fb, ex - 2, ey - 1, 5, 2, p->enemy);
            rgb_px(fb, ex + (q->evx[i] >= 0 ? -3 : 3), ey, p->enemy);
        }
    }
    for (int b = 0; b < 4; b++) {
        if (!q->ob_active[b]) continue;
        rgb_rect(fb, px_norm_x(q->obx[b]) - 1, px_norm_y(q->oby[b]), 3, 1, p->bullet_e);
    }
    if (q->b_active) {
        rgb_rect(fb, px_norm_x(q->bx) - 1, px_norm_y(q->by), 4, 1, p->bullet_p);
    }
    int px = px_norm_x(q->px);
    int py = px_norm_y(q->py);
    rgb_rect(fb, px - 4, py - 1, 9, 3, p->player);
    rgb_rect(fb, px - 1, py - 3, 3, 2, p->collectible);
    rgb_px(fb, px + q->facing * 3, py, p->player_core);
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void render_qbert(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const QBertState* q = &s->g.qbert;
    int done_c = 0;
    for (int i = 0; i < 21; i++) done_c += (q->cubes[i] >= q->target_color);
    rgb_draw_hud(fb, s, p, (float)done_c / 21.0f, p->collectible);
    const int cx0 = 32, cy0 = 14, dx_step = 9, dy_step = 8;
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c <= r; c++) {
            int cx = cx0 + (2 * c - r) * (dx_step / 2);
            int cy = cy0 + r * dy_step;
            uint8_t st = q->cubes[qbert_idx(r, c)];
            RgbColor top = (st >= q->target_color) ? p->collectible : ((st > 0) ? p->friendly : p->wall_hi);
            rgb_rect(fb, cx - 3, cy - 2, 7, 4, top);
            rgb_rect(fb, cx - 3, cy + 2, 3, 3, rgb_scale(p->wall, 0.7f));
            rgb_rect(fb, cx, cy + 2, 4, 3, p->wall);
        }
    }
    if (q->disc_active[0]) {
        rgb_rect(fb, cx0 - (q->disc_row[0] + 2) * 5, cy0 + q->disc_row[0] * dy_step, 5, 2, p->friendly);
    }
    if (q->disc_active[1]) {
        rgb_rect(fb, cx0 + (q->disc_row[1] + 1) * 5, cy0 + q->disc_row[1] * dy_step, 5, 2, p->friendly);
    }
    for (int i = 0; i < 3; i++) {
        if (!q->ball_type[i]) continue;
        int bx = cx0 + (2 * q->ball_c[i] - q->ball_r[i]) * (dx_step / 2);
        int by = cy0 + q->ball_r[i] * dy_step - 3;
        rgb_rect(fb, bx - 1, by - 1, 3, 3, q->ball_type[i] == 2 ? p->friendly : p->enemy);
    }
    if (q->coily_active) {
        int gx = cx0 + (2 * q->cc - q->cr) * (dx_step / 2);
        int gy = cy0 + q->cr * dy_step - 3;
        rgb_sprite5x5(fb, gx, gy, S5(0x0E, 0x1B, 0x0E, 0x04, 0x0E), p->enemy2);
    }
    int px = cx0 + (2 * q->pc - q->pr) * (dx_step / 2);
    int py = cy0 + q->pr * dy_step - 3;
    rgb_sprite5x5(fb, px, py, S5(0x0E, 0x1B, 0x1F, 0x0E, 0x0A), p->player);
    rgb_px(fb, px, py - 1, p->player_core);
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void render_asterix(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const AsterixState* a = &s->g.asterix;
    rgb_draw_hud(fb, s, p, (float)a->items_eaten / 12.0f, p->collectible);
    for (int lane = 0; lane < 8; lane++) {
        int ly = 7 + lane * 7;
        if (lane & 1) rgb_rect(fb, 0, ly, 64, 6, p->bg_alt);
        rgb_hline(fb, 0, 63, ly + 6, p->wall);
    }
    for (int i = 0; i < 12; i++) {
        if (!a->i_type[i]) continue;
        int ix = px_norm_x(a->ix[i]);
        int iy = 10 + (int)a->iy[i] * 7;
        if (a->i_type[i] == 1) {
            rgb_rect(fb, ix - 2, iy - 2, 4, 4, p->collectible);
            rgb_px(fb, ix, iy, p->player_core);
        } else {
            rgb_sprite5x5(fb, ix, iy, S5(0x11, 0x0A, 0x1F, 0x0A, 0x11), p->enemy);
        }
    }
    int px = px_norm_x(a->px);
    int py = 10 + a->py * 7;
    rgb_sprite5x5(fb, px, py, S5(0x0E, 0x1F, 0x1B, 0x0E, 0x0A), p->player);
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void render_centipede(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const CentipedeState* c = &s->g.centipede;
    int alive = 0;
    for (int i = 0; i < 12; i++) alive += c->seg_alive[i];
    rgb_draw_hud(fb, s, p, (float)alive / 12.0f, p->friendly);
    int ox = 8, oy = 7;
    for (int r = 0; r < 18; r++) {
        for (int col = 0; col < 16; col++) {
            uint8_t hp = c->mush[r * 16 + col];
            if (!hp) continue;
            rgb_rect(fb, ox + col * 3, oy + r * 3, 2, 2, rgb_scale(p->wall_hi, 0.35f + 0.16f * (float)hp));
        }
    }
    for (int i = 0; i < 12; i++) {
        if (!c->seg_alive[i]) continue;
        int sx = ox + c->seg_x[i] * 3;
        int sy = oy + c->seg_y[i] * 3;
        int is_head = (i == 0 || !c->seg_alive[i - 1]);
        rgb_rect(fb, sx, sy, 3, 3, is_head ? p->enemy : p->friendly);
    }
    if (c->sp_active) {
        rgb_sprite5x5(fb, ox + (int)(c->sp_x * 3.0f), oy + (int)(c->sp_y * 3.0f), S5(0x15, 0x0E, 0x1F, 0x0E, 0x15), p->enemy2);
    }
    if (c->fl_active) {
        rgb_rect(fb, ox + c->fl_x * 3, oy + c->fl_y * 3, 2, 3, p->collectible);
    }
    if (c->b_active) {
        rgb_rect(fb, ox + (int)(c->bx * 3.0f), oy + (int)(c->by * 3.0f) - 1, 1, 3, p->bullet_p);
    }
    int px = ox + (int)(c->px * 3.0f) + 1;
    int py = oy + (int)(c->py * 3.0f) + 1;
    rgb_sprite5x5(fb, px, py, S5(0x04, 0x0E, 0x1F, 0x1F, 0x0A), p->player);
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void render_demon_attack(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const DemonAttackState* d = &s->g.demon_attack;
    int act = 0;
    for (int i = 0; i < 10; i++) act += (d->d_type[i] > 0);
    rgb_draw_hud(fb, s, p, (float)act / 10.0f, p->enemy);
    rgb_hline(fb, 0, 63, 59, p->wall);
    uint32_t dm = S5(0x11, 0x0E, 0x1F, 0x0A, 0x11);
    for (int i = 0; i < 10; i++) {
        if (!d->d_type[i]) continue;
        int dx = px_norm_x(d->dx[i]);
        int dy = px_norm_y(d->dy[i]);
        if (d->d_type[i] == 1) rgb_sprite5x5(fb, dx, dy, dm, p->enemy);
        else rgb_rect(fb, dx - 1, dy - 1, 3, 3, p->enemy2);
    }
    for (int k = 0; k < 5; k++) {
        if (!d->l_active[k]) continue;
        rgb_rect(fb, px_norm_x(d->lx[k]), px_norm_y(d->ly[k]) - 1, 1, 4, p->bullet_e);
    }
    if (d->b_active) {
        rgb_rect(fb, px_norm_x(d->bx), px_norm_y(d->by) - 2, 1, 4, p->bullet_p);
    }
    int px = px_norm_x(d->px);
    rgb_sprite5x5(fb, px, 56, S5(0x04, 0x0E, 0x15, 0x1F, 0x0A), p->player);
    *out_px = px;
    *out_py = 56;
}

ATARI_DEV static void render_berzerk(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const BerzerkState* b = &s->g.berzerk;
    rgb_draw_hud(fb, s, p, (float)b->robots_left / 6.0f, p->enemy);
    const int ox = 4, oy = 7, cw = 5, ch = 6;
    for (int r = 0; r < 9; r++) {
        for (int c = 0; c < 11; c++) {
            if (!b->walls[r * 11 + c]) continue;
            rgb_rect(fb, ox + c * cw, oy + r * ch, cw, ch, p->wall);
            rgb_rect(fb, ox + c * cw + 1, oy + r * ch + 1, cw - 2, ch - 2, p->wall_hi);
        }
    }
    for (int i = 0; i < 6; i++) {
        if (!b->r_alive[i]) continue;
        int rx = ox + (int)(b->rx[i] * (float)cw) + 2;
        int ry = oy + (int)(b->ry[i] * (float)ch) + 2;
        rgb_sprite5x5(fb, rx, ry, S5(0x0E, 0x15, 0x1F, 0x0E, 0x0A), p->enemy);
    }
    for (int k = 0; k < 4; k++) {
        if (!b->rb_active[k]) continue;
        rgb_rect(fb, ox + (int)(b->rbx[k] * (float)cw) + 1, oy + (int)(b->rby[k] * (float)ch) + 1, 2, 2, p->bullet_e);
    }
    if (b->otto_active) {
        int gx = ox + (int)(b->otto_x * (float)cw) + 2;
        int gy = oy + (int)(b->otto_y * (float)ch) + 2;
        rgb_rect(fb, gx - 2, gy - 2, 5, 5, p->collectible);
        rgb_px(fb, gx - 1, gy - 1, p->enemy);
        rgb_px(fb, gx + 1, gy - 1, p->enemy);
    }
    if (b->pb_active) {
        rgb_rect(fb, ox + (int)(b->pbx * (float)cw) + 1, oy + (int)(b->pby * (float)ch) + 1, 2, 2, p->bullet_p);
    }
    int px = ox + (int)(b->px * (float)cw) + 2;
    int py = oy + (int)(b->py * (float)ch) + 2;
    rgb_sprite5x5(fb, px, py, S5(0x0E, 0x0E, 0x1F, 0x04, 0x0A), p->player);
    rgb_px(fb, px + b->pdir_x * 3, py + b->pdir_y * 3, p->player_core);
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void render_bank_heist(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const BankHeistState* b = &s->g.bank_heist;
    rgb_draw_hud(fb, s, p, (float)b->fuel / (float)clampi(b->max_fuel, 1, 1000), p->hud_accent);
    const int ox = 2, oy = 7, cw = 5, ch = 5;
    for (int r = 0; r < 10; r++) {
        for (int c = 0; c < 12; c++) {
            if (!b->walls[r * 12 + c]) continue;
            rgb_rect(fb, ox + c * cw, oy + r * ch, cw, ch, p->wall);
            rgb_px(fb, ox + c * cw + 1, oy + r * ch + 1, p->wall_hi);
        }
    }
    for (int i = 0; i < 3; i++) {
        if (b->b_active[i]) {
            int bx = ox + b->bx[i] * cw + 1;
            int by = oy + b->by[i] * ch + 1;
            rgb_rect(fb, bx, by, 4, 4, p->collectible);
            rgb_px(fb, bx + 1, by + 1, p->hud_bg);
        }
        if (b->c_active[i]) {
            int cx = ox + b->cx[i] * cw + 1;
            int cy = oy + b->cy[i] * ch + 1;
            rgb_rect(fb, cx, cy, 4, 3, p->enemy);
            rgb_px(fb, cx + 1, cy, p->player_core);
        }
    }
    if (b->dyn_active) {
        int dx = ox + b->dyn_x * cw + 2;
        int dy = oy + b->dyn_y * ch + 2;
        rgb_rect(fb, dx - 1, dy - 1, 3, 3, (b->dyn_timer & 4) ? p->bullet_p : p->enemy2);
    }
    int px = ox + b->px * cw + 2;
    int py = oy + b->py * ch + 2;
    rgb_rect(fb, px - 2, py - 2, 5, 4, p->player);
    rgb_px(fb, px, py - 1, p->player_core);
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void render_amidar(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const AmidarState* a = &s->g.amidar;
    rgb_draw_hud(fb, s, p, 1.0f - (float)a->edges_left / 58.0f, p->friendly);
    const int ox = 8, oy = 11, dx = 8, dy = 11;
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 6; c++) {
            if (a->box_done[r * 6 + c]) {
                rgb_rect(fb, ox + c * dx + 1, oy + r * dy + 1, dx - 1, dy - 1, rgb_scale(p->friendly, 0.45f));
            }
        }
    }
    for (int r = 0; r < 5; r++) {
        for (int c = 0; c < 6; c++) {
            rgb_hline(fb, ox + c * dx, ox + (c + 1) * dx, oy + r * dy,
                      a->h_edge[r * 6 + c] ? p->collectible : p->wall);
        }
    }
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 7; c++) {
            rgb_vline(fb, ox + c * dx, oy + r * dy, oy + (r + 1) * dy,
                      a->v_edge[r * 7 + c] ? p->collectible : p->wall);
        }
    }
    for (int i = 0; i < 5; i++) {
        int ex = ox + a->ex[i] * dx;
        int ey = oy + a->ey[i] * dy;
        RgbColor ec = (a->freeze_timer > 0) ? p->friendly : (a->e_role[i] ? p->enemy : p->enemy2);
        rgb_rect(fb, ex - 2, ey - 2, 5, 5, ec);
    }
    int px = ox + a->px * dx;
    int py = oy + a->py * dy;
    rgb_sprite5x5(fb, px, py, S5(0x0E, 0x1F, 0x1F, 0x1F, 0x0E), p->player);
    rgb_px(fb, px, py, p->player_core);
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void render_beam_rider(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const BeamRiderState* br = &s->g.beam_rider;
    rgb_draw_hud(fb, s, p, (float)br->torpedoes / 3.0f, p->bullet_p);
    /* Horizon & 5 perspective grid beams */
    rgb_hline(fb, 0, 63, 12, p->wall_hi);
    for (int b = 0; b < 5; b++) {
        int top_x = 20 + b * 6;
        int bot_x = 8 + b * 12;
        for (int y = 12; y < 62; y++) {
            float t = (float)(y - 12) / 50.0f;
            int x = (int)((float)top_x + (float)(bot_x - top_x) * t);
            rgb_px(fb, x, y, (b == br->sector) ? p->wall_hi : p->wall);
        }
    }
    for (int i = 0; i < 8; i++) {
        if (!br->e_type[i]) continue;
        float t = clampf(1.0f - br->e_z[i], 0.0f, 1.0f);
        int top_x = 20 + br->e_sector[i] * 6;
        int bot_x = 8 + br->e_sector[i] * 12;
        int ex = (int)((float)top_x + (float)(bot_x - top_x) * t);
        int ey = 12 + (int)(t * 46.0f);
        int sz = 1 + (int)(t * 2.0f);
        rgb_rect(fb, ex - sz, ey - sz, 2 * sz + 1, 2 * sz, br->e_type[i] == 2 ? p->enemy2 : p->enemy);
    }
    if (br->sentinel_active) {
        int sx = 20 + br->sentinel_sector * 6;
        rgb_rect(fb, sx - 4, 10, 9, 4, p->collectible);
    }
    for (int k = 0; k < 4; k++) {
        if (!br->l_active[k]) continue;
        float t = clampf(1.0f - br->l_z[k], 0.0f, 1.0f);
        int lx = (int)((float)(20 + br->l_sector[k] * 6) + (float)(-12 + br->l_sector[k] * 6) * t);
        int ly = 12 + (int)(t * 46.0f);
        rgb_rect(fb, lx, ly - 2, 2, 4, p->bullet_p);
    }
    if (br->torp_active) {
        float t = clampf(1.0f - br->torp_z, 0.0f, 1.0f);
        int tx = (int)((float)(20 + br->torp_sector * 6) + (float)(-12 + br->torp_sector * 6) * t);
        int ty = 12 + (int)(t * 46.0f);
        rgb_rect(fb, tx - 1, ty - 2, 3, 5, p->collectible);
    }
    int px = 8 + br->sector * 12;
    rgb_sprite5x5(fb, px, 57, S5(0x04, 0x0E, 0x1F, 0x15, 0x11), p->player);
    *out_px = px;
    *out_py = 56;
}

ATARI_DEV static void render_gopher(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const GopherState* g = &s->g.gopher;
    rgb_draw_hud(fb, s, p, (float)g->gophers_hit / 8.0f, p->friendly);
    /* Sky, grass strip, and underground soil */
    rgb_rect(fb, 0, 5, 64, 21, p->bg_alt);
    rgb_rect(fb, 0, 26, 64, 5, p->friendly);
    rgb_rect(fb, 0, 31, 64, 33, rgb_scale(p->wall, 0.55f));
    const int xs[6] = {7, 17, 27, 37, 47, 57};
    for (int i = 0; i < 6; i++) {
        if (g->hole_state[i] > 0) {
            rgb_rect(fb, xs[i] - 3, 30, 7, 14, p->bg);
        }
        if (g->hole_state[i] == 2 || (g->g_mode == 2 && g->g_pos == i)) {
            rgb_sprite5x5(fb, xs[i], 28, S5(0x0A, 0x1F, 0x1B, 0x0E, 0x0E), p->enemy);
        } else if (g->g_mode == 1 && g->g_pos == i) {
            rgb_rect(fb, xs[i] - 2, 42, 5, 4, p->enemy2);
        }
    }
    for (int k = 0; k < 3; k++) {
        if (!g->carrots[k]) continue;
        int sx = xs[g->carrot_slots[k] % 6];
        rgb_sprite5x5(fb, sx, 25, S5(0x0A, 0x04, 0x0E, 0x0E, 0x04), p->collectible);
    }
    int px = xs[clampi(g->px, 0, 5)];
    rgb_sprite5x5(fb, px, 21, S5(0x0E, 0x0E, 0x1F, 0x04, 0x0A), p->player);
    rgb_px(fb, px, 20, p->player_core);
    *out_px = px;
    *out_py = 24;
}

ATARI_DEV static void render_kangaroo(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const KangarooState* k = &s->g.kangaroo;
    rgb_draw_hud(fb, s, p, (float)k->timer / 1400.0f, p->hud_accent);
    const int fy[3] = {56, 39, 22};
    for (int f = 0; f < 3; f++) {
        rgb_rect(fb, 2, fy[f], 60, 3, p->wall_hi);
    }
    int l0x = px_norm_x(k->ladder0_x);
    int l1x = px_norm_x(k->ladder1_x);
    rgb_rect(fb, l0x - 2, fy[1] + 2, 5, fy[0] - fy[1] - 2, p->wall);
    rgb_rect(fb, l1x - 2, fy[2] + 2, 5, fy[1] - fy[2] - 2, p->wall);
    for (int y = fy[1] + 4; y < fy[0]; y += 4) rgb_hline(fb, l0x - 2, l0x + 2, y, p->collectible);
    for (int y = fy[2] + 4; y < fy[1]; y += 4) rgb_hline(fb, l1x - 2, l1x + 2, y, p->collectible);
    /* Baby kangaroo */
    int bx = px_norm_x(k->baby_x);
    rgb_sprite5x5(fb, bx, fy[2] - 3, S5(0x06, 0x0E, 0x1F, 0x0A, 0x0A), p->friendly);
    for (int i = 0; i < 3; i++) {
        if (!k->f_active[i]) continue;
        rgb_rect(fb, px_norm_x(k->fx[i]) - 1, fy[i] - 9, 3, 3, p->collectible);
    }
    for (int i = 0; i < 4; i++) {
        if (!k->m_active[i]) continue;
        int mx = px_norm_x(k->mx[i]);
        int my = fy[clampi((int)k->my[i], 0, 2)] - 3;
        rgb_sprite5x5(fb, mx, my, S5(0x0E, 0x15, 0x0E, 0x1F, 0x0A), p->enemy);
    }
    for (int a = 0; a < 4; a++) {
        if (!k->a_active[a]) continue;
        int ax = px_norm_x(k->ax[a]);
        int ay = 53 - (int)(k->ay[a] * 17.0f);
        rgb_rect(fb, ax - 1, ay - 1, 3, 3, p->bullet_e);
    }
    int px = px_norm_x(k->px);
    int py = 53 - (int)(k->py * 17.0f);
    rgb_sprite5x5(fb, px, py, S5(0x06, 0x0E, 0x1F, 0x0A, 0x0A), p->player);
    if (k->punch_timer > 0) rgb_rect(fb, px + k->facing * 4, py - 1, 3, 2, p->bullet_p);
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void render_road_runner(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const RoadRunnerState* rr = &s->g.road_runner;
    rgb_draw_hud(fb, s, p, (float)rr->distance / 1200.0f, p->collectible);
    const int ly[4] = {16, 28, 40, 52};
    for (int l = 0; l < 4; l++) {
        rgb_rect(fb, 0, ly[l] - 5, 64, 11, (l & 1) ? p->bg_alt : p->bg);
        for (int x = 0; x < 64; x += 8) rgb_hline(fb, x, x + 3, ly[l] + 5, p->wall);
    }
    for (int i = 0; i < 8; i++) {
        if (!rr->seed_active[i]) continue;
        rgb_rect(fb, px_norm_x(rr->seed_x[i]) - 1, ly[rr->seed_lane[i] & 3] - 1, 3, 3, p->collectible);
    }
    for (int i = 0; i < 6; i++) {
        if (!rr->haz_type[i]) continue;
        int hx = px_norm_x(rr->haz_x[i]);
        int hy = ly[rr->haz_lane[i] & 3];
        if (rr->haz_type[i] == 1) rgb_rect(fb, hx - 4, hy - 2, 9, 5, p->enemy);
        else rgb_sprite5x5(fb, hx, hy, S5(0x04, 0x0E, 0x1F, 0x0E, 0x04), p->enemy2);
    }
    int cx = px_norm_x(rr->coyote_x);
    int cy = ly[rr->coyote_lane & 3];
    rgb_sprite5x5(fb, cx, cy, S5(0x0A, 0x0E, 0x1F, 0x0E, 0x0A), p->enemy2);
    int px = px_norm_x(rr->px);
    int py = ly[rr->lane & 3];
    rgb_sprite5x5(fb, px, py, S5(0x0C, 0x1E, 0x0F, 0x0A, 0x12), p->player);
    rgb_px(fb, px + 1, py - 1, p->player_core);
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void render_yars_revenge(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const YarsRevengeState* y = &s->g.yars_revenge;
    rgb_draw_hud(fb, s, p, (float)y->cannon_charge / 4.0f, p->bullet_p);
    /* Shimmering Neutral Zone vertical band */
    int nz0 = px_norm_x(y->nz_x);
    int nz1 = px_norm_x(y->nz_x + 0.14f);
    for (int ry = 6; ry < 62; ry++) {
        for (int rx = nz0; rx <= nz1; rx++) {
            uint32_t h = (uint32_t)((rx * 13 + ry * 7 + s->step_count) & 7);
            rgb_px(fb, rx, ry, h < 3 ? p->bg_alt : p->wall);
        }
    }
    /* Destructible 4x8 shield */
    for (int col = 0; col < 4; col++) {
        for (int row = 0; row < 8; row++) {
            if (!y->shield[col * 8 + row]) continue;
            int sx = px_norm_x(0.62f + 0.05f * (float)col);
            int sy = px_norm_y(0.10f + 0.10f * (float)row);
            rgb_rect(fb, sx, sy, 3, 5, p->enemy2);
        }
    }
    /* Qotile / Swirl */
    int qy = px_norm_y(y->qotile_y);
    rgb_sprite5x5(fb, 55, qy, S5(0x0E, 0x1F, 0x1B, 0x1F, 0x0E), p->enemy);
    if (y->swirl_active) {
        rgb_sprite5x5(fb, px_norm_x(y->swirl_x), px_norm_y(y->swirl_y), S5(0x11, 0x0A, 0x04, 0x0A, 0x11), p->collectible);
    }
    /* Homing missile */
    rgb_rect(fb, px_norm_x(y->mx) - 1, px_norm_y(y->my) - 1, 3, 3, p->bullet_e);
    if (y->b_active) rgb_rect(fb, px_norm_x(y->bx), px_norm_y(y->by), 3, 1, p->bullet_p);
    if (y->c_active) rgb_rect(fb, px_norm_x(y->cx) - 2, px_norm_y(y->cy) - 2, 6, 5, p->collectible);
    int px = px_norm_x(y->px);
    int py = px_norm_y(y->py);
    rgb_sprite5x5(fb, px, py, S5(0x0E, 0x1F, 0x0E, 0x1F, 0x0A), p->player);
    rgb_px(fb, px, py, p->player_core);
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void render_pong(const AtariEnvState* s, uint8_t* fb, const ThemePalette* p, int* out_px, int* out_py) {
    const PongState* pg = &s->g.pong;
    /* Top HUD: left CPU score bar (red) and right player score bar (cyan), each out of 21. */
    rgb_rect(fb, 0, 0, RGB_W, 5, p->hud_bg);
    rgb_hline(fb, 0, RGB_W - 1, 4, p->wall);
    int cw = clampi((pg->cpu_score * 26) / 21, 0, 26);
    int pw_bar = clampi((pg->player_score * 26) / 21, 0, 26);
    rgb_rect(fb, 2, 1, 26, 2, p->bg);
    rgb_rect(fb, 36, 1, 26, 2, p->bg);
    if (cw > 0) rgb_rect(fb, 2, 1, cw, 2, p->enemy);
    if (pw_bar > 0) rgb_rect(fb, 36, 1, pw_bar, 2, p->player);
    /* Court top/bottom walls and dashed center net */
    rgb_hline(fb, 0, RGB_W - 1, 6, p->wall_hi);
    rgb_hline(fb, 0, RGB_W - 1, 62, p->wall_hi);
    for (int y = 8; y < 61; y += 4) {
        rgb_rect(fb, 31, y, 2, 2, p->bg_alt);
    }
    int ph = clampi((int)(pg->paddle_h * 56.0f), 6, 16);
    int cy = px_norm_y(pg->cpu_y);
    int py = px_norm_y(pg->player_y);
    /* Left CPU paddle */
    rgb_rect(fb, 5, cy - ph / 2, 3, ph, p->enemy);
    rgb_rect(fb, 7, cy - ph / 4, 1, ph / 2 > 1 ? ph / 2 : 1, p->enemy2);
    /* Right Player paddle */
    rgb_rect(fb, 56, py - ph / 2, 3, ph, p->player);
    rgb_rect(fb, 56, py - ph / 4, 1, ph / 2 > 1 ? ph / 2 : 1, p->player_core);
    /* Crisp 3x3 ball */
    int bx = px_norm_x(pg->ball_x);
    int by = px_norm_y(pg->ball_y);
    rgb_rect(fb, bx - 1, by - 1, 3, 3, p->bullet_p);
    *out_px = 57;
    *out_py = py;
}

ATARI_DEV static void dispatch_render_rgb_body(const AtariEnvState* s, uint8_t* fb, int* out_px, int* out_py) {
    const ThemePalette* p = (s->variant_id == 1) ? &PALETTE_SOLAR : &PALETTE_CLASSIC;
    int px = 32, py = 32;
    switch (s->game_id) {
        case GAME_AMIDAR:         render_amidar(s, fb, p, &px, &py); break;
        case GAME_ASTERIX:        render_asterix(s, fb, p, &px, &py); break;
        case GAME_BANK_HEIST:     render_bank_heist(s, fb, p, &px, &py); break;
        case GAME_BEAM_RIDER:     render_beam_rider(s, fb, p, &px, &py); break;
        case GAME_BERZERK:        render_berzerk(s, fb, p, &px, &py); break;
        case GAME_BREAKOUT:       render_breakout(s, fb, p, &px, &py); break;
        case GAME_CENTIPEDE:      render_centipede(s, fb, p, &px, &py); break;
        case GAME_DEMON_ATTACK:   render_demon_attack(s, fb, p, &px, &py); break;
        case GAME_GOPHER:         render_gopher(s, fb, p, &px, &py); break;
        case GAME_KANGAROO:       render_kangaroo(s, fb, p, &px, &py); break;
        case GAME_MS_PACMAN:      render_ms_pacman(s, fb, p, &px, &py); break;
        case GAME_PONG:           render_pong(s, fb, p, &px, &py); break;
        case GAME_QBERT:          render_qbert(s, fb, p, &px, &py); break;
        case GAME_ROAD_RUNNER:    render_road_runner(s, fb, p, &px, &py); break;
        case GAME_SEAQUEST:       render_seaquest(s, fb, p, &px, &py); break;
        case GAME_SPACE_INVADERS: render_space_invaders(s, fb, p, &px, &py); break;
        case GAME_YARS_REVENGE:   render_yars_revenge(s, fb, p, &px, &py); break;
        default:                  render_breakout(s, fb, p, &px, &py); break;
    }
    *out_px = px;
    *out_py = py;
}

ATARI_DEV static void dispatch_render_rgb(const AtariEnvState* s, uint8_t* fb) {
    const ThemePalette* p = (s->variant_id == 1) ? &PALETTE_SOLAR : &PALETTE_CLASSIC;
    for (int i = 0; i < RGB_H * RGB_W; i++) {
        fb[i * 3 + 0] = p->bg.r;
        fb[i * 3 + 1] = p->bg.g;
        fb[i * 3 + 2] = p->bg.b;
    }
    int px = 32, py = 32;
    dispatch_render_rgb_body(s, fb, &px, &py);
    if (s->obs_mode == OBS_PARTIAL) {
        rgb_apply_fog(fb, px, py, p);
    }
}

#endif /* ATARI_C_RENDER_RGB_H */
