/*
 * atari_c_engine.c — Vectorized pure-C11 visual Atari engine runtime.
 * Supports seed pools (seed_pool_size), visual/dynamics variant_id,
 * continuous speed_scale drift, and instant vec_configure().
 */

#include <stdio.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "atari_c.h"
#include "games_part1.h"
#include "games_part2.h"
#include "render_rgb.h"

const GameInfo GAME_INFOS[NUM_GAMES] = {
    [GAME_AMIDAR] = {
        "amidar", 5, {ALE_NOOP, ALE_UP, ALE_RIGHT, ALE_LEFT, ALE_DOWN}, 3,
        "Perimeter-painting maze with patrolling tracers and jump stun"
    },
    [GAME_ASTERIX] = {
        "asterix", 5, {ALE_NOOP, ALE_UP, ALE_RIGHT, ALE_LEFT, ALE_DOWN}, 3,
        "8-lane collector/dodger with escalating item values"
    },
    [GAME_BANK_HEIST] = {
        "bank_heist", 10,
        {ALE_NOOP, ALE_FIRE, ALE_UP, ALE_RIGHT, ALE_LEFT, ALE_DOWN, ALE_UPRIGHT, ALE_UPLEFT, ALE_DOWNRIGHT, ALE_DOWNLEFT},
        3, "Wrapping town maze: rob banks, drop dynamite, manage fuel"
    },
    [GAME_BEAM_RIDER] = {
        "beam_rider", 6, {ALE_NOOP, ALE_FIRE, ALE_RIGHT, ALE_LEFT, ALE_DOWN, ALE_RIGHTFIRE}, 3,
        "5-sector perspective rail shooter with torpedoes and sentinel boss"
    },
    [GAME_BERZERK] = {
        "berzerk", 10,
        {ALE_NOOP, ALE_FIRE, ALE_UP, ALE_RIGHT, ALE_LEFT, ALE_DOWN, ALE_UPRIGHT, ALE_UPLEFT, ALE_DOWNRIGHT, ALE_DOWNLEFT},
        3, "Multi-room electrified maze shooter with robots and Evil Otto"
    },
    [GAME_BREAKOUT] = {
        "breakout", 4, {ALE_NOOP, ALE_FIRE, ALE_RIGHT, ALE_LEFT}, 5,
        "6x18 brick wall breakout with speedups and tunneling"
    },
    [GAME_CENTIPEDE] = {
        "centipede", 10,
        {ALE_NOOP, ALE_FIRE, ALE_UP, ALE_RIGHT, ALE_LEFT, ALE_DOWN, ALE_UPFIRE, ALE_RIGHTFIRE, ALE_LEFTFIRE, ALE_DOWNFIRE},
        3, "16x18 grid shooter: splitting centipede, mushrooms, spider, flea"
    },
    [GAME_DEMON_ATTACK] = {
        "demon_attack", 6, {ALE_NOOP, ALE_FIRE, ALE_RIGHT, ALE_LEFT, ALE_RIGHTFIRE, ALE_LEFTFIRE}, 4,
        "Escalating diving and splitting alien wave shooter"
    },
    [GAME_GOPHER] = {
        "gopher", 4, {ALE_NOOP, ALE_FIRE, ALE_RIGHT, ALE_LEFT}, 3,
        "3-carrot garden defense: fill holes and whack tunneling gopher"
    },
    [GAME_KANGAROO] = {
        "kangaroo", 6, {ALE_NOOP, ALE_FIRE, ALE_UP, ALE_RIGHT, ALE_LEFT, ALE_DOWN}, 3,
        "3-floor ladder platformer: punch monkeys, dodge apples, reach baby"
    },
    [GAME_MS_PACMAN] = {
        "ms_pacman", 5, {ALE_NOOP, ALE_UP, ALE_RIGHT, ALE_LEFT, ALE_DOWN}, 3,
        "15x17 corridor maze with pellets, power pellets, 4-AI ghosts, warp"
    },
    [GAME_PONG] = {
        "pong", 3, {ALE_NOOP, ALE_UP, ALE_DOWN}, 21,
        "21-point paddle tennis against tracking AI opponent"
    },
    [GAME_QBERT] = {
        "qbert", 5, {ALE_NOOP, ALE_UP, ALE_RIGHT, ALE_LEFT, ALE_DOWN}, 4,
        "6-row 21-cube pyramid: color flipping, Coily, balls, escape discs"
    },
    [GAME_ROAD_RUNNER] = {
        "road_runner", 6, {ALE_NOOP, ALE_UP, ALE_RIGHT, ALE_LEFT, ALE_DOWN, ALE_FIRE}, 3,
        "4-lane highway: birdseed combos, trucks, mines, Wile E. Coyote lure"
    },
    [GAME_SEAQUEST] = {
        "seaquest", 10,
        {ALE_NOOP, ALE_FIRE, ALE_UP, ALE_RIGHT, ALE_LEFT, ALE_DOWN, ALE_UPFIRE, ALE_RIGHTFIRE, ALE_LEFTFIRE, ALE_DOWNFIRE},
        4, "Underwater shooter: rescue divers and surface before oxygen runs out"
    },
    [GAME_SPACE_INVADERS] = {
        "space_invaders", 6, {ALE_NOOP, ALE_FIRE, ALE_RIGHT, ALE_LEFT, ALE_RIGHTFIRE, ALE_LEFTFIRE}, 3,
        "6x6 marching invaders, destructible shields, bombs, mystery UFO"
    },
    [GAME_YARS_REVENGE] = {
        "yars_revenge", 10,
        {ALE_NOOP, ALE_FIRE, ALE_UP, ALE_RIGHT, ALE_LEFT, ALE_DOWN, ALE_UPFIRE, ALE_RIGHTFIRE, ALE_LEFTFIRE, ALE_DOWNFIRE},
        4, "Neutral zone, destructible barrier, Zorlon Cannon, missile, swirl"
    },
};

int atari_c_num_games(void) { return NUM_GAMES; }

int atari_c_rgb_height(void) { return RGB_H; }

int atari_c_rgb_width(void) { return RGB_W; }

size_t atari_c_state_nbytes(void) { return sizeof(AtariEnvState); }

static inline float resolve_effective_speed(int variant_id, float speed_scale) {
    if (speed_scale > 0.0f && fabsf(speed_scale - 1.0f) > 1e-6f) {
        return clampf(speed_scale, 0.25f, 4.0f);
    }
    return (variant_id == 1) ? 1.25f : 1.0f;
}

static inline uint64_t episode_rng_for(const AtariEnvState* s) {
    if (s->seed_pool_size > 0) {
        uint64_t slot = (uint64_t)((s->group_id + s->ep_num) % s->seed_pool_size);
        return seed_hash3(s->base_seed, 0ULL, slot);
    }
    return seed_hash3(s->base_seed, (uint64_t)s->group_id, (uint64_t)s->ep_num);
}

static void dispatch_reset(AtariEnvState* s) {
    switch (s->game_id) {
        case GAME_AMIDAR:         amidar_reset(s); break;
        case GAME_ASTERIX:        asterix_reset(s); break;
        case GAME_BANK_HEIST:     bank_heist_reset(s); break;
        case GAME_BEAM_RIDER:     beam_rider_reset(s); break;
        case GAME_BERZERK:        berzerk_reset(s); break;
        case GAME_BREAKOUT:       breakout_reset(s); break;
        case GAME_CENTIPEDE:      centipede_reset(s); break;
        case GAME_DEMON_ATTACK:   demon_attack_reset(s); break;
        case GAME_GOPHER:         gopher_reset(s); break;
        case GAME_KANGAROO:       kangaroo_reset(s); break;
        case GAME_MS_PACMAN:      ms_pacman_reset(s); break;
        case GAME_PONG:           pong_reset(s); break;
        case GAME_QBERT:          qbert_reset(s); break;
        case GAME_ROAD_RUNNER:    road_runner_reset(s); break;
        case GAME_SEAQUEST:       seaquest_reset(s); break;
        case GAME_SPACE_INVADERS: space_invaders_reset(s); break;
        case GAME_YARS_REVENGE:   yars_revenge_reset(s); break;
        default:                  breakout_reset(s); break;
    }
    s->prev_lives = s->lives;
    s->ep_steps = 0;
    s->steps_without_reward = 0;
    s->last_taken_action = ALE_NOOP;
    s->running_ep_score = 0.0f;
    s->deferred_reward = 0.0f;
}

static float dispatch_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
    float r = 0.0f;
    switch (s->game_id) {
        case GAME_AMIDAR:         r = amidar_tick(s, ale_action, life_lost, game_over); break;
        case GAME_ASTERIX:        r = asterix_tick(s, ale_action, life_lost, game_over); break;
        case GAME_BANK_HEIST:     r = bank_heist_tick(s, ale_action, life_lost, game_over); break;
        case GAME_BEAM_RIDER:     r = beam_rider_tick(s, ale_action, life_lost, game_over); break;
        case GAME_BERZERK:        r = berzerk_tick(s, ale_action, life_lost, game_over); break;
        case GAME_BREAKOUT:       r = breakout_tick(s, ale_action, life_lost, game_over); break;
        case GAME_CENTIPEDE:      r = centipede_tick(s, ale_action, life_lost, game_over); break;
        case GAME_DEMON_ATTACK:   r = demon_attack_tick(s, ale_action, life_lost, game_over); break;
        case GAME_GOPHER:         r = gopher_tick(s, ale_action, life_lost, game_over); break;
        case GAME_KANGAROO:       r = kangaroo_tick(s, ale_action, life_lost, game_over); break;
        case GAME_MS_PACMAN:      r = ms_pacman_tick(s, ale_action, life_lost, game_over); break;
        case GAME_PONG:           r = pong_tick(s, ale_action, life_lost, game_over); break;
        case GAME_QBERT:          r = qbert_tick(s, ale_action, life_lost, game_over); break;
        case GAME_ROAD_RUNNER:    r = road_runner_tick(s, ale_action, life_lost, game_over); break;
        case GAME_SEAQUEST:       r = seaquest_tick(s, ale_action, life_lost, game_over); break;
        case GAME_SPACE_INVADERS: r = space_invaders_tick(s, ale_action, life_lost, game_over); break;
        case GAME_YARS_REVENGE:   r = yars_revenge_tick(s, ale_action, life_lost, game_over); break;
        default:                  r = breakout_tick(s, ale_action, life_lost, game_over); break;
    }
    return isfinite(r) ? r : 0.0f;
}

static inline void render_rgb_chw(const AtariEnvState* s, uint8_t* dst_chw) {
    uint8_t tmp[RGB_SIZE];
    dispatch_render_rgb(s, tmp);
    const int hw = RGB_H * RGB_W;
    uint8_t* r = dst_chw;
    uint8_t* g = dst_chw + hw;
    uint8_t* b = dst_chw + 2 * hw;
    for (int p = 0; p < hw; p++) {
        r[p] = tmp[3 * p];
        g[p] = tmp[3 * p + 1];
        b[p] = tmp[3 * p + 2];
    }
}

static inline void write_obs(VecAtariC* vec, int i, int reset_stack) {
    if (vec->rgb_observations == NULL) return;
    const int fs = (vec->frame_stack > 0) ? vec->frame_stack : 1;
    uint8_t* base = vec->rgb_observations + (size_t)i * (size_t)fs * RGB_SIZE;
    if (reset_stack || fs <= 1) {
        render_rgb_chw(&vec->envs[i], base);
        for (int k = 1; k < fs; k++) {
            memcpy(base + (size_t)k * RGB_SIZE, base, RGB_SIZE);
        }
    } else {
        memmove(base, base + RGB_SIZE, (size_t)(fs - 1) * RGB_SIZE);
        render_rgb_chw(&vec->envs[i], base + (size_t)(fs - 1) * RGB_SIZE);
    }
}

static int map_action(const VecAtariC* vec, int act_idx) {
    if (vec->action_set_mode == ACTION_SET_FULL) {
        return clampi(act_idx, 0, NUM_FULL_ACTIONS - 1);
    }
    const GameInfo* info = &GAME_INFOS[vec->game_id];
    int idx = clampi(act_idx, 0, info->num_minimal_actions - 1);
    return info->minimal_actions[idx];
}

void atari_c_vec_reset(VecAtariC* vec, uint64_t seed) {
    const int n = vec->num_envs;
    const int gs = vec->group_size > 0 ? vec->group_size : 1;
    const float eff_sp = resolve_effective_speed(vec->variant_id, vec->speed_scale);
    for (int i = 0; i < n; i++) {
        AtariEnvState* s = &vec->envs[i];
        int group_id = i / gs;
        int member_id = i % gs;
        s->base_seed = seed;
        s->group_id = group_id;
        s->ep_num = 0;
        s->game_id = vec->game_id;
        s->frameskip = vec->frameskip;
        s->obs_mode = vec->obs_mode;
        s->reward_mode = vec->reward_mode;
        s->action_set_mode = vec->action_set_mode;
        s->seed_pool_size = vec->seed_pool_size;
        s->variant_id = vec->variant_id;
        s->speed_scale = eff_sp;
        s->sticky_prob = vec->sticky_prob;
        s->max_steps_without_reward = vec->max_steps_without_reward;
        s->max_episode_steps = vec->max_episode_steps;
        s->step_count = 0;
        s->rng_state = episode_rng_for(s);
        s->sticky_rng = seed_hash3(seed ^ 0x9E3779B97F4A7C15ULL, (uint64_t)group_id, (uint64_t)member_id);
        dispatch_reset(s);
        write_obs(vec, i, 1);
        vec->rewards[i] = 0.0f;
        vec->raw_rewards[i] = 0.0f;
        vec->terminals[i] = 0;
        vec->truncations[i] = 0;
        vec->boundaries[i] = BOUNDARY_NONE;
        vec->ep_scores[i] = 0.0f;
        vec->ep_lengths[i] = 0;
        vec->ep_nums[i] = 0;
    }
}

void atari_c_vec_configure(
    VecAtariC* vec,
    int obs_mode,
    int reward_mode,
    float sticky_prob,
    int variant_id,
    float speed_scale,
    int seed_pool_size
) {
    vec->obs_mode = obs_mode;
    vec->reward_mode = reward_mode;
    vec->sticky_prob = clampf(sticky_prob, 0.0f, 1.0f);
    vec->variant_id = variant_id;
    vec->speed_scale = (speed_scale > 0.0f) ? clampf(speed_scale, 0.25f, 4.0f) : 1.0f;
    vec->seed_pool_size = (seed_pool_size > 0) ? seed_pool_size : 0;
    const float eff_sp = resolve_effective_speed(vec->variant_id, vec->speed_scale);
    for (int i = 0; i < vec->num_envs; i++) {
        AtariEnvState* s = &vec->envs[i];
        s->obs_mode = vec->obs_mode;
        s->reward_mode = vec->reward_mode;
        s->sticky_prob = vec->sticky_prob;
        s->variant_id = vec->variant_id;
        s->speed_scale = eff_sp;
        s->seed_pool_size = vec->seed_pool_size;
    }
}

static void step_one(VecAtariC* vec, int i) {
    AtariEnvState* s = &vec->envs[i];
    int ale_req = map_action(vec, vec->actions[i]);
    float step_raw = 0.0f;
    int life_lost = 0;
    int game_over = 0;

    for (int f = 0; f < s->frameskip; f++) {
        int taken = s->last_taken_action;
        if (s->sticky_prob <= 0.0f || rng_uniform(&s->sticky_rng) >= s->sticky_prob) {
            taken = ale_req;
            s->last_taken_action = taken;
        }
        int ll = 0, go = 0;
        step_raw += dispatch_tick(s, taken, &ll, &go);
        if (ll) life_lost = 1;
        if (go) { game_over = 1; break; }
        if (ll) break;
    }

    s->step_count++;
    s->ep_steps++;
    s->running_ep_score += step_raw;
    s->deferred_reward += step_raw;
    if (step_raw != 0.0f) s->steps_without_reward = 0;
    else s->steps_without_reward++;

    int boundary = BOUNDARY_NONE;
    if (game_over) boundary = BOUNDARY_GAME_OVER;
    else if (s->steps_without_reward >= s->max_steps_without_reward ||
             s->ep_steps >= s->max_episode_steps) boundary = BOUNDARY_TRUNCATED;
    else if (life_lost) boundary = BOUNDARY_LIFE_LOSS;

    float agent_rew = 0.0f;
    if (s->reward_mode == REWARD_DENSE) {
        agent_rew = step_raw;
        s->deferred_reward = 0.0f;
    } else {
        if (boundary >= BOUNDARY_GAME_OVER) {
            agent_rew = s->deferred_reward;
            s->deferred_reward = 0.0f;
        }
    }

    vec->raw_rewards[i] = step_raw;
    vec->rewards[i] = agent_rew;
    vec->boundaries[i] = boundary;
    vec->terminals[i] = (uint8_t)(boundary == BOUNDARY_GAME_OVER);
    vec->truncations[i] = (uint8_t)(boundary == BOUNDARY_TRUNCATED);

    if (boundary >= BOUNDARY_GAME_OVER) {
        vec->ep_scores[i] = s->running_ep_score;
        vec->ep_lengths[i] = s->ep_steps;
        vec->ep_nums[i] = s->ep_num;
        s->ep_num++;
        s->rng_state = episode_rng_for(s);
        dispatch_reset(s);
    } else {
        vec->ep_scores[i] = 0.0f;
        vec->ep_lengths[i] = 0;
        vec->ep_nums[i] = s->ep_num;
    }

    write_obs(vec, i, boundary >= BOUNDARY_GAME_OVER);
}

void atari_c_vec_step(VecAtariC* vec) {
    const int n = vec->num_envs;
#ifdef _OPENMP
    if (n >= 64 && vec->num_threads > 1) {
        int i;
        #pragma omp parallel for schedule(static) num_threads(vec->num_threads)
        for (i = 0; i < n; i++) step_one(vec, i);
        return;
    }
#endif
    for (int i = 0; i < n; i++) step_one(vec, i);
}

void atari_c_vec_switch_game(VecAtariC* vec, int new_game_id, uint64_t seed) {
    if (new_game_id < 0 || new_game_id >= NUM_GAMES) return;
    vec->game_id = new_game_id;
    vec->num_actions = (vec->action_set_mode == ACTION_SET_FULL)
        ? NUM_FULL_ACTIONS
        : GAME_INFOS[new_game_id].num_minimal_actions;
    const int n = vec->num_envs;
    const int gs = vec->group_size > 0 ? vec->group_size : 1;
    const float eff_sp = resolve_effective_speed(vec->variant_id, vec->speed_scale);
    for (int i = 0; i < n; i++) {
        AtariEnvState* s = &vec->envs[i];
        int group_id = i / gs;
        int member_id = i % gs;
        vec->ep_scores[i] = s->running_ep_score;
        vec->ep_lengths[i] = s->ep_steps;
        vec->ep_nums[i] = s->ep_num;
        s->game_id = new_game_id;
        s->base_seed = seed;
        s->group_id = group_id;
        s->ep_num = 0;
        s->obs_mode = vec->obs_mode;
        s->reward_mode = vec->reward_mode;
        s->sticky_prob = vec->sticky_prob;
        s->variant_id = vec->variant_id;
        s->speed_scale = eff_sp;
        s->seed_pool_size = vec->seed_pool_size;
        s->rng_state = episode_rng_for(s);
        s->sticky_rng = seed_hash3(seed ^ 0x9E3779B97F4A7C15ULL, (uint64_t)group_id, (uint64_t)member_id);
        dispatch_reset(s);
        write_obs(vec, i, 1);
        vec->rewards[i] = 0.0f;
        vec->raw_rewards[i] = 0.0f;
        vec->terminals[i] = 0;
        vec->truncations[i] = 1;
        vec->boundaries[i] = BOUNDARY_TRUNCATED;
    }
}

void atari_c_vec_clone_states(const VecAtariC* vec, uint8_t* out_bytes) {
    memcpy(out_bytes, vec->envs, (size_t)vec->num_envs * sizeof(AtariEnvState));
}

void atari_c_vec_restore_states(VecAtariC* vec, const uint8_t* in_bytes) {
    memcpy(vec->envs, in_bytes, (size_t)vec->num_envs * sizeof(AtariEnvState));
    const AtariEnvState* s0 = &vec->envs[0];
    if (s0->game_id >= 0 && s0->game_id < NUM_GAMES) {
        vec->game_id = s0->game_id;
        vec->num_actions = (vec->action_set_mode == ACTION_SET_FULL)
            ? NUM_FULL_ACTIONS
            : GAME_INFOS[vec->game_id].num_minimal_actions;
    }
    vec->obs_mode = s0->obs_mode;
    vec->reward_mode = s0->reward_mode;
    vec->sticky_prob = s0->sticky_prob;
    vec->variant_id = s0->variant_id;
    vec->speed_scale = s0->speed_scale;
    vec->seed_pool_size = s0->seed_pool_size;
    for (int i = 0; i < vec->num_envs; i++) {
        write_obs(vec, i, 1);
    }
}

void atari_c_render_rgb(const VecAtariC* vec, int idx, uint8_t* out_rgb) {
    if (idx < 0 || idx >= vec->num_envs || out_rgb == NULL) return;
    dispatch_render_rgb(&vec->envs[idx], out_rgb);
}

void atari_c_compute_gae(
    int T,
    int N,
    const float* rewards,
    const float* values,
    const float* dones,
    const float* next_value,
    const float* next_done,
    float gamma,
    float gae_lambda,
    float* out_adv,
    float* out_ret
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(N >= 256)
#endif
    for (int i = 0; i < N; i++) {
        float last_gae = 0.0f;
        for (int t = T - 1; t >= 0; t--) {
            int idx = t * N + i;
            float nnt = (t == T - 1) ? (1.0f - next_done[i]) : (1.0f - dones[idx]);
            float nv = (t == T - 1) ? next_value[i] : values[idx + N];
            float delta = rewards[idx] + gamma * nv * nnt - values[idx];
            last_gae = delta + gamma * gae_lambda * nnt * last_gae;
            out_adv[idx] = last_gae;
            out_ret[idx] = last_gae + values[idx];
        }
    }
}

void atari_c_compute_vtrace(
    int T,
    int N,
    const float* log_rhos,
    const float* discounts,
    const float* rewards,
    const float* values,
    const float* bootstrap_value,
    float rho_bar,
    float c_bar,
    float* out_vs,
    float* out_pg_adv
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(N >= 256)
#endif
    for (int i = 0; i < N; i++) {
        float acc = 0.0f;
        for (int t = T - 1; t >= 0; t--) {
            int idx = t * N + i;
            float rho = expf(clampf(log_rhos[idx], -20.0f, 20.0f));
            float c_rho = (rho < rho_bar) ? rho : rho_bar;
            float c = (rho < c_bar) ? rho : c_bar;
            float v_next = (t == T - 1) ? bootstrap_value[i] : values[idx + N];
            float delta = c_rho * (rewards[idx] + discounts[idx] * v_next - values[idx]);
            acc = delta + discounts[idx] * c * acc;
            out_vs[idx] = values[idx] + acc;
        }
        for (int t = 0; t < T; t++) {
            int idx = t * N + i;
            float rho = expf(clampf(log_rhos[idx], -20.0f, 20.0f));
            float c_rho = (rho < rho_bar) ? rho : rho_bar;
            float vs_next = (t == T - 1) ? bootstrap_value[i] : out_vs[idx + N];
            out_pg_adv[idx] = c_rho * (rewards[idx] + discounts[idx] * vs_next - values[idx]);
        }
    }
}
