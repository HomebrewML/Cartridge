/*
 * atari_core.h — Single-source C11 / CUDA per-env reset, dispatch, and step logic.
 *
 * Included by both `atari_c_engine.c` (CPU C11) and `atari_cuda.cu` (GPU CUDA) so
 * physics, RNG, sticky actions, deferred episodic rewards, and auto-resets are
 * 100% bit-exact identical across CPU and GPU.
 */

#ifndef ATARI_C_CORE_H
#define ATARI_C_CORE_H

#include "atari_c.h"
#include "games_part1.h"
#include "games_part2.h"

ATARI_HD static inline uint64_t episode_rng_for(const AtariEnvState* s) {
    if (s->seed_pool_size > 0) {
        uint64_t slot = (uint64_t)((s->group_id + s->ep_num) % s->seed_pool_size);
        return seed_hash3(s->base_seed, 0ULL, slot);
    }
    return seed_hash3(s->base_seed, (uint64_t)s->group_id, (uint64_t)s->ep_num);
}

ATARI_DEV static inline void dispatch_reset(AtariEnvState* s) {
    memset(&s->g, 0, sizeof(s->g));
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

ATARI_DEV static inline float dispatch_tick(AtariEnvState* s, int ale_action, int* life_lost, int* game_over) {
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

/* Advance one AtariEnvState by frameskip ticks with sticky actions & auto-reset.
 * Returns the integer boundary code (0..3).
 */
ATARI_DEV static inline int32_t step_state_core(
    AtariEnvState* s,
    int act_idx,
    float* out_raw_rew,
    float* out_rew,
    uint8_t* out_term,
    uint8_t* out_trunc,
    float* out_ep_score,
    int32_t* out_ep_len,
    int32_t* out_ep_num
) {
    int ale_req = clampi(act_idx, 0, NUM_FULL_ACTIONS - 1);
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

    int32_t boundary = BOUNDARY_NONE;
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

    if (out_raw_rew) *out_raw_rew = step_raw;
    if (out_rew) *out_rew = agent_rew;
    if (out_term) *out_term = (uint8_t)(boundary == BOUNDARY_GAME_OVER);
    if (out_trunc) *out_trunc = (uint8_t)(boundary == BOUNDARY_TRUNCATED);

    if (boundary >= BOUNDARY_GAME_OVER) {
        if (out_ep_score) *out_ep_score = s->running_ep_score;
        if (out_ep_len) *out_ep_len = s->ep_steps;
        if (out_ep_num) *out_ep_num = s->ep_num;
        s->ep_num++;
        s->rng_state = episode_rng_for(s);
        dispatch_reset(s);
    } else {
        if (out_ep_score) *out_ep_score = 0.0f;
        if (out_ep_len) *out_ep_len = 0;
        if (out_ep_num) *out_ep_num = s->ep_num;
    }
    return boundary;
}

/* Single-source per-env configuration & deterministic reset (used by CPU and CUDA). */
ATARI_DEV static inline void init_env_state(
    AtariEnvState* s,
    int32_t game_id,
    int32_t obs_mode,
    int32_t reward_mode,
    int32_t frameskip,
    int32_t max_steps_without_reward,
    int32_t max_episode_steps,
    int32_t seed_pool_size,
    int32_t variant_id,
    float speed_scale,
    float sticky_prob,
    uint64_t seed,
    int32_t group_id,
    int32_t member_id,
    int reset_step_count
) {
    s->base_seed = seed;
    s->group_id = group_id;
    s->ep_num = 0;
    s->game_id = game_id;
    s->frameskip = frameskip > 0 ? frameskip : 1;
    s->obs_mode = obs_mode;
    s->reward_mode = reward_mode;
    s->seed_pool_size = seed_pool_size > 0 ? seed_pool_size : 0;
    s->variant_id = variant_id;
    s->speed_scale = (speed_scale > 0.0f) ? clampf(speed_scale, 0.25f, 4.0f) : 1.0f;
    s->sticky_prob = sticky_prob;
    s->max_steps_without_reward = max_steps_without_reward > 0 ? max_steps_without_reward : 4500;
    s->max_episode_steps = max_episode_steps > 0 ? max_episode_steps : 2500;
    if (reset_step_count) s->step_count = 0;
    s->rng_state = episode_rng_for(s);
    s->sticky_rng = seed_hash3(seed ^ 0x9E3779B97F4A7C15ULL, (uint64_t)group_id, (uint64_t)member_id);
    dispatch_reset(s);
}

/* Single-source state-ring replay advancement (for deterministic 1-state + k-action replay). */
ATARI_DEV static inline void replay_step_state_ring(
    AtariEnvState* st,
    AtariEnvState* ring,
    int32_t fs,
    int32_t action
) {
    int32_t bnd = step_state_core(st, action, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
    if (bnd >= BOUNDARY_GAME_OVER || fs <= 1) {
        for (int k = 0; k < fs; k++) ring[k] = *st;
    } else {
        for (int k = 0; k < fs - 1; k++) ring[k] = ring[k + 1];
        ring[fs - 1] = *st;
    }
}

/* Single-source per-env GAE(lambda) reverse scan (identical on CPU OpenMP and CUDA). */
ATARI_HD static inline void compute_gae_env(
    int32_t T,
    int32_t N,
    int32_t i,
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

/* Single-source per-env IMPALA V-trace scan (identical on CPU OpenMP and CUDA). */
ATARI_HD static inline void compute_vtrace_env(
    int32_t T,
    int32_t N,
    int32_t i,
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

#endif /* ATARI_C_CORE_H */
