/*
 * atari_c_engine.c — Vectorized pure-C11 visual Atari engine runtime.
 * Supports seed pools (seed_pool_size), visual/dynamics variant_id,
 * continuous speed_scale drift, heterogeneous per-env configs, masked stepping,
 * state-only mode, deterministic replay reconstruction, and instant vec_configure().
 */

#include <stdio.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "atari_core.h"
#include "render_rgb.h"

int atari_c_num_games(void) { return NUM_GAMES; }

int atari_c_rgb_height(void) { return RGB_H; }

int atari_c_rgb_width(void) { return RGB_W; }

size_t atari_c_state_nbytes(void) { return sizeof(AtariEnvState); }
size_t atari_c_state_game_id_offset(void) { return offsetof(AtariEnvState, game_id); }

static inline void render_rgb_chw(const AtariEnvState* s, uint8_t* restrict dst_chw) {
    uint8_t tmp[RGB_SIZE];
    dispatch_render_rgb(s, tmp);
    const int hw = RGB_H * RGB_W;
    uint8_t* restrict r = dst_chw;
    uint8_t* restrict g = dst_chw + hw;
    uint8_t* restrict b = dst_chw + 2 * hw;
    const uint8_t* restrict src = tmp;
    for (int p = 0; p < hw; p++) {
        r[p] = src[3 * p];
        g[p] = src[3 * p + 1];
        b[p] = src[3 * p + 2];
    }
}

static inline void write_obs(VecAtariC* vec, int i, int reset_stack) {
    if (vec->render_mode == RENDER_STATE_ONLY || vec->rgb_observations == NULL) return;
    if (vec->render_mode == RENDER_RGB_SINGLE) {
        uint8_t* dst = vec->rgb_observations + (size_t)i * RGB_SIZE;
        render_rgb_chw(&vec->envs[i], dst);
        return;
    }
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

void atari_c_vec_reset(VecAtariC* vec, uint64_t seed) {
    const int n = vec->num_envs;
    vec->ep_log_count = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(vec->num_threads) if(n >= 64 && vec->num_threads > 1)
#endif
    for (int i = 0; i < n; i++) {
        init_env_state(
            &vec->envs[i],
            vec->game_id, vec->obs_mode, vec->reward_mode,
            vec->frameskip, vec->max_steps_without_reward, vec->max_episode_steps,
            vec->seed_pool_size, vec->variant_id, vec->speed_scale, vec->sticky_prob,
            seed, i, 0, 1
        );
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
    int seed_pool_size,
    int frameskip,
    int max_episode_steps,
    int max_steps_without_reward
) {
    vec->obs_mode = obs_mode;
    vec->reward_mode = reward_mode;
    vec->sticky_prob = clampf(sticky_prob, 0.0f, 1.0f);
    vec->variant_id = variant_id;
    vec->speed_scale = (speed_scale > 0.0f) ? clampf(speed_scale, 0.25f, 4.0f) : 1.0f;
    vec->seed_pool_size = (seed_pool_size > 0) ? seed_pool_size : 0;
    if (frameskip > 0) vec->frameskip = frameskip;
    if (max_episode_steps > 0) vec->max_episode_steps = max_episode_steps;
    if (max_steps_without_reward > 0) vec->max_steps_without_reward = max_steps_without_reward;
    for (int i = 0; i < vec->num_envs; i++) {
        AtariEnvState* s = &vec->envs[i];
        s->obs_mode = vec->obs_mode;
        s->reward_mode = vec->reward_mode;
        s->sticky_prob = vec->sticky_prob;
        s->variant_id = vec->variant_id;
        s->speed_scale = vec->speed_scale;
        s->seed_pool_size = vec->seed_pool_size;
        if (frameskip > 0) s->frameskip = frameskip;
        if (max_episode_steps > 0) s->max_episode_steps = max_episode_steps;
        if (max_steps_without_reward > 0) s->max_steps_without_reward = max_steps_without_reward;
    }
}

void atari_c_vec_configure_envs(
    VecAtariC* vec,
    const int32_t* game_ids,
    const int32_t* obs_modes,
    const int32_t* reward_modes,
    const float* sticky_probs,
    const int32_t* variant_ids,
    const float* speed_scales,
    const int32_t* seed_pool_sizes,
    const uint64_t* seeds,
    const int32_t* frameskips,
    const int32_t* max_episode_steps,
    const int32_t* max_steps_without_reward,
    int local_n
) {
    const int n = vec->num_envs;
    vec->ep_log_count = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(vec->num_threads) if(n >= 64 && vec->num_threads > 1)
#endif
    for (int i = 0; i < n; i++) {
        int gid = clampi(game_ids[i], 0, NUM_GAMES - 1);
        int om = (obs_modes[i] == OBS_PARTIAL) ? OBS_PARTIAL : OBS_FULL;
        int rm = (reward_modes[i] == REWARD_EPISODIC) ? REWARD_EPISODIC : REWARD_DENSE;
        float sp_sticky = clampf(sticky_probs[i], 0.0f, 1.0f);
        int vid = variant_ids[i];
        float sp_raw = (speed_scales[i] > 0.0f) ? clampf(speed_scales[i], 0.25f, 4.0f) : 1.0f;
        int pool = (seed_pool_sizes[i] > 0) ? seed_pool_sizes[i] : 0;
        int fsk = (frameskips && frameskips[i] > 0) ? frameskips[i] : vec->frameskip;
        int max_ep = (max_episode_steps && max_episode_steps[i] > 0) ? max_episode_steps[i] : vec->max_episode_steps;
        int max_nr = (max_steps_without_reward && max_steps_without_reward[i] > 0)
            ? max_steps_without_reward[i] : vec->max_steps_without_reward;
        int local_i = (local_n > 0) ? (i % local_n) : i;
        init_env_state(
            &vec->envs[i],
            gid, om, rm,
            fsk, max_nr, max_ep,
            pool, vid, sp_raw, sp_sticky,
            seeds[i], local_i, 0, 1
        );
        write_obs(vec, i, 1);
        vec->rewards[i] = 0.0f;
        vec->raw_rewards[i] = 0.0f;
        vec->terminals[i] = 0;
        vec->truncations[i] = 1;
        vec->boundaries[i] = BOUNDARY_TRUNCATED;
        vec->ep_scores[i] = 0.0f;
        vec->ep_lengths[i] = 0;
        vec->ep_nums[i] = 0;
    }
    if (n > 0) {
        vec->game_id = vec->envs[0].game_id;
    }
}

static inline void step_one(VecAtariC* vec, int i, int parallel) {
    int32_t boundary = step_state_core(
        &vec->envs[i],
        vec->actions[i],
        &vec->raw_rewards[i],
        &vec->rewards[i],
        &vec->terminals[i],
        &vec->truncations[i],
        &vec->ep_scores[i],
        &vec->ep_lengths[i],
        &vec->ep_nums[i]
    );
    vec->boundaries[i] = boundary;
    if (boundary >= BOUNDARY_GAME_OVER && vec->ep_log_scores != NULL) {
#ifdef _OPENMP
        if (parallel) {
            #pragma omp critical(atari_c_ep_log)
            {
                int pos = vec->ep_log_count++;
                if (pos < vec->ep_log_cap) {
                    vec->ep_log_scores[pos] = vec->ep_scores[i];
                    vec->ep_log_envs[pos] = i;
                }
            }
        } else
#endif
        {
            (void)parallel;
            int pos = vec->ep_log_count++;
            if (pos < vec->ep_log_cap) {
                vec->ep_log_scores[pos] = vec->ep_scores[i];
                vec->ep_log_envs[pos] = i;
            }
        }
    }
    write_obs(vec, i, boundary >= BOUNDARY_GAME_OVER);
}

void atari_c_vec_step(VecAtariC* vec) {
    const int n = vec->num_envs;
#ifdef _OPENMP
    if (n >= 64 && vec->num_threads > 1) {
        int i;
        #pragma omp parallel for schedule(static) num_threads(vec->num_threads)
        for (i = 0; i < n; i++) step_one(vec, i, 1);
        return;
    }
#endif
    for (int i = 0; i < n; i++) step_one(vec, i, 0);
}

void atari_c_vec_step_masked(VecAtariC* vec, const uint8_t* active_mask) {
    if (active_mask == NULL) {
        atari_c_vec_step(vec);
        return;
    }
    const int n = vec->num_envs;
#ifdef _OPENMP
    if (n >= 64 && vec->num_threads > 1) {
        int i;
        #pragma omp parallel for schedule(static) num_threads(vec->num_threads)
        for (i = 0; i < n; i++) {
            if (active_mask[i]) {
                step_one(vec, i, 1);
            } else {
                vec->rewards[i] = 0.0f;
                vec->raw_rewards[i] = 0.0f;
                vec->terminals[i] = 0;
                vec->truncations[i] = 0;
                vec->boundaries[i] = BOUNDARY_NONE;
                vec->ep_scores[i] = 0.0f;
                vec->ep_lengths[i] = 0;
            }
        }
        return;
    }
#endif
    for (int i = 0; i < n; i++) {
        if (active_mask[i]) {
            step_one(vec, i, 0);
        } else {
            vec->rewards[i] = 0.0f;
            vec->raw_rewards[i] = 0.0f;
            vec->terminals[i] = 0;
            vec->truncations[i] = 0;
            vec->boundaries[i] = BOUNDARY_NONE;
            vec->ep_scores[i] = 0.0f;
            vec->ep_lengths[i] = 0;
        }
    }
}

void atari_c_vec_switch_game(VecAtariC* vec, int new_game_id, uint64_t seed) {
    if (new_game_id < 0 || new_game_id >= NUM_GAMES) return;
    vec->game_id = new_game_id;
    vec->ep_log_count = 0;
    const int n = vec->num_envs;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(vec->num_threads) if(n >= 64 && vec->num_threads > 1)
#endif
    for (int i = 0; i < n; i++) {
        AtariEnvState* s = &vec->envs[i];
        vec->ep_scores[i] = s->running_ep_score;
        vec->ep_lengths[i] = s->ep_steps;
        vec->ep_nums[i] = s->ep_num;
        init_env_state(
            s,
            new_game_id, vec->obs_mode, vec->reward_mode,
            vec->frameskip, vec->max_steps_without_reward, vec->max_episode_steps,
            vec->seed_pool_size, vec->variant_id, vec->speed_scale, vec->sticky_prob,
            seed, i, 0, 0
        );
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
    const int n = vec->num_envs;
    vec->ep_log_count = 0;
    memcpy(vec->envs, in_bytes, (size_t)n * sizeof(AtariEnvState));
    const AtariEnvState* s0 = &vec->envs[0];
    if (s0->game_id >= 0 && s0->game_id < NUM_GAMES) {
        vec->game_id = s0->game_id;
    }
    vec->obs_mode = s0->obs_mode;
    vec->reward_mode = s0->reward_mode;
    vec->sticky_prob = s0->sticky_prob;
    vec->variant_id = s0->variant_id;
    vec->speed_scale = s0->speed_scale;
    vec->seed_pool_size = s0->seed_pool_size;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(vec->num_threads) if(n >= 64 && vec->num_threads > 1)
#endif
    for (int i = 0; i < n; i++) {
        write_obs(vec, i, 1);
    }
}

void atari_c_render_rgb(const VecAtariC* vec, int idx, uint8_t* out_rgb) {
    if (idx < 0 || idx >= vec->num_envs || out_rgb == NULL) return;
    dispatch_render_rgb(&vec->envs[idx], out_rgb);
}

void atari_c_render_states_chw(const AtariEnvState* states, int count, uint8_t* out_chw, int num_threads) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(num_threads) if(count >= 32 && num_threads > 1)
#endif
    for (int i = 0; i < count; i++) {
        render_rgb_chw(&states[i], out_chw + (size_t)i * RGB_SIZE);
    }
}

void atari_c_replay_states_chw(
    const AtariEnvState* start_states,
    const int32_t* actions,
    const uint8_t* pre_pads,
    int count,
    int frame_stack,
    int n_step,
    uint8_t* out_obs_chw,
    uint8_t* out_next_chw,
    int num_threads
) {
    const int fs = clampi(frame_stack, 1, 16);
    const int ns = clampi(n_step, 1, 16);
    const int total_acts = (fs - 1) + ns;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(num_threads) if(count >= 32 && num_threads > 1)
#endif
    for (int i = 0; i < count; i++) {
        AtariEnvState st = start_states[i];
        int pad = pre_pads ? clampi((int)pre_pads[i], 0, fs - 1) : 0;
        const int32_t* acts = actions + (size_t)i * (size_t)total_acts;
        uint8_t ring[16 * RGB_SIZE];
        render_rgb_chw(&st, ring);
        for (int k = 1; k < fs; k++) {
            memcpy(ring + (size_t)k * RGB_SIZE, ring, RGB_SIZE);
        }
        int steps_to_obs = (fs - 1) - pad;
        for (int step = 0; step < steps_to_obs; step++) {
            int32_t b = step_state_core(&st, acts[step], NULL, NULL, NULL, NULL, NULL, NULL, NULL);
            if (b >= BOUNDARY_GAME_OVER) {
                render_rgb_chw(&st, ring);
                for (int k = 1; k < fs; k++) memcpy(ring + (size_t)k * RGB_SIZE, ring, RGB_SIZE);
            } else if (fs > 1) {
                memmove(ring, ring + RGB_SIZE, (size_t)(fs - 1) * RGB_SIZE);
                render_rgb_chw(&st, ring + (size_t)(fs - 1) * RGB_SIZE);
            } else {
                render_rgb_chw(&st, ring);
            }
        }
        if (out_obs_chw) {
            memcpy(out_obs_chw + (size_t)i * (size_t)fs * RGB_SIZE, ring, (size_t)fs * RGB_SIZE);
        }
        if (out_next_chw) {
            for (int step = 0; step < ns; step++) {
                int32_t b = step_state_core(&st, acts[steps_to_obs + step], NULL, NULL, NULL, NULL, NULL, NULL, NULL);
                if (b >= BOUNDARY_GAME_OVER) {
                    render_rgb_chw(&st, ring);
                    for (int k = 1; k < fs; k++) memcpy(ring + (size_t)k * RGB_SIZE, ring, RGB_SIZE);
                } else if (fs > 1) {
                    memmove(ring, ring + RGB_SIZE, (size_t)(fs - 1) * RGB_SIZE);
                    render_rgb_chw(&st, ring + (size_t)(fs - 1) * RGB_SIZE);
                } else {
                    render_rgb_chw(&st, ring);
                }
            }
            memcpy(out_next_chw + (size_t)i * (size_t)fs * RGB_SIZE, ring, (size_t)fs * RGB_SIZE);
        }
    }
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
    float* out_ret,
    int num_threads
) {
    const int nt = (num_threads > 1) ? num_threads : 1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt) if(N >= 256 && nt > 1)
#else
    (void)nt;
#endif
    for (int i = 0; i < N; i++) {
        compute_gae_env(T, N, i, rewards, values, dones, next_value, next_done, gamma, gae_lambda, out_adv, out_ret);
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
    float* out_pg_adv,
    int num_threads
) {
    const int nt = (num_threads > 1) ? num_threads : 1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt) if(N >= 256 && nt > 1)
#else
    (void)nt;
#endif
    for (int i = 0; i < N; i++) {
        compute_vtrace_env(T, N, i, log_rhos, discounts, rewards, values, bootstrap_value, rho_bar, c_bar, out_vs, out_pg_adv);
    }
}
