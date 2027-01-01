/*
 * atari_cuda.cu — Zero-PyTorch single-source CUDA engine, shared-memory GPU
 * rasterizer, deterministic state-replay kernels, fused GAE/V-trace, and
 * standard DLPack C ABI for Cartridge (`cartridge._atari_cuda`).
 *
 * Compiles with `nvcc` against the exact same `atari_core.h` & `render_rgb.h`
 * used by the pure-C11 CPU engine, guaranteeing bit-exact physics and pixels.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "atari_core.h"
#include "render_rgb.h"

/* -------------------------------------------------------------------------
 * Minimal Standard DLPack C ABI (compatible with PyTorch, JAX, CuPy)
 * ------------------------------------------------------------------------- */
typedef enum {
    kDLCPU = 1,
    kDLCUDA = 2,
} DLDeviceType;

typedef enum {
    kDLInt = 0U,
    kDLUInt = 1U,
    kDLFloat = 2U,
    kDLBfloat = 4U,
} DLDataTypeCode;

typedef struct {
    int32_t device_type;
    int32_t device_id;
} DLDevice;

typedef struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} DLDataType;

typedef struct {
    void* data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(struct DLManagedTensor* self);
} DLManagedTensor;

/* Output render format codes */
enum CudaObsFormat {
    FMT_NCHW_U8 = 0,
    FMT_NHWC_U8 = 1,
    FMT_NCHW_F32 = 2,
    FMT_NHWC_F32 = 3,
    FMT_NHWC_BF16 = 4,
    FMT_NCHW_BF16 = 5,
    FMT_NONE = 6,
};

#define CUDA_CHECK_PY(expr) do {                                                \
    cudaError_t _err = (expr);                                                  \
    if (_err != cudaSuccess) {                                                  \
        PyErr_Format(PyExc_RuntimeError, "CUDA error (%s:%d): %s",              \
                     __FILE__, __LINE__, cudaGetErrorString(_err));             \
        return NULL;                                                            \
    }                                                                           \
} while (0)

__device__ static inline uint16_t f32_to_bf16_bits(float v) {
#if __CUDA_ARCH__ >= 800
    __nv_bfloat16 b = __float2bfloat16(v);
    uint16_t bits;
    memcpy(&bits, &b, sizeof(bits));
    return bits;
#else
    uint32_t u = __float_as_uint(v);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
#endif
}

/* -------------------------------------------------------------------------
 * CUDA Kernels: Reset, Configure, Switch, Step
 * ------------------------------------------------------------------------- */
__global__ void k_vec_reset(
    AtariEnvState* __restrict__ envs,
    AtariEnvState* __restrict__ state_ring,
    int32_t* __restrict__ ring_head,
    float* __restrict__ rewards,
    float* __restrict__ raw_rewards,
    uint8_t* __restrict__ terminals,
    uint8_t* __restrict__ truncations,
    int32_t* __restrict__ boundaries,
    float* __restrict__ ep_scores,
    int32_t* __restrict__ ep_lengths,
    int32_t* __restrict__ ep_nums,
    int32_t n,
    int32_t fs,
    int32_t game_id,
    int32_t frameskip,
    int32_t obs_mode,
    int32_t reward_mode,
    int32_t seed_pool_size,
    int32_t variant_id,
    float speed_scale,
    float sticky_prob,
    int32_t max_steps_without_reward,
    int32_t max_episode_steps,
    uint64_t seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    AtariEnvState* s = &envs[i];
    init_env_state(
        s,
        game_id, obs_mode, reward_mode,
        frameskip, max_steps_without_reward, max_episode_steps,
        seed_pool_size, variant_id, speed_scale, sticky_prob,
        seed, i, 0, 1
    );
    for (int f = 0; f < fs; f++) {
        state_ring[(size_t)f * (size_t)n + (size_t)i] = *s;
    }
    ring_head[i] = fs - 1;
    rewards[i] = 0.0f;
    raw_rewards[i] = 0.0f;
    terminals[i] = 0;
    truncations[i] = 0;
    boundaries[i] = BOUNDARY_NONE;
    ep_scores[i] = 0.0f;
    ep_lengths[i] = 0;
    ep_nums[i] = 0;
}

__global__ void k_vec_configure(
    AtariEnvState* __restrict__ envs,
    int32_t n,
    int32_t obs_mode,
    int32_t reward_mode,
    float sticky_prob,
    int32_t variant_id,
    float speed_scale,
    int32_t seed_pool_size,
    int32_t frameskip,
    int32_t max_episode_steps,
    int32_t max_steps_without_reward
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    AtariEnvState* s = &envs[i];
    s->obs_mode = obs_mode;
    s->reward_mode = reward_mode;
    s->sticky_prob = sticky_prob;
    s->variant_id = variant_id;
    s->speed_scale = speed_scale;
    s->seed_pool_size = seed_pool_size;
    if (frameskip > 0) s->frameskip = frameskip;
    if (max_episode_steps > 0) s->max_episode_steps = max_episode_steps;
    if (max_steps_without_reward > 0) s->max_steps_without_reward = max_steps_without_reward;
}

__global__ void k_vec_switch_game(
    AtariEnvState* __restrict__ envs,
    AtariEnvState* __restrict__ state_ring,
    int32_t* __restrict__ ring_head,
    float* __restrict__ rewards,
    float* __restrict__ raw_rewards,
    uint8_t* __restrict__ terminals,
    uint8_t* __restrict__ truncations,
    int32_t* __restrict__ boundaries,
    float* __restrict__ ep_scores,
    int32_t* __restrict__ ep_lengths,
    int32_t* __restrict__ ep_nums,
    int32_t n,
    int32_t fs,
    int32_t new_game_id,
    int32_t obs_mode,
    int32_t reward_mode,
    float sticky_prob,
    int32_t variant_id,
    float speed_scale,
    int32_t seed_pool_size,
    uint64_t seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    AtariEnvState* s = &envs[i];
    ep_scores[i] = s->running_ep_score;
    ep_lengths[i] = s->ep_steps;
    ep_nums[i] = s->ep_num;
    init_env_state(
        s,
        new_game_id, obs_mode, reward_mode,
        s->frameskip, s->max_steps_without_reward, s->max_episode_steps,
        seed_pool_size, variant_id, speed_scale, sticky_prob,
        seed, i, 0, 0
    );
    for (int f = 0; f < fs; f++) {
        state_ring[(size_t)f * (size_t)n + (size_t)i] = *s;
    }
    ring_head[i] = fs - 1;
    rewards[i] = 0.0f;
    raw_rewards[i] = 0.0f;
    terminals[i] = 0;
    truncations[i] = 1;
    boundaries[i] = BOUNDARY_TRUNCATED;
}

__global__ void k_vec_configure_envs(
    AtariEnvState* __restrict__ envs,
    AtariEnvState* __restrict__ state_ring,
    int32_t* __restrict__ ring_head,
    float* __restrict__ rewards,
    float* __restrict__ raw_rewards,
    uint8_t* __restrict__ terminals,
    uint8_t* __restrict__ truncations,
    int32_t* __restrict__ boundaries,
    float* __restrict__ ep_scores,
    int32_t* __restrict__ ep_lengths,
    int32_t* __restrict__ ep_nums,
    const int32_t* __restrict__ game_ids,
    const int32_t* __restrict__ obs_modes,
    const int32_t* __restrict__ reward_modes,
    const float* __restrict__ sticky_probs,
    const int32_t* __restrict__ variant_ids,
    const float* __restrict__ speed_scales,
    const int32_t* __restrict__ seed_pool_sizes,
    const uint64_t* __restrict__ seeds,
    const int32_t* __restrict__ frameskips,
    const int32_t* __restrict__ max_episode_steps_arr,
    const int32_t* __restrict__ max_steps_without_reward_arr,
    int32_t n,
    int32_t fs,
    int32_t frameskip,
    int32_t max_steps_without_reward,
    int32_t max_episode_steps,
    int32_t local_n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    AtariEnvState* s = &envs[i];
    int gid = clampi(game_ids[i], 0, NUM_GAMES - 1);
    int om = (obs_modes[i] == OBS_PARTIAL) ? OBS_PARTIAL : OBS_FULL;
    int rm = (reward_modes[i] == REWARD_EPISODIC) ? REWARD_EPISODIC : REWARD_DENSE;
    float stk = clampf(sticky_probs[i], 0.0f, 1.0f);
    int vid = variant_ids[i];
    float sp_raw = (speed_scales[i] > 0.0f) ? clampf(speed_scales[i], 0.25f, 4.0f) : 1.0f;
    int pool = (seed_pool_sizes[i] > 0) ? seed_pool_sizes[i] : 0;
    int fsk = (frameskips != nullptr && frameskips[i] > 0) ? frameskips[i] : frameskip;
    int max_ep = (max_episode_steps_arr != nullptr && max_episode_steps_arr[i] > 0) ? max_episode_steps_arr[i] : max_episode_steps;
    int max_nr = (max_steps_without_reward_arr != nullptr && max_steps_without_reward_arr[i] > 0) ? max_steps_without_reward_arr[i] : max_steps_without_reward;
    int local_i = (local_n > 0) ? (i % local_n) : i;
    init_env_state(
        s,
        gid, om, rm,
        fsk, max_nr, max_ep,
        pool, vid, sp_raw, stk,
        seeds[i], local_i, 0, 1
    );
    for (int f = 0; f < fs; f++) {
        state_ring[(size_t)f * (size_t)n + (size_t)i] = *s;
    }
    ring_head[i] = fs - 1;
    rewards[i] = 0.0f;
    raw_rewards[i] = 0.0f;
    terminals[i] = 0;
    truncations[i] = 1;
    boundaries[i] = BOUNDARY_TRUNCATED;
    ep_scores[i] = 0.0f;
    ep_lengths[i] = 0;
    ep_nums[i] = 0;
}

__global__ void k_vec_step(
    AtariEnvState* __restrict__ envs,
    AtariEnvState* __restrict__ state_ring,
    int32_t* __restrict__ ring_head,
    const int32_t* __restrict__ actions,
    const uint8_t* __restrict__ active_mask,
    float* __restrict__ rewards,
    float* __restrict__ raw_rewards,
    uint8_t* __restrict__ terminals,
    uint8_t* __restrict__ truncations,
    int32_t* __restrict__ boundaries,
    float* __restrict__ ep_scores,
    int32_t* __restrict__ ep_lengths,
    int32_t* __restrict__ ep_nums,
    float* __restrict__ ep_log_scores,
    int32_t* __restrict__ ep_log_envs,
    int32_t* __restrict__ ep_log_count,
    int32_t ep_log_cap,
    int32_t n,
    int32_t fs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (active_mask != nullptr && !active_mask[i]) {
        rewards[i] = 0.0f;
        raw_rewards[i] = 0.0f;
        terminals[i] = 0;
        truncations[i] = 0;
        boundaries[i] = BOUNDARY_NONE;
        ep_scores[i] = 0.0f;
        ep_lengths[i] = 0;
        return;
    }
    AtariEnvState* s = &envs[i];
    int32_t boundary = step_state_core(
        s,
        actions[i],
        &raw_rewards[i],
        &rewards[i],
        &terminals[i],
        &truncations[i],
        &ep_scores[i],
        &ep_lengths[i],
        &ep_nums[i]
    );
    boundaries[i] = boundary;
    if (boundary >= BOUNDARY_GAME_OVER && ep_log_count != nullptr) {
        int pos = atomicAdd(ep_log_count, 1);
        if (pos < ep_log_cap) {
            ep_log_scores[pos] = ep_scores[i];
            ep_log_envs[pos] = i;
        }
    }
    if (boundary >= BOUNDARY_GAME_OVER || fs <= 1) {
        for (int f = 0; f < fs; f++) {
            state_ring[(size_t)f * (size_t)n + (size_t)i] = *s;
        }
        ring_head[i] = fs - 1;
    } else {
        int32_t next_head = (ring_head[i] + 1) % fs;
        state_ring[(size_t)next_head * (size_t)n + (size_t)i] = *s;
        ring_head[i] = next_head;
    }
}

__global__ void k_eval_init(
    const int32_t* __restrict__ quotas,
    int32_t* __restrict__ counts,
    uint8_t* __restrict__ active,
    float* __restrict__ sums,
    int32_t n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    counts[i] = 0;
    sums[i] = 0.0f;
    active[i] = (quotas[i] > 0) ? 1 : 0;
}

__global__ void k_eval_update(
    const int32_t* __restrict__ boundaries,
    const float* __restrict__ ep_scores,
    const int32_t* __restrict__ quotas,
    int32_t* __restrict__ counts,
    uint8_t* __restrict__ active,
    float* __restrict__ sums,
    int32_t* __restrict__ remaining,
    int32_t n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (active[i] && boundaries[i] >= BOUNDARY_GAME_OVER) {
        sums[i] += ep_scores[i];
        int c = counts[i] + 1;
        counts[i] = c;
        atomicSub(remaining, 1);
        if (c >= quotas[i]) {
            active[i] = 0;
        }
    }
}

/* Broadcast restored envs across all frame-stack ring slots */
__global__ void k_broadcast_state_ring(
    const AtariEnvState* __restrict__ envs,
    AtariEnvState* __restrict__ state_ring,
    int32_t* __restrict__ ring_head,
    int32_t n,
    int32_t fs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    AtariEnvState s = envs[i];
    for (int f = 0; f < fs; f++) {
        state_ring[(size_t)f * (size_t)n + (size_t)i] = s;
    }
    ring_head[i] = fs - 1;
}

/* -------------------------------------------------------------------------
 * Shared-Memory GPU Rasterizer (1 block of 128 threads per 64x64 frame)
 * Writes directly to target memory layout & dtype in VRAM (zero transpose!).
 * ------------------------------------------------------------------------- */
template <int OutFmt>
__device__ static inline void write_smem_pixels(
    const uint8_t* __restrict__ fb,
    int partial,
    int cx,
    int cy,
    const ThemePalette* p,
    void* __restrict__ out_ptr,
    int32_t item_idx,
    int32_t frame_slot,
    int32_t fs
) {
    const int c_total = fs * 3;
    const int c_base = frame_slot * 3;
    const int hw = RGB_H * RGB_W;
    const float inv255 = 1.0f / 255.0f;

    for (int pix = threadIdx.x; pix < hw; pix += blockDim.x) {
        uint8_t r = fb[3 * pix + 0];
        uint8_t g = fb[3 * pix + 1];
        uint8_t b = fb[3 * pix + 2];
        if (partial) {
            fog_pixel(pix & 63, pix >> 6, cx, cy, p, &r, &g, &b);
        }
        if constexpr (OutFmt == FMT_NCHW_U8) {
            uint8_t* dst = (uint8_t*)out_ptr + ((size_t)item_idx * (size_t)c_total + (size_t)c_base) * (size_t)hw;
            dst[pix] = r; dst[hw + pix] = g; dst[2 * hw + pix] = b;
        } else if constexpr (OutFmt == FMT_NHWC_U8) {
            uint8_t* dst = (uint8_t*)out_ptr + ((size_t)item_idx * (size_t)hw + (size_t)pix) * (size_t)c_total + (size_t)c_base;
            dst[0] = r; dst[1] = g; dst[2] = b;
        } else if constexpr (OutFmt == FMT_NCHW_F32) {
            float* dst = (float*)out_ptr + ((size_t)item_idx * (size_t)c_total + (size_t)c_base) * (size_t)hw;
            dst[pix] = (float)r * inv255; dst[hw + pix] = (float)g * inv255; dst[2 * hw + pix] = (float)b * inv255;
        } else if constexpr (OutFmt == FMT_NHWC_F32) {
            float* dst = (float*)out_ptr + ((size_t)item_idx * (size_t)hw + (size_t)pix) * (size_t)c_total + (size_t)c_base;
            dst[0] = (float)r * inv255; dst[1] = (float)g * inv255; dst[2] = (float)b * inv255;
        } else if constexpr (OutFmt == FMT_NHWC_BF16) {
            uint16_t* dst = (uint16_t*)out_ptr + ((size_t)item_idx * (size_t)hw + (size_t)pix) * (size_t)c_total + (size_t)c_base;
            dst[0] = f32_to_bf16_bits((float)r * inv255);
            dst[1] = f32_to_bf16_bits((float)g * inv255);
            dst[2] = f32_to_bf16_bits((float)b * inv255);
        } else {
            uint16_t* dst = (uint16_t*)out_ptr + ((size_t)item_idx * (size_t)c_total + (size_t)c_base) * (size_t)hw;
            dst[pix] = f32_to_bf16_bits((float)r * inv255);
            dst[hw + pix] = f32_to_bf16_bits((float)g * inv255);
            dst[2 * hw + pix] = f32_to_bf16_bits((float)b * inv255);
        }
    }
}

__device__ static inline void smem_render_and_write_frame(
    const AtariEnvState* __restrict__ st,
    void* __restrict__ out_ptr,
    int32_t item_idx,
    int32_t frame_slot,
    int32_t fs,
    int32_t out_fmt
) {
    __shared__ uint8_t fb[RGB_SIZE];
    __shared__ int s_px;
    __shared__ int s_py;

    const ThemePalette* p = (st->variant_id == 1) ? &PALETTE_SOLAR : &PALETTE_CLASSIC;
    const uint8_t bg_r = p->bg.r, bg_g = p->bg.g, bg_b = p->bg.b;

    /* Parallel clear of 4096 pixels across 128 threads (32 px/thread) */
    for (int pix = threadIdx.x; pix < RGB_H * RGB_W; pix += blockDim.x) {
        fb[3 * pix + 0] = bg_r;
        fb[3 * pix + 1] = bg_g;
        fb[3 * pix + 2] = bg_b;
    }
    __syncthreads();

    /* Thread 0 draws game sprites/HUD into 12 KB on-chip Shared Memory */
    if (threadIdx.x == 0) {
        int px = 32, py = 32;
        dispatch_render_rgb_body(st, fb, &px, &py);
        s_px = px;
        s_py = py;
    }
    __syncthreads();

    const int partial = (st->obs_mode == OBS_PARTIAL);
    switch (out_fmt) {
        case FMT_NCHW_U8:   write_smem_pixels<FMT_NCHW_U8>(fb, partial, s_px, s_py, p, out_ptr, item_idx, frame_slot, fs); break;
        case FMT_NHWC_U8:   write_smem_pixels<FMT_NHWC_U8>(fb, partial, s_px, s_py, p, out_ptr, item_idx, frame_slot, fs); break;
        case FMT_NCHW_F32:  write_smem_pixels<FMT_NCHW_F32>(fb, partial, s_px, s_py, p, out_ptr, item_idx, frame_slot, fs); break;
        case FMT_NHWC_F32:  write_smem_pixels<FMT_NHWC_F32>(fb, partial, s_px, s_py, p, out_ptr, item_idx, frame_slot, fs); break;
        case FMT_NHWC_BF16: write_smem_pixels<FMT_NHWC_BF16>(fb, partial, s_px, s_py, p, out_ptr, item_idx, frame_slot, fs); break;
        default:            write_smem_pixels<FMT_NCHW_BF16>(fb, partial, s_px, s_py, p, out_ptr, item_idx, frame_slot, fs); break;
    }
}

/* Render live state_ring (shape: fs x N) for all active envs in chronological order (oldest..newest) */
__global__ void k_render_env_ring(
    const AtariEnvState* __restrict__ state_ring,
    const int32_t* __restrict__ ring_head,
    const uint8_t* __restrict__ active_mask,
    void* __restrict__ out_ptr,
    int32_t n,
    int32_t fs,
    int32_t out_fmt
) {
    int bid = blockIdx.x;
    int env_i = bid / fs;
    int f_slot = bid % fs; /* 0 = oldest, fs-1 = newest */
    if (env_i >= n) return;
    if (active_mask != nullptr && !active_mask[env_i]) return;
    int ring_slot = (ring_head[env_i] + 1 + f_slot) % fs;
    const AtariEnvState* st = &state_ring[(size_t)ring_slot * (size_t)n + (size_t)env_i];
    smem_render_and_write_frame(st, out_ptr, env_i, f_slot, fs, out_fmt);
}

/* Render arbitrary flat batch of states: shape (B, fs, sizeof(AtariEnvState)) */
__global__ void k_render_batch_states(
    const AtariEnvState* __restrict__ states,
    void* __restrict__ out_ptr,
    int32_t batch_b,
    int32_t fs,
    int32_t out_fmt
) {
    int bid = blockIdx.x;
    int b = bid / fs;
    int f = bid % fs;
    if (b >= batch_b) return;
    const AtariEnvState* st = &states[(size_t)b * (size_t)fs + (size_t)f];
    smem_render_and_write_frame(st, out_ptr, b, f, fs, out_fmt);
}

/* Fused FIFO-ring render kernel:
 * Ring stores 1 state per (t, env) in shape (T_cap, N_envs, sizeof(AtariEnvState))
 * along with reset_flags (T_cap, N_envs) uint8 (1 when state[t, env] started a fresh stack).
 * Pairs=true renders (obs, next_obs); Pairs=false renders single stacked obs.
 */
template <bool Pairs>
__global__ void k_render_fifo(
    const AtariEnvState* __restrict__ ring_states,
    const uint8_t* __restrict__ ring_resets,
    const int64_t* __restrict__ t_indices,
    const int64_t* __restrict__ env_indices,
    const int32_t* __restrict__ steps_ahead,
    void* __restrict__ out_obs,
    void* __restrict__ out_next_obs,
    int32_t batch_b,
    int32_t t_cap,
    int32_t n_envs,
    int32_t fs,
    int32_t out_fmt
) {
    int bid = blockIdx.x;
    int b;
    int is_next = 0;
    int f_slot;
    if constexpr (Pairs) {
        int total_per_b = 2 * fs;
        b = bid / total_per_b;
        int rem = bid % total_per_b;
        is_next = rem / fs;
        f_slot = rem % fs; /* 0 = oldest (t-(fs-1)), fs-1 = newest (t) */
    } else {
        b = bid / fs;
        f_slot = bid % fs;
    }
    if (b >= batch_b) return;

    int32_t e = (int32_t)env_indices[b];
    int32_t t_end = (int32_t)t_indices[b];
    if constexpr (Pairs) {
        if (is_next) {
            int32_t adv = (steps_ahead != nullptr) ? steps_ahead[b] : 1;
            t_end = (t_end + adv) % t_cap;
        }
    }

    int back = (fs - 1) - f_slot;
    int32_t t_cur = t_end;
    for (int k = 0; k < back; k++) {
        if (ring_resets[(size_t)t_cur * (size_t)n_envs + (size_t)e]) {
            break;
        }
        t_cur = (t_cur - 1 + t_cap) % t_cap;
    }

    const AtariEnvState* st = &ring_states[(size_t)t_cur * (size_t)n_envs + (size_t)e];
    smem_render_and_write_frame(st, (Pairs && is_next) ? out_next_obs : out_obs, b, f_slot, fs, out_fmt);
}

/* Deterministic 1-state + k-action GPU replay kernel (for 160x compressed Reservoir & N-step buffers!).
 * Populates temp_states[b, 0..fs-1] for obs and temp_states[b, fs..2*fs-1] for next_obs.
 */
__global__ void k_replay_to_states(
    const AtariEnvState* __restrict__ start_states,
    const int32_t* __restrict__ actions,
    const uint8_t* __restrict__ pre_pads,
    const int64_t* __restrict__ sort_perm,
    AtariEnvState* __restrict__ out_states_2fs,
    int32_t batch_b,
    int32_t fs,
    int32_t n_step
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_b) return;
    /* Indirect via game_id-sorted permutation so warps run uniform games! */
    int b = (sort_perm != nullptr) ? (int)sort_perm[tid] : tid;

    AtariEnvState st = start_states[b];
    int pad = (pre_pads != nullptr) ? clampi((int)pre_pads[b], 0, fs - 1) : 0;
    int total_acts = (fs - 1) + n_step;
    const int32_t* acts = actions + (size_t)b * (size_t)total_acts;

    AtariEnvState* dst_obs = out_states_2fs + (size_t)b * (size_t)(2 * fs);
    AtariEnvState* dst_next = dst_obs + fs;
    for (int k = 0; k < fs; k++) dst_obs[k] = st;

    int steps_to_obs = (fs - 1) - pad;
    for (int step = 0; step < steps_to_obs; step++) {
        replay_step_state_ring(&st, dst_obs, fs, acts[step]);
    }
    for (int k = 0; k < fs; k++) dst_next[k] = dst_obs[k];

    for (int step = 0; step < n_step; step++) {
        replay_step_state_ring(&st, dst_next, fs, acts[steps_to_obs + step]);
    }
}

/* Render paired (obs, next_obs) from out_states_2fs[B, 2*fs] */
__global__ void k_render_2fs_pairs(
    const AtariEnvState* __restrict__ states_2fs,
    void* __restrict__ out_obs,
    void* __restrict__ out_next_obs,
    int32_t batch_b,
    int32_t fs,
    int32_t out_fmt
) {
    int bid = blockIdx.x;
    int total_per_b = 2 * fs;
    int b = bid / total_per_b;
    int rem = bid % total_per_b;
    int is_next = rem / fs;
    int f_slot = rem % fs;
    if (b >= batch_b) return;
    const AtariEnvState* st = &states_2fs[(size_t)b * (size_t)total_per_b + (size_t)rem];
    smem_render_and_write_frame(st, is_next ? out_next_obs : out_obs, b, f_slot, fs, out_fmt);
}

/* -------------------------------------------------------------------------
 * Fused Single-Launch CUDA GAE & V-Trace Kernels (1 thread per env!)
 * ------------------------------------------------------------------------- */
__global__ void k_compute_gae_cuda(
    int32_t T,
    int32_t N,
    const float* __restrict__ rewards,
    const float* __restrict__ values,
    const float* __restrict__ dones,
    const float* __restrict__ next_value,
    const float* __restrict__ next_done,
    float gamma,
    float gae_lambda,
    float* __restrict__ out_adv,
    float* __restrict__ out_ret
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    compute_gae_env(T, N, i, rewards, values, dones, next_value, next_done, gamma, gae_lambda, out_adv, out_ret);
}

__global__ void k_compute_vtrace_cuda(
    int32_t T,
    int32_t N,
    const float* __restrict__ log_rhos,
    const float* __restrict__ discounts,
    const float* __restrict__ rewards,
    const float* __restrict__ values,
    const float* __restrict__ bootstrap_value,
    float rho_bar,
    float c_bar,
    float* __restrict__ out_vs,
    float* __restrict__ out_pg_adv
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    compute_vtrace_env(T, N, i, log_rhos, discounts, rewards, values, bootstrap_value, rho_bar, c_bar, out_vs, out_pg_adv);
}

/* -------------------------------------------------------------------------
 * CudaVecAtari Handle & DLPack Export/Import Helpers
 * ------------------------------------------------------------------------- */
static const char* CUDA_CAPSULE_NAME = "cartridge._atari_cuda.CudaVecAtari";

typedef struct CudaVecAtari {
    int32_t device_id;
    int32_t num_envs;
    int32_t game_id;
    int32_t frameskip;
    int32_t frame_stack;
    int32_t obs_format;
    int32_t obs_mode;
    int32_t reward_mode;
    int32_t seed_pool_size;
    int32_t variant_id;
    float speed_scale;
    float sticky_prob;
    int32_t max_steps_without_reward;
    int32_t max_episode_steps;
    int32_t closed;
    int32_t live_dlpack;
    int32_t free_pending;

    AtariEnvState* d_envs;        /* (N,) */
    AtariEnvState* d_state_ring;  /* (frame_stack, N) */
    int32_t* d_ring_head;         /* (N,) per-env circular ring write cursor */
    void* d_obs;                  /* (N, fs*3, 64, 64) or NHWC in u8/f32/bf16, or nullptr for FMT_NONE */
    float* d_rewards;             /* (N,) */
    float* d_raw_rewards;         /* (N,) */
    uint8_t* d_terminals;         /* (N,) */
    uint8_t* d_truncations;       /* (N,) */
    int32_t* d_boundaries;        /* (N,) */
    float* d_ep_scores;           /* (N,) */
    int32_t* d_ep_lengths;        /* (N,) */
    int32_t* d_ep_nums;           /* (N,) */

    /* Async GPU episode-return ring (zero per-tick sync) */
    float* d_ep_log_scores;
    int32_t* d_ep_log_envs;
    int32_t* d_ep_log_count;
    int32_t ep_log_cap;

    /* Lazily-allocated GPU eval quota tracker & reusable configure_envs scratch */
    int32_t* d_eval_quotas;
    int32_t* d_eval_counts;
    uint8_t* d_eval_active;
    float* d_eval_sums;
    int32_t* d_eval_remaining;
    uint8_t* d_cfg_pack;
    size_t cfg_pack_bytes;
} CudaVecAtari;

static size_t obs_elem_bytes(int fmt) {
    if (fmt == FMT_NONE) return 0;
    if (fmt == FMT_NCHW_U8 || fmt == FMT_NHWC_U8) return 1;
    if (fmt == FMT_NHWC_BF16 || fmt == FMT_NCHW_BF16) return 2;
    return 4;
}

static void free_cuda_device_buffers(CudaVecAtari* v) {
    if (!v) return;
    if (!v->d_envs && !v->d_state_ring && !v->d_ring_head && !v->d_obs &&
        !v->d_rewards && !v->d_raw_rewards && !v->d_terminals && !v->d_truncations &&
        !v->d_boundaries && !v->d_ep_scores && !v->d_ep_lengths && !v->d_ep_nums &&
        !v->d_ep_log_scores && !v->d_ep_log_envs && !v->d_ep_log_count &&
        !v->d_eval_quotas && !v->d_eval_counts && !v->d_eval_active &&
        !v->d_eval_sums && !v->d_eval_remaining && !v->d_cfg_pack) {
        return;
    }
    cudaSetDevice(v->device_id);
    if (v->d_envs) { cudaFree(v->d_envs); v->d_envs = nullptr; }
    if (v->d_state_ring) { cudaFree(v->d_state_ring); v->d_state_ring = nullptr; }
    if (v->d_ring_head) { cudaFree(v->d_ring_head); v->d_ring_head = nullptr; }
    if (v->d_obs) { cudaFree(v->d_obs); v->d_obs = nullptr; }
    if (v->d_rewards) { cudaFree(v->d_rewards); v->d_rewards = nullptr; }
    if (v->d_raw_rewards) { cudaFree(v->d_raw_rewards); v->d_raw_rewards = nullptr; }
    if (v->d_terminals) { cudaFree(v->d_terminals); v->d_terminals = nullptr; }
    if (v->d_truncations) { cudaFree(v->d_truncations); v->d_truncations = nullptr; }
    if (v->d_boundaries) { cudaFree(v->d_boundaries); v->d_boundaries = nullptr; }
    if (v->d_ep_scores) { cudaFree(v->d_ep_scores); v->d_ep_scores = nullptr; }
    if (v->d_ep_lengths) { cudaFree(v->d_ep_lengths); v->d_ep_lengths = nullptr; }
    if (v->d_ep_nums) { cudaFree(v->d_ep_nums); v->d_ep_nums = nullptr; }
    if (v->d_ep_log_scores) { cudaFree(v->d_ep_log_scores); v->d_ep_log_scores = nullptr; }
    if (v->d_ep_log_envs) { cudaFree(v->d_ep_log_envs); v->d_ep_log_envs = nullptr; }
    if (v->d_ep_log_count) { cudaFree(v->d_ep_log_count); v->d_ep_log_count = nullptr; }
    if (v->d_eval_quotas) { cudaFree(v->d_eval_quotas); v->d_eval_quotas = nullptr; }
    if (v->d_eval_counts) { cudaFree(v->d_eval_counts); v->d_eval_counts = nullptr; }
    if (v->d_eval_active) { cudaFree(v->d_eval_active); v->d_eval_active = nullptr; }
    if (v->d_eval_sums) { cudaFree(v->d_eval_sums); v->d_eval_sums = nullptr; }
    if (v->d_eval_remaining) { cudaFree(v->d_eval_remaining); v->d_eval_remaining = nullptr; }
    if (v->d_cfg_pack) { cudaFree(v->d_cfg_pack); v->d_cfg_pack = nullptr; v->cfg_pack_bytes = 0; }
}

static void release_cuda_vec(CudaVecAtari* v) {
    if (!v) return;
    v->closed = 1;
    __atomic_store_n(&v->free_pending, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&v->live_dlpack, __ATOMIC_SEQ_CST) == 0) {
        free_cuda_device_buffers(v);
    }
}

static void cuda_capsule_destructor(PyObject* cap) {
    CudaVecAtari* v = (CudaVecAtari*)PyCapsule_GetPointer(cap, CUDA_CAPSULE_NAME);
    if (!v) { PyErr_Clear(); return; }
    release_cuda_vec(v);
    free(v);
}

static CudaVecAtari* unpack_cuda_handle(PyObject* obj) {
    if (!PyCapsule_CheckExact(obj)) {
        PyErr_SetString(PyExc_TypeError, "handle must be a CudaVecAtari PyCapsule");
        return nullptr;
    }
    CudaVecAtari* v = (CudaVecAtari*)PyCapsule_GetPointer(obj, CUDA_CAPSULE_NAME);
    if (!v) return nullptr;
    if (v->closed) {
        PyErr_SetString(PyExc_ValueError, "CUDA vec handle is closed");
        return nullptr;
    }
    return v;
}

typedef struct DLPackExportCtx {
    PyObject* owner_cap;
    CudaVecAtari* vec;
    int64_t shape[4];
    int64_t strides[4];
} DLPackExportCtx;

static void dlpack_view_deleter(DLManagedTensor* self) {
    if (!self) return;
    DLPackExportCtx* ctx = (DLPackExportCtx*)self->manager_ctx;
    if (ctx) {
        if (ctx->owner_cap && Py_IsInitialized()) {
            PyGILState_STATE gstate = PyGILState_Ensure();
            CudaVecAtari* v = ctx->vec;
            if (v) {
                int32_t rem = __atomic_sub_fetch(&v->live_dlpack, 1, __ATOMIC_SEQ_CST);
                if (rem == 0 && __atomic_load_n(&v->free_pending, __ATOMIC_SEQ_CST)) {
                    int prev_dev = -1;
                    cudaError_t gd = cudaGetDevice(&prev_dev);
                    free_cuda_device_buffers(v);
                    if (gd == cudaSuccess && prev_dev >= 0 && prev_dev != v->device_id) {
                        (void)cudaSetDevice(prev_dev);
                    }
                }
            }
            Py_DECREF(ctx->owner_cap);
            PyGILState_Release(gstate);
        }
        free(ctx);
    }
    free(self);
}

static void dlpack_capsule_destructor(PyObject* cap) {
    if (PyCapsule_IsValid(cap, "dltensor")) {
        DLManagedTensor* dlm = (DLManagedTensor*)PyCapsule_GetPointer(cap, "dltensor");
        if (dlm && dlm->deleter) dlm->deleter(dlm);
    }
}

static PyObject* make_dlpack_view(
    PyObject* owner_cap,
    CudaVecAtari* vec,
    void* data_ptr,
    int32_t device_id,
    int32_t ndim,
    const int64_t* shape,
    uint8_t dtype_code,
    uint8_t dtype_bits
) {
    DLManagedTensor* dlm = (DLManagedTensor*)calloc(1, sizeof(DLManagedTensor));
    DLPackExportCtx* ctx = (DLPackExportCtx*)calloc(1, sizeof(DLPackExportCtx));
    if (!dlm || !ctx) {
        free(dlm);
        free(ctx);
        return PyErr_NoMemory();
    }
    Py_INCREF(owner_cap);
    ctx->owner_cap = owner_cap;
    ctx->vec = vec;
    if (vec) __atomic_add_fetch(&vec->live_dlpack, 1, __ATOMIC_SEQ_CST);
    int64_t stride = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        ctx->shape[i] = shape[i];
        ctx->strides[i] = stride;
        stride *= shape[i];
    }
    dlm->dl_tensor.data = data_ptr;
    dlm->dl_tensor.device.device_type = kDLCUDA;
    dlm->dl_tensor.device.device_id = device_id;
    dlm->dl_tensor.ndim = ndim;
    dlm->dl_tensor.dtype.code = dtype_code;
    dlm->dl_tensor.dtype.bits = dtype_bits;
    dlm->dl_tensor.dtype.lanes = 1;
    dlm->dl_tensor.shape = ctx->shape;
    dlm->dl_tensor.strides = ctx->strides;
    dlm->dl_tensor.byte_offset = 0;
    dlm->manager_ctx = ctx;
    dlm->deleter = dlpack_view_deleter;

    PyObject* cap = PyCapsule_New(dlm, "dltensor", dlpack_capsule_destructor);
    if (!cap) {
        dlpack_view_deleter(dlm);
        return nullptr;
    }
    return cap;
}

typedef struct ImportedTensor {
    void* data;
    int32_t device_id;
    int32_t ndim;
    DLDataType dtype;
    int64_t shape[6];
    DLManagedTensor* dlm;
    PyObject* cap;
} ImportedTensor;

static void release_imported(ImportedTensor* t) {
    if (!t) return;
    if (t->dlm && t->dlm->deleter) {
        t->dlm->deleter(t->dlm);
        t->dlm = nullptr;
    }
    Py_XDECREF(t->cap);
    t->cap = nullptr;
}

static int import_cuda_tensor(PyObject* obj, const char* name, ImportedTensor* out) {
    memset(out, 0, sizeof(*out));
    PyObject* cap = nullptr;
    if (PyCapsule_CheckExact(obj) && PyCapsule_IsValid(obj, "dltensor")) {
        Py_INCREF(obj);
        cap = obj;
    } else {
        cap = PyObject_CallMethod(obj, "__dlpack__", nullptr);
        if (!cap) return -1;
    }
    if (!PyCapsule_IsValid(cap, "dltensor")) {
        Py_DECREF(cap);
        PyErr_Format(PyExc_TypeError, "%s.__dlpack__() did not return a valid 'dltensor' capsule", name);
        return -1;
    }
    DLManagedTensor* dlm = (DLManagedTensor*)PyCapsule_GetPointer(cap, "dltensor");
    if (!dlm) { Py_DECREF(cap); return -1; }
    PyCapsule_SetName(cap, "used_dltensor");
    if (dlm->dl_tensor.device.device_type != kDLCUDA) {
        if (dlm->deleter) dlm->deleter(dlm);
        Py_DECREF(cap);
        PyErr_Format(PyExc_ValueError, "%s must reside on CUDA (got device_type=%d)", name, dlm->dl_tensor.device.device_type);
        return -1;
    }
    if (dlm->dl_tensor.ndim > 6) {
        if (dlm->deleter) dlm->deleter(dlm);
        Py_DECREF(cap);
        PyErr_Format(PyExc_ValueError, "%s ndim=%d exceeds max 6", name, dlm->dl_tensor.ndim);
        return -1;
    }
    /* Verify C-contiguity when strides are provided */
    if (dlm->dl_tensor.strides != nullptr) {
        int64_t expected_stride = 1;
        for (int i = dlm->dl_tensor.ndim - 1; i >= 0; i--) {
            if (dlm->dl_tensor.shape[i] > 1 && dlm->dl_tensor.strides[i] != expected_stride) {
                if (dlm->deleter) dlm->deleter(dlm);
                Py_DECREF(cap);
                PyErr_Format(PyExc_ValueError, "%s must be C-contiguous", name);
                return -1;
            }
            expected_stride *= dlm->dl_tensor.shape[i];
        }
    }
    out->data = (void*)((uint8_t*)dlm->dl_tensor.data + dlm->dl_tensor.byte_offset);
    out->device_id = dlm->dl_tensor.device.device_id;
    out->ndim = dlm->dl_tensor.ndim;
    out->dtype = dlm->dl_tensor.dtype;
    for (int i = 0; i < out->ndim; i++) out->shape[i] = dlm->dl_tensor.shape[i];
    out->dlm = dlm;
    out->cap = cap;
    return 0;
}

/* -------------------------------------------------------------------------
 * Python API Entrypoints
 * ------------------------------------------------------------------------- */
static PyObject* py_cuda_device_count(PyObject* self, PyObject* args) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        count = 0;
    }
    return PyLong_FromLong(count);
}

static int check_variant_and_speed(int variant_id, double speed_scale, const char* ctx) {
    if (variant_id != 0 && variant_id != 1) {
        PyErr_Format(PyExc_ValueError, "%s: variant_id must be 0 or 1, got %d", ctx, variant_id);
        return -1;
    }
    if (!isfinite(speed_scale) || speed_scale < 0.25 || speed_scale > 4.0) {
        char sbuf[32];
        snprintf(sbuf, sizeof(sbuf), "%g", speed_scale);
        PyErr_Format(PyExc_ValueError, "%s: speed_scale must be finite in [0.25, 4.0], got %s", ctx, sbuf);
        return -1;
    }
    return 0;
}

static int check_render_fmt(int out_fmt) {
    if (out_fmt < FMT_NCHW_U8 || out_fmt > FMT_NCHW_BF16) {
        PyErr_Format(PyExc_ValueError, "invalid render out_fmt %d (expected 0..5)", out_fmt);
        return -1;
    }
    return 0;
}

static int check_dl_dtype(const ImportedTensor* t, uint8_t code, uint8_t bits, const char* name) {
    if (t->dtype.code != code || t->dtype.bits != bits || t->dtype.lanes != 1) {
        PyErr_Format(PyExc_TypeError, "%s has unexpected dtype (code=%u bits=%u lanes=%u, expected code=%u bits=%u lanes=1)",
                     name, (unsigned)t->dtype.code, (unsigned)t->dtype.bits, (unsigned)t->dtype.lanes,
                     (unsigned)code, (unsigned)bits);
        return -1;
    }
    return 0;
}

static int check_dl_bits8(const ImportedTensor* t, const char* name) {
    if (t->dtype.bits != 8 || t->dtype.lanes != 1) {
        PyErr_Format(PyExc_TypeError, "%s must have 8-bit scalar dtype (uint8/bool)", name);
        return -1;
    }
    return 0;
}

static int check_same_device(const ImportedTensor* t, int32_t expected_dev, const char* name) {
    if (t->device_id != expected_dev) {
        PyErr_Format(PyExc_ValueError, "%s is on cuda:%d, expected cuda:%d", name, t->device_id, expected_dev);
        return -1;
    }
    return 0;
}

static int check_out_obs_tensor(
    const ImportedTensor* t,
    int32_t batch_b,
    int32_t fs,
    int out_fmt,
    int32_t expected_dev,
    const char* name
) {
    if (check_same_device(t, expected_dev, name) < 0) return -1;
    uint8_t code = (out_fmt <= FMT_NHWC_U8) ? kDLUInt : ((out_fmt >= FMT_NHWC_BF16) ? kDLBfloat : kDLFloat);
    uint8_t bits = (uint8_t)(obs_elem_bytes(out_fmt) * 8);
    if (check_dl_dtype(t, code, bits, name) < 0) return -1;
    int32_t c_tot = fs * RGB_C;
    int is_nhwc = (out_fmt == FMT_NHWC_U8 || out_fmt == FMT_NHWC_F32 || out_fmt == FMT_NHWC_BF16);
    int64_t d1 = is_nhwc ? RGB_H : c_tot;
    int64_t d2 = is_nhwc ? RGB_W : RGB_H;
    int64_t d3 = is_nhwc ? c_tot : RGB_W;
    if (t->ndim != 4 || t->shape[0] != batch_b || t->shape[1] != d1 || t->shape[2] != d2 || t->shape[3] != d3) {
        PyErr_Format(PyExc_ValueError, "%s must have shape (%d, %lld, %lld, %lld)",
                     name, batch_b, (long long)d1, (long long)d2, (long long)d3);
        return -1;
    }
    return 0;
}

static PyObject* py_device_supports_bf16(PyObject* self, PyObject* args) {
    int device_id = 0;
    if (!PyArg_ParseTuple(args, "|i", &device_id)) return NULL;
    int major = 0;
    cudaError_t err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id);
    return PyBool_FromLong(err == cudaSuccess && major >= 8);
}

static PyObject* py_cuda_device_total_memory(PyObject* self, PyObject* args) {
    int device_id = 0;
    if (!PyArg_ParseTuple(args, "|i", &device_id)) return NULL;
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return PyLong_FromUnsignedLongLong(0ULL);
    }
    return PyLong_FromUnsignedLongLong((unsigned long long)prop.totalGlobalMem);
}

static PyObject* py_vec_init(PyObject* self, PyObject* args, PyObject* kwargs) {
    int num_envs, game_id;
    unsigned long long seed = 0;
    int device_id = 0;
    int frameskip = 4;
    int frame_stack = 4;
    int obs_format = FMT_NCHW_U8;
    int obs_mode = OBS_FULL;
    int reward_mode = REWARD_DENSE;
    double sticky_prob = 0.25;
    int max_steps_without_reward = 4500;
    int max_episode_steps = 2500;
    int seed_pool_size = 0;
    int variant_id = 0;
    double speed_scale = 1.0;
    unsigned long long stream_ptr = 0;

    static const char* kwlist[] = {
        "num_envs", "game_id", "seed", "device_id",
        "frameskip", "frame_stack", "obs_format",
        "obs_mode", "reward_mode", "sticky_prob",
        "max_steps_without_reward", "max_episode_steps",
        "seed_pool_size", "variant_id", "speed_scale", "stream",
        NULL
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "ii|KiiiiiidiiiidK", (char**)kwlist,
            &num_envs, &game_id, &seed, &device_id,
            &frameskip, &frame_stack, &obs_format,
            &obs_mode, &reward_mode, &sticky_prob,
            &max_steps_without_reward, &max_episode_steps,
            &seed_pool_size, &variant_id, &speed_scale, &stream_ptr)) {
        return NULL;
    }
    if (num_envs < 1 || game_id < 0 || game_id >= NUM_GAMES) {
        PyErr_SetString(PyExc_ValueError, "invalid num_envs or game_id");
        return NULL;
    }
    if (frame_stack < 1 || frame_stack > 16) {
        PyErr_SetString(PyExc_ValueError, "frame_stack must be in [1, 16]");
        return NULL;
    }
    if (obs_format < FMT_NCHW_U8 || obs_format > FMT_NONE) {
        PyErr_SetString(PyExc_ValueError, "invalid obs_format");
        return NULL;
    }
    if (check_variant_and_speed(variant_id, speed_scale, "vec_init") < 0) return NULL;
    CUDA_CHECK_PY(cudaSetDevice(device_id));

    CudaVecAtari* v = (CudaVecAtari*)calloc(1, sizeof(CudaVecAtari));
    if (!v) return PyErr_NoMemory();
    v->device_id = device_id;
    v->num_envs = num_envs;
    v->game_id = game_id;
    v->frameskip = frameskip > 0 ? frameskip : 1;
    v->frame_stack = frame_stack;
    v->obs_format = obs_format;
    v->obs_mode = obs_mode;
    v->reward_mode = reward_mode;
    v->seed_pool_size = seed_pool_size > 0 ? seed_pool_size : 0;
    v->variant_id = variant_id;
    v->speed_scale = clampf((float)speed_scale, 0.25f, 4.0f);
    v->sticky_prob = clampf((float)sticky_prob, 0.0f, 1.0f);
    v->max_steps_without_reward = max_steps_without_reward > 0 ? max_steps_without_reward : 4500;
    v->max_episode_steps = max_episode_steps > 0 ? max_episode_steps : 2500;
    v->closed = 0;
    v->live_dlpack = 0;
    v->free_pending = 0;

    cudaError_t e = cudaSuccess;
    if (e == cudaSuccess) e = cudaMalloc(&v->d_envs, (size_t)num_envs * sizeof(AtariEnvState));
    if (e == cudaSuccess) e = cudaMalloc(&v->d_state_ring, (size_t)frame_stack * (size_t)num_envs * sizeof(AtariEnvState));
    if (e == cudaSuccess) e = cudaMalloc(&v->d_ring_head, (size_t)num_envs * sizeof(int32_t));
    if (obs_format != FMT_NONE) {
        size_t obs_bytes = (size_t)num_envs * (size_t)frame_stack * RGB_SIZE * obs_elem_bytes(obs_format);
        if (e == cudaSuccess) e = cudaMalloc(&v->d_obs, obs_bytes);
    } else {
        v->d_obs = nullptr;
    }
    if (e == cudaSuccess) e = cudaMalloc(&v->d_rewards, (size_t)num_envs * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc(&v->d_raw_rewards, (size_t)num_envs * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc(&v->d_terminals, (size_t)num_envs * sizeof(uint8_t));
    if (e == cudaSuccess) e = cudaMalloc(&v->d_truncations, (size_t)num_envs * sizeof(uint8_t));
    if (e == cudaSuccess) e = cudaMalloc(&v->d_boundaries, (size_t)num_envs * sizeof(int32_t));
    v->ep_log_cap = 65536;
    if (e == cudaSuccess) e = cudaMalloc(&v->d_ep_scores, (size_t)num_envs * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc(&v->d_ep_lengths, (size_t)num_envs * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&v->d_ep_nums, (size_t)num_envs * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&v->d_ep_log_scores, (size_t)v->ep_log_cap * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc(&v->d_ep_log_envs, (size_t)v->ep_log_cap * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&v->d_ep_log_count, sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMemset(v->d_ep_log_count, 0, sizeof(int32_t));
    if (e != cudaSuccess) {
        release_cuda_vec(v);
        free(v);
        PyErr_Format(PyExc_RuntimeError, "cudaMalloc failed: %s", cudaGetErrorString(e));
        return NULL;
    }

    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    int threads = 128;
    int blocks = (num_envs + threads - 1) / threads;
    k_vec_reset<<<blocks, threads, 0, stream>>>(
        v->d_envs, v->d_state_ring, v->d_ring_head, v->d_rewards, v->d_raw_rewards,
        v->d_terminals, v->d_truncations, v->d_boundaries,
        v->d_ep_scores, v->d_ep_lengths, v->d_ep_nums,
        v->num_envs, v->frame_stack, v->game_id,
        v->frameskip, v->obs_mode, v->reward_mode,
        v->seed_pool_size, v->variant_id, v->speed_scale, v->sticky_prob,
        v->max_steps_without_reward, v->max_episode_steps, (uint64_t)seed
    );
    if (v->obs_format != FMT_NONE && v->d_obs != nullptr) {
        k_render_env_ring<<<num_envs * frame_stack, 128, 0, stream>>>(
            v->d_state_ring, v->d_ring_head, nullptr, v->d_obs, v->num_envs, v->frame_stack, v->obs_format
        );
    }
    {
        cudaError_t _err = cudaGetLastError();
        if (_err != cudaSuccess) {
            release_cuda_vec(v);
            free(v);
            PyErr_Format(PyExc_RuntimeError, "CUDA error (%s:%d): %s", __FILE__, __LINE__, cudaGetErrorString(_err));
            return NULL;
        }
    }

    PyObject* cap = PyCapsule_New(v, CUDA_CAPSULE_NAME, cuda_capsule_destructor);
    if (!cap) { release_cuda_vec(v); free(v); return NULL; }
    return cap;
}

static PyObject* py_vec_reset(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    unsigned long long seed = 0;
    int render = 1;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "OK|iK", &handle_obj, &seed, &render, &stream_ptr)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    CUDA_CHECK_PY(cudaSetDevice(v->device_id));
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    CUDA_CHECK_PY(cudaMemsetAsync(v->d_ep_log_count, 0, sizeof(int32_t), stream));
    int blocks = (v->num_envs + 127) / 128;
    k_vec_reset<<<blocks, 128, 0, stream>>>(
        v->d_envs, v->d_state_ring, v->d_ring_head, v->d_rewards, v->d_raw_rewards,
        v->d_terminals, v->d_truncations, v->d_boundaries,
        v->d_ep_scores, v->d_ep_lengths, v->d_ep_nums,
        v->num_envs, v->frame_stack, v->game_id,
        v->frameskip, v->obs_mode, v->reward_mode,
        v->seed_pool_size, v->variant_id, v->speed_scale, v->sticky_prob,
        v->max_steps_without_reward, v->max_episode_steps, (uint64_t)seed
    );
    if (render && v->obs_format != FMT_NONE && v->d_obs != nullptr) {
        k_render_env_ring<<<v->num_envs * v->frame_stack, 128, 0, stream>>>(
            v->d_state_ring, v->d_ring_head, nullptr, v->d_obs, v->num_envs, v->frame_stack, v->obs_format
        );
    }
    CUDA_CHECK_PY(cudaGetLastError());
    Py_RETURN_NONE;
}

static PyObject* py_vec_configure(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject* handle_obj;
    int obs_mode, reward_mode, variant_id, seed_pool_size;
    int frameskip = -1, max_episode_steps = -1, max_steps_without_reward = -1;
    double sticky_prob, speed_scale;
    unsigned long long stream_ptr = 0;
    static const char* kwlist[] = {
        "handle", "obs_mode", "reward_mode", "sticky_prob",
        "variant_id", "speed_scale", "seed_pool_size",
        "frameskip", "max_episode_steps", "max_steps_without_reward", "stream", NULL
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "Oiididi|iiiK", (char**)kwlist,
            &handle_obj, &obs_mode, &reward_mode, &sticky_prob,
            &variant_id, &speed_scale, &seed_pool_size,
            &frameskip, &max_episode_steps, &max_steps_without_reward, &stream_ptr)) {
        return NULL;
    }
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    if (check_variant_and_speed(variant_id, speed_scale, "vec_configure") < 0) return NULL;
    CUDA_CHECK_PY(cudaSetDevice(v->device_id));
    v->obs_mode = obs_mode;
    v->reward_mode = reward_mode;
    v->sticky_prob = clampf((float)sticky_prob, 0.0f, 1.0f);
    v->variant_id = variant_id;
    v->speed_scale = clampf((float)speed_scale, 0.25f, 4.0f);
    v->seed_pool_size = seed_pool_size > 0 ? seed_pool_size : 0;
    if (frameskip > 0) v->frameskip = frameskip;
    if (max_episode_steps > 0) v->max_episode_steps = max_episode_steps;
    if (max_steps_without_reward > 0) v->max_steps_without_reward = max_steps_without_reward;
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    int blocks = (v->num_envs + 127) / 128;
    k_vec_configure<<<blocks, 128, 0, stream>>>(
        v->d_envs, v->num_envs, v->obs_mode, v->reward_mode,
        v->sticky_prob, v->variant_id, v->speed_scale, v->seed_pool_size,
        frameskip, max_episode_steps, max_steps_without_reward
    );
    CUDA_CHECK_PY(cudaGetLastError());
    Py_RETURN_NONE;
}

static PyObject* py_vec_switch_game(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    int new_game_id;
    unsigned long long seed = 0;
    int render = 1;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "OiK|iK", &handle_obj, &new_game_id, &seed, &render, &stream_ptr)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    if (new_game_id < 0 || new_game_id >= NUM_GAMES) {
        PyErr_Format(PyExc_ValueError, "invalid game_id %d", new_game_id);
        return NULL;
    }
    CUDA_CHECK_PY(cudaSetDevice(v->device_id));
    v->game_id = new_game_id;
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    CUDA_CHECK_PY(cudaMemsetAsync(v->d_ep_log_count, 0, sizeof(int32_t), stream));
    int blocks = (v->num_envs + 127) / 128;
    k_vec_switch_game<<<blocks, 128, 0, stream>>>(
        v->d_envs, v->d_state_ring, v->d_ring_head, v->d_rewards, v->d_raw_rewards,
        v->d_terminals, v->d_truncations, v->d_boundaries,
        v->d_ep_scores, v->d_ep_lengths, v->d_ep_nums,
        v->num_envs, v->frame_stack, v->game_id,
        v->obs_mode, v->reward_mode, v->sticky_prob, v->variant_id,
        v->speed_scale, v->seed_pool_size, (uint64_t)seed
    );
    if (render && v->obs_format != FMT_NONE && v->d_obs != nullptr) {
        k_render_env_ring<<<v->num_envs * v->frame_stack, 128, 0, stream>>>(
            v->d_state_ring, v->d_ring_head, nullptr, v->d_obs, v->num_envs, v->frame_stack, v->obs_format
        );
    }
    CUDA_CHECK_PY(cudaGetLastError());
    Py_RETURN_NONE;
}

static void release_py_bufs(Py_buffer* bufs, const int* got, int count) {
    for (int i = 0; i < count; i++) {
        if (got[i]) PyBuffer_Release(&bufs[i]);
    }
}

static PyObject* py_vec_configure_envs(PyObject* self, PyObject* args) {
    PyObject *handle_obj, *gids_o, *oms_o, *rms_o, *stk_o, *vids_o, *sps_o, *pls_o, *sds_o;
    int render = 1;
    unsigned long long stream_ptr = 0;
    int local_n = 0;
    PyObject *fsk_o = Py_None, *mep_o = Py_None, *mnr_o = Py_None;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOO|iKiOOO",
            &handle_obj, &gids_o, &oms_o, &rms_o, &stk_o, &vids_o, &sps_o, &pls_o, &sds_o,
            &render, &stream_ptr, &local_n, &fsk_o, &mep_o, &mnr_o)) {
        return NULL;
    }
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    PyObject* objs[11] = {gids_o, oms_o, rms_o, stk_o, vids_o, sps_o, pls_o, sds_o, fsk_o, mep_o, mnr_o};
    Py_buffer bufs[11];
    int got[11] = {0};
    memset(bufs, 0, sizeof(bufs));
    int n = v->num_envs;
    size_t sz_i32 = (size_t)n * sizeof(int32_t);
    size_t sz_f32 = (size_t)n * sizeof(float);
    size_t sz_u64 = (size_t)n * sizeof(uint64_t);
    size_t min_lens[11] = {sz_i32, sz_i32, sz_i32, sz_f32, sz_i32, sz_f32, sz_i32, sz_u64, sz_i32, sz_i32, sz_i32};
    for (int i = 0; i < 11; i++) {
        if (i >= 8 && objs[i] == Py_None) continue;
        if (PyObject_GetBuffer(objs[i], &bufs[i], PyBUF_SIMPLE) < 0) {
            release_py_bufs(bufs, got, 11);
            return NULL;
        }
        got[i] = 1;
        if ((size_t)bufs[i].len < min_lens[i]) {
            release_py_bufs(bufs, got, 11);
            PyErr_SetString(PyExc_ValueError, "configure_envs buffer length mismatch");
            return NULL;
        }
    }
    int has_fsk = got[8], has_mep = got[9], has_mnr = got[10];
    if (cudaSetDevice(v->device_id) != cudaSuccess) {
        release_py_bufs(bufs, got, 11);
        PyErr_SetString(PyExc_RuntimeError, "cudaSetDevice failed");
        return NULL;
    }
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;

    size_t off_g = 0;
    size_t off_o = off_g + sz_i32;
    size_t off_r = off_o + sz_i32;
    size_t off_st = off_r + sz_i32;
    size_t off_v = off_st + sz_f32;
    size_t off_sp = off_v + sz_i32;
    size_t off_p = off_sp + sz_f32;
    size_t off_fsk = off_p + sz_i32;
    size_t off_mep = off_fsk + (has_fsk ? sz_i32 : 0);
    size_t off_mnr = off_mep + (has_mep ? sz_i32 : 0);
    size_t off_sd = ((off_mnr + (has_mnr ? sz_i32 : 0)) + 7u) & ~((size_t)7u);
    size_t total = off_sd + sz_u64;

    uint8_t* h_pack = (uint8_t*)malloc(total);
    cudaError_t ce = h_pack ? cudaSuccess : cudaErrorMemoryAllocation;
    if (ce == cudaSuccess && total > v->cfg_pack_bytes) {
        if (v->d_cfg_pack) { cudaFree(v->d_cfg_pack); v->d_cfg_pack = nullptr; v->cfg_pack_bytes = 0; }
        ce = cudaMalloc(&v->d_cfg_pack, total);
        if (ce == cudaSuccess) v->cfg_pack_bytes = total;
    }
    if (ce == cudaSuccess) {
        memcpy(h_pack + off_g, bufs[0].buf, sz_i32);
        memcpy(h_pack + off_o, bufs[1].buf, sz_i32);
        memcpy(h_pack + off_r, bufs[2].buf, sz_i32);
        memcpy(h_pack + off_st, bufs[3].buf, sz_f32);
        memcpy(h_pack + off_v, bufs[4].buf, sz_i32);
        memcpy(h_pack + off_sp, bufs[5].buf, sz_f32);
        memcpy(h_pack + off_p, bufs[6].buf, sz_i32);
        if (has_fsk) memcpy(h_pack + off_fsk, bufs[8].buf, sz_i32);
        if (has_mep) memcpy(h_pack + off_mep, bufs[9].buf, sz_i32);
        if (has_mnr) memcpy(h_pack + off_mnr, bufs[10].buf, sz_i32);
        memcpy(h_pack + off_sd, bufs[7].buf, sz_u64);
        ce = cudaMemcpyAsync(v->d_cfg_pack, h_pack, total, cudaMemcpyHostToDevice, stream);
    }
    release_py_bufs(bufs, got, 11);
    if (ce != cudaSuccess) {
        free(h_pack);
        PyErr_Format(PyExc_RuntimeError, "configure_envs CUDA alloc/copy failed: %s", cudaGetErrorString(ce));
        return NULL;
    }

    uint8_t* d_pack = v->d_cfg_pack;
    ce = cudaMemsetAsync(v->d_ep_log_count, 0, sizeof(int32_t), stream);
    if (ce != cudaSuccess) {
        free(h_pack);
        PyErr_Format(PyExc_RuntimeError, "configure_envs cudaMemsetAsync failed: %s", cudaGetErrorString(ce));
        return NULL;
    }
    int blocks = (n + 127) / 128;
    k_vec_configure_envs<<<blocks, 128, 0, stream>>>(
        v->d_envs, v->d_state_ring, v->d_ring_head, v->d_rewards, v->d_raw_rewards,
        v->d_terminals, v->d_truncations, v->d_boundaries,
        v->d_ep_scores, v->d_ep_lengths, v->d_ep_nums,
        (const int32_t*)(d_pack + off_g),
        (const int32_t*)(d_pack + off_o),
        (const int32_t*)(d_pack + off_r),
        (const float*)(d_pack + off_st),
        (const int32_t*)(d_pack + off_v),
        (const float*)(d_pack + off_sp),
        (const int32_t*)(d_pack + off_p),
        (const uint64_t*)(d_pack + off_sd),
        has_fsk ? (const int32_t*)(d_pack + off_fsk) : nullptr,
        has_mep ? (const int32_t*)(d_pack + off_mep) : nullptr,
        has_mnr ? (const int32_t*)(d_pack + off_mnr) : nullptr,
        n, v->frame_stack, v->frameskip,
        v->max_steps_without_reward, v->max_episode_steps, local_n
    );
    if (render && v->obs_format != FMT_NONE && v->d_obs != nullptr) {
        k_render_env_ring<<<n * v->frame_stack, 128, 0, stream>>>(
            v->d_state_ring, v->d_ring_head, nullptr, v->d_obs, n, v->frame_stack, v->obs_format
        );
    }
    ce = cudaStreamSynchronize(stream);
    free(h_pack);
    if (ce != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "configure_envs cudaStreamSynchronize failed: %s", cudaGetErrorString(ce));
        return NULL;
    }
    CUDA_CHECK_PY(cudaGetLastError());
    Py_RETURN_NONE;
}

static PyObject* py_vec_step(PyObject* self, PyObject* args) {
    PyObject *handle_obj, *acts_obj;
    PyObject* mask_obj = Py_None;
    int render = 1;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "OO|OiK", &handle_obj, &acts_obj, &mask_obj, &render, &stream_ptr)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    ImportedTensor t_act = {}, t_mask = {};
    if (import_cuda_tensor(acts_obj, "actions", &t_act) < 0) return NULL;
    if (check_same_device(&t_act, v->device_id, "actions") < 0 ||
        check_dl_dtype(&t_act, kDLInt, 32, "actions") < 0 ||
        t_act.ndim != 1 || t_act.shape[0] != v->num_envs) {
        release_imported(&t_act);
        if (!PyErr_Occurred()) {
            PyErr_Format(PyExc_ValueError, "actions must be CUDA int32 of shape (%d,)", v->num_envs);
        }
        return NULL;
    }
    const uint8_t* mask_ptr = nullptr;
    int has_mask = 0;
    if (mask_obj != Py_None) {
        if (import_cuda_tensor(mask_obj, "active_mask", &t_mask) < 0) {
            release_imported(&t_act);
            return NULL;
        }
        has_mask = 1;
        if (check_same_device(&t_mask, v->device_id, "active_mask") < 0 ||
            check_dl_bits8(&t_mask, "active_mask") < 0 ||
            t_mask.ndim != 1 || t_mask.shape[0] != v->num_envs) {
            release_imported(&t_mask);
            release_imported(&t_act);
            if (!PyErr_Occurred()) {
                PyErr_Format(PyExc_ValueError, "active_mask must be CUDA uint8/bool of shape (%d,)", v->num_envs);
            }
            return NULL;
        }
        mask_ptr = (const uint8_t*)t_mask.data;
    }

    if (cudaSetDevice(v->device_id) != cudaSuccess) {
        if (has_mask) release_imported(&t_mask);
        release_imported(&t_act);
        PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", v->device_id);
        return NULL;
    }
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    int blocks = (v->num_envs + 127) / 128;
    k_vec_step<<<blocks, 128, 0, stream>>>(
        v->d_envs, v->d_state_ring, v->d_ring_head,
        (const int32_t*)t_act.data, mask_ptr,
        v->d_rewards, v->d_raw_rewards,
        v->d_terminals, v->d_truncations, v->d_boundaries,
        v->d_ep_scores, v->d_ep_lengths, v->d_ep_nums,
        v->d_ep_log_scores, v->d_ep_log_envs, v->d_ep_log_count, v->ep_log_cap,
        v->num_envs, v->frame_stack
    );
    if (render && v->obs_format != FMT_NONE && v->d_obs != nullptr) {
        k_render_env_ring<<<v->num_envs * v->frame_stack, 128, 0, stream>>>(
            v->d_state_ring, v->d_ring_head, mask_ptr, v->d_obs, v->num_envs, v->frame_stack, v->obs_format
        );
    }
    if (has_mask) release_imported(&t_mask);
    release_imported(&t_act);
    CUDA_CHECK_PY(cudaGetLastError());
    Py_RETURN_NONE;
}

static PyObject* py_vec_clone_states(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "O|K", &handle_obj, &stream_ptr)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    Py_ssize_t total = (Py_ssize_t)v->num_envs * (Py_ssize_t)sizeof(AtariEnvState);
    PyObject* out = PyBytes_FromStringAndSize(NULL, total);
    if (!out) return NULL;
    if (cudaSetDevice(v->device_id) != cudaSuccess) {
        Py_DECREF(out);
        PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", v->device_id);
        return NULL;
    }
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    cudaError_t ce = cudaMemcpyAsync(PyBytes_AS_STRING(out), v->d_envs, (size_t)total, cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
        Py_DECREF(out);
        PyErr_Format(PyExc_RuntimeError, "cudaMemcpy D2H failed: %s", cudaGetErrorString(ce));
        return NULL;
    }
    return out;
}

static PyObject* py_vec_restore_states(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    Py_buffer view;
    int render = 1;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "Oy*|iK", &handle_obj, &view, &render, &stream_ptr)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) { PyBuffer_Release(&view); return NULL; }
    Py_ssize_t expected = (Py_ssize_t)v->num_envs * (Py_ssize_t)sizeof(AtariEnvState);
    if (view.len != expected) {
        PyBuffer_Release(&view);
        PyErr_Format(PyExc_ValueError, "state buffer size mismatch: got %zd, expected %zd", view.len, expected);
        return NULL;
    }
    const AtariEnvState* src = (const AtariEnvState*)view.buf;
    for (int i = 0; i < v->num_envs; i++) {
        if (src[i].game_id < 0 || src[i].game_id >= NUM_GAMES) {
            PyBuffer_Release(&view);
            PyErr_Format(PyExc_ValueError, "corrupt state buffer: invalid game_id=%d at env %d", src[i].game_id, i);
            return NULL;
        }
        if (src[i].obs_mode != OBS_FULL && src[i].obs_mode != OBS_PARTIAL) {
            PyBuffer_Release(&view);
            PyErr_Format(PyExc_ValueError, "corrupt state buffer: invalid obs_mode=%d at env %d", src[i].obs_mode, i);
            return NULL;
        }
        if (src[i].reward_mode != REWARD_DENSE && src[i].reward_mode != REWARD_EPISODIC) {
            PyBuffer_Release(&view);
            PyErr_Format(PyExc_ValueError, "corrupt state buffer: invalid reward_mode=%d at env %d", src[i].reward_mode, i);
            return NULL;
        }
        if (src[i].variant_id != 0 && src[i].variant_id != 1) {
            PyBuffer_Release(&view);
            PyErr_Format(PyExc_ValueError, "corrupt state buffer: invalid variant_id=%d at env %d", src[i].variant_id, i);
            return NULL;
        }
        if (!isfinite(src[i].speed_scale) || src[i].speed_scale < 0.25f || src[i].speed_scale > 4.0f) {
            char sbuf[32];
            snprintf(sbuf, sizeof(sbuf), "%g", (double)src[i].speed_scale);
            PyBuffer_Release(&view);
            PyErr_Format(PyExc_ValueError, "corrupt state buffer: invalid speed_scale=%s at env %d", sbuf, i);
            return NULL;
        }
        if (!isfinite(src[i].sticky_prob) || src[i].sticky_prob < 0.0f || src[i].sticky_prob > 1.0f) {
            PyBuffer_Release(&view);
            PyErr_Format(PyExc_ValueError, "corrupt state buffer: invalid sticky_prob at env %d", i);
            return NULL;
        }
        if (src[i].frameskip < 1 || src[i].max_episode_steps < 1 || src[i].max_steps_without_reward < 1 || src[i].seed_pool_size < 0) {
            PyBuffer_Release(&view);
            PyErr_Format(PyExc_ValueError, "corrupt state buffer: invalid timing/pool metadata at env %d", i);
            return NULL;
        }
    }
    if (cudaSetDevice(v->device_id) != cudaSuccess) {
        PyBuffer_Release(&view);
        PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", v->device_id);
        return NULL;
    }
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    cudaError_t ce = cudaMemcpyAsync(v->d_envs, view.buf, (size_t)expected, cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    int32_t g0 = src[0].game_id, o0 = src[0].obs_mode, r0 = src[0].reward_mode;
    float stk0 = src[0].sticky_prob, sp0 = src[0].speed_scale;
    int32_t v0 = src[0].variant_id, p0 = src[0].seed_pool_size;
    PyBuffer_Release(&view);
    if (ce != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "cudaMemcpy H2D failed: %s", cudaGetErrorString(ce));
        return NULL;
    }
    v->game_id = g0;
    v->obs_mode = o0;
    v->reward_mode = r0;
    v->sticky_prob = stk0;
    v->variant_id = v0;
    v->speed_scale = sp0;
    v->seed_pool_size = p0;
    CUDA_CHECK_PY(cudaMemsetAsync(v->d_ep_log_count, 0, sizeof(int32_t), stream));
    k_broadcast_state_ring<<<(v->num_envs + 127) / 128, 128, 0, stream>>>(
        v->d_envs, v->d_state_ring, v->d_ring_head, v->num_envs, v->frame_stack
    );
    if (render && v->obs_format != FMT_NONE && v->d_obs != nullptr) {
        k_render_env_ring<<<v->num_envs * v->frame_stack, 128, 0, stream>>>(
            v->d_state_ring, v->d_ring_head, nullptr, v->d_obs, v->num_envs, v->frame_stack, v->obs_format
        );
    }
    CUDA_CHECK_PY(cudaGetLastError());
    Py_RETURN_NONE;
}

static PyObject* py_vec_get_config(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    if (!PyArg_ParseTuple(args, "O", &handle_obj)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    return Py_BuildValue(
        "(iiififi)",
        v->game_id,
        v->obs_mode,
        v->reward_mode,
        (double)v->sticky_prob,
        v->variant_id,
        (double)v->speed_scale,
        v->seed_pool_size
    );
}

/* Export zero-copy DLPack views of internal GPU buffers:
 * buf_id: 0=obs, 1=states, 2=rewards, 3=raw_rewards, 4=terminals,
 *         5=truncations, 6=boundaries, 7=ep_scores, 8=ep_lengths, 9=ep_nums
 */
static PyObject* py_vec_buffer_dlpack(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    int buf_id;
    if (!PyArg_ParseTuple(args, "Oi", &handle_obj, &buf_id)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    int64_t sh4[4];
    int64_t sh2[2];
    int64_t sh1[1] = {v->num_envs};
    switch (buf_id) {
        case 0: {
            if (v->obs_format == FMT_NONE || v->d_obs == nullptr) {
                PyErr_SetString(PyExc_ValueError, "obs_format='none' environment has no GPU observation buffer");
                return NULL;
            }
            int c = v->frame_stack * RGB_C;
            int is_nhwc = (v->obs_format == FMT_NHWC_U8 || v->obs_format == FMT_NHWC_F32 || v->obs_format == FMT_NHWC_BF16);
            if (is_nhwc) { sh4[0] = v->num_envs; sh4[1] = RGB_H; sh4[2] = RGB_W; sh4[3] = c; }
            else         { sh4[0] = v->num_envs; sh4[1] = c; sh4[2] = RGB_H; sh4[3] = RGB_W; }
            uint8_t code = (v->obs_format <= FMT_NHWC_U8) ? kDLUInt : ((v->obs_format >= FMT_NHWC_BF16) ? kDLBfloat : kDLFloat);
            uint8_t bits = (uint8_t)(obs_elem_bytes(v->obs_format) * 8);
            return make_dlpack_view(handle_obj, v, v->d_obs, v->device_id, 4, sh4, code, bits);
        }
        case 1:
            sh2[0] = v->num_envs;
            sh2[1] = (int64_t)sizeof(AtariEnvState);
            return make_dlpack_view(handle_obj, v, v->d_envs, v->device_id, 2, sh2, kDLUInt, 8);
        case 2: return make_dlpack_view(handle_obj, v, v->d_rewards, v->device_id, 1, sh1, kDLFloat, 32);
        case 3: return make_dlpack_view(handle_obj, v, v->d_raw_rewards, v->device_id, 1, sh1, kDLFloat, 32);
        case 4: return make_dlpack_view(handle_obj, v, v->d_terminals, v->device_id, 1, sh1, kDLUInt, 8);
        case 5: return make_dlpack_view(handle_obj, v, v->d_truncations, v->device_id, 1, sh1, kDLUInt, 8);
        case 6: return make_dlpack_view(handle_obj, v, v->d_boundaries, v->device_id, 1, sh1, kDLInt, 32);
        case 7: return make_dlpack_view(handle_obj, v, v->d_ep_scores, v->device_id, 1, sh1, kDLFloat, 32);
        case 8: return make_dlpack_view(handle_obj, v, v->d_ep_lengths, v->device_id, 1, sh1, kDLInt, 32);
        case 9: return make_dlpack_view(handle_obj, v, v->d_ep_nums, v->device_id, 1, sh1, kDLInt, 32);
        default:
            PyErr_Format(PyExc_ValueError, "invalid buf_id %d", buf_id);
            return NULL;
    }
}

static PyObject* py_vec_close(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    if (!PyArg_ParseTuple(args, "O", &handle_obj)) return NULL;
    if (!PyCapsule_CheckExact(handle_obj)) {
        PyErr_SetString(PyExc_TypeError, "handle must be a CudaVecAtari PyCapsule");
        return NULL;
    }
    CudaVecAtari* v = (CudaVecAtari*)PyCapsule_GetPointer(handle_obj, CUDA_CAPSULE_NAME);
    if (!v) return NULL;
    release_cuda_vec(v);
    Py_RETURN_NONE;
}

/* Standalone GPU State Renderer: states_gpu (B, fs, sizeof(AtariEnvState)) or (B, sizeof(AtariEnvState)) -> out_gpu */
static PyObject* py_render_states_gpu(PyObject* self, PyObject* args) {
    PyObject *st_obj, *out_obj;
    int out_fmt = FMT_NCHW_U8;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "OO|iK", &st_obj, &out_obj, &out_fmt, &stream_ptr)) return NULL;
    if (check_render_fmt(out_fmt) < 0) return NULL;
    ImportedTensor t_st = {}, t_out = {};
    PyObject* ret = NULL;
    int32_t batch_b = 0, fs = 1;
    if (import_cuda_tensor(st_obj, "states", &t_st) < 0) goto cleanup;
    if (import_cuda_tensor(out_obj, "out", &t_out) < 0) goto cleanup;
    if (check_dl_dtype(&t_st, kDLUInt, 8, "states") < 0) goto cleanup;
    if (t_st.ndim == 2 && t_st.shape[1] == (int64_t)sizeof(AtariEnvState)) {
        batch_b = (int32_t)t_st.shape[0];
        fs = 1;
    } else if (t_st.ndim == 3 && t_st.shape[2] == (int64_t)sizeof(AtariEnvState)) {
        batch_b = (int32_t)t_st.shape[0];
        fs = (int32_t)t_st.shape[1];
    } else {
        PyErr_Format(PyExc_ValueError, "states must be (B, %zu) or (B, fs, %zu) uint8",
                     sizeof(AtariEnvState), sizeof(AtariEnvState));
        goto cleanup;
    }
    if (fs < 1 || fs > 16) {
        PyErr_Format(PyExc_ValueError, "frame_stack must be in [1, 16], got %d", fs);
        goto cleanup;
    }
    if (check_out_obs_tensor(&t_out, batch_b, fs, out_fmt, t_st.device_id, "out") < 0) goto cleanup;
    if (batch_b > 0) {
        if (cudaSetDevice(t_st.device_id) != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", t_st.device_id);
            goto cleanup;
        }
        cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
        k_render_batch_states<<<batch_b * fs, 128, 0, stream>>>(
            (const AtariEnvState*)t_st.data, t_out.data, batch_b, fs, out_fmt
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "CUDA error (%s:%d): %s", __FILE__, __LINE__, cudaGetErrorString(err));
            goto cleanup;
        }
    }
    Py_INCREF(Py_None);
    ret = Py_None;
cleanup:
    release_imported(&t_st);
    release_imported(&t_out);
    return ret;
}

/* Fused FIFO-ring render directly from (T_cap, N, sizeof(AtariEnvState)) ring + (T_cap, N) resets + indices */
static PyObject* py_render_fifo_pairs_gpu(PyObject* self, PyObject* args) {
    PyObject *ring_o, *rst_o, *tidx_o, *eidx_o, *adv_o, *out_obs_o, *out_nobs_o;
    int fs = 4, out_fmt = FMT_NHWC_BF16;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(
            args, "OOOOOOO|iiK",
            &ring_o, &rst_o, &tidx_o, &eidx_o, &adv_o, &out_obs_o, &out_nobs_o,
            &fs, &out_fmt, &stream_ptr)) {
        return NULL;
    }
    if (check_render_fmt(out_fmt) < 0) return NULL;
    if (fs < 1 || fs > 16) {
        PyErr_Format(PyExc_ValueError, "frame_stack must be in [1, 16], got %d", fs);
        return NULL;
    }
    ImportedTensor t_ring = {}, t_rst = {}, t_ti = {}, t_ei = {}, t_adv = {}, t_oo = {}, t_on = {};
    PyObject* ret = NULL;
    const int32_t* adv_ptr = nullptr;
    int32_t t_cap = 0, n_envs = 0, batch_b = 0;
    if (import_cuda_tensor(ring_o, "ring_states", &t_ring) < 0) goto cleanup;
    if (import_cuda_tensor(rst_o, "ring_resets", &t_rst) < 0) goto cleanup;
    if (import_cuda_tensor(tidx_o, "t_indices", &t_ti) < 0) goto cleanup;
    if (import_cuda_tensor(eidx_o, "env_indices", &t_ei) < 0) goto cleanup;
    if (import_cuda_tensor(out_obs_o, "out_obs", &t_oo) < 0) goto cleanup;
    if (import_cuda_tensor(out_nobs_o, "out_next_obs", &t_on) < 0) goto cleanup;
    if (adv_o != Py_None) {
        if (import_cuda_tensor(adv_o, "steps_ahead", &t_adv) < 0) goto cleanup;
        adv_ptr = (const int32_t*)t_adv.data;
    }
    if (check_dl_dtype(&t_ring, kDLUInt, 8, "ring_states") < 0) goto cleanup;
    if (t_ring.ndim != 3 || t_ring.shape[0] < 1 || t_ring.shape[1] < 1 ||
        t_ring.shape[2] != (int64_t)sizeof(AtariEnvState)) {
        PyErr_Format(PyExc_ValueError, "ring_states must be (T_cap>=1, N>=1, %zu) uint8", sizeof(AtariEnvState));
        goto cleanup;
    }
    t_cap = (int32_t)t_ring.shape[0];
    n_envs = (int32_t)t_ring.shape[1];
    if (check_same_device(&t_rst, t_ring.device_id, "ring_resets") < 0 ||
        check_dl_bits8(&t_rst, "ring_resets") < 0) goto cleanup;
    if (t_rst.ndim != 2 || t_rst.shape[0] != t_cap || t_rst.shape[1] != n_envs) {
        PyErr_Format(PyExc_ValueError, "ring_resets must have shape (%d, %d)", t_cap, n_envs);
        goto cleanup;
    }
    if (check_same_device(&t_ti, t_ring.device_id, "t_indices") < 0 ||
        check_dl_dtype(&t_ti, kDLInt, 64, "t_indices") < 0) goto cleanup;
    if (t_ti.ndim != 1) {
        PyErr_SetString(PyExc_ValueError, "t_indices must be 1D int64");
        goto cleanup;
    }
    batch_b = (int32_t)t_ti.shape[0];
    if (check_same_device(&t_ei, t_ring.device_id, "env_indices") < 0 ||
        check_dl_dtype(&t_ei, kDLInt, 64, "env_indices") < 0) goto cleanup;
    if (t_ei.ndim != 1 || t_ei.shape[0] != batch_b) {
        PyErr_Format(PyExc_ValueError, "env_indices must have shape (%d,)", batch_b);
        goto cleanup;
    }
    if (adv_ptr != nullptr) {
        if (check_same_device(&t_adv, t_ring.device_id, "steps_ahead") < 0 ||
            check_dl_dtype(&t_adv, kDLInt, 32, "steps_ahead") < 0) goto cleanup;
        if (t_adv.ndim != 1 || t_adv.shape[0] != batch_b) {
            PyErr_Format(PyExc_ValueError, "steps_ahead must have shape (%d,)", batch_b);
            goto cleanup;
        }
    }
    if (check_out_obs_tensor(&t_oo, batch_b, fs, out_fmt, t_ring.device_id, "out_obs") < 0) goto cleanup;
    if (check_out_obs_tensor(&t_on, batch_b, fs, out_fmt, t_ring.device_id, "out_next_obs") < 0) goto cleanup;
    if (batch_b > 0) {
        if (cudaSetDevice(t_ring.device_id) != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", t_ring.device_id);
            goto cleanup;
        }
        cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
        k_render_fifo<true><<<batch_b * 2 * fs, 128, 0, stream>>>(
            (const AtariEnvState*)t_ring.data,
            (const uint8_t*)t_rst.data,
            (const int64_t*)t_ti.data,
            (const int64_t*)t_ei.data,
            adv_ptr,
            t_oo.data,
            t_on.data,
            batch_b, t_cap, n_envs, fs, out_fmt
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "CUDA error (%s:%d): %s", __FILE__, __LINE__, cudaGetErrorString(err));
            goto cleanup;
        }
    }
    Py_INCREF(Py_None);
    ret = Py_None;
cleanup:
    release_imported(&t_adv);
    release_imported(&t_ring); release_imported(&t_rst); release_imported(&t_ti);
    release_imported(&t_ei); release_imported(&t_oo); release_imported(&t_on);
    return ret;
}

static PyObject* py_render_fifo_single_gpu(PyObject* self, PyObject* args) {
    PyObject *ring_o, *rst_o, *tidx_o, *eidx_o, *out_obs_o;
    int fs = 4, out_fmt = FMT_NHWC_BF16;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(
            args, "OOOOO|iiK",
            &ring_o, &rst_o, &tidx_o, &eidx_o, &out_obs_o,
            &fs, &out_fmt, &stream_ptr)) {
        return NULL;
    }
    if (check_render_fmt(out_fmt) < 0) return NULL;
    if (fs < 1 || fs > 16) {
        PyErr_Format(PyExc_ValueError, "frame_stack must be in [1, 16], got %d", fs);
        return NULL;
    }
    ImportedTensor t_ring = {}, t_rst = {}, t_ti = {}, t_ei = {}, t_oo = {};
    PyObject* ret = NULL;
    int32_t t_cap = 0, n_envs = 0, batch_b = 0;
    if (import_cuda_tensor(ring_o, "ring_states", &t_ring) < 0) goto cleanup;
    if (import_cuda_tensor(rst_o, "ring_resets", &t_rst) < 0) goto cleanup;
    if (import_cuda_tensor(tidx_o, "t_indices", &t_ti) < 0) goto cleanup;
    if (import_cuda_tensor(eidx_o, "env_indices", &t_ei) < 0) goto cleanup;
    if (import_cuda_tensor(out_obs_o, "out_obs", &t_oo) < 0) goto cleanup;
    if (check_dl_dtype(&t_ring, kDLUInt, 8, "ring_states") < 0) goto cleanup;
    if (t_ring.ndim != 3 || t_ring.shape[0] < 1 || t_ring.shape[1] < 1 ||
        t_ring.shape[2] != (int64_t)sizeof(AtariEnvState)) {
        PyErr_Format(PyExc_ValueError, "ring_states must be (T_cap>=1, N>=1, %zu) uint8", sizeof(AtariEnvState));
        goto cleanup;
    }
    t_cap = (int32_t)t_ring.shape[0];
    n_envs = (int32_t)t_ring.shape[1];
    if (check_same_device(&t_rst, t_ring.device_id, "ring_resets") < 0 ||
        check_dl_bits8(&t_rst, "ring_resets") < 0) goto cleanup;
    if (t_rst.ndim != 2 || t_rst.shape[0] != t_cap || t_rst.shape[1] != n_envs) {
        PyErr_Format(PyExc_ValueError, "ring_resets must have shape (%d, %d)", t_cap, n_envs);
        goto cleanup;
    }
    if (check_same_device(&t_ti, t_ring.device_id, "t_indices") < 0 ||
        check_dl_dtype(&t_ti, kDLInt, 64, "t_indices") < 0) goto cleanup;
    if (t_ti.ndim != 1) {
        PyErr_SetString(PyExc_ValueError, "t_indices must be 1D int64");
        goto cleanup;
    }
    batch_b = (int32_t)t_ti.shape[0];
    if (check_same_device(&t_ei, t_ring.device_id, "env_indices") < 0 ||
        check_dl_dtype(&t_ei, kDLInt, 64, "env_indices") < 0) goto cleanup;
    if (t_ei.ndim != 1 || t_ei.shape[0] != batch_b) {
        PyErr_Format(PyExc_ValueError, "env_indices must have shape (%d,)", batch_b);
        goto cleanup;
    }
    if (check_out_obs_tensor(&t_oo, batch_b, fs, out_fmt, t_ring.device_id, "out_obs") < 0) goto cleanup;
    if (batch_b > 0) {
        if (cudaSetDevice(t_ring.device_id) != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", t_ring.device_id);
            goto cleanup;
        }
        cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
        k_render_fifo<false><<<batch_b * fs, 128, 0, stream>>>(
            (const AtariEnvState*)t_ring.data,
            (const uint8_t*)t_rst.data,
            (const int64_t*)t_ti.data,
            (const int64_t*)t_ei.data,
            nullptr,
            t_oo.data,
            nullptr,
            batch_b, t_cap, n_envs, fs, out_fmt
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "CUDA error (%s:%d): %s", __FILE__, __LINE__, cudaGetErrorString(err));
            goto cleanup;
        }
    }
    Py_INCREF(Py_None);
    ret = Py_None;
cleanup:
    release_imported(&t_ring); release_imported(&t_rst); release_imported(&t_ti);
    release_imported(&t_ei); release_imported(&t_oo);
    return ret;
}

/* Deterministic 1-state + k-action GPU replay & render for compressed Reservoir/N-step buffers!
 * Caller supplies pre-allocated scratch_states (B, 2*fs, sizeof(AtariEnvState)) uint8 to avoid per-step cudaMalloc!
 */
static PyObject* py_replay_states_gpu(PyObject* self, PyObject* args) {
    PyObject *st_o, *act_o, *pad_o, *perm_o, *scratch_o, *out_obs_o, *out_nobs_o;
    int fs = 4, n_step = 1, out_fmt = FMT_NHWC_BF16;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(
            args, "OOOOOOO|iiiK",
            &st_o, &act_o, &pad_o, &perm_o, &scratch_o, &out_obs_o, &out_nobs_o,
            &fs, &n_step, &out_fmt, &stream_ptr)) {
        return NULL;
    }
    if (check_render_fmt(out_fmt) < 0) return NULL;
    if (fs < 1 || fs > 16 || n_step < 1 || n_step > 16) {
        PyErr_Format(PyExc_ValueError, "frame_stack (%d) and n_step (%d) must be in [1, 16]", fs, n_step);
        return NULL;
    }
    ImportedTensor t_st = {}, t_act = {}, t_pad = {}, t_perm = {}, t_scr = {}, t_oo = {}, t_on = {};
    PyObject* ret = NULL;
    const uint8_t* pad_ptr = nullptr;
    const int64_t* perm_ptr = nullptr;
    int32_t batch_b = 0;
    int32_t total_acts = (fs - 1) + n_step;
    if (import_cuda_tensor(st_o, "start_states", &t_st) < 0) goto cleanup;
    if (import_cuda_tensor(act_o, "actions", &t_act) < 0) goto cleanup;
    if (import_cuda_tensor(scratch_o, "scratch_states", &t_scr) < 0) goto cleanup;
    if (import_cuda_tensor(out_obs_o, "out_obs", &t_oo) < 0) goto cleanup;
    if (import_cuda_tensor(out_nobs_o, "out_next_obs", &t_on) < 0) goto cleanup;
    if (pad_o != Py_None) {
        if (import_cuda_tensor(pad_o, "pre_pads", &t_pad) < 0) goto cleanup;
        pad_ptr = (const uint8_t*)t_pad.data;
    }
    if (perm_o != Py_None) {
        if (import_cuda_tensor(perm_o, "sort_perm", &t_perm) < 0) goto cleanup;
        perm_ptr = (const int64_t*)t_perm.data;
    }
    if (check_dl_dtype(&t_st, kDLUInt, 8, "start_states") < 0) goto cleanup;
    if (t_st.ndim != 2 || t_st.shape[1] != (int64_t)sizeof(AtariEnvState)) {
        PyErr_Format(PyExc_ValueError, "start_states must have shape (B, %zu)", sizeof(AtariEnvState));
        goto cleanup;
    }
    batch_b = (int32_t)t_st.shape[0];
    if (check_same_device(&t_act, t_st.device_id, "actions") < 0 ||
        check_dl_dtype(&t_act, kDLInt, 32, "actions") < 0) goto cleanup;
    if (t_act.ndim != 2 || t_act.shape[0] != batch_b || t_act.shape[1] != total_acts) {
        PyErr_Format(PyExc_ValueError, "actions must have shape (%d, %d)", batch_b, total_acts);
        goto cleanup;
    }
    if (check_same_device(&t_scr, t_st.device_id, "scratch_states") < 0 ||
        check_dl_dtype(&t_scr, kDLUInt, 8, "scratch_states") < 0) goto cleanup;
    if (t_scr.ndim != 3 || t_scr.shape[0] != batch_b || t_scr.shape[1] != 2 * fs ||
        t_scr.shape[2] != (int64_t)sizeof(AtariEnvState)) {
        PyErr_Format(PyExc_ValueError, "scratch_states must have shape (%d, %d, %zu)",
                     batch_b, 2 * fs, sizeof(AtariEnvState));
        goto cleanup;
    }
    if (pad_ptr != nullptr) {
        if (check_same_device(&t_pad, t_st.device_id, "pre_pads") < 0 ||
            check_dl_bits8(&t_pad, "pre_pads") < 0) goto cleanup;
        if (t_pad.ndim != 1 || t_pad.shape[0] != batch_b) {
            PyErr_Format(PyExc_ValueError, "pre_pads must have shape (%d,)", batch_b);
            goto cleanup;
        }
    }
    if (perm_ptr != nullptr) {
        if (check_same_device(&t_perm, t_st.device_id, "sort_perm") < 0 ||
            check_dl_dtype(&t_perm, kDLInt, 64, "sort_perm") < 0) goto cleanup;
        if (t_perm.ndim != 1 || t_perm.shape[0] != batch_b) {
            PyErr_Format(PyExc_ValueError, "sort_perm must have shape (%d,)", batch_b);
            goto cleanup;
        }
    }
    if (check_out_obs_tensor(&t_oo, batch_b, fs, out_fmt, t_st.device_id, "out_obs") < 0) goto cleanup;
    if (check_out_obs_tensor(&t_on, batch_b, fs, out_fmt, t_st.device_id, "out_next_obs") < 0) goto cleanup;

    if (batch_b > 0) {
        if (cudaSetDevice(t_st.device_id) != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", t_st.device_id);
            goto cleanup;
        }
        cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
        k_replay_to_states<<<(batch_b + 63) / 64, 64, 0, stream>>>(
            (const AtariEnvState*)t_st.data,
            (const int32_t*)t_act.data,
            pad_ptr, perm_ptr,
            (AtariEnvState*)t_scr.data,
            batch_b, fs, n_step
        );
        k_render_2fs_pairs<<<batch_b * 2 * fs, 128, 0, stream>>>(
            (const AtariEnvState*)t_scr.data, t_oo.data, t_on.data, batch_b, fs, out_fmt
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "CUDA error (%s:%d): %s", __FILE__, __LINE__, cudaGetErrorString(err));
            goto cleanup;
        }
    }
    Py_INCREF(Py_None);
    ret = Py_None;
cleanup:
    release_imported(&t_perm);
    release_imported(&t_pad);
    release_imported(&t_st); release_imported(&t_act); release_imported(&t_scr);
    release_imported(&t_oo); release_imported(&t_on);
    return ret;
}

static int check_2d_f32_dev(const ImportedTensor* t, int32_t T, int32_t N, int32_t dev, const char* name) {
    if (check_same_device(t, dev, name) < 0 || check_dl_dtype(t, kDLFloat, 32, name) < 0) return -1;
    if (t->ndim != 2 || t->shape[0] != T || t->shape[1] != N) {
        PyErr_Format(PyExc_ValueError, "%s must have shape (%d, %d)", name, T, N);
        return -1;
    }
    return 0;
}

static int check_1d_f32_dev(const ImportedTensor* t, int32_t N, int32_t dev, const char* name) {
    if (check_same_device(t, dev, name) < 0 || check_dl_dtype(t, kDLFloat, 32, name) < 0) return -1;
    if (t->ndim != 1 || t->shape[0] != N) {
        PyErr_Format(PyExc_ValueError, "%s must have shape (%d,)", name, N);
        return -1;
    }
    return 0;
}

static PyObject* py_compute_gae_cuda(PyObject* self, PyObject* args) {
    PyObject *r_o, *v_o, *d_o, *nv_o, *nd_o, *adv_o, *ret_o;
    double gamma, gae_lambda;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOOdd|K", &r_o, &v_o, &d_o, &nv_o, &nd_o, &adv_o, &ret_o, &gamma, &gae_lambda, &stream_ptr)) {
        return NULL;
    }
    ImportedTensor tr = {}, tv = {}, td = {}, tnv = {}, tnd = {}, tadv = {}, tret = {};
    PyObject* ret = NULL;
    int32_t T = 0, N = 0;
    if (import_cuda_tensor(r_o, "rewards", &tr) < 0) goto cleanup;
    if (import_cuda_tensor(v_o, "values", &tv) < 0) goto cleanup;
    if (import_cuda_tensor(d_o, "dones", &td) < 0) goto cleanup;
    if (import_cuda_tensor(nv_o, "next_value", &tnv) < 0) goto cleanup;
    if (import_cuda_tensor(nd_o, "next_done", &tnd) < 0) goto cleanup;
    if (import_cuda_tensor(adv_o, "out_adv", &tadv) < 0) goto cleanup;
    if (import_cuda_tensor(ret_o, "out_ret", &tret) < 0) goto cleanup;
    if (check_dl_dtype(&tr, kDLFloat, 32, "rewards") < 0 || tr.ndim != 2) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "rewards must be 2D float32 (T, N)");
        goto cleanup;
    }
    T = (int32_t)tr.shape[0];
    N = (int32_t)tr.shape[1];
    if (check_2d_f32_dev(&tv, T, N, tr.device_id, "values") < 0 ||
        check_2d_f32_dev(&td, T, N, tr.device_id, "dones") < 0 ||
        check_1d_f32_dev(&tnv, N, tr.device_id, "next_value") < 0 ||
        check_1d_f32_dev(&tnd, N, tr.device_id, "next_done") < 0 ||
        check_2d_f32_dev(&tadv, T, N, tr.device_id, "out_adv") < 0 ||
        check_2d_f32_dev(&tret, T, N, tr.device_id, "out_ret") < 0) {
        goto cleanup;
    }
    if (T > 0 && N > 0) {
        if (cudaSetDevice(tr.device_id) != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", tr.device_id);
            goto cleanup;
        }
        cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
        k_compute_gae_cuda<<<(N + 127) / 128, 128, 0, stream>>>(
            T, N,
            (const float*)tr.data, (const float*)tv.data, (const float*)td.data,
            (const float*)tnv.data, (const float*)tnd.data,
            (float)gamma, (float)gae_lambda,
            (float*)tadv.data, (float*)tret.data
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "CUDA error (%s:%d): %s", __FILE__, __LINE__, cudaGetErrorString(err));
            goto cleanup;
        }
    }
    Py_INCREF(Py_None);
    ret = Py_None;
cleanup:
    release_imported(&tr); release_imported(&tv); release_imported(&td);
    release_imported(&tnv); release_imported(&tnd); release_imported(&tadv); release_imported(&tret);
    return ret;
}

static PyObject* py_compute_vtrace_cuda(PyObject* self, PyObject* args) {
    PyObject *lr_o, *dc_o, *r_o, *v_o, *bv_o, *vs_o, *pg_o;
    double rho_bar = 1.0, c_bar = 1.0;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOO|ddK", &lr_o, &dc_o, &r_o, &v_o, &bv_o, &vs_o, &pg_o, &rho_bar, &c_bar, &stream_ptr)) {
        return NULL;
    }
    ImportedTensor tlr = {}, tdc = {}, tr = {}, tv = {}, tbv = {}, tvs = {}, tpg = {};
    PyObject* ret = NULL;
    int32_t T = 0, N = 0;
    if (import_cuda_tensor(lr_o, "log_rhos", &tlr) < 0) goto cleanup;
    if (import_cuda_tensor(dc_o, "discounts", &tdc) < 0) goto cleanup;
    if (import_cuda_tensor(r_o, "rewards", &tr) < 0) goto cleanup;
    if (import_cuda_tensor(v_o, "values", &tv) < 0) goto cleanup;
    if (import_cuda_tensor(bv_o, "bootstrap_value", &tbv) < 0) goto cleanup;
    if (import_cuda_tensor(vs_o, "out_vs", &tvs) < 0) goto cleanup;
    if (import_cuda_tensor(pg_o, "out_pg_adv", &tpg) < 0) goto cleanup;
    if (check_dl_dtype(&tr, kDLFloat, 32, "rewards") < 0 || tr.ndim != 2) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "rewards must be 2D float32 (T, N)");
        goto cleanup;
    }
    T = (int32_t)tr.shape[0];
    N = (int32_t)tr.shape[1];
    if (check_2d_f32_dev(&tlr, T, N, tr.device_id, "log_rhos") < 0 ||
        check_2d_f32_dev(&tdc, T, N, tr.device_id, "discounts") < 0 ||
        check_2d_f32_dev(&tv, T, N, tr.device_id, "values") < 0 ||
        check_1d_f32_dev(&tbv, N, tr.device_id, "bootstrap_value") < 0 ||
        check_2d_f32_dev(&tvs, T, N, tr.device_id, "out_vs") < 0 ||
        check_2d_f32_dev(&tpg, T, N, tr.device_id, "out_pg_adv") < 0) {
        goto cleanup;
    }
    if (T > 0 && N > 0) {
        if (cudaSetDevice(tr.device_id) != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", tr.device_id);
            goto cleanup;
        }
        cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
        k_compute_vtrace_cuda<<<(N + 127) / 128, 128, 0, stream>>>(
            T, N,
            (const float*)tlr.data, (const float*)tdc.data, (const float*)tr.data,
            (const float*)tv.data, (const float*)tbv.data,
            (float)rho_bar, (float)c_bar,
            (float*)tvs.data, (float*)tpg.data
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            PyErr_Format(PyExc_RuntimeError, "CUDA error (%s:%d): %s", __FILE__, __LINE__, cudaGetErrorString(err));
            goto cleanup;
        }
    }
    Py_INCREF(Py_None);
    ret = Py_None;
cleanup:
    release_imported(&tlr); release_imported(&tdc); release_imported(&tr);
    release_imported(&tv); release_imported(&tbv); release_imported(&tvs); release_imported(&tpg);
    return ret;
}

static PyObject* py_state_nbytes(PyObject* self, PyObject* args) {
    return PyLong_FromSize_t(sizeof(AtariEnvState));
}

static PyObject* py_state_game_id_offset(PyObject* self, PyObject* args) {
    return PyLong_FromSize_t(offsetof(AtariEnvState, game_id));
}

static PyObject* py_vec_drain_episodes(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "O|K", &handle_obj, &stream_ptr)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    CUDA_CHECK_PY(cudaSetDevice(v->device_id));
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    int32_t cnt = 0;
    CUDA_CHECK_PY(cudaMemcpyAsync(&cnt, v->d_ep_log_count, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK_PY(cudaStreamSynchronize(stream));
    int32_t n_copy = (cnt > v->ep_log_cap) ? v->ep_log_cap : (cnt > 0 ? cnt : 0);
    PyObject* scores_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n_copy * (Py_ssize_t)sizeof(float));
    PyObject* envs_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n_copy * (Py_ssize_t)sizeof(int32_t));
    if (!scores_b || !envs_b) { Py_XDECREF(scores_b); Py_XDECREF(envs_b); return NULL; }
    cudaError_t ce = cudaSuccess;
    if (n_copy > 0) {
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(PyBytes_AS_STRING(scores_b), v->d_ep_log_scores, (size_t)n_copy * sizeof(float), cudaMemcpyDeviceToHost, stream);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(PyBytes_AS_STRING(envs_b), v->d_ep_log_envs, (size_t)n_copy * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    }
    if (ce == cudaSuccess) ce = cudaMemsetAsync(v->d_ep_log_count, 0, sizeof(int32_t), stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
        Py_DECREF(scores_b);
        Py_DECREF(envs_b);
        PyErr_Format(PyExc_RuntimeError, "drain_episodes CUDA error: %s", cudaGetErrorString(ce));
        return NULL;
    }
    PyObject* res = PyTuple_Pack(2, scores_b, envs_b);
    Py_DECREF(scores_b);
    Py_DECREF(envs_b);
    return res;
}

static PyObject* py_vec_eval_init(PyObject* self, PyObject* args) {
    PyObject *handle_obj, *quotas_o;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "OO|K", &handle_obj, &quotas_o, &stream_ptr)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    Py_buffer bq;
    if (PyObject_GetBuffer(quotas_o, &bq, PyBUF_SIMPLE) < 0) return NULL;
    int n = v->num_envs;
    if ((size_t)bq.len < (size_t)n * sizeof(int32_t)) {
        PyBuffer_Release(&bq);
        PyErr_SetString(PyExc_ValueError, "quotas buffer too small");
        return NULL;
    }
    if (cudaSetDevice(v->device_id) != cudaSuccess) {
        PyBuffer_Release(&bq);
        PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", v->device_id);
        return NULL;
    }
    if (!v->d_eval_quotas) {
        cudaError_t ce = cudaSuccess;
        if (ce == cudaSuccess) ce = cudaMalloc(&v->d_eval_quotas, (size_t)n * sizeof(int32_t));
        if (ce == cudaSuccess) ce = cudaMalloc(&v->d_eval_counts, (size_t)n * sizeof(int32_t));
        if (ce == cudaSuccess) ce = cudaMalloc(&v->d_eval_active, (size_t)n * sizeof(uint8_t));
        if (ce == cudaSuccess) ce = cudaMalloc(&v->d_eval_sums, (size_t)n * sizeof(float));
        if (ce == cudaSuccess) ce = cudaMalloc(&v->d_eval_remaining, sizeof(int32_t));
        if (ce != cudaSuccess) {
            PyBuffer_Release(&bq);
            PyErr_Format(PyExc_RuntimeError, "eval tracker cudaMalloc failed: %s", cudaGetErrorString(ce));
            return NULL;
        }
    }
    const int32_t* q_host = (const int32_t*)bq.buf;
    int32_t total_q = 0;
    for (int i = 0; i < n; i++) total_q += (q_host[i] > 0 ? q_host[i] : 0);
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    cudaError_t ce = cudaMemcpyAsync(v->d_eval_quotas, q_host, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(v->d_eval_remaining, &total_q, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    PyBuffer_Release(&bq);
    if (ce != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "eval_init CUDA error: %s", cudaGetErrorString(ce));
        return NULL;
    }
    k_eval_init<<<(n + 127) / 128, 128, 0, stream>>>(
        v->d_eval_quotas, v->d_eval_counts, v->d_eval_active, v->d_eval_sums, n
    );
    CUDA_CHECK_PY(cudaGetLastError());
    Py_RETURN_NONE;
}

static PyObject* py_vec_eval_step(PyObject* self, PyObject* args) {
    PyObject *handle_obj, *acts_obj;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "OO|K", &handle_obj, &acts_obj, &stream_ptr)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    if (!v->d_eval_active) {
        PyErr_SetString(PyExc_RuntimeError, "call vec_eval_init before vec_eval_step");
        return NULL;
    }
    ImportedTensor t_act = {};
    if (import_cuda_tensor(acts_obj, "actions", &t_act) < 0) return NULL;
    if (check_same_device(&t_act, v->device_id, "actions") < 0 ||
        check_dl_dtype(&t_act, kDLInt, 32, "actions") < 0 ||
        t_act.ndim != 1 || t_act.shape[0] != v->num_envs) {
        release_imported(&t_act);
        if (!PyErr_Occurred()) {
            PyErr_Format(PyExc_ValueError, "actions must be CUDA int32 of shape (%d,)", v->num_envs);
        }
        return NULL;
    }
    if (cudaSetDevice(v->device_id) != cudaSuccess) {
        release_imported(&t_act);
        PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", v->device_id);
        return NULL;
    }
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    int blocks = (v->num_envs + 127) / 128;
    k_vec_step<<<blocks, 128, 0, stream>>>(
        v->d_envs, v->d_state_ring, v->d_ring_head,
        (const int32_t*)t_act.data, v->d_eval_active,
        v->d_rewards, v->d_raw_rewards,
        v->d_terminals, v->d_truncations, v->d_boundaries,
        v->d_ep_scores, v->d_ep_lengths, v->d_ep_nums,
        nullptr, nullptr, nullptr, 0,
        v->num_envs, v->frame_stack
    );
    k_eval_update<<<blocks, 128, 0, stream>>>(
        v->d_boundaries, v->d_ep_scores, v->d_eval_quotas,
        v->d_eval_counts, v->d_eval_active, v->d_eval_sums,
        v->d_eval_remaining, v->num_envs
    );
    if (v->obs_format != FMT_NONE && v->d_obs != nullptr) {
        k_render_env_ring<<<v->num_envs * v->frame_stack, 128, 0, stream>>>(
            v->d_state_ring, v->d_ring_head, v->d_eval_active, v->d_obs, v->num_envs, v->frame_stack, v->obs_format
        );
    }
    release_imported(&t_act);
    CUDA_CHECK_PY(cudaGetLastError());
    Py_RETURN_NONE;
}

static PyObject* py_vec_eval_remaining(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "O|K", &handle_obj, &stream_ptr)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v || !v->d_eval_remaining) {
        if (v) PyErr_SetString(PyExc_RuntimeError, "eval tracker not initialized");
        return NULL;
    }
    CUDA_CHECK_PY(cudaSetDevice(v->device_id));
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    int32_t rem = 0;
    CUDA_CHECK_PY(cudaMemcpyAsync(&rem, v->d_eval_remaining, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK_PY(cudaStreamSynchronize(stream));
    return PyLong_FromLong(rem);
}

static PyObject* py_vec_eval_results(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    unsigned long long stream_ptr = 0;
    if (!PyArg_ParseTuple(args, "O|K", &handle_obj, &stream_ptr)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v || !v->d_eval_sums) {
        if (v) PyErr_SetString(PyExc_RuntimeError, "eval tracker not initialized");
        return NULL;
    }
    int n = v->num_envs;
    PyObject* sums_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n * (Py_ssize_t)sizeof(float));
    PyObject* cnts_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n * (Py_ssize_t)sizeof(int32_t));
    if (!sums_b || !cnts_b) { Py_XDECREF(sums_b); Py_XDECREF(cnts_b); return NULL; }
    if (cudaSetDevice(v->device_id) != cudaSuccess) {
        Py_DECREF(sums_b);
        Py_DECREF(cnts_b);
        PyErr_Format(PyExc_RuntimeError, "cudaSetDevice(%d) failed", v->device_id);
        return NULL;
    }
    cudaStream_t stream = (cudaStream_t)(uintptr_t)stream_ptr;
    cudaError_t ce = cudaMemcpyAsync(PyBytes_AS_STRING(sums_b), v->d_eval_sums, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(PyBytes_AS_STRING(cnts_b), v->d_eval_counts, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
        Py_DECREF(sums_b);
        Py_DECREF(cnts_b);
        PyErr_Format(PyExc_RuntimeError, "eval_results CUDA error: %s", cudaGetErrorString(ce));
        return NULL;
    }
    PyObject* res = PyTuple_Pack(2, sums_b, cnts_b);
    Py_DECREF(sums_b);
    Py_DECREF(cnts_b);
    return res;
}

static PyObject* py_vec_bench_run(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    int ticks = 200;
    int render = 1;
    if (!PyArg_ParseTuple(args, "O|ii", &handle_obj, &ticks, &render)) return NULL;
    CudaVecAtari* v = unpack_cuda_handle(handle_obj);
    if (!v) return NULL;
    CUDA_CHECK_PY(cudaSetDevice(v->device_id));
    int n = v->num_envs;
    int32_t* h_acts = (int32_t*)malloc((size_t)n * sizeof(int32_t));
    int32_t* d_acts = nullptr;
    if (!h_acts) return PyErr_NoMemory();
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < n; i++) {
        rng = splitmix64(rng);
        h_acts[i] = (int32_t)(rng % NUM_FULL_ACTIONS);
    }
    cudaError_t ce = cudaMalloc(&d_acts, (size_t)n * sizeof(int32_t));
    if (ce == cudaSuccess) ce = cudaMemcpy(d_acts, h_acts, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice);
    free(h_acts);
    if (ce != cudaSuccess) {
        if (d_acts) cudaFree(d_acts);
        PyErr_Format(PyExc_RuntimeError, "bench alloc/copy failed: %s", cudaGetErrorString(ce));
        return NULL;
    }
    int blocks = (n + 127) / 128;
    int do_render = (render && v->obs_format != FMT_NONE && v->d_obs != nullptr);
    for (int t = 0; t < 10; t++) {
        k_vec_step<<<blocks, 128>>>(
            v->d_envs, v->d_state_ring, v->d_ring_head, d_acts, nullptr,
            v->d_rewards, v->d_raw_rewards, v->d_terminals, v->d_truncations, v->d_boundaries,
            v->d_ep_scores, v->d_ep_lengths, v->d_ep_nums,
            nullptr, nullptr, nullptr, 0, n, v->frame_stack
        );
        if (do_render) {
            k_render_env_ring<<<n * v->frame_stack, 128>>>(
                v->d_state_ring, v->d_ring_head, nullptr, v->d_obs, n, v->frame_stack, v->obs_format
            );
        }
    }
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, 0);
    for (int t = 0; t < ticks; t++) {
        k_vec_step<<<blocks, 128>>>(
            v->d_envs, v->d_state_ring, v->d_ring_head, d_acts, nullptr,
            v->d_rewards, v->d_raw_rewards, v->d_terminals, v->d_truncations, v->d_boundaries,
            v->d_ep_scores, v->d_ep_lengths, v->d_ep_nums,
            nullptr, nullptr, nullptr, 0, n, v->frame_stack
        );
        if (do_render) {
            k_render_env_ring<<<n * v->frame_stack, 128>>>(
                v->d_state_ring, v->d_ring_head, nullptr, v->d_obs, n, v->frame_stack, v->obs_format
            );
        }
    }
    cudaEventRecord(ev1, 0);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_acts);
    CUDA_CHECK_PY(cudaGetLastError());
    return PyFloat_FromDouble((double)ms * 1e-3);
}

static PyMethodDef AtariCudaMethods[] = {
    {"cuda_device_count", py_cuda_device_count, METH_NOARGS, "Return number of visible CUDA devices"},
    {"device_supports_bf16", py_device_supports_bf16, METH_VARARGS, "Return True if CUDA device compute capability >= 8.0"},
    {"cuda_device_total_memory", py_cuda_device_total_memory, METH_VARARGS, "Return total global memory in bytes for CUDA device_id (0 if unavailable)"},
    {"state_nbytes", py_state_nbytes, METH_NOARGS, "Return sizeof(AtariEnvState)"},
    {"state_game_id_offset", py_state_game_id_offset, METH_NOARGS, "Return offsetof(AtariEnvState, game_id)"},
    {"vec_init", (PyCFunction)(void(*)(void))py_vec_init, METH_VARARGS | METH_KEYWORDS, "Initialize GPU-resident vectorized Atari CUDA engine"},
    {"vec_reset", py_vec_reset, METH_VARARGS, "Reset GPU environments"},
    {"vec_configure", (PyCFunction)(void(*)(void))py_vec_configure, METH_VARARGS | METH_KEYWORDS, "Reconfigure GPU env dynamics/palette/POMDP"},
    {"vec_configure_envs", py_vec_configure_envs, METH_VARARGS, "Configure heterogeneous per-env configs on GPU"},
    {"vec_switch_game", py_vec_switch_game, METH_VARARGS, "Hot-swap active game on GPU"},
    {"vec_step", py_vec_step, METH_VARARGS, "Step GPU environments (optional active_mask & render toggle)"},
    {"vec_drain_episodes", py_vec_drain_episodes, METH_VARARGS, "Drain completed episode scores & env indices from GPU log"},
    {"vec_eval_init", py_vec_eval_init, METH_VARARGS, "Initialize GPU per-env eval quota tracker"},
    {"vec_eval_step", py_vec_eval_step, METH_VARARGS, "Step & update masked GPU eval environments"},
    {"vec_eval_remaining", py_vec_eval_remaining, METH_VARARGS, "Read remaining GPU eval episode quota scalar"},
    {"vec_eval_results", py_vec_eval_results, METH_VARARGS, "Read per-env GPU eval score sums and completed counts"},
    {"vec_bench_run", py_vec_bench_run, METH_VARARGS, "CUDA-event timed pure GPU throughput microbenchmark"},
    {"vec_clone_states", py_vec_clone_states, METH_VARARGS, "Clone GPU environment states to host bytes"},
    {"vec_restore_states", py_vec_restore_states, METH_VARARGS, "Restore GPU environment states from host bytes"},
    {"vec_get_config", py_vec_get_config, METH_VARARGS, "Return current (game_id, obs_mode, reward_mode, sticky, variant_id, speed_scale, seed_pool_size)"},
    {"vec_buffer_dlpack", py_vec_buffer_dlpack, METH_VARARGS, "Export zero-copy DLPack capsule for internal GPU buffer"},
    {"vec_close", py_vec_close, METH_VARARGS, "Free GPU engine memory idempotently"},
    {"render_states_gpu", py_render_states_gpu, METH_VARARGS, "Render (B, [fs,] 592) CUDA states directly to target layout/dtype"},
    {"render_fifo_pairs_gpu", py_render_fifo_pairs_gpu, METH_VARARGS, "Render (obs, next_obs) directly from GPU 1-state FIFO ring"},
    {"render_fifo_single_gpu", py_render_fifo_single_gpu, METH_VARARGS, "Render stacked obs directly from GPU 1-state FIFO ring"},
    {"replay_states_gpu", py_replay_states_gpu, METH_VARARGS, "Deterministically replay 1-state+k-action GPU reservoir samples to (obs, next_obs)"},
    {"compute_gae_cuda", py_compute_gae_cuda, METH_VARARGS, "Fused single-launch CUDA GAE(lambda) kernel"},
    {"compute_vtrace_cuda", py_compute_vtrace_cuda, METH_VARARGS, "Fused single-launch CUDA V-trace kernel"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef atari_cuda_module = {
    PyModuleDef_HEAD_INIT,
    "_atari_cuda",
    "Single-source CUDA vectorized arcade engine & shared-memory GPU renderer for Cartridge",
    -1,
    AtariCudaMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__atari_cuda(void) {
    return PyModule_Create(&atari_cuda_module);
}
