#ifndef ATARI_C_H
#define ATARI_C_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
#define ATARI_HD __host__ __device__
#define ATARI_DEV __device__
#define ATARI_CONST __device__ __constant__ static const
#define ATARI_LOCAL_CONST const
#else
#define ATARI_HD
#define ATARI_DEV
#define ATARI_CONST static const
#define ATARI_LOCAL_CONST static const
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define NUM_GAMES 17
#define NUM_FULL_ACTIONS 18
#define RGB_H 64
#define RGB_W 64
#define RGB_C 3
#define RGB_SIZE (RGB_H * RGB_W * RGB_C)

/* Exact ALE action enum values */
enum AleAction {
    ALE_NOOP = 0,
    ALE_FIRE = 1,
    ALE_UP = 2,
    ALE_RIGHT = 3,
    ALE_LEFT = 4,
    ALE_DOWN = 5,
    ALE_UPRIGHT = 6,
    ALE_UPLEFT = 7,
    ALE_DOWNRIGHT = 8,
    ALE_DOWNLEFT = 9,
    ALE_UPFIRE = 10,
    ALE_RIGHTFIRE = 11,
    ALE_LEFTFIRE = 12,
    ALE_DOWNFIRE = 13,
    ALE_UPRIGHTFIRE = 14,
    ALE_UPLEFTFIRE = 15,
    ALE_DOWNRIGHTFIRE = 16,
    ALE_DOWNLEFTFIRE = 17
};

/* Episode boundary codes */
enum BoundaryCode {
    BOUNDARY_NONE = 0,
    BOUNDARY_LIFE_LOSS = 1,
    BOUNDARY_GAME_OVER = 2,
    BOUNDARY_TRUNCATED = 3
};

/* Reward delivery modes */
enum RewardMode {
    REWARD_DENSE = 0,
    REWARD_EPISODIC = 1
};

/* Observation visibility modes */
enum ObsMode {
    OBS_FULL = 0,
    OBS_PARTIAL = 1
};

/* Observation render modes */
enum RenderMode {
    RENDER_RGB_STACK = 0,
    RENDER_RGB_SINGLE = 1,
    RENDER_STATE_ONLY = 2
};

/* 17 canonical procedural arcade games in alphabetical order */
enum GameId {
    GAME_AMIDAR = 0,
    GAME_ASTERIX = 1,
    GAME_BANK_HEIST = 2,
    GAME_BEAM_RIDER = 3,
    GAME_BERZERK = 4,
    GAME_BREAKOUT = 5,
    GAME_CENTIPEDE = 6,
    GAME_DEMON_ATTACK = 7,
    GAME_GOPHER = 8,
    GAME_KANGAROO = 9,
    GAME_MS_PACMAN = 10,
    GAME_PONG = 11,
    GAME_QBERT = 12,
    GAME_ROAD_RUNNER = 13,
    GAME_SEAQUEST = 14,
    GAME_SPACE_INVADERS = 15,
    GAME_YARS_REVENGE = 16
};

/* -------------------------------------------------------------------------
 * Fast deterministic per-env PRNG (splitmix64 / xorshift64*)
 * ------------------------------------------------------------------------- */
ATARI_HD static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

ATARI_HD static inline uint64_t seed_hash3(uint64_t base, uint64_t a, uint64_t b) {
    uint64_t h = splitmix64(base + 0x243F6A8885A308D3ULL);
    h = splitmix64(h ^ (a * 0x9E3779B97F4A7C15ULL));
    h = splitmix64(h ^ (b * 0xD1B54A32D192ED03ULL));
    return h ? h : 0xA5A5A5A5A5A5A5A5ULL;
}

ATARI_HD static inline uint64_t rng_next_u64(uint64_t* state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

ATARI_HD static inline float rng_uniform(uint64_t* state) {
    return (float)((rng_next_u64(state) >> 40) * (1.0f / 16777216.0f));
}

ATARI_HD static inline int rng_int(uint64_t* state, int bound) {
    if (bound <= 1) return 0;
    return (int)(rng_next_u64(state) % (uint64_t)bound);
}

ATARI_HD static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

ATARI_HD static inline int clampi(int x, int lo, int hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/* Action decoding helpers for ALE 18-action space */
ATARI_HD static inline int ale_dx(int a) {
    switch (a) {
        case ALE_RIGHT:
        case ALE_UPRIGHT:
        case ALE_DOWNRIGHT:
        case ALE_RIGHTFIRE:
        case ALE_UPRIGHTFIRE:
        case ALE_DOWNRIGHTFIRE:
            return 1;
        case ALE_LEFT:
        case ALE_UPLEFT:
        case ALE_DOWNLEFT:
        case ALE_LEFTFIRE:
        case ALE_UPLEFTFIRE:
        case ALE_DOWNLEFTFIRE:
            return -1;
        default:
            return 0;
    }
}

ATARI_HD static inline int ale_dy(int a) {
    switch (a) {
        case ALE_UP:
        case ALE_UPRIGHT:
        case ALE_UPLEFT:
        case ALE_UPFIRE:
        case ALE_UPRIGHTFIRE:
        case ALE_UPLEFTFIRE:
            return -1;
        case ALE_DOWN:
        case ALE_DOWNRIGHT:
        case ALE_DOWNLEFT:
        case ALE_DOWNFIRE:
        case ALE_DOWNRIGHTFIRE:
        case ALE_DOWNLEFTFIRE:
            return 1;
        default:
            return 0;
    }
}

ATARI_HD static inline int ale_fire(int a) {
    switch (a) {
        case ALE_FIRE:
        case ALE_UPFIRE:
        case ALE_RIGHTFIRE:
        case ALE_LEFTFIRE:
        case ALE_DOWNFIRE:
        case ALE_UPRIGHTFIRE:
        case ALE_UPLEFTFIRE:
        case ALE_DOWNRIGHTFIRE:
        case ALE_DOWNLEFTFIRE:
            return 1;
        default:
            return 0;
    }
}

/* -------------------------------------------------------------------------
 * Per-game flat POD state structs
 * ------------------------------------------------------------------------- */

typedef struct BreakoutState {
    uint8_t bricks[6 * 18];
    int bricks_left;
    int level;
    int hit_count;
    int serve_timer;
    int top_hit;
    float paddle_x;
    float paddle_w;
    float ball_x;
    float ball_y;
    float ball_vx;
    float ball_vy;
} BreakoutState;

typedef struct SpaceInvadersState {
    uint8_t aliens[36];
    int aliens_left;
    int level;
    int dir;
    int move_timer;
    int fire_cooldown;
    float fleet_x;
    float fleet_y;
    float player_x;
    float p_bullet_x;
    float p_bullet_y;
    int p_bullet_active;
    float bombs_x[4];
    float bombs_y[4];
    uint8_t bombs_active[4];
    float ufo_x;
    int ufo_active;
    int ufo_dir;
    int ufo_timer;
    int shields[3][3];
    int invuln_timer;
} SpaceInvadersState;

typedef struct MsPacmanState {
    uint8_t tiles[15 * 17];
    int map_id;
    int pellets_left;
    int level;
    int px, py;
    int pdir;
    int move_timer;
    int gx[4], gy[4];
    int gdir[4];
    int fright_timer;
    int eaten_combo;
    int g_timer;
    int fruit_active;
    int fruit_timer;
    int fruit_x, fruit_y;
    int invuln_timer;
} MsPacmanState;

typedef struct SeaquestState {
    float px, py;
    int facing;
    int fire_cd;
    float bx, by;
    int bdir;
    int b_active;
    float ex[8], ey[8], evx[8];
    uint8_t e_type[8];
    float obx[4], oby[4], obvx[4];
    uint8_t ob_active[4];
    int divers_carried;
    float oxygen;
    int level;
    int spawn_timer;
    int kills_this_level;
    int invuln_timer;
    int surfaced_rewarded;
} SeaquestState;

typedef struct PongState {
    float player_y;
    float cpu_y;
    float paddle_h;
    float ball_x;
    float ball_y;
    float ball_vx;
    float ball_vy;
    int player_score;
    int cpu_score;
    int serve_timer;
    int rally_hits;
} PongState;

typedef struct QBertState {
    uint8_t cubes[21];
    int target_color;
    int level;
    int pr, pc;
    int jump_cd;
    int coily_active;
    int coily_hatched;
    int cr, cc;
    int coily_timer;
    int ball_r[3], ball_c[3];
    uint8_t ball_type[3];
    int ball_timer;
    uint8_t disc_active[2];
    int disc_row[2];
    int freeze_timer;
    int spawn_timer;
    int invuln_timer;
} QBertState;

typedef struct AsterixState {
    int py;
    float px;
    int move_cd;
    float ix[12];
    float ivx[12];
    uint8_t iy[12];
    uint8_t i_type[12];
    int wave_type;
    int level;
    int items_eaten;
    int spawn_timer;
    int invuln_timer;
    int polarity;
} AsterixState;

typedef struct CentipedeState {
    uint8_t mush[16 * 18];
    int seg_x[12], seg_y[12];
    int8_t seg_dir[12];
    uint8_t seg_alive[12];
    int seg_timer;
    float px, py;
    float bx, by;
    int b_active;
    int fire_cd;
    float sp_x, sp_y, sp_vx, sp_vy;
    int sp_active;
    int sp_timer;
    int fl_x, fl_y;
    int fl_active;
    int fl_timer;
    int level;
    int invuln_timer;
} CentipedeState;

typedef struct DemonAttackState {
    float px;
    float bx, by;
    int b_active;
    int fire_cd;
    float dx[10], dy[10], dvx[10], dvy[10];
    uint8_t d_type[10];
    int wave;
    int wave_kills;
    int spawn_timer;
    float lx[5], ly[5];
    uint8_t l_active[5];
    int l_cd;
    int invuln_timer;
} DemonAttackState;

typedef struct BerzerkState {
    uint8_t walls[11 * 9];
    float px, py;
    int pdir_x, pdir_y;
    float pbx, pby, pbvx, pbvy;
    int pb_active;
    int fire_cd;
    float rx[6], ry[6];
    int r_alive[6];
    int r_fire_cd[6];
    float rbx[4], rby[4], rbvx[4], rbvy[4];
    uint8_t rb_active[4];
    int robots_left;
    float otto_x, otto_y;
    int otto_active;
    int otto_timer;
    int room;
    int exit_dir;
    int invuln_timer;
} BerzerkState;

typedef struct BankHeistState {
    uint8_t walls[12 * 10];
    int map_id;
    int px, py;
    int pdir;
    int move_cd;
    int bx[3], by[3];
    uint8_t b_active[3];
    int cx[3], cy[3];
    uint8_t c_active[3];
    int c_cd;
    int dyn_x, dyn_y, dyn_timer;
    int dyn_active;
    int fuel;
    int max_fuel;
    int city;
    int banks_robbed;
    int police_spawn_cd;
    int invuln_timer;
} BankHeistState;

typedef struct AmidarState {
    uint8_t h_edge[5 * 6];
    uint8_t v_edge[4 * 7];
    uint8_t box_done[4 * 6];
    int edges_left;
    int px, py;
    int pdir;
    int move_cd;
    int ex[5], ey[5];
    int edir[5];
    int e_role[5];
    int e_cd;
    int jumps_left;
    int freeze_timer;
    int level;
    int invuln_timer;
} AmidarState;

typedef struct BeamRiderState {
    int sector;
    int move_cd;
    int fire_cd;
    int l_sector[4];
    float l_z[4];
    uint8_t l_active[4];
    int torpedoes;
    int torp_sector;
    float torp_z;
    int torp_active;
    int e_sector[8];
    float e_z[8];
    uint8_t e_type[8];
    int e_zig_cd[8];
    int sentinel_active;
    int sentinel_sector;
    int sentinel_hp;
    int sentinel_dir;
    int sector_num;
    int kills_left;
    int spawn_timer;
    int invuln_timer;
} BeamRiderState;

typedef struct GopherState {
    int px;
    int move_cd;
    int act_cd;
    uint8_t carrots[3];
    uint8_t carrot_slots[3];
    uint8_t hole_state[6];
    int hole_timer[6];
    int g_pos;
    int g_dir;
    int g_mode;
    int g_timer;
    int level;
    int gophers_hit;
} GopherState;

typedef struct KangarooState {
    float px, py;
    float pvy;
    int facing;
    int on_ground;
    int punch_timer;
    int punch_cd;
    float ladder0_x;
    float ladder1_x;
    float baby_x;
    float mx[4], my[4], mvx[4];
    uint8_t m_active[4];
    float ax[4], ay[4], avx[4], avy[4];
    uint8_t a_active[4];
    float fx[3], fy[3];
    uint8_t f_active[3];
    int apple_cd;
    int level;
    int invuln_timer;
    int timer;
} KangarooState;

typedef struct RoadRunnerState {
    int lane;
    float px;
    int move_cd;
    float seed_x[8];
    uint8_t seed_lane[8];
    uint8_t seed_active[8];
    float haz_x[6];
    float haz_vx[6];
    uint8_t haz_lane[6];
    uint8_t haz_type[6];
    float coyote_x;
    int coyote_lane;
    int coyote_cd;
    int combo;
    int level;
    int spawn_timer;
    int distance;
    int invuln_timer;
} RoadRunnerState;

typedef struct YarsRevengeState {
    float px, py;
    int fire_cd;
    float bx, by;
    int b_active;
    uint8_t shield[4 * 8];
    float nz_x;
    float qotile_y;
    int qotile_dir;
    int swirl_active;
    int swirl_charge;
    float swirl_x, swirl_y, swirl_vx, swirl_vy;
    int swirl_cd;
    float mx, my;
    int m_cd;
    int cannon_charge;
    float cx, cy;
    int c_active;
    int level;
    int invuln_timer;
} YarsRevengeState;

/* Flat POD per-environment state (cloneable via raw memcpy) */
typedef struct AtariEnvState {
    uint64_t rng_state;
    uint64_t sticky_rng;
    uint64_t base_seed;
    int32_t group_id;
    int32_t ep_num;
    int32_t game_id;
    int32_t frameskip;
    int32_t obs_mode;
    int32_t reward_mode;
    int32_t seed_pool_size;
    int32_t variant_id;
    float speed_scale;
    float sticky_prob;
    int32_t max_steps_without_reward;
    int32_t max_episode_steps;
    int32_t step_count;
    int32_t ep_steps;
    int32_t steps_without_reward;
    int32_t lives;
    int32_t prev_lives;
    int32_t last_taken_action;
    float running_ep_score;
    float deferred_reward;
    union {
        AmidarState amidar;
        AsterixState asterix;
        BankHeistState bank_heist;
        BeamRiderState beam_rider;
        BerzerkState berzerk;
        BreakoutState breakout;
        CentipedeState centipede;
        DemonAttackState demon_attack;
        GopherState gopher;
        KangarooState kangaroo;
        MsPacmanState ms_pacman;
        PongState pong;
        QBertState qbert;
        RoadRunnerState road_runner;
        SeaquestState seaquest;
        SpaceInvadersState space_invaders;
        YarsRevengeState yars_revenge;
    } g;
} AtariEnvState;

ATARI_HD static inline float resolve_effective_speed(int variant_id, float speed_scale) {
    if (speed_scale > 0.0f && fabsf(speed_scale - 1.0f) > 1e-6f) {
        return clampf(speed_scale, 0.25f, 4.0f);
    }
    return (variant_id == 1) ? 1.25f : 1.0f;
}

ATARI_HD static inline float eff_speed(const AtariEnvState* s) {
    return resolve_effective_speed(s->variant_id, s->speed_scale);
}

/* Vectorized engine handle */
typedef struct VecAtariC {
    int32_t num_envs;
    int32_t num_threads;
    int32_t game_id;
    int32_t frameskip;
    int32_t frame_stack;
    int32_t render_mode;
    int32_t obs_mode;
    int32_t reward_mode;
    int32_t seed_pool_size;
    int32_t variant_id;
    float speed_scale;
    float sticky_prob;
    int32_t max_steps_without_reward;
    int32_t max_episode_steps;
    AtariEnvState* envs;
    /* External zero-copy NumPy buffers */
    uint8_t* rgb_observations;  /* (num_envs, frame_stack * RGB_C, RGB_H, RGB_W) */
    int32_t* actions;           /* (num_envs,) */
    float* rewards;         /* (num_envs,) */
    float* raw_rewards;     /* (num_envs,) */
    uint8_t* terminals;     /* (num_envs,) */
    uint8_t* truncations;   /* (num_envs,) */
    int32_t* boundaries;    /* (num_envs,) */
    float* ep_scores;       /* (num_envs,) */
    int32_t* ep_lengths;    /* (num_envs,) */
    int32_t* ep_nums;       /* (num_envs,) */
    /* C-side episode-return log (symmetric with CudaVecAtari, zero per-tick Python scan) */
    float* ep_log_scores;
    int32_t* ep_log_envs;
    int32_t ep_log_count;
    int32_t ep_log_cap;
} VecAtariC;

int atari_c_num_games(void);
int atari_c_rgb_height(void);
int atari_c_rgb_width(void);
size_t atari_c_state_nbytes(void);
size_t atari_c_state_game_id_offset(void);

void atari_c_vec_reset(VecAtariC* vec, uint64_t seed);
void atari_c_vec_step(VecAtariC* vec);
void atari_c_vec_step_masked(VecAtariC* vec, const uint8_t* active_mask);
void atari_c_vec_switch_game(VecAtariC* vec, int new_game_id, uint64_t seed);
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
);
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
);
void atari_c_vec_clone_states(const VecAtariC* vec, uint8_t* out_bytes);
void atari_c_vec_restore_states(VecAtariC* vec, const uint8_t* in_bytes);
void atari_c_render_rgb(const VecAtariC* vec, int idx, uint8_t* out_rgb);
void atari_c_render_states_chw(const AtariEnvState* states, int count, uint8_t* out_chw, int num_threads);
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
);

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
);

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
);

#ifdef __cplusplus
}
#endif

#endif /* ATARI_C_H */
