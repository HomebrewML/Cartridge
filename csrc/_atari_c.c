/*
 * _atari_c.c — CPython + NumPy zero-copy extension module for Cartridge C11 arcade engine.
 */

#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdio.h>
#include <stdlib.h>

#include "atari_c.h"

static int check_contig_1d(PyObject* obj, int expected_n, int typenum, const char* name, PyArrayObject** out) {
    if (!PyArray_Check(obj)) {
        PyErr_Format(PyExc_TypeError, "%s must be a NumPy array", name);
        return -1;
    }
    PyArrayObject* arr = (PyArrayObject*)obj;
    if (!PyArray_IS_C_CONTIGUOUS(arr)) {
        PyErr_Format(PyExc_ValueError, "%s must be C-contiguous", name);
        return -1;
    }
    if (PyArray_NDIM(arr) != 1 || PyArray_DIM(arr, 0) != expected_n) {
        PyErr_Format(PyExc_ValueError, "%s must have shape (%d,)", name, expected_n);
        return -1;
    }
    int actual = PyArray_TYPE(arr);
    if (typenum == NPY_UINT8 && (actual == NPY_UINT8 || actual == NPY_BOOL)) {
        *out = arr;
        return 0;
    }
    if (actual != typenum) {
        PyErr_Format(PyExc_TypeError, "%s has unexpected dtype (got type %d, expected %d)", name, actual, typenum);
        return -1;
    }
    *out = arr;
    return 0;
}

static const char* CAPSULE_NAME = "cartridge._atari_c.VecAtariC";

typedef struct VecAtariCHandle {
    VecAtariC* vec;
    PyObject* py_refs[10];
    int num_refs;
    int closed;
} VecAtariCHandle;

static void release_handle(VecAtariCHandle* h) {
    if (!h || h->closed) return;
    h->closed = 1;
    if (h->vec) {
        free(h->vec->ep_log_scores);
        h->vec->ep_log_scores = NULL;
        free(h->vec->ep_log_envs);
        h->vec->ep_log_envs = NULL;
        free(h->vec->envs);
        h->vec->envs = NULL;
        free(h->vec);
        h->vec = NULL;
    }
    for (int i = 0; i < h->num_refs; i++) {
        Py_XDECREF(h->py_refs[i]);
        h->py_refs[i] = NULL;
    }
    h->num_refs = 0;
}

static void vec_capsule_destructor(PyObject* capsule) {
    VecAtariCHandle* h = (VecAtariCHandle*)PyCapsule_GetPointer(capsule, CAPSULE_NAME);
    if (!h) {
        PyErr_Clear();
        return;
    }
    release_handle(h);
    free(h);
}

static VecAtariCHandle* unpack_handle_struct(PyObject* obj) {
    if (!PyCapsule_CheckExact(obj)) {
        PyErr_SetString(PyExc_TypeError, "handle must be a VecAtariC PyCapsule");
        return NULL;
    }
    VecAtariCHandle* h = (VecAtariCHandle*)PyCapsule_GetPointer(obj, CAPSULE_NAME);
    if (!h) return NULL;
    return h;
}

static VecAtariC* unpack_handle(PyObject* obj) {
    VecAtariCHandle* h = unpack_handle_struct(obj);
    if (!h) return NULL;
    if (h->closed || !h->vec) {
        PyErr_SetString(PyExc_ValueError, "vec handle is closed");
        return NULL;
    }
    return h->vec;
}

static PyObject* py_vec_init(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject *obs_obj, *act_obj, *rew_obj, *raw_obj, *term_obj, *trunc_obj;
    PyObject *bound_obj, *epsc_obj, *eplen_obj, *epnum_obj;
    int num_envs, game_id;
    unsigned long long seed = 0;
    int frameskip = 4;
    int obs_mode = OBS_FULL;
    int reward_mode = REWARD_DENSE;
    double sticky_prob = 0.25;
    int max_steps_without_reward = 4500;
    int max_episode_steps = 2500;
    int num_threads = 1;
    int seed_pool_size = 0;
    int variant_id = 0;
    double speed_scale = 1.0;
    int frame_stack = 4;
    int render_mode = RENDER_RGB_STACK;

    static char* kwlist[] = {
        "observations", "actions", "rewards", "raw_rewards",
        "terminals", "truncations", "boundaries",
        "ep_scores", "ep_lengths", "ep_nums",
        "num_envs", "game_id", "seed",
        "frameskip", "obs_mode", "reward_mode",
        "sticky_prob",
        "max_steps_without_reward", "max_episode_steps", "num_threads",
        "seed_pool_size", "variant_id", "speed_scale", "frame_stack",
        "render_mode",
        NULL
    };

    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOOOOOOOOOii|Kiiidiiiiidii", kwlist,
            &obs_obj, &act_obj, &rew_obj, &raw_obj,
            &term_obj, &trunc_obj, &bound_obj,
            &epsc_obj, &eplen_obj, &epnum_obj,
            &num_envs, &game_id, &seed,
            &frameskip, &obs_mode, &reward_mode,
            &sticky_prob,
            &max_steps_without_reward, &max_episode_steps, &num_threads,
            &seed_pool_size, &variant_id, &speed_scale, &frame_stack,
            &render_mode)) {
        return NULL;
    }

    if (num_envs < 1) { PyErr_SetString(PyExc_ValueError, "num_envs must be >= 1"); return NULL; }
    if (game_id < 0 || game_id >= NUM_GAMES) {
        PyErr_Format(PyExc_ValueError, "invalid game_id %d (expected 0..%d)", game_id, NUM_GAMES - 1);
        return NULL;
    }
    if (variant_id != 0 && variant_id != 1) {
        PyErr_Format(PyExc_ValueError, "variant_id must be 0 or 1, got %d", variant_id);
        return NULL;
    }
    if (!isfinite(speed_scale) || speed_scale < 0.25 || speed_scale > 4.0) {
        char sbuf[32];
        snprintf(sbuf, sizeof(sbuf), "%g", speed_scale);
        PyErr_Format(PyExc_ValueError, "speed_scale must be finite in [0.25, 4.0], got %s", sbuf);
        return NULL;
    }
    if (frameskip < 1) frameskip = 1;
    if (num_threads < 1) num_threads = 1;
    if (max_steps_without_reward < 1) max_steps_without_reward = 4500;
    if (max_episode_steps < 1) max_episode_steps = 2500;
    if (seed_pool_size < 0) seed_pool_size = 0;
    if (frame_stack < 1 || frame_stack > 16) {
        PyErr_Format(PyExc_ValueError, "frame_stack must be in [1, 16], got %d", frame_stack);
        return NULL;
    }
    if (render_mode < RENDER_RGB_STACK || render_mode > RENDER_STATE_ONLY) {
        PyErr_Format(PyExc_ValueError, "render_mode must be 0, 1, or 2, got %d", render_mode);
        return NULL;
    }

    uint8_t* obs_ptr = NULL;
    if (render_mode != RENDER_STATE_ONLY) {
        if (!PyArray_Check(obs_obj)) { PyErr_SetString(PyExc_TypeError, "observations must be a NumPy array"); return NULL; }
        PyArrayObject* obs_arr = (PyArrayObject*)obs_obj;
        int expected_c = (render_mode == RENDER_RGB_SINGLE) ? RGB_C : (frame_stack * RGB_C);
        if (!PyArray_IS_C_CONTIGUOUS(obs_arr) || PyArray_TYPE(obs_arr) != NPY_UINT8 ||
            PyArray_NDIM(obs_arr) != 4 || PyArray_DIM(obs_arr, 0) != num_envs ||
            PyArray_DIM(obs_arr, 1) != expected_c || PyArray_DIM(obs_arr, 2) != RGB_H ||
            PyArray_DIM(obs_arr, 3) != RGB_W) {
            PyErr_Format(PyExc_ValueError,
                         "RGB observations must be contiguous uint8 CHW with shape (%d, %d, %d, %d)",
                         num_envs, expected_c, RGB_H, RGB_W);
            return NULL;
        }
        obs_ptr = (uint8_t*)PyArray_DATA(obs_arr);
    }

    PyArrayObject *act_arr, *rew_arr, *raw_arr, *term_arr, *trunc_arr, *bound_arr, *epsc_arr, *eplen_arr, *epnum_arr;
    if (check_contig_1d(act_obj, num_envs, NPY_INT32, "actions", &act_arr) < 0) return NULL;
    if (check_contig_1d(rew_obj, num_envs, NPY_FLOAT32, "rewards", &rew_arr) < 0) return NULL;
    if (check_contig_1d(raw_obj, num_envs, NPY_FLOAT32, "raw_rewards", &raw_arr) < 0) return NULL;
    if (check_contig_1d(term_obj, num_envs, NPY_UINT8, "terminals", &term_arr) < 0) return NULL;
    if (check_contig_1d(trunc_obj, num_envs, NPY_UINT8, "truncations", &trunc_arr) < 0) return NULL;
    if (check_contig_1d(bound_obj, num_envs, NPY_INT32, "boundaries", &bound_arr) < 0) return NULL;
    if (check_contig_1d(epsc_obj, num_envs, NPY_FLOAT32, "ep_scores", &epsc_arr) < 0) return NULL;
    if (check_contig_1d(eplen_obj, num_envs, NPY_INT32, "ep_lengths", &eplen_arr) < 0) return NULL;
    if (check_contig_1d(epnum_obj, num_envs, NPY_INT32, "ep_nums", &epnum_arr) < 0) return NULL;

    VecAtariC* vec = (VecAtariC*)calloc(1, sizeof(VecAtariC));
    if (!vec) return PyErr_NoMemory();
    vec->envs = (AtariEnvState*)calloc((size_t)num_envs, sizeof(AtariEnvState));
    if (!vec->envs) { free(vec); return PyErr_NoMemory(); }
    vec->ep_log_cap = 65536;
    vec->ep_log_scores = (float*)malloc((size_t)vec->ep_log_cap * sizeof(float));
    vec->ep_log_envs = (int32_t*)malloc((size_t)vec->ep_log_cap * sizeof(int32_t));
    if (!vec->ep_log_scores || !vec->ep_log_envs) {
        free(vec->ep_log_scores);
        free(vec->ep_log_envs);
        free(vec->envs);
        free(vec);
        return PyErr_NoMemory();
    }

    VecAtariCHandle* handle = (VecAtariCHandle*)calloc(1, sizeof(VecAtariCHandle));
    if (!handle) { free(vec->ep_log_scores); free(vec->ep_log_envs); free(vec->envs); free(vec); return PyErr_NoMemory(); }

    vec->num_envs = num_envs;
    vec->num_threads = num_threads;
    vec->game_id = game_id;
    vec->frameskip = frameskip;
    vec->frame_stack = frame_stack;
    vec->render_mode = render_mode;
    vec->obs_mode = obs_mode;
    vec->reward_mode = reward_mode;
    vec->seed_pool_size = seed_pool_size;
    vec->variant_id = variant_id;
    vec->speed_scale = (float)clampf((float)speed_scale, 0.25f, 4.0f);
    vec->sticky_prob = (float)clampf((float)sticky_prob, 0.0f, 1.0f);
    vec->max_steps_without_reward = max_steps_without_reward;
    vec->max_episode_steps = max_episode_steps;

    vec->rgb_observations = obs_ptr;
    vec->actions = (int32_t*)PyArray_DATA(act_arr);
    vec->rewards = (float*)PyArray_DATA(rew_arr);
    vec->raw_rewards = (float*)PyArray_DATA(raw_arr);
    vec->terminals = (uint8_t*)PyArray_DATA(term_arr);
    vec->truncations = (uint8_t*)PyArray_DATA(trunc_arr);
    vec->boundaries = (int32_t*)PyArray_DATA(bound_arr);
    vec->ep_scores = (float*)PyArray_DATA(epsc_arr);
    vec->ep_lengths = (int32_t*)PyArray_DATA(eplen_arr);
    vec->ep_nums = (int32_t*)PyArray_DATA(epnum_arr);

    PyObject* refs[10] = {
        obs_obj, act_obj, rew_obj, raw_obj, term_obj,
        trunc_obj, bound_obj, epsc_obj, eplen_obj, epnum_obj
    };
    for (int i = 0; i < 10; i++) {
        Py_INCREF(refs[i]);
        handle->py_refs[i] = refs[i];
    }
    handle->num_refs = 10;
    handle->vec = vec;
    handle->closed = 0;

    atari_c_vec_reset(vec, (uint64_t)seed);
    PyObject* cap = PyCapsule_New(handle, CAPSULE_NAME, vec_capsule_destructor);
    if (!cap) {
        release_handle(handle);
        free(handle);
        return NULL;
    }
    return cap;
}

static PyObject* py_vec_reset(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    unsigned long long seed = 0;
    if (!PyArg_ParseTuple(args, "OK", &handle_obj, &seed)) return NULL;
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    Py_BEGIN_ALLOW_THREADS
    atari_c_vec_reset(vec, (uint64_t)seed);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static PyObject* py_vec_step(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    if (!PyArg_ParseTuple(args, "O", &handle_obj)) return NULL;
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    Py_BEGIN_ALLOW_THREADS
    atari_c_vec_step(vec);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static PyObject* py_vec_step_masked(PyObject* self, PyObject* args) {
    PyObject *handle_obj, *mask_obj;
    if (!PyArg_ParseTuple(args, "OO", &handle_obj, &mask_obj)) return NULL;
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    const uint8_t* mask_ptr = NULL;
    if (mask_obj != Py_None) {
        PyArrayObject* mask_arr;
        if (check_contig_1d(mask_obj, vec->num_envs, NPY_UINT8, "active_mask", &mask_arr) < 0) return NULL;
        mask_ptr = (const uint8_t*)PyArray_DATA(mask_arr);
    }
    Py_BEGIN_ALLOW_THREADS
    atari_c_vec_step_masked(vec, mask_ptr);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static PyObject* py_vec_switch_game(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    int new_game_id;
    unsigned long long seed = 0;
    if (!PyArg_ParseTuple(args, "OiK", &handle_obj, &new_game_id, &seed)) return NULL;
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    if (new_game_id < 0 || new_game_id >= NUM_GAMES) {
        PyErr_Format(PyExc_ValueError, "invalid game_id %d", new_game_id);
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    atari_c_vec_switch_game(vec, new_game_id, (uint64_t)seed);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static PyObject* py_vec_configure(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject* handle_obj;
    int obs_mode, reward_mode, variant_id, seed_pool_size;
    int frameskip = -1, max_episode_steps = -1, max_steps_without_reward = -1;
    double sticky_prob, speed_scale;
    static char* kwlist[] = {
        "handle", "obs_mode", "reward_mode", "sticky_prob",
        "variant_id", "speed_scale", "seed_pool_size",
        "frameskip", "max_episode_steps", "max_steps_without_reward", NULL
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "Oiididi|iii", kwlist,
            &handle_obj, &obs_mode, &reward_mode, &sticky_prob,
            &variant_id, &speed_scale, &seed_pool_size,
            &frameskip, &max_episode_steps, &max_steps_without_reward)) {
        return NULL;
    }
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    if (variant_id != 0 && variant_id != 1) {
        PyErr_Format(PyExc_ValueError, "variant_id must be 0 or 1, got %d", variant_id);
        return NULL;
    }
    if (!isfinite(speed_scale) || speed_scale < 0.25 || speed_scale > 4.0) {
        char sbuf[32];
        snprintf(sbuf, sizeof(sbuf), "%g", speed_scale);
        PyErr_Format(PyExc_ValueError, "speed_scale must be finite in [0.25, 4.0], got %s", sbuf);
        return NULL;
    }
    atari_c_vec_configure(
        vec, obs_mode, reward_mode, (float)sticky_prob,
        variant_id, (float)speed_scale, seed_pool_size,
        frameskip, max_episode_steps, max_steps_without_reward
    );
    Py_RETURN_NONE;
}

static PyObject* py_vec_drain_episodes(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    if (!PyArg_ParseTuple(args, "O", &handle_obj)) return NULL;
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    int32_t cnt = vec->ep_log_count;
    int32_t n_copy = (cnt > vec->ep_log_cap) ? vec->ep_log_cap : (cnt > 0 ? cnt : 0);
    PyObject* scores_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n_copy * (Py_ssize_t)sizeof(float));
    PyObject* envs_b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n_copy * (Py_ssize_t)sizeof(int32_t));
    if (!scores_b || !envs_b) { Py_XDECREF(scores_b); Py_XDECREF(envs_b); return NULL; }
    if (n_copy > 0) {
        memcpy(PyBytes_AS_STRING(scores_b), vec->ep_log_scores, (size_t)n_copy * sizeof(float));
        memcpy(PyBytes_AS_STRING(envs_b), vec->ep_log_envs, (size_t)n_copy * sizeof(int32_t));
    }
    vec->ep_log_count = 0;
    PyObject* res = PyTuple_Pack(2, scores_b, envs_b);
    Py_DECREF(scores_b);
    Py_DECREF(envs_b);
    return res;
}

static PyObject* py_vec_configure_envs(PyObject* self, PyObject* args) {
    PyObject *handle_obj, *gids_o, *oms_o, *rms_o, *stk_o, *vids_o, *sps_o, *pls_o, *sds_o;
    int local_n = 0;
    PyObject *fsk_o = Py_None, *mep_o = Py_None, *mnr_o = Py_None;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOOO|iOOO",
            &handle_obj, &gids_o, &oms_o, &rms_o, &stk_o, &vids_o, &sps_o, &pls_o, &sds_o,
            &local_n, &fsk_o, &mep_o, &mnr_o)) {
        return NULL;
    }
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    PyArrayObject *gids_a, *oms_a, *rms_a, *stk_a, *vids_a, *sps_a, *pls_a, *sds_a;
    PyArrayObject *fsk_a = NULL, *mep_a = NULL, *mnr_a = NULL;
    int n = vec->num_envs;
    if (check_contig_1d(gids_o, n, NPY_INT32, "game_ids", &gids_a) < 0) return NULL;
    if (check_contig_1d(oms_o, n, NPY_INT32, "obs_modes", &oms_a) < 0) return NULL;
    if (check_contig_1d(rms_o, n, NPY_INT32, "reward_modes", &rms_a) < 0) return NULL;
    if (check_contig_1d(stk_o, n, NPY_FLOAT32, "sticky_probs", &stk_a) < 0) return NULL;
    if (check_contig_1d(vids_o, n, NPY_INT32, "variant_ids", &vids_a) < 0) return NULL;
    if (check_contig_1d(sps_o, n, NPY_FLOAT32, "speed_scales", &sps_a) < 0) return NULL;
    if (check_contig_1d(pls_o, n, NPY_INT32, "seed_pool_sizes", &pls_a) < 0) return NULL;
    if (check_contig_1d(sds_o, n, NPY_UINT64, "seeds", &sds_a) < 0) return NULL;
    if (fsk_o != Py_None && check_contig_1d(fsk_o, n, NPY_INT32, "frameskips", &fsk_a) < 0) return NULL;
    if (mep_o != Py_None && check_contig_1d(mep_o, n, NPY_INT32, "max_episode_steps", &mep_a) < 0) return NULL;
    if (mnr_o != Py_None && check_contig_1d(mnr_o, n, NPY_INT32, "max_steps_without_reward", &mnr_a) < 0) return NULL;
    const int32_t* gids_p = (const int32_t*)PyArray_DATA(gids_a);
    const int32_t* oms_p = (const int32_t*)PyArray_DATA(oms_a);
    const int32_t* rms_p = (const int32_t*)PyArray_DATA(rms_a);
    const float* stk_p = (const float*)PyArray_DATA(stk_a);
    const int32_t* vids_p = (const int32_t*)PyArray_DATA(vids_a);
    const float* sps_p = (const float*)PyArray_DATA(sps_a);
    const int32_t* pls_p = (const int32_t*)PyArray_DATA(pls_a);
    const uint64_t* sds_p = (const uint64_t*)PyArray_DATA(sds_a);
    const int32_t* fsk_p = fsk_a ? (const int32_t*)PyArray_DATA(fsk_a) : NULL;
    const int32_t* mep_p = mep_a ? (const int32_t*)PyArray_DATA(mep_a) : NULL;
    const int32_t* mnr_p = mnr_a ? (const int32_t*)PyArray_DATA(mnr_a) : NULL;
    Py_BEGIN_ALLOW_THREADS
    atari_c_vec_configure_envs(vec, gids_p, oms_p, rms_p, stk_p, vids_p, sps_p, pls_p, sds_p, fsk_p, mep_p, mnr_p, local_n);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static PyObject* py_vec_states_view(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    if (!PyArg_ParseTuple(args, "O", &handle_obj)) return NULL;
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    npy_intp dims[2] = {(npy_intp)vec->num_envs, (npy_intp)sizeof(AtariEnvState)};
    PyObject* arr = PyArray_SimpleNewFromData(2, dims, NPY_UINT8, (void*)vec->envs);
    if (!arr) return NULL;
    Py_INCREF(handle_obj);
    if (PyArray_SetBaseObject((PyArrayObject*)arr, handle_obj) < 0) {
        Py_DECREF(handle_obj);
        Py_DECREF(arr);
        return NULL;
    }
    return arr;
}

static PyObject* py_vec_clone_states(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    if (!PyArg_ParseTuple(args, "O", &handle_obj)) return NULL;
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    Py_ssize_t total = (Py_ssize_t)vec->num_envs * (Py_ssize_t)sizeof(AtariEnvState);
    PyObject* out = PyBytes_FromStringAndSize(NULL, total);
    if (!out) return NULL;
    atari_c_vec_clone_states(vec, (uint8_t*)PyBytes_AS_STRING(out));
    return out;
}

static PyObject* py_vec_restore_states(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    Py_buffer view;
    if (!PyArg_ParseTuple(args, "Oy*", &handle_obj, &view)) return NULL;
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) { PyBuffer_Release(&view); return NULL; }
    Py_ssize_t expected = (Py_ssize_t)vec->num_envs * (Py_ssize_t)sizeof(AtariEnvState);
    if (view.len != expected) {
        PyBuffer_Release(&view);
        PyErr_Format(PyExc_ValueError, "state buffer size mismatch: got %zd, expected %zd", view.len, expected);
        return NULL;
    }
    const AtariEnvState* src = (const AtariEnvState*)view.buf;
    for (int i = 0; i < vec->num_envs; i++) {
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
    const uint8_t* buf_ptr = (const uint8_t*)view.buf;
    Py_BEGIN_ALLOW_THREADS
    atari_c_vec_restore_states(vec, buf_ptr);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&view);
    Py_RETURN_NONE;
}

static PyObject* py_vec_get_config(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    if (!PyArg_ParseTuple(args, "O", &handle_obj)) return NULL;
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    return Py_BuildValue(
        "(iiififi)",
        vec->game_id,
        vec->obs_mode,
        vec->reward_mode,
        (double)vec->sticky_prob,
        vec->variant_id,
        (double)vec->speed_scale,
        vec->seed_pool_size
    );
}

static PyObject* py_vec_render_rgb(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    int idx = 0;
    if (!PyArg_ParseTuple(args, "O|i", &handle_obj, &idx)) return NULL;
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    if (idx < 0 || idx >= vec->num_envs) { PyErr_SetString(PyExc_IndexError, "env index out of range"); return NULL; }
    npy_intp dims[3] = {RGB_H, RGB_W, RGB_C};
    PyObject* out = PyArray_SimpleNew(3, dims, NPY_UINT8);
    if (!out) return NULL;
    atari_c_render_rgb(vec, idx, (uint8_t*)PyArray_DATA((PyArrayObject*)out));
    return out;
}

static PyObject* py_render_states_chw(PyObject* self, PyObject* args) {
    PyObject* st_obj;
    int num_threads = 1;
    if (!PyArg_ParseTuple(args, "O|i", &st_obj, &num_threads)) return NULL;
    if (!PyArray_Check(st_obj)) { PyErr_SetString(PyExc_TypeError, "states must be a NumPy array"); return NULL; }
    PyArrayObject* st_a = (PyArrayObject*)st_obj;
    if (!PyArray_IS_C_CONTIGUOUS(st_a) || PyArray_TYPE(st_a) != NPY_UINT8 ||
        PyArray_NDIM(st_a) != 2 || PyArray_DIM(st_a, 1) != (npy_intp)sizeof(AtariEnvState)) {
        PyErr_Format(PyExc_ValueError, "states must be contiguous uint8 of shape (B, %zu)", sizeof(AtariEnvState));
        return NULL;
    }
    int count = (int)PyArray_DIM(st_a, 0);
    npy_intp dims[4] = {count, RGB_C, RGB_H, RGB_W};
    PyObject* out = PyArray_SimpleNew(4, dims, NPY_UINT8);
    if (!out) return NULL;
    const AtariEnvState* st_p = (const AtariEnvState*)PyArray_DATA(st_a);
    uint8_t* out_p = (uint8_t*)PyArray_DATA((PyArrayObject*)out);
    Py_BEGIN_ALLOW_THREADS
    atari_c_render_states_chw(st_p, count, out_p, num_threads);
    Py_END_ALLOW_THREADS
    return out;
}

static PyObject* py_replay_states_chw(PyObject* self, PyObject* args) {
    PyObject *st_obj, *act_obj, *pad_obj = Py_None;
    int frame_stack = 4, n_step = 1, num_threads = 1;
    if (!PyArg_ParseTuple(args, "OO|Oiii", &st_obj, &act_obj, &pad_obj, &frame_stack, &n_step, &num_threads)) {
        return NULL;
    }
    if (!PyArray_Check(st_obj) || !PyArray_Check(act_obj)) {
        PyErr_SetString(PyExc_TypeError, "states and actions must be NumPy arrays");
        return NULL;
    }
    PyArrayObject* st_a = (PyArrayObject*)st_obj;
    PyArrayObject* act_a = (PyArrayObject*)act_obj;
    if (!PyArray_IS_C_CONTIGUOUS(st_a) || PyArray_TYPE(st_a) != NPY_UINT8 ||
        PyArray_NDIM(st_a) != 2 || PyArray_DIM(st_a, 1) != (npy_intp)sizeof(AtariEnvState)) {
        PyErr_Format(PyExc_ValueError, "states must be contiguous uint8 (B, %zu)", sizeof(AtariEnvState));
        return NULL;
    }
    int count = (int)PyArray_DIM(st_a, 0);
    int total_acts = (frame_stack - 1) + n_step;
    if (!PyArray_IS_C_CONTIGUOUS(act_a) || PyArray_TYPE(act_a) != NPY_INT32 ||
        PyArray_NDIM(act_a) != 2 || PyArray_DIM(act_a, 0) != count || PyArray_DIM(act_a, 1) != total_acts) {
        PyErr_Format(PyExc_ValueError, "actions must be contiguous int32 (%d, %d)", count, total_acts);
        return NULL;
    }
    const uint8_t* pad_p = NULL;
    if (pad_obj != Py_None) {
        PyArrayObject* pad_a;
        if (check_contig_1d(pad_obj, count, NPY_UINT8, "pre_pads", &pad_a) < 0) return NULL;
        pad_p = (const uint8_t*)PyArray_DATA(pad_a);
    }
    npy_intp dims[4] = {count, frame_stack * RGB_C, RGB_H, RGB_W};
    PyObject* obs_o = PyArray_SimpleNew(4, dims, NPY_UINT8);
    PyObject* nobs_o = PyArray_SimpleNew(4, dims, NPY_UINT8);
    if (!obs_o || !nobs_o) { Py_XDECREF(obs_o); Py_XDECREF(nobs_o); return NULL; }
    const AtariEnvState* st_p = (const AtariEnvState*)PyArray_DATA(st_a);
    const int32_t* act_p = (const int32_t*)PyArray_DATA(act_a);
    uint8_t* obs_p = (uint8_t*)PyArray_DATA((PyArrayObject*)obs_o);
    uint8_t* nobs_p = (uint8_t*)PyArray_DATA((PyArrayObject*)nobs_o);
    Py_BEGIN_ALLOW_THREADS
    atari_c_replay_states_chw(st_p, act_p, pad_p, count, frame_stack, n_step, obs_p, nobs_p, num_threads);
    Py_END_ALLOW_THREADS
    PyObject* res = PyTuple_Pack(2, obs_o, nobs_o);
    Py_DECREF(obs_o);
    Py_DECREF(nobs_o);
    return res;
}

static PyObject* py_vec_close(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    if (!PyArg_ParseTuple(args, "O", &handle_obj)) return NULL;
    VecAtariCHandle* h = unpack_handle_struct(handle_obj);
    if (!h) return NULL;
    release_handle(h);
    Py_RETURN_NONE;
}

static int check_contig_2d_f32(PyObject* obj, int expected_t, int expected_n, const char* name, PyArrayObject** out) {
    if (!PyArray_Check(obj)) {
        PyErr_Format(PyExc_TypeError, "%s must be a NumPy array", name);
        return -1;
    }
    PyArrayObject* arr = (PyArrayObject*)obj;
    if (!PyArray_IS_C_CONTIGUOUS(arr) || PyArray_TYPE(arr) != NPY_FLOAT32) {
        PyErr_Format(PyExc_ValueError, "%s must be C-contiguous float32", name);
        return -1;
    }
    if (PyArray_NDIM(arr) != 2) {
        PyErr_Format(PyExc_ValueError, "%s must be 2D (T, N)", name);
        return -1;
    }
    if ((expected_t >= 0 && PyArray_DIM(arr, 0) != expected_t) ||
        (expected_n >= 0 && PyArray_DIM(arr, 1) != expected_n)) {
        PyErr_Format(PyExc_ValueError, "%s must have shape (%d, %d)", name, expected_t, expected_n);
        return -1;
    }
    *out = arr;
    return 0;
}

static PyObject* py_compute_gae(PyObject* self, PyObject* args) {
    PyObject *rew_o, *val_o, *done_o, *nval_o, *ndone_o;
    double gamma, gae_lambda;
    int num_threads = 1;
    if (!PyArg_ParseTuple(args, "OOOOOdd|i", &rew_o, &val_o, &done_o, &nval_o, &ndone_o, &gamma, &gae_lambda, &num_threads)) {
        return NULL;
    }
    if (num_threads < 1) num_threads = 1;
    PyArrayObject *rew_a, *val_a, *done_a, *nval_a, *ndone_a;
    if (check_contig_2d_f32(rew_o, -1, -1, "rewards", &rew_a) < 0) return NULL;
    int T = (int)PyArray_DIM(rew_a, 0);
    int N = (int)PyArray_DIM(rew_a, 1);
    if (check_contig_2d_f32(val_o, T, N, "values", &val_a) < 0) return NULL;
    if (check_contig_2d_f32(done_o, T, N, "dones", &done_a) < 0) return NULL;
    if (check_contig_1d(nval_o, N, NPY_FLOAT32, "next_value", &nval_a) < 0) return NULL;
    if (check_contig_1d(ndone_o, N, NPY_FLOAT32, "next_done", &ndone_a) < 0) return NULL;

    npy_intp dims[2] = {T, N};
    PyObject* adv_o = PyArray_SimpleNew(2, dims, NPY_FLOAT32);
    PyObject* ret_o = PyArray_SimpleNew(2, dims, NPY_FLOAT32);
    if (!adv_o || !ret_o) { Py_XDECREF(adv_o); Py_XDECREF(ret_o); return NULL; }

    float* adv_p = (float*)PyArray_DATA((PyArrayObject*)adv_o);
    float* ret_p = (float*)PyArray_DATA((PyArrayObject*)ret_o);
    const float* r_p = (const float*)PyArray_DATA(rew_a);
    const float* v_p = (const float*)PyArray_DATA(val_a);
    const float* d_p = (const float*)PyArray_DATA(done_a);
    const float* nv_p = (const float*)PyArray_DATA(nval_a);
    const float* nd_p = (const float*)PyArray_DATA(ndone_a);
    Py_BEGIN_ALLOW_THREADS
    atari_c_compute_gae(T, N, r_p, v_p, d_p, nv_p, nd_p, (float)gamma, (float)gae_lambda, adv_p, ret_p, num_threads);
    Py_END_ALLOW_THREADS
    PyObject* res = PyTuple_Pack(2, adv_o, ret_o);
    Py_DECREF(adv_o);
    Py_DECREF(ret_o);
    return res;
}

static PyObject* py_compute_vtrace(PyObject* self, PyObject* args) {
    PyObject *lrho_o, *disc_o, *rew_o, *val_o, *boot_o;
    double rho_bar = 1.0, c_bar = 1.0;
    int num_threads = 1;
    if (!PyArg_ParseTuple(args, "OOOOO|ddi", &lrho_o, &disc_o, &rew_o, &val_o, &boot_o, &rho_bar, &c_bar, &num_threads)) {
        return NULL;
    }
    if (num_threads < 1) num_threads = 1;
    PyArrayObject *lrho_a, *disc_a, *rew_a, *val_a, *boot_a;
    if (check_contig_2d_f32(rew_o, -1, -1, "rewards", &rew_a) < 0) return NULL;
    int T = (int)PyArray_DIM(rew_a, 0);
    int N = (int)PyArray_DIM(rew_a, 1);
    if (check_contig_2d_f32(lrho_o, T, N, "log_rhos", &lrho_a) < 0) return NULL;
    if (check_contig_2d_f32(disc_o, T, N, "discounts", &disc_a) < 0) return NULL;
    if (check_contig_2d_f32(val_o, T, N, "values", &val_a) < 0) return NULL;
    if (check_contig_1d(boot_o, N, NPY_FLOAT32, "bootstrap_value", &boot_a) < 0) return NULL;

    npy_intp dims[2] = {T, N};
    PyObject* vs_o = PyArray_SimpleNew(2, dims, NPY_FLOAT32);
    PyObject* pg_o = PyArray_SimpleNew(2, dims, NPY_FLOAT32);
    if (!vs_o || !pg_o) { Py_XDECREF(vs_o); Py_XDECREF(pg_o); return NULL; }

    float* vs_p = (float*)PyArray_DATA((PyArrayObject*)vs_o);
    float* pg_p = (float*)PyArray_DATA((PyArrayObject*)pg_o);
    const float* lr_p = (const float*)PyArray_DATA(lrho_a);
    const float* dc_p = (const float*)PyArray_DATA(disc_a);
    const float* r_p = (const float*)PyArray_DATA(rew_a);
    const float* v_p = (const float*)PyArray_DATA(val_a);
    const float* bv_p = (const float*)PyArray_DATA(boot_a);
    Py_BEGIN_ALLOW_THREADS
    atari_c_compute_vtrace(T, N, lr_p, dc_p, r_p, v_p, bv_p, (float)rho_bar, (float)c_bar, vs_p, pg_p, num_threads);
    Py_END_ALLOW_THREADS
    PyObject* res = PyTuple_Pack(2, vs_o, pg_o);
    Py_DECREF(vs_o);
    Py_DECREF(pg_o);
    return res;
}

static PyObject* py_num_games(PyObject* self, PyObject* args) { return PyLong_FromLong(atari_c_num_games()); }
static PyObject* py_state_nbytes(PyObject* self, PyObject* args) { return PyLong_FromSize_t(atari_c_state_nbytes()); }
static PyObject* py_state_game_id_offset(PyObject* self, PyObject* args) { return PyLong_FromSize_t(atari_c_state_game_id_offset()); }
static PyObject* py_rgb_shape(PyObject* self, PyObject* args) {
    return Py_BuildValue("(iii)", atari_c_rgb_height(), atari_c_rgb_width(), RGB_C);
}

static PyMethodDef AtariCMethods[] = {
    {"vec_init", (PyCFunction)(void(*)(void))py_vec_init, METH_VARARGS | METH_KEYWORDS, "Initialize vectorized Atari-in-C engine"},
    {"vec_reset", py_vec_reset, METH_VARARGS, "Reset all environments with group/pool determinism"},
    {"vec_step", py_vec_step, METH_VARARGS, "Step all environments in C (GIL released)"},
    {"vec_step_masked", py_vec_step_masked, METH_VARARGS, "Step active environments only in C (GIL released)"},
    {"vec_switch_game", py_vec_switch_game, METH_VARARGS, "Switch active game in-place"},
    {"vec_configure", (PyCFunction)(void(*)(void))py_vec_configure, METH_VARARGS | METH_KEYWORDS, "Reconfigure obs/reward/sticky/variant/speed/pool/timing"},
    {"vec_drain_episodes", py_vec_drain_episodes, METH_VARARGS, "Drain completed episode scores & env indices from C log"},
    {"vec_configure_envs", py_vec_configure_envs, METH_VARARGS, "Configure heterogeneous per-env game/obs/dynamics/seeds"},
    {"vec_states_view", py_vec_states_view, METH_VARARGS, "Zero-copy (N, state_nbytes) uint8 view of live AtariEnvState array"},
    {"vec_clone_states", py_vec_clone_states, METH_VARARGS, "Clone all environment states to bytes"},
    {"vec_restore_states", py_vec_restore_states, METH_VARARGS, "Restore all environment states from bytes"},
    {"vec_get_config", py_vec_get_config, METH_VARARGS, "Return current (game_id, obs_mode, reward_mode, sticky, variant_id, speed_scale, seed_pool_size)"},
    {"vec_render_rgb", py_vec_render_rgb, METH_VARARGS, "Render single environment 64x64x3 uint8 RGB frame"},
    {"render_states_chw", py_render_states_chw, METH_VARARGS, "Render batch of (B, state_nbytes) states to (B, 3, 64, 64) uint8 CHW"},
    {"replay_states_chw", py_replay_states_chw, METH_VARARGS, "Deterministically replay (B, state_nbytes) + actions to stacked (obs, next_obs)"},
    {"vec_close", py_vec_close, METH_VARARGS, "Free vectorized engine memory idempotently"},
    {"compute_gae", py_compute_gae, METH_VARARGS, "Exact C11 GAE(lambda) kernel (GIL released)"},
    {"compute_vtrace", py_compute_vtrace, METH_VARARGS, "Exact C11 V-trace kernel (GIL released)"},
    {"num_games", py_num_games, METH_NOARGS, "Return number of games (17)"},
    {"state_nbytes", py_state_nbytes, METH_NOARGS, "Return sizeof(AtariEnvState)"},
    {"state_game_id_offset", py_state_game_id_offset, METH_NOARGS, "Return offsetof(AtariEnvState, game_id)"},
    {"rgb_shape", py_rgb_shape, METH_NOARGS, "Return RGB frame shape (64, 64, 3)"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef atari_c_module = {
    PyModuleDef_HEAD_INIT,
    "_atari_c",
    "Pure C11 vectorized arcade engine for Cartridge",
    -1,
    AtariCMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__atari_c(void) {
    import_array();
    return PyModule_Create(&atari_c_module);
}
