/*
 * _atari_c.c — CPython + NumPy zero-copy extension module for Cartridge C11 arcade engine.
 */

#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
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
    int group_size = 1;
    int frameskip = 4;
    int obs_mode = OBS_FULL;
    int reward_mode = REWARD_DENSE;
    int action_set_mode = ACTION_SET_MINIMAL;
    double sticky_prob = 0.25;
    int max_steps_without_reward = 4500;
    int max_episode_steps = 2500;
    int num_threads = 1;
    int seed_pool_size = 0;
    int variant_id = 0;
    double speed_scale = 1.0;
    int frame_stack = 4;

    static char* kwlist[] = {
        "observations", "actions", "rewards", "raw_rewards",
        "terminals", "truncations", "boundaries",
        "ep_scores", "ep_lengths", "ep_nums",
        "num_envs", "game_id", "seed",
        "group_size", "frameskip", "obs_mode", "reward_mode",
        "action_set_mode", "sticky_prob",
        "max_steps_without_reward", "max_episode_steps", "num_threads",
        "seed_pool_size", "variant_id", "speed_scale", "frame_stack",
        NULL
    };

    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOOOOOOOOOii|Kiiiiidiiiiidi", kwlist,
            &obs_obj, &act_obj, &rew_obj, &raw_obj,
            &term_obj, &trunc_obj, &bound_obj,
            &epsc_obj, &eplen_obj, &epnum_obj,
            &num_envs, &game_id, &seed,
            &group_size, &frameskip, &obs_mode, &reward_mode,
            &action_set_mode, &sticky_prob,
            &max_steps_without_reward, &max_episode_steps, &num_threads,
            &seed_pool_size, &variant_id, &speed_scale, &frame_stack)) {
        return NULL;
    }

    if (num_envs < 1) { PyErr_SetString(PyExc_ValueError, "num_envs must be >= 1"); return NULL; }
    if (game_id < 0 || game_id >= NUM_GAMES) {
        PyErr_Format(PyExc_ValueError, "invalid game_id %d (expected 0..%d)", game_id, NUM_GAMES - 1);
        return NULL;
    }
    if (frameskip < 1) frameskip = 1;
    if (group_size < 1) group_size = 1;
    if (num_threads < 1) num_threads = 1;
    if (max_steps_without_reward < 1) max_steps_without_reward = 4500;
    if (max_episode_steps < 1) max_episode_steps = 2500;
    if (seed_pool_size < 0) seed_pool_size = 0;
    if (frame_stack < 1 || frame_stack > 16) {
        PyErr_Format(PyExc_ValueError, "frame_stack must be in [1, 16], got %d", frame_stack);
        return NULL;
    }

    if (!PyArray_Check(obs_obj)) { PyErr_SetString(PyExc_TypeError, "observations must be a NumPy array"); return NULL; }
    PyArrayObject* obs_arr = (PyArrayObject*)obs_obj;
    int expected_c = frame_stack * RGB_C;
    if (!PyArray_IS_C_CONTIGUOUS(obs_arr) || PyArray_TYPE(obs_arr) != NPY_UINT8 ||
        PyArray_NDIM(obs_arr) != 4 || PyArray_DIM(obs_arr, 0) != num_envs ||
        PyArray_DIM(obs_arr, 1) != expected_c || PyArray_DIM(obs_arr, 2) != RGB_H ||
        PyArray_DIM(obs_arr, 3) != RGB_W) {
        PyErr_Format(PyExc_ValueError,
                     "RGB observations must be contiguous uint8 CHW with shape (%d, %d, %d, %d)",
                     num_envs, expected_c, RGB_H, RGB_W);
        return NULL;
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

    VecAtariCHandle* handle = (VecAtariCHandle*)calloc(1, sizeof(VecAtariCHandle));
    if (!handle) { free(vec->envs); free(vec); return PyErr_NoMemory(); }

    vec->num_envs = num_envs;
    vec->group_size = group_size;
    vec->num_threads = num_threads;
    vec->game_id = game_id;
    vec->frameskip = frameskip;
    vec->frame_stack = frame_stack;
    vec->obs_mode = obs_mode;
    vec->reward_mode = reward_mode;
    vec->action_set_mode = action_set_mode;
    vec->seed_pool_size = seed_pool_size;
    vec->variant_id = variant_id;
    vec->speed_scale = (float)clampf((float)speed_scale, 0.25f, 4.0f);
    vec->num_actions = (action_set_mode == ACTION_SET_FULL)
        ? NUM_FULL_ACTIONS
        : GAME_INFOS[game_id].num_minimal_actions;
    vec->sticky_prob = (float)clampf((float)sticky_prob, 0.0f, 1.0f);
    vec->max_steps_without_reward = max_steps_without_reward;
    vec->max_episode_steps = max_episode_steps;

    vec->rgb_observations = (uint8_t*)PyArray_DATA(obs_arr);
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
    atari_c_vec_reset(vec, (uint64_t)seed);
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
    atari_c_vec_switch_game(vec, new_game_id, (uint64_t)seed);
    Py_RETURN_NONE;
}

static PyObject* py_vec_configure(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject* handle_obj;
    int obs_mode, reward_mode, variant_id, seed_pool_size;
    double sticky_prob, speed_scale;
    static char* kwlist[] = {
        "handle", "obs_mode", "reward_mode", "sticky_prob",
        "variant_id", "speed_scale", "seed_pool_size", NULL
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "Oiididi", kwlist,
            &handle_obj, &obs_mode, &reward_mode, &sticky_prob,
            &variant_id, &speed_scale, &seed_pool_size)) {
        return NULL;
    }
    VecAtariC* vec = unpack_handle(handle_obj);
    if (!vec) return NULL;
    atari_c_vec_configure(
        vec, obs_mode, reward_mode, (float)sticky_prob,
        variant_id, (float)speed_scale, seed_pool_size
    );
    Py_RETURN_NONE;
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
    }
    atari_c_vec_restore_states(vec, (const uint8_t*)view.buf);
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
    if (!PyArg_ParseTuple(args, "OOOOOdd", &rew_o, &val_o, &done_o, &nval_o, &ndone_o, &gamma, &gae_lambda)) {
        return NULL;
    }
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
    atari_c_compute_gae(T, N, r_p, v_p, d_p, nv_p, nd_p, (float)gamma, (float)gae_lambda, adv_p, ret_p);
    Py_END_ALLOW_THREADS
    PyObject* res = PyTuple_Pack(2, adv_o, ret_o);
    Py_DECREF(adv_o);
    Py_DECREF(ret_o);
    return res;
}

static PyObject* py_compute_vtrace(PyObject* self, PyObject* args) {
    PyObject *lrho_o, *disc_o, *rew_o, *val_o, *boot_o;
    double rho_bar = 1.0, c_bar = 1.0;
    if (!PyArg_ParseTuple(args, "OOOOO|dd", &lrho_o, &disc_o, &rew_o, &val_o, &boot_o, &rho_bar, &c_bar)) {
        return NULL;
    }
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
    atari_c_compute_vtrace(T, N, lr_p, dc_p, r_p, v_p, bv_p, (float)rho_bar, (float)c_bar, vs_p, pg_p);
    Py_END_ALLOW_THREADS
    PyObject* res = PyTuple_Pack(2, vs_o, pg_o);
    Py_DECREF(vs_o);
    Py_DECREF(pg_o);
    return res;
}

static PyObject* py_num_games(PyObject* self, PyObject* args) { return PyLong_FromLong(atari_c_num_games()); }
static PyObject* py_state_nbytes(PyObject* self, PyObject* args) { return PyLong_FromSize_t(atari_c_state_nbytes()); }
static PyObject* py_rgb_shape(PyObject* self, PyObject* args) {
    return Py_BuildValue("(iii)", atari_c_rgb_height(), atari_c_rgb_width(), RGB_C);
}

static PyMethodDef AtariCMethods[] = {
    {"vec_init", (PyCFunction)(void(*)(void))py_vec_init, METH_VARARGS | METH_KEYWORDS, "Initialize vectorized Atari-in-C engine"},
    {"vec_reset", py_vec_reset, METH_VARARGS, "Reset all environments with group/pool determinism"},
    {"vec_step", py_vec_step, METH_VARARGS, "Step all environments in C (GIL released)"},
    {"vec_switch_game", py_vec_switch_game, METH_VARARGS, "Switch active game in-place"},
    {"vec_configure", (PyCFunction)(void(*)(void))py_vec_configure, METH_VARARGS | METH_KEYWORDS, "Reconfigure obs/reward/sticky/variant/speed/pool"},
    {"vec_clone_states", py_vec_clone_states, METH_VARARGS, "Clone all environment states to bytes"},
    {"vec_restore_states", py_vec_restore_states, METH_VARARGS, "Restore all environment states from bytes"},
    {"vec_get_config", py_vec_get_config, METH_VARARGS, "Return current (game_id, obs_mode, reward_mode, sticky, variant_id, speed_scale, seed_pool_size)"},
    {"vec_render_rgb", py_vec_render_rgb, METH_VARARGS, "Render single environment 64x64x3 uint8 RGB frame"},
    {"vec_close", py_vec_close, METH_VARARGS, "Free vectorized engine memory idempotently"},
    {"compute_gae", py_compute_gae, METH_VARARGS, "Exact C11 GAE(lambda) kernel (GIL released)"},
    {"compute_vtrace", py_compute_vtrace, METH_VARARGS, "Exact C11 V-trace kernel (GIL released)"},
    {"num_games", py_num_games, METH_NOARGS, "Return number of games (17)"},
    {"state_nbytes", py_state_nbytes, METH_NOARGS, "Return sizeof(AtariEnvState)"},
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
