/*
 * pg_certvec_v2.c — Native PostgreSQL 17.12 CustomScan & Zero-Duplication Extension for CertVec
 *
 * Implements:
 *  1. Shared-memory Unified 4 KiB S3-FIFO Page Cache (`ShmemInitStruct`) + `mmap(MAP_SHARED)` Tier-0/B1.
 *  2. Genuine Cost-Based PostgreSQL 17.12 `CustomScan (CertVecScan)` Physical Operator:
 *     - Mode A (Declarative Q-TopK via `create_upper_paths_hook` on `UPPERREL_ORDERED`):
 *       Intercepts `SELECT ... FROM <arbitrary filtered/joined rel> ORDER BY certvec_[hybrid_]score(...) DESC LIMIT k`,
 *       eliminates `Sort`, wraps PostgreSQL's optimal relational child plan (preserving 100% MVCC visibility),
 *       streams filtered `doc_id`s directly into a zero-array C `CRoaring` bitmap (native 0-row empty guard!),
 *       executes `pm_execute_query()` via the narrow 6-function C ABI, and emits sorted results directly to `Limit`.
 *     - Mode B (Declarative Q-Thresh via `set_rel_pathlist_hook`):
 *       Intercepts `WHERE ... AND certvec_score(...) >= :tau`, strips only the vector predicate from the child scan,
 *       runs 0-FP certified `PM_MODE_THRESHOLD`, populates a backend-local exact-score lookup cache for downstream
 *       `AVG(score)` / `GROUP BY` / `JOIN`, and streams only certified qualifying rows upward.
 *  3. Non-strict empty-predicate-safe `pm_roaring_agg` + explicit SRF surface (`pm_certvec_{topk,hybrid_topk,thresh}`).
 */

#include "postgres.h"

#include "access/htup_details.h"
#include "catalog/pg_operator.h"
#include "catalog/pg_type.h"
#include "commands/explain.h"
#include "executor/executor.h"
#include "executor/nodeCustom.h"
#include "fmgr.h"
#include "funcapi.h"
#include "miscadmin.h"
#include "nodes/extensible.h"
#include "nodes/makefuncs.h"
#include "nodes/nodeFuncs.h"
#include "optimizer/cost.h"
#include "optimizer/optimizer.h"
#include "optimizer/pathnode.h"
#include "optimizer/paths.h"
#include "optimizer/planner.h"
#include "optimizer/tlist.h"
#include "storage/ipc.h"
#include "storage/lwlock.h"
#include "storage/shmem.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/guc.h"
#include "utils/hsearch.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"

#include "pm_certvec.h"
#include "roaring.h"

#include <math.h>
#include <string.h>

PG_MODULE_MAGIC;

/* ============================================================================
 * GUCs & Shared Memory State
 * ============================================================================ */
static int   g_cache_mb = 256;
static char* g_default_index_dir = NULL;
static char* g_default_sidecar_dir = NULL;
static int   g_tier_mode = PM_TIER_SPLIT_B1B4;
static int   g_use_o_direct = 1;
static bool  g_enable_custom_scan = true;
static double g_thresh_selectivity = 0.02;
static uint64 g_backend_queries = 0;
static uint64 g_backend_nvme_bytes = 0;
static uint64 g_backend_nvme_b4_bytes = 0;
static uint64 g_backend_nvme_t2_bytes = 0;

static shmem_request_hook_type       prev_shmem_request_hook = NULL;
static shmem_startup_hook_type       prev_shmem_startup_hook = NULL;
static create_upper_paths_hook_type  prev_create_upper_paths_hook = NULL;
static set_rel_pathlist_hook_type    prev_set_rel_pathlist_hook = NULL;

static void*  g_pg_shmem_cache = NULL;
static size_t g_pg_shmem_bytes = 0;

#define MAX_OPEN_INDEXES 8
typedef struct {
    char         path[512];
    char         sidecar[512];
    pm_handle_t* handle;
} CachedIndex;

static CachedIndex g_open_idx[MAX_OPEN_INDEXES];
static int         g_num_open = 0;

/* Backend-local last Q-Thresh exact-score cache so upstream AVG(certvec_score(...)) is O(1) */
typedef struct {
    int32  doc_id;
    double score;
} ThreshScoreEntry;

static uint64 g_last_thresh_qhash = 0;
static HTAB*  g_last_thresh_scores = NULL;

static uint64 hash_query_bytes(const char* ptr, size_t len) {
    uint64 h = 1469598103934665603ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (unsigned char)ptr[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* Namespace threshold score cache by (index_dir, sidecar_dir, mode, qbytes, w0, aux, field_ids, set_ops, r_vals, weights)
 * so consecutive dynamic-weight W3 hybrid threshold queries sharing query vectors NEVER collide! */
static uint64 hash_bytes_mix(uint64 h, const void* ptr, size_t len) {
    const unsigned char* p = (const unsigned char*)ptr;
    for (size_t i = 0; i < len; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static uint64 hash_thresh_key(const char* index_dir, const char* sidecar_dir, int mode_tag,
                              const char* qptr, size_t qlen,
                              float w0, const char* aux_ptr, size_t aux_len,
                              int32 L, const uint32_t* fids, const pm_set_op_t* sops,
                              const uint32_t* rvals, const float* wts) {
    uint64 h = 1469598103934665603ULL;
    if (index_dir) h = hash_bytes_mix(h, index_dir, strlen(index_dir));
    h ^= 0xFFu; h *= 1099511628211ULL;
    if (sidecar_dir) h = hash_bytes_mix(h, sidecar_dir, strlen(sidecar_dir));
    h ^= (uint64)(mode_tag & 0xFF); h *= 1099511628211ULL;
    h ^= (uint64)L; h *= 1099511628211ULL;
    if (qptr && qlen > 0) h = hash_bytes_mix(h, qptr, qlen);
    h = hash_bytes_mix(h, &w0, sizeof(w0));
    h ^= (uint64)aux_len; h *= 1099511628211ULL;
    if (aux_ptr && aux_len > 0) h = hash_bytes_mix(h, aux_ptr, aux_len);
    if (fids && L > 0)  h = hash_bytes_mix(h, fids,  (size_t)L * sizeof(uint32_t));
    if (sops && L > 0)  h = hash_bytes_mix(h, sops,  (size_t)L * sizeof(pm_set_op_t));
    if (rvals && L > 0) h = hash_bytes_mix(h, rvals, (size_t)L * sizeof(uint32_t));
    if (wts && L > 0)   h = hash_bytes_mix(h, wts,   (size_t)L * sizeof(float));
    return h;
}

static void reset_last_thresh_cache(uint64 qhash, uint32_t expected_rows) {
    if (g_last_thresh_scores) {
        hash_destroy(g_last_thresh_scores);
        g_last_thresh_scores = NULL;
    }
    g_last_thresh_qhash = qhash;
    HASHCTL hctl;
    memset(&hctl, 0, sizeof(hctl));
    hctl.keysize = sizeof(int32);
    hctl.entrysize = sizeof(ThreshScoreEntry);
    hctl.hcxt = TopMemoryContext;
    g_last_thresh_scores = hash_create("CertVecThreshScores",
                                       (long)(expected_rows > 64 ? expected_rows : 64),
                                       &hctl, HASH_ELEM | HASH_BLOBS | HASH_CONTEXT);
}

static void pg_certvec_shmem_request(void) {
    if (prev_shmem_request_hook) prev_shmem_request_hook();
    if (g_cache_mb > 0) {
        size_t data_bytes = (size_t)g_cache_mb * 1024ULL * 1024ULL;
        g_pg_shmem_bytes = pm_s3fifo_required_shmem_bytes(data_bytes);
        RequestAddinShmemSpace(g_pg_shmem_bytes);
    }
}

static void pg_certvec_shmem_startup(void) {
    bool found = false;
    if (prev_shmem_startup_hook) prev_shmem_startup_hook();
    if (g_pg_shmem_bytes == 0) return;

    LWLockAcquire(AddinShmemInitLock, LW_EXCLUSIVE);
    g_pg_shmem_cache = ShmemInitStruct("pg_certvec_s3fifo_cache", g_pg_shmem_bytes, &found);
    if (!found && g_pg_shmem_cache != NULL) {
        memset(g_pg_shmem_cache, 0, 64);
    }
    LWLockRelease(AddinShmemInitLock);
}

static pm_handle_t* get_or_open_index(const char* index_dir, const char* sidecar_dir) {
    const char* sc = sidecar_dir ? sidecar_dir : "";
    for (int i = 0; i < g_num_open; ++i) {
        if (strcmp(g_open_idx[i].path, index_dir) == 0 && strcmp(g_open_idx[i].sidecar, sc) == 0) {
            return g_open_idx[i].handle;
        }
    }
    if (g_num_open >= MAX_OPEN_INDEXES) {
        ereport(ERROR, (errmsg("pg_certvec: max open indexes (%d) exceeded", MAX_OPEN_INDEXES)));
    }
    pm_open_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.tier_mode = (pm_tier_mode_t)g_tier_mode;
    opts.io_backend = PM_IO_URING;
    opts.self_calibrate = 1;
    opts.use_o_direct = (uint8_t)g_use_o_direct;
    opts.shared_cache_mem = g_pg_shmem_cache;
    opts.shared_cache_bytes = g_pg_shmem_bytes;
    opts.sidecar_dir = (sc[0] != '\0') ? sc : NULL;

    LWLockAcquire(AddinShmemInitLock, LW_EXCLUSIVE);
    pm_handle_t* h = pm_open(index_dir, &opts);
    LWLockRelease(AddinShmemInitLock);
    if (!h) {
        ereport(ERROR, (errmsg("pg_certvec: failed to open index at '%s'", index_dir)));
    }
    snprintf(g_open_idx[g_num_open].path, sizeof(g_open_idx[g_num_open].path), "%s", index_dir);
    snprintf(g_open_idx[g_num_open].sidecar, sizeof(g_open_idx[g_num_open].sidecar), "%s", sc);
    g_open_idx[g_num_open].handle = h;
    g_num_open++;
    return h;
}

/* ============================================================================
 * Helper: Array Unpacking & Empty-Safe Roaring Helpers
 * ============================================================================ */
static bytea* serialize_empty_roaring(void) {
    roaring_bitmap_t* empty = roaring_bitmap_create();
    size_t sz = roaring_bitmap_portable_size_in_bytes(empty);
    bytea* res = (bytea*)palloc(VARHDRSZ + sz);
    SET_VARSIZE(res, VARHDRSZ + sz);
    roaring_bitmap_portable_serialize(empty, VARDATA(res));
    roaring_bitmap_free(empty);
    return res;
}

static uint32_t* unpack_int4_array(ArrayType* a, int32 L) {
    Datum* elems = NULL; bool* nulls = NULL; int ne = 0;
    deconstruct_array_builtin(a, INT4OID, &elems, &nulls, &ne);
    if (ne != L) ereport(ERROR, (errmsg("pg_certvec: int4 array length %d != L=%d", ne, L)));
    uint32_t* out = (uint32_t*)palloc(sizeof(uint32_t) * (size_t)L);
    for (int i = 0; i < L; ++i) {
        if (nulls[i]) ereport(ERROR, (errmsg("pg_certvec: NULL element in int4 array")));
        out[i] = (uint32_t)DatumGetInt32(elems[i]);
    }
    return out;
}

static pm_set_op_t* unpack_setop_array(ArrayType* a, int32 L) {
    Datum* elems = NULL; bool* nulls = NULL; int ne = 0;
    deconstruct_array_builtin(a, INT4OID, &elems, &nulls, &ne);
    if (ne != L) ereport(ERROR, (errmsg("pg_certvec: set_op array length %d != L=%d", ne, L)));
    pm_set_op_t* out = (pm_set_op_t*)palloc(sizeof(pm_set_op_t) * (size_t)L);
    for (int i = 0; i < L; ++i) {
        if (nulls[i]) ereport(ERROR, (errmsg("pg_certvec: NULL element in set_op array")));
        out[i] = (pm_set_op_t)DatumGetInt32(elems[i]);
    }
    return out;
}

static float* unpack_float4_array(ArrayType* a, int32 L) {
    Datum* elems = NULL; bool* nulls = NULL; int ne = 0;
    deconstruct_array(a, FLOAT4OID, sizeof(float4), true, TYPALIGN_INT, &elems, &nulls, &ne);
    if (ne != L) ereport(ERROR, (errmsg("pg_certvec: float4 array length %d != L=%d", ne, L)));
    float* out = (float*)palloc(sizeof(float) * (size_t)L);
    for (int i = 0; i < L; ++i) {
        if (nulls[i]) ereport(ERROR, (errmsg("pg_certvec: NULL element in float4 array")));
        out[i] = DatumGetFloat4(elems[i]);
    }
    return out;
}

static void parse_aux_bytea(bytea* ab, float4 w0, pm_aux_scores_t* aux) {
    memset(aux, 0, sizeof(*aux));
    if (!ab) return;
    size_t blen = (size_t)VARSIZE_ANY_EXHDR(ab);
    if (blen < sizeof(uint32_t)) ereport(ERROR, (errmsg("pg_certvec: truncated aux bytea")));
    const char* p = VARDATA_ANY(ab);
    uint32_t cnt = 0;
    memcpy(&cnt, p, sizeof(uint32_t));
    if ((size_t)cnt > (blen - sizeof(uint32_t)) / 8ULL)
        ereport(ERROR, (errmsg("pg_certvec: malformed aux bytea count=%u exceeds len=%zu", cnt, blen)));
    p += sizeof(uint32_t);
    aux->kind = PM_AUX_SPARSE_PAIRS;
    aux->count = cnt;
    if (cnt > 0) {
        uint32_t* rbuf = (uint32_t*)palloc((size_t)cnt * sizeof(uint32_t));
        float* sbuf = (float*)palloc((size_t)cnt * sizeof(float));
        memcpy(rbuf, p, (size_t)cnt * sizeof(uint32_t));
        memcpy(sbuf, p + (size_t)cnt * sizeof(uint32_t), (size_t)cnt * sizeof(float));
        aux->rids = rbuf;
        aux->scores = sbuf;
    }
    aux->w0 = w0;
}

static void validate_qbytes_len(const pm_handle_t* h, int32 L, const uint32_t* fids, const bytea* qbytes) {
    pm_index_info_t info;
    pm_get_info(h, &info);
    if (L <= 0 || L > 256) ereport(ERROR, (errmsg("pg_certvec: invalid L=%d (expected 1..256)", L)));
    size_t need_floats = 0;
    for (int32 i = 0; i < L; ++i) {
        uint32_t fid = fids ? fids[i] : 0u;
        if (fid >= info.n_fields) ereport(ERROR, (errmsg("pg_certvec: invalid field_id=%u (n_fields=%u)", fid, info.n_fields)));
        need_floats += info.dims[fid];
    }
    size_t have_bytes = (size_t)VARSIZE_ANY_EXHDR(qbytes);
    if (have_bytes < need_floats * sizeof(float))
        ereport(ERROR, (errmsg("pg_certvec: qbytes truncated (%zu < %zu bytes)", have_bytes, need_floats * sizeof(float))));
}

/* ============================================================================
 * 1. Non-Strict Empty-Safe Aggregates: pm_roaring_agg & pm_aux_agg
 * ============================================================================ */
typedef struct {
    roaring_bitmap_t* bm;
} RoaringAggState;

static void roaring_agg_cleanup(void* arg) {
    RoaringAggState* st = (RoaringAggState*)arg;
    if (st && st->bm) {
        roaring_bitmap_free(st->bm);
        st->bm = NULL;
    }
}

PG_FUNCTION_INFO_V1(pm_roaring_agg_trans);
Datum pm_roaring_agg_trans(PG_FUNCTION_ARGS) {
    MemoryContext agg_ctx;
    RoaringAggState* st;
    if (!AggCheckCallContext(fcinfo, &agg_ctx))
        ereport(ERROR, (errmsg("pm_roaring_agg_trans called in non-aggregate context")));
    if (PG_ARGISNULL(0)) {
        MemoryContext old_ctx = MemoryContextSwitchTo(agg_ctx);
        st = (RoaringAggState*)palloc0(sizeof(RoaringAggState));
        st->bm = roaring_bitmap_create();
        MemoryContextCallback* cb = (MemoryContextCallback*)palloc(sizeof(MemoryContextCallback));
        cb->func = roaring_agg_cleanup;
        cb->arg = st;
        MemoryContextRegisterResetCallback(agg_ctx, cb);
        MemoryContextSwitchTo(old_ctx);
    } else {
        st = (RoaringAggState*)PG_GETARG_POINTER(0);
    }
    if (!PG_ARGISNULL(1)) {
        int32 rid = PG_GETARG_INT32(1);
        if (rid >= 0) roaring_bitmap_add(st->bm, (uint32_t)rid);
    }
    PG_RETURN_POINTER(st);
}

PG_FUNCTION_INFO_V1(pm_roaring_agg_final);
Datum pm_roaring_agg_final(PG_FUNCTION_ARGS) {
    /* Non-strict empty-predicate guard: 0 matching rows => 0-cardinality CRoaring bytea (NEVER NULL!) */
    if (PG_ARGISNULL(0))
        PG_RETURN_BYTEA_P(serialize_empty_roaring());
    RoaringAggState* st = (RoaringAggState*)PG_GETARG_POINTER(0);
    if (!st || !st->bm)
        PG_RETURN_BYTEA_P(serialize_empty_roaring());
    roaring_bitmap_run_optimize(st->bm);
    size_t sz = roaring_bitmap_portable_size_in_bytes(st->bm);
    bytea* res = (bytea*)palloc(VARHDRSZ + sz);
    SET_VARSIZE(res, VARHDRSZ + sz);
    roaring_bitmap_portable_serialize(st->bm, VARDATA(res));
    PG_RETURN_BYTEA_P(res);
}

typedef struct {
    uint32_t* rids;
    float*    scores;
    uint32_t  count;
    uint32_t  cap;
} AuxAggState;

PG_FUNCTION_INFO_V1(pm_aux_agg_trans);
Datum pm_aux_agg_trans(PG_FUNCTION_ARGS) {
    MemoryContext agg_ctx;
    AuxAggState* st;
    if (!AggCheckCallContext(fcinfo, &agg_ctx))
        ereport(ERROR, (errmsg("pm_aux_agg_trans called in non-aggregate context")));
    MemoryContext old_ctx = MemoryContextSwitchTo(agg_ctx);
    if (PG_ARGISNULL(0)) {
        st = (AuxAggState*)palloc0(sizeof(AuxAggState));
        st->cap = 256;
        st->rids = (uint32_t*)palloc(sizeof(uint32_t) * st->cap);
        st->scores = (float*)palloc(sizeof(float) * st->cap);
    } else {
        st = (AuxAggState*)PG_GETARG_POINTER(0);
    }
    if (!PG_ARGISNULL(1) && !PG_ARGISNULL(2)) {
        int32 rid = PG_GETARG_INT32(1);
        float4 sc = PG_GETARG_FLOAT4(2);
        if (rid >= 0) {
            if (st->count >= st->cap) {
                st->cap *= 2u;
                st->rids = (uint32_t*)repalloc(st->rids, sizeof(uint32_t) * st->cap);
                st->scores = (float*)repalloc(st->scores, sizeof(float) * st->cap);
            }
            st->rids[st->count] = (uint32_t)rid;
            st->scores[st->count] = sc;
            st->count++;
        }
    }
    MemoryContextSwitchTo(old_ctx);
    PG_RETURN_POINTER(st);
}

PG_FUNCTION_INFO_V1(pm_aux_agg_final);
Datum pm_aux_agg_final(PG_FUNCTION_ARGS) {
    if (PG_ARGISNULL(0)) PG_RETURN_NULL();
    AuxAggState* st = (AuxAggState*)PG_GETARG_POINTER(0);
    size_t sz = sizeof(uint32_t) + (size_t)st->count * (sizeof(uint32_t) + sizeof(float));
    bytea* res = (bytea*)palloc(VARHDRSZ + sz);
    SET_VARSIZE(res, VARHDRSZ + sz);
    char* p = VARDATA(res);
    memcpy(p, &st->count, sizeof(uint32_t)); p += sizeof(uint32_t);
    if (st->count > 0) {
        memcpy(p, st->rids, (size_t)st->count * sizeof(uint32_t)); p += (size_t)st->count * sizeof(uint32_t);
        memcpy(p, st->scores, (size_t)st->count * sizeof(float));
    }
    PG_RETURN_BYTEA_P(res);
}

/* ============================================================================
 * 2. Declarative Scalar Score Functions (used by CustomScan & fallback / AVG())
 * ============================================================================ */
PG_FUNCTION_INFO_V1(certvec_score_scalar);
Datum certvec_score_scalar(PG_FUNCTION_ARGS) {
    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(3))
        PG_RETURN_NULL();
    int32 doc_id = PG_GETARG_INT32(0);
    char* index_dir = text_to_cstring(PG_GETARG_TEXT_PP(1));
    char* sidecar_dir = PG_ARGISNULL(2) ? NULL : text_to_cstring(PG_GETARG_TEXT_PP(2));
    bytea* qbytes = PG_GETARG_BYTEA_PP(3);
    int32 L = PG_GETARG_INT32(4);
    uint64 qh = hash_thresh_key(index_dir, sidecar_dir, 0, VARDATA_ANY(qbytes), (size_t)VARSIZE_ANY_EXHDR(qbytes),
                                0.0f, NULL, 0, L, NULL, NULL, NULL, NULL);

    /* O(1) hit from just-executed Q-Thresh CustomScan (namespaced by full query signature!) */
    if (g_last_thresh_scores && g_last_thresh_qhash == qh) {
        bool found = false;
        ThreshScoreEntry* e = (ThreshScoreEntry*)hash_search(g_last_thresh_scores, &doc_id, HASH_FIND, &found);
        if (found) PG_RETURN_FLOAT8(e->score);
    }

    /* Exact 1-entity fallback via the same 6-function C ABI */
    pm_handle_t* h = get_or_open_index(index_dir, sidecar_dir);
    validate_qbytes_len(h, L, NULL, qbytes);
    double delta = PG_ARGISNULL(5) ? 0.05 : PG_GETARG_FLOAT8(5);
    int32  nprobe = PG_ARGISNULL(6) ? 16 : PG_GETARG_INT32(6);
    int32  c1_pool = PG_ARGISNULL(7) ? 600 : PG_GETARG_INT32(7);

    uint32_t single_rid = (uint32_t)doc_id;
    pm_bitmap_view_t bmv;
    bmv.kind = PM_BM_RID_ARRAY;
    bmv.data = &single_rid;
    bmv.len = 1;

    pm_query_spec_t qs;
    memset(&qs, 0, sizeof(qs));
    qs.L = (uint32_t)L;
    qs.q_vecs = (const float*)VARDATA_ANY(qbytes);
    qs.agg_kind = PM_AGG_WSUM;
    qs.mode = PM_MODE_TOPK;
    qs.k = 1;
    qs.delta = delta;
    qs.split_lambda = 0.2;
    qs.nprobe = (uint32_t)nprobe;
    qs.c1_pool = (uint32_t)c1_pool;
    qs.force_path1 = 1;

    pm_hit_t hit;
    uint32_t out_cnt = 1;
    int rc = pm_execute_query(h, &bmv, NULL, &qs, &hit, &out_cnt, NULL, NULL, NULL);
    if (rc != 0 || out_cnt == 0) PG_RETURN_NULL();
    PG_RETURN_FLOAT8(hit.score);
}

PG_FUNCTION_INFO_V1(certvec_hybrid_score_scalar);
Datum certvec_hybrid_score_scalar(PG_FUNCTION_ARGS) {
    if (PG_ARGISNULL(0) || PG_ARGISNULL(3) || PG_ARGISNULL(5))
        PG_RETURN_NULL();
    int32 doc_id = PG_GETARG_INT32(0);
    bytea* aux_b = PG_ARGISNULL(1) ? NULL : PG_GETARG_BYTEA_PP(1);
    float4 w0_v = PG_ARGISNULL(2) ? 0.0f : PG_GETARG_FLOAT4(2);
    char* index_dir = text_to_cstring(PG_GETARG_TEXT_PP(3));
    char* sidecar_dir = PG_ARGISNULL(4) ? NULL : text_to_cstring(PG_GETARG_TEXT_PP(4));
    bytea* qbytes = PG_GETARG_BYTEA_PP(5);
    int32  L = PG_GETARG_INT32(6);
    uint32_t* fids = (PG_NARGS() > 10 && !PG_ARGISNULL(10)) ? unpack_int4_array(PG_GETARG_ARRAYTYPE_P(10), L) : NULL;
    pm_set_op_t* sops = (PG_NARGS() > 11 && !PG_ARGISNULL(11)) ? unpack_setop_array(PG_GETARG_ARRAYTYPE_P(11), L) : NULL;
    uint32_t* rvals = (PG_NARGS() > 12 && !PG_ARGISNULL(12)) ? unpack_int4_array(PG_GETARG_ARRAYTYPE_P(12), L) : NULL;
    float* wts = (PG_NARGS() > 13 && !PG_ARGISNULL(13)) ? unpack_float4_array(PG_GETARG_ARRAYTYPE_P(13), L) : NULL;

    uint64 qh = hash_thresh_key(index_dir, sidecar_dir, 1, VARDATA_ANY(qbytes), (size_t)VARSIZE_ANY_EXHDR(qbytes),
                                w0_v, aux_b ? VARDATA_ANY(aux_b) : NULL, aux_b ? (size_t)VARSIZE_ANY_EXHDR(aux_b) : 0,
                                L, fids, sops, rvals, wts);
    if (g_last_thresh_scores && g_last_thresh_qhash == qh) {
        bool found = false;
        ThreshScoreEntry* e = (ThreshScoreEntry*)hash_search(g_last_thresh_scores, &doc_id, HASH_FIND, &found);
        if (found) {
            if (fids) pfree(fids);
            if (sops) pfree(sops);
            if (rvals) pfree(rvals);
            if (wts) pfree(wts);
            PG_RETURN_FLOAT8(e->score);
        }
    }
    pm_handle_t* h = get_or_open_index(index_dir, sidecar_dir);
    validate_qbytes_len(h, L, fids, qbytes);

    pm_aux_scores_t aux;
    memset(&aux, 0, sizeof(aux));
    if (aux_b) parse_aux_bytea(aux_b, w0_v, &aux);

    double delta = PG_ARGISNULL(7) ? 0.05 : PG_GETARG_FLOAT8(7);
    int32  nprobe = PG_ARGISNULL(8) ? 16 : PG_GETARG_INT32(8);
    int32  c1_pool = PG_ARGISNULL(9) ? 600 : PG_GETARG_INT32(9);

    uint32_t single_rid = (uint32_t)doc_id;
    pm_bitmap_view_t bmv;
    bmv.kind = PM_BM_RID_ARRAY;
    bmv.data = &single_rid;
    bmv.len = 1;

    pm_query_spec_t qs;
    memset(&qs, 0, sizeof(qs));
    qs.L = (uint32_t)L;
    qs.q_vecs = (const float*)VARDATA_ANY(qbytes);
    qs.field_ids = fids; qs.set_ops = sops; qs.r_vals = rvals; qs.weights = wts;
    qs.agg_kind = PM_AGG_WSUM;
    qs.mode = PM_MODE_TOPK;
    qs.k = 1; qs.delta = delta; qs.split_lambda = 0.2;
    qs.nprobe = (uint32_t)nprobe; qs.c1_pool = (uint32_t)c1_pool;
    qs.force_path1 = 1;

    pm_hit_t hit;
    uint32_t out_cnt = 1;
    int rc = pm_execute_query(h, &bmv, &aux, &qs, &hit, &out_cnt, NULL, NULL, NULL);
    if (fids) pfree(fids);
    if (sops) pfree(sops);
    if (rvals) pfree(rvals);
    if (wts) pfree(wts);
    if (rc != 0 || out_cnt == 0) PG_RETURN_NULL();
    PG_RETURN_FLOAT8(hit.score);
}

/* ============================================================================
 * 3. Native PostgreSQL 17.12 CustomScan Operator (`CertVecScan`)
 *    - Mode 0: Declarative Q-TopK (single-field `certvec_score`)
 *    - Mode 1: Declarative Q-TopK Hybrid (`certvec_hybrid_score`)
 *    - Mode 2: Declarative Q-Thresh (`WHERE certvec_score(...) >= :tau`)
 *    - Mode 3: Declarative Q-Thresh Hybrid (`WHERE certvec_hybrid_score(...) >= :tau`)
 * ============================================================================ */
#define CV_MODE_TOPK          0
#define CV_MODE_HYBRID_TOPK   1
#define CV_MODE_THRESH        2
#define CV_MODE_HYBRID_THRESH 3

typedef struct ChildTupleNode {
    MinimalTuple           tuple;
    struct ChildTupleNode* next;
} ChildTupleNode;

typedef struct {
    int32           doc_id;
    uint32          dup_count;
    ChildTupleNode* head;
    ChildTupleNode* tail;
} ChildTupleEntry;

typedef struct {
    CustomScanState  css;
    int              cv_mode;
    int              docid_child_attno;  /* 1-based attno of doc_id in child_plan->targetlist */
    int              score_out_attno;    /* 1-based attno of score in scan tuple (0 if none) */
    int              n_out_cols;
    int*             out_to_child_attno; /* [n_out_cols]: child attno (>0), -1 for score */
    bool             need_child_tuples;

    /* Compiled expression states from cscan->custom_exprs */
    List*            arg_expr_states;
    ExprState*       limit_or_tau_state;

    /* Runtime execution state */
    bool             executed;
    pm_hit_t*        hits;
    uint32_t         hit_count;
    uint32_t         hit_pos;
    uint32_t         emitted_rows;
    ChildTupleNode*  cur_dup_node;
    uint32_t         cur_dup_rem;
    bool             has_duplicates;
    HTAB*            child_tuples;
    TupleTableSlot*  child_tmp_slot;
    pm_query_stats_t last_stats;
    int              last_tier_mode;
    int32            last_k;
    double           last_tau;
} CertVecScanState;

typedef struct {
    pm_hit_t* hits;
    uint32_t  count;
    uint32_t  cap;
} ThreshVec;

static int thresh_collect_cb(void* ctx, uint32_t rid, double sc) {
    ThreshVec* tv = (ThreshVec*)ctx;
    if (tv->count >= tv->cap) {
        tv->cap = (tv->cap == 0) ? 256u : (tv->cap * 2u);
        tv->hits = (pm_hit_t*)repalloc(tv->hits, sizeof(pm_hit_t) * tv->cap);
    }
    tv->hits[tv->count].rid = rid;
    tv->hits[tv->count].score = sc;
    tv->count++;
    return 0;
}

static int classify_certvec_func(Oid funcid) {
    char* fname = get_func_name(funcid);
    if (!fname) return -1;
    int res = -1;
    if (strcmp(fname, "certvec_score") == 0) res = CV_MODE_TOPK;
    else if (strcmp(fname, "certvec_hybrid_score") == 0) res = CV_MODE_HYBRID_TOPK;
    pfree(fname);
    return res;
}

static bool is_desc_float8_sortop(Oid sortop) {
    char* opname = get_opname(sortop);
    if (!opname) return false;
    bool ok = (strcmp(opname, ">") == 0);
    pfree(opname);
    return ok;
}

static bool is_ge_op(Oid opno, bool* swapped) {
    char* opname = get_opname(opno);
    if (!opname) return false;
    bool ok = false;
    if (strcmp(opname, ">=") == 0) { ok = true; *swapped = false; }
    else if (strcmp(opname, "<=") == 0) { ok = true; *swapped = true; }
    pfree(opname);
    return ok;
}

static int find_expr_attno(List* tlist, Expr* target) {
    ListCell* lc;
    int idx = 1;
    foreach(lc, tlist) {
        TargetEntry* tle = lfirst_node(TargetEntry, lc);
        if (equal(tle->expr, target)) return idx;
        idx++;
    }
    return 0;
}

static Node* certvec_create_scan_state(CustomScan* cscan);
static void  certvec_begin_custom_scan(CustomScanState* node, EState* estate, int eflags);
static TupleTableSlot* certvec_exec_custom_scan(CustomScanState* node);
static void  certvec_end_custom_scan(CustomScanState* node);
static void  certvec_rescan_custom_scan(CustomScanState* node);
static void  certvec_explain_custom_scan(CustomScanState* node, List* ancestors, ExplainState* es);
static Plan* certvec_plan_custom_path(PlannerInfo* root, RelOptInfo* rel, CustomPath* best_path,
                                      List* tlist, List* clauses, List* custom_plans);

static const CustomPathMethods certvec_path_methods = {
    .CustomName = "CertVecScan",
    .PlanCustomPath = certvec_plan_custom_path,
    .ReparameterizeCustomPathByChild = NULL,
};

static const CustomScanMethods certvec_scan_methods = {
    .CustomName = "CertVecScan",
    .CreateCustomScanState = certvec_create_scan_state,
};

static const CustomExecMethods certvec_exec_methods = {
    .CustomName = "CertVecScan",
    .BeginCustomScan = certvec_begin_custom_scan,
    .ExecCustomScan = certvec_exec_custom_scan,
    .EndCustomScan = certvec_end_custom_scan,
    .ReScanCustomScan = certvec_rescan_custom_scan,
    .ExplainCustomScan = certvec_explain_custom_scan,
};

/*
 * Planner Hook A (`UPPERREL_ORDERED`): Declarative `ORDER BY certvec_[hybrid_]score(...) DESC LIMIT k`
 */
static void pg_certvec_create_upper_paths(PlannerInfo* root, UpperRelationKind stage,
                                          RelOptInfo* input_rel, RelOptInfo* output_rel,
                                          void* extra) {
    if (prev_create_upper_paths_hook)
        prev_create_upper_paths_hook(root, stage, input_rel, output_rel, extra);

    if (!g_enable_custom_scan || stage != UPPERREL_ORDERED) return;
    if (!root->parse || !root->parse->sortClause || !root->parse->limitCount || root->parse->limitOffset) return;
    if (list_length(root->parse->sortClause) != 1) return;
    if (!input_rel || !input_rel->cheapest_total_path) return;
    if (root->parse->hasAggs || root->parse->groupClause || root->parse->hasWindowFuncs) return;

    SortGroupClause* sgc = linitial_node(SortGroupClause, root->parse->sortClause);
    if (!is_desc_float8_sortop(sgc->sortop)) return;

    TargetEntry* score_tle = NULL;
    {
        ListCell* tlc;
        foreach(tlc, root->parse->targetList) {
            TargetEntry* cand = lfirst_node(TargetEntry, tlc);
            if (cand->ressortgroupref == sgc->tleSortGroupRef) { score_tle = cand; break; }
        }
    }
    if (!score_tle || !IsA(score_tle->expr, FuncExpr)) return;

    FuncExpr* fexpr = (FuncExpr*)score_tle->expr;
    int cv_mode = classify_certvec_func(fexpr->funcid);
    if (cv_mode != CV_MODE_TOPK && cv_mode != CV_MODE_HYBRID_TOPK) return;
    if (list_length(fexpr->args) < 5) return;

    /* Ensure doc_id (arg 0) AND every non-score output targetList expr exist in child_path->pathtarget,
     * and verify no query/limit argument references a table Var (prevents computed-SELECT & Var-arg crashes!). */
    Path* child_path = input_rel->cheapest_total_path;
    Expr* docid_expr = (Expr*)linitial(fexpr->args);
    bool docid_found = false;
    ListCell* lc;
    foreach(lc, child_path->pathtarget->exprs) {
        if (equal(lfirst(lc), docid_expr)) { docid_found = true; break; }
    }
    if (!docid_found) return;

    /* Reject table Vars in non-doc_id arguments or LIMIT expression */
    {
        int arg_i = 0;
        foreach(lc, fexpr->args) {
            if (arg_i > 0 && contain_var_clause((Node*)lfirst(lc))) return;
            arg_i++;
        }
        if (contain_var_clause(root->parse->limitCount)) return;
    }
    /* Reject computed non-score SELECT expressions not directly produced by child_path */
    foreach(lc, input_rel->reltarget->exprs) {
        Expr* te = (Expr*)lfirst(lc);
        if (equal(te, score_tle->expr)) continue;
        bool found_in_child = false;
        ListCell* clc;
        foreach(clc, child_path->pathtarget->exprs) {
            if (equal(lfirst(clc), te)) { found_in_child = true; break; }
        }
        if (!found_in_child) return;
    }

    double est_k = 10.0;
    if (IsA(root->parse->limitCount, Const)) {
        Const* c = (Const*)root->parse->limitCount;
        if (c->constisnull) return; /* SQL LIMIT NULL means ALL rows — fall back safely! */
        if (c->consttype == INT8OID) {
            int64 v = DatumGetInt64(c->constvalue);
            if (v < 0 || v > INT32_MAX) return;
            est_k = (double)v;
        } else if (c->consttype == INT4OID) {
            int32 v = DatumGetInt32(c->constvalue);
            if (v < 0) return;
            est_k = (double)v;
        }
    }

    CustomPath* cpath = makeNode(CustomPath);
    cpath->path.pathtype = T_CustomScan;
    cpath->path.parent = output_rel;
    cpath->path.pathtarget = input_rel->reltarget;
    cpath->path.param_info = NULL;
    cpath->path.parallel_aware = false;
    cpath->path.parallel_safe = false;
    cpath->path.parallel_workers = 0;
    cpath->path.rows = Min(child_path->rows, est_k);
    cpath->path.pathkeys = root->sort_pathkeys; /* Already sorted DESC by exact score! */
    /* Calibrated analytical filtering + verification cost model propagating child_path->total_cost faithfully! */
    double est_np = Max(1.0, child_path->rows);
    double c1_param = 600.0;
    int c1_arg_idx = (cv_mode == CV_MODE_HYBRID_TOPK) ? 9 : 7;
    if (list_length(fexpr->args) > c1_arg_idx) {
        Node* c1n = (Node*)list_nth(fexpr->args, c1_arg_idx);
        if (IsA(c1n, Const) && !((Const*)c1n)->constisnull && ((Const*)c1n)->consttype == INT4OID)
            c1_param = Max(10.0, (double)DatumGetInt32(((Const*)c1n)->constvalue));
    }
    double child_base_cost = child_path->total_cost;
    /* Strip artificial per-row COST 100000 of scalar certvec_score() from child targetlist if PG added it */
    if (child_base_cost > est_np * 1000.0)
        child_base_cost = Max(1.0, est_np * (cpu_tuple_cost * 2.0 + 0.05));
    double child_stream_cost = child_base_cost + est_np * cpu_tuple_cost;
    double stage_a_cost = Min(est_np * 0.0025, 25000.0 * 0.0025 + 15.0);
    double io_per_cand = (g_tier_mode == PM_TIER_DRAM_T1) ? 0.02 : ((g_tier_mode == PM_TIER_SPLIT_B1B4) ? 0.08 : 0.20);
    double est_c1 = Min(est_np, c1_param);
    double stage_b_cost = est_c1 * io_per_cand;
    cpath->path.startup_cost = child_stream_cost + stage_a_cost + stage_b_cost;
    cpath->path.total_cost = cpath->path.startup_cost + cpu_tuple_cost * cpath->path.rows;
    cpath->flags = 0;
    cpath->custom_paths = list_make1(child_path);
    cpath->custom_private = list_make3(
        makeInteger(cv_mode),
        copyObject(fexpr),
        copyObject(root->parse->limitCount)
    );
    cpath->methods = &certvec_path_methods;

    add_path(output_rel, &cpath->path);
}

/*
 * Planner Hook B (`set_rel_pathlist_hook`): Declarative `WHERE ... AND certvec_score(...) >= :tau`
 */
static void pg_certvec_set_rel_pathlist(PlannerInfo* root, RelOptInfo* rel,
                                        Index rti, RangeTblEntry* rte) {
    if (prev_set_rel_pathlist_hook)
        prev_set_rel_pathlist_hook(root, rel, rti, rte);

    if (!g_enable_custom_scan || !rel || rel->reloptkind != RELOPT_BASEREL) return;
    if (!rel->baserestrictinfo || !rel->pathlist) return;

    FuncExpr* thresh_fexpr = NULL;
    Expr* tau_expr = NULL;
    OpExpr* matched_op = NULL;
    int thresh_mode = CV_MODE_THRESH;

    ListCell* lc;
    foreach(lc, rel->baserestrictinfo) {
        RestrictInfo* rinfo = lfirst_node(RestrictInfo, lc);
        if (!IsA(rinfo->clause, OpExpr)) continue;
        OpExpr* op = (OpExpr*)rinfo->clause;
        if (list_length(op->args) != 2) continue;
        bool swapped = false;
        if (!is_ge_op(op->opno, &swapped)) continue;
        Node* lhs = swapped ? lsecond(op->args) : linitial(op->args);
        Node* rhs = swapped ? linitial(op->args) : lsecond(op->args);
        if (IsA(lhs, FuncExpr)) {
            int fcls = classify_certvec_func(((FuncExpr*)lhs)->funcid);
            if (fcls == CV_MODE_TOPK || fcls == CV_MODE_HYBRID_TOPK) {
                thresh_fexpr = (FuncExpr*)lhs;
                tau_expr = (Expr*)rhs;
                matched_op = op;
                thresh_mode = (fcls == CV_MODE_HYBRID_TOPK) ? CV_MODE_HYBRID_THRESH : CV_MODE_THRESH;
                break;
            }
        }
    }
    if (!thresh_fexpr || !tau_expr) return;
    /* Guard: reject table Vars in tau or non-doc_id arguments (prevents ExecEvalExpr ecxt_scantuple==NULL crash!) */
    if (contain_var_clause((Node*)tau_expr)) return;
    {
        int arg_i = 0;
        foreach(lc, thresh_fexpr->args) {
            if (arg_i > 0 && contain_var_clause((Node*)lfirst(lc))) return;
            arg_i++;
        }
    }

    /* Pick cheapest non-partial, unparameterized base scan path (e.g., IndexScan/BitmapHeapScan/SeqScan) */
    Path* best_child = NULL;
    foreach(lc, rel->pathlist) {
        Path* p = (Path*)lfirst(lc);
        if (p->parallel_workers > 0 || p->param_info != NULL) continue;
        if (!best_child || p->total_cost < best_child->total_cost) best_child = p;
    }
    if (!best_child) return;

    Expr* docid_expr = (Expr*)linitial(thresh_fexpr->args);
    if (!IsA(docid_expr, Var) || (Index)((Var*)docid_expr)->varno != rti) return;

    /* Clone best_child so add_path(rel, &cpath->path) cannot pfree() our child path when dominating it! */
    Path* owned_child = NULL;
    if (IsA(best_child, IndexPath)) {
        IndexPath* cp = (IndexPath*)palloc(sizeof(IndexPath));
        memcpy(cp, best_child, sizeof(IndexPath));
        owned_child = &cp->path;
    } else if (IsA(best_child, BitmapHeapPath)) {
        BitmapHeapPath* cp = (BitmapHeapPath*)palloc(sizeof(BitmapHeapPath));
        memcpy(cp, best_child, sizeof(BitmapHeapPath));
        owned_child = &cp->path;
    } else {
        owned_child = create_seqscan_path(root, rel, NULL, 0);
    }

    /* Calibrated analytical Q-Thresh selectivity & cost model (strip row-by-row COST 100000) */
    double base_scan_cost = Max(1.0, rel->pages * seq_page_cost + rel->tuples * cpu_tuple_cost);
    double est_filtered = Max(1.0, rel->rows / Max(1e-4, g_thresh_selectivity));
    if (rel->tuples > 0 && est_filtered > rel->tuples) est_filtered = rel->tuples;
    double stage_a_det_cost = est_filtered * 0.003;
    double io_per_cand = (g_tier_mode == PM_TIER_DRAM_T1) ? 0.02 : 0.12;
    double est_surv = Max(1.0, est_filtered * g_thresh_selectivity);

    CustomPath* cpath = makeNode(CustomPath);
    cpath->path.pathtype = T_CustomScan;
    cpath->path.parent = rel;
    cpath->path.pathtarget = rel->reltarget;
    cpath->path.param_info = NULL;
    cpath->path.parallel_aware = false;
    cpath->path.parallel_safe = false;
    cpath->path.parallel_workers = 0;
    cpath->path.rows = est_surv;
    cpath->path.pathkeys = NIL;
    cpath->path.startup_cost = base_scan_cost + stage_a_det_cost + est_surv * io_per_cand;
    cpath->path.total_cost = cpath->path.startup_cost + cpu_tuple_cost * cpath->path.rows;
    cpath->flags = 0;
    cpath->custom_paths = list_make1(owned_child);
    cpath->custom_private = list_make4(
        makeInteger(thresh_mode),
        copyObject(thresh_fexpr),
        copyObject(tau_expr),
        copyObject(matched_op)
    );
    cpath->methods = &certvec_path_methods;

    add_path(rel, &cpath->path);
}

/* Strip ONLY the exact matched certvec_[hybrid_]score(...) >= tau predicate from child_plan->qual
 * (NEVER strips a second independent threshold predicate on the same relation! Closes r0-a W5d.) */
static List* strip_certvec_qual(List* quals, OpExpr* matched_op) {
    List* out = NIL;
    ListCell* lc;
    foreach(lc, quals) {
        Expr* q = (Expr*)lfirst(lc);
        if (matched_op && equal(q, matched_op)) continue;
        out = lappend(out, q);
    }
    return out;
}

static Plan* certvec_plan_custom_path(PlannerInfo* root, RelOptInfo* rel, CustomPath* best_path,
                                      List* tlist, List* clauses, List* custom_plans) {
    Plan* child_plan = (Plan*)linitial(custom_plans);
    int cv_mode = intVal(linitial(best_path->custom_private));
    FuncExpr* fexpr = (FuncExpr*)lsecond(best_path->custom_private);
    Expr* limit_or_tau = (Expr*)lthird(best_path->custom_private);
    bool is_thresh_mode = (cv_mode == CV_MODE_THRESH || cv_mode == CV_MODE_HYBRID_THRESH);

    if (is_thresh_mode) {
        OpExpr* matched_op = (list_length(best_path->custom_private) >= 4)
                           ? (OpExpr*)lfourth(best_path->custom_private) : NULL;
        /* Child executes ONLY non-bound relational predicates (preserving any second threshold qual!) */
        child_plan->qual = strip_certvec_qual(child_plan->qual, matched_op);
    }

    /* CRITICAL: Never let child_plan evaluate certvec_[hybrid_]score() row-by-row in its targetlist! */
    {
        ListCell* clc;
        foreach(clc, child_plan->targetlist) {
            TargetEntry* ctle = lfirst_node(TargetEntry, clc);
            if (IsA(ctle->expr, FuncExpr) && equal(ctle->expr, fexpr)) {
                ctle->expr = (Expr*)makeConst(FLOAT8OID, -1, InvalidOid, sizeof(float8),
                                              Float8GetDatum(0.0), false, FLOAT8PASSBYVAL);
            }
        }
    }

    Expr* docid_expr = (Expr*)linitial(fexpr->args);
    int docid_child_attno = find_expr_attno(child_plan->targetlist, docid_expr);
    if (docid_child_attno == 0 && is_thresh_mode) {
        int new_att = list_length(child_plan->targetlist) + 1;
        child_plan->targetlist = lappend(child_plan->targetlist,
                                         makeTargetEntry(copyObject(docid_expr), (AttrNumber)new_att, NULL, false));
        docid_child_attno = new_att;
    }
    if (docid_child_attno == 0)
        ereport(ERROR, (errmsg("CertVecScan: doc_id column not found in child plan targetlist")));

    /* Build custom_scan_tlist with exact output expressions; set_customscan_references()
     * automatically rewrites cscan->scan.plan.targetlist to Var(INDEX_VAR, i) so PG NEVER
     * evaluates certvec_[hybrid_]score() row-by-row while Limit/Join/Agg match tlist cleanly! */
    List* scan_tlist = NIL;
    List* att_map = NIL;
    int score_out_attno = 0;
    int out_idx = 1;
    ListCell* lc;

    foreach(lc, tlist) {
        TargetEntry* tle = lfirst_node(TargetEntry, lc);
        int child_att = 0;
        if (IsA(tle->expr, FuncExpr) && equal(tle->expr, fexpr)) {
            child_att = -1; /* Filled directly by CertVecScan with exact FP64 score */
            score_out_attno = out_idx;
        } else {
            child_att = find_expr_attno(child_plan->targetlist, tle->expr);
            if (child_att == 0)
                ereport(ERROR, (errmsg("CertVecScan: output column %d not found in child targetlist", out_idx)));
        }

        TargetEntry* stle = makeTargetEntry(copyObject(tle->expr), (AttrNumber)out_idx,
                                            tle->resname ? pstrdup(tle->resname) : NULL, false);
        scan_tlist = lappend(scan_tlist, stle);
        att_map = lappend_int(att_map, child_att);
        out_idx++;
    }

    /* Pack query arguments (skipping arg 0 = doc_id) + limit_or_tau into custom_exprs so setrefs/Params work! */
    List* cexprs = NIL;
    int arg_i = 0;
    foreach(lc, fexpr->args) {
        if (arg_i > 0) cexprs = lappend(cexprs, copyObject(lfirst(lc)));
        arg_i++;
    }
    cexprs = lappend(cexprs, copyObject(limit_or_tau));

    CustomScan* cscan = makeNode(CustomScan);
    cscan->scan.scanrelid = 0;
    cscan->scan.plan.targetlist = tlist;
    cscan->scan.plan.qual = NIL; /* All predicates enforced by child_plan + CertVecScan 0-FP verification */
    cscan->flags = best_path->flags;
    cscan->custom_plans = list_make1(child_plan);
    cscan->custom_exprs = cexprs;
    cscan->custom_scan_tlist = scan_tlist;
    cscan->custom_relids = rel->relids ? bms_copy(rel->relids) : NULL;
    cscan->custom_private = list_make4(
        makeInteger(cv_mode),
        makeInteger(docid_child_attno),
        makeInteger(score_out_attno),
        att_map
    );
    cscan->methods = &certvec_scan_methods;
    return &cscan->scan.plan;
}

static Node* certvec_create_scan_state(CustomScan* cscan) {
    CertVecScanState* st = (CertVecScanState*)newNode(sizeof(CertVecScanState), T_CustomScanState);
    st->css.methods = &certvec_exec_methods;
    return (Node*)st;
}

static void certvec_begin_custom_scan(CustomScanState* node, EState* estate, int eflags) {
    CertVecScanState* st = (CertVecScanState*)node;
    CustomScan* cscan = (CustomScan*)node->ss.ps.plan;

    st->cv_mode = intVal(linitial(cscan->custom_private));
    st->docid_child_attno = intVal(lsecond(cscan->custom_private));
    st->score_out_attno = intVal(lthird(cscan->custom_private));
    List* att_map = (List*)lfourth(cscan->custom_private);

    st->n_out_cols = list_length(att_map);
    st->out_to_child_attno = (int*)palloc(sizeof(int) * (size_t)st->n_out_cols);
    st->need_child_tuples = false;
    int idx = 0;
    ListCell* lc;
    foreach(lc, att_map) {
        int catt = lfirst_int(lc);
        st->out_to_child_attno[idx] = catt;
        if (catt > 0 && catt != st->docid_child_attno)
            st->need_child_tuples = true;
        idx++;
    }

    Plan* child_plan = (Plan*)linitial(cscan->custom_plans);
    PlanState* child_ps = ExecInitNode(child_plan, estate, eflags);
    node->custom_ps = list_make1(child_ps);

    /* Compile expression states for all query args + trailing limit_or_tau */
    int n_exprs = list_length(cscan->custom_exprs);
    st->arg_expr_states = NIL;
    int ei = 0;
    foreach(lc, cscan->custom_exprs) {
        ExprState* es = ExecInitExpr((Expr*)lfirst(lc), &node->ss.ps);
        if (ei < n_exprs - 1)
            st->arg_expr_states = lappend(st->arg_expr_states, es);
        else
            st->limit_or_tau_state = es;
        ei++;
    }

    st->executed = false;
    st->hits = NULL;
    st->hit_count = 0;
    st->hit_pos = 0;
    st->emitted_rows = 0;
    st->cur_dup_node = NULL;
    st->cur_dup_rem = 0;
    st->has_duplicates = false;
    st->child_tuples = NULL;
    st->child_tmp_slot = NULL;
    memset(&st->last_stats, 0, sizeof(st->last_stats));
    st->last_tier_mode = g_tier_mode;
    st->last_k = 10;
    st->last_tau = 0.0;
}

static Datum eval_nth_arg(List* states, int idx, ExprContext* ectx, bool* isnull) {
    if (idx >= list_length(states)) { *isnull = true; return (Datum)0; }
    ExprState* es = (ExprState*)list_nth(states, idx);
    return ExecEvalExpr(es, ectx, isnull);
}

static void certvec_run_once(CertVecScanState* st) {
    PlanState* child_ps = (PlanState*)linitial(st->css.custom_ps);
    ExprContext* ectx = st->css.ss.ps.ps_ExprContext;
    st->executed = true;

    /* Always track child tuple multiplicity (and minimal tuples when non-doc_id cols are projected)
     * so 1-to-N duplicate-producing JOINs preserve exact SQL multiset semantics! */
    if (st->need_child_tuples) {
        TupleDesc cdesc = ExecGetResultType(child_ps);
        st->child_tmp_slot = MakeSingleTupleTableSlot(cdesc, &TTSOpsMinimalTuple);
    }
    {
        HASHCTL hctl;
        memset(&hctl, 0, sizeof(hctl));
        hctl.keysize = sizeof(int32);
        hctl.entrysize = sizeof(ChildTupleEntry);
        hctl.hcxt = CurrentMemoryContext;
        st->child_tuples = hash_create("CertVecChildTuples", 16384, &hctl,
                                       HASH_ELEM | HASH_BLOBS | HASH_CONTEXT);
    }

    /* 1. Stream MVCC-visible filtered doc_ids directly from PostgreSQL child plan into CRoaring! */
    roaring_bitmap_t* bm = roaring_bitmap_create();
    uint64_t total_child_rows = 0;
    for (;;) {
        TupleTableSlot* cslot = ExecProcNode(child_ps);
        if (TupIsNull(cslot)) break;
        bool isnull = false;
        Datum d_id = slot_getattr(cslot, st->docid_child_attno, &isnull);
        if (isnull) continue;
        int32 doc_id = DatumGetInt32(d_id);
        if (doc_id < 0) continue;
        total_child_rows++;
        roaring_bitmap_add(bm, (uint32_t)doc_id);
        bool found = false;
        ChildTupleEntry* ent = (ChildTupleEntry*)hash_search(st->child_tuples, &doc_id, HASH_ENTER, &found);
        if (!found) {
            ent->dup_count = 0;
            ent->head = NULL;
            ent->tail = NULL;
        } else {
            st->has_duplicates = true;
        }
        ent->dup_count++;
        if (st->need_child_tuples) {
            ChildTupleNode* nd = (ChildTupleNode*)palloc(sizeof(ChildTupleNode));
            nd->tuple = ExecCopySlotMinimalTuple(cslot);
            nd->next = NULL;
            if (!ent->tail) { ent->head = ent->tail = nd; }
            else { ent->tail->next = nd; ent->tail = nd; }
        }
    }
    (void)total_child_rows;

    /* Native C empty-predicate guard: 0 matching rows => 0 rows returned (NEVER falls back to unfiltered!) */
    uint64_t n_valid = roaring_bitmap_get_cardinality(bm);
    if (n_valid == 0) {
        roaring_bitmap_free(bm);
        st->hit_count = 0;
        st->hit_pos = 0;
        return;
    }
    roaring_bitmap_run_optimize(bm);

    pm_bitmap_view_t bmv;
    bmv.kind = PM_BM_ROARING_PTR;
    bmv.data = bm;
    bmv.len = 0;

    /* 2. Evaluate query arguments (supporting BOTH SQL literals and prepared-statement Params $1/$2!) */
    bool isnull = false;
    char* index_dir = NULL;
    char* sidecar_dir = NULL;
    bytea* qbytes = NULL;
    int32 L = 1, nprobe = 16, c1_pool = 600;
    double delta = 0.05;
    pm_aux_scores_t aux;
    memset(&aux, 0, sizeof(aux));
    uint32_t* fids = NULL;
    pm_set_op_t* sops = NULL;
    uint32_t* rvals = NULL;
    float* wts = NULL;

    bool is_hybrid = (st->cv_mode == CV_MODE_HYBRID_TOPK || st->cv_mode == CV_MODE_HYBRID_THRESH);
    bool is_thresh = (st->cv_mode == CV_MODE_THRESH || st->cv_mode == CV_MODE_HYBRID_THRESH);
    bytea* aux_b_raw = NULL;
    float4 w0_raw = 0.0f;

    if (is_hybrid) {
        /* args (after doc_id): 0:aux_pairs, 1:w0, 2:index_dir, 3:sidecar_dir, 4:qbytes, 5:L, 6:delta, 7:nprobe, 8:c1_pool, 9..12:arrays */
        Datum d_aux = eval_nth_arg(st->arg_expr_states, 0, ectx, &isnull);
        bool w0_null = false;
        Datum d_w0 = eval_nth_arg(st->arg_expr_states, 1, ectx, &w0_null);
        w0_raw = w0_null ? 0.0f : DatumGetFloat4(d_w0);
        if (!isnull) { aux_b_raw = DatumGetByteaPP(d_aux); parse_aux_bytea(aux_b_raw, w0_raw, &aux); }

        Datum d_idx = eval_nth_arg(st->arg_expr_states, 2, ectx, &isnull);
        if (isnull) { roaring_bitmap_free(bm); st->hit_count = 0; return; }
        index_dir = text_to_cstring(DatumGetTextPP(d_idx));
        Datum d_sc = eval_nth_arg(st->arg_expr_states, 3, ectx, &isnull);
        sidecar_dir = isnull ? NULL : text_to_cstring(DatumGetTextPP(d_sc));
        Datum d_qb = eval_nth_arg(st->arg_expr_states, 4, ectx, &isnull);
        if (isnull) { roaring_bitmap_free(bm); st->hit_count = 0; return; }
        qbytes = DatumGetByteaPP(d_qb);
        Datum d_L = eval_nth_arg(st->arg_expr_states, 5, ectx, &isnull);
        if (isnull) { roaring_bitmap_free(bm); st->hit_count = 0; return; }
        L = DatumGetInt32(d_L);
        if (L <= 0) { roaring_bitmap_free(bm); st->hit_count = 0; return; }
        Datum d_del = eval_nth_arg(st->arg_expr_states, 6, ectx, &isnull);
        if (!isnull) delta = DatumGetFloat8(d_del);
        Datum d_np = eval_nth_arg(st->arg_expr_states, 7, ectx, &isnull);
        if (!isnull) nprobe = DatumGetInt32(d_np);
        Datum d_c1 = eval_nth_arg(st->arg_expr_states, 8, ectx, &isnull);
        if (!isnull) c1_pool = DatumGetInt32(d_c1);

        Datum d_fi = eval_nth_arg(st->arg_expr_states, 9, ectx, &isnull);
        if (!isnull) fids = unpack_int4_array(DatumGetArrayTypeP(d_fi), L);
        Datum d_so = eval_nth_arg(st->arg_expr_states, 10, ectx, &isnull);
        if (!isnull) sops = unpack_setop_array(DatumGetArrayTypeP(d_so), L);
        Datum d_rv = eval_nth_arg(st->arg_expr_states, 11, ectx, &isnull);
        if (!isnull) rvals = unpack_int4_array(DatumGetArrayTypeP(d_rv), L);
        Datum d_wt = eval_nth_arg(st->arg_expr_states, 12, ectx, &isnull);
        if (!isnull) wts = unpack_float4_array(DatumGetArrayTypeP(d_wt), L);
    } else {
        /* args (after doc_id): 0:index_dir, 1:sidecar_dir, 2:qbytes, 3:L, 4:delta, 5:nprobe, 6:c1_pool */
        Datum d_idx = eval_nth_arg(st->arg_expr_states, 0, ectx, &isnull);
        if (isnull) { roaring_bitmap_free(bm); st->hit_count = 0; return; }
        index_dir = text_to_cstring(DatumGetTextPP(d_idx));
        Datum d_sc = eval_nth_arg(st->arg_expr_states, 1, ectx, &isnull);
        sidecar_dir = isnull ? NULL : text_to_cstring(DatumGetTextPP(d_sc));
        Datum d_qb = eval_nth_arg(st->arg_expr_states, 2, ectx, &isnull);
        if (isnull) { roaring_bitmap_free(bm); st->hit_count = 0; return; }
        qbytes = DatumGetByteaPP(d_qb);
        Datum d_L = eval_nth_arg(st->arg_expr_states, 3, ectx, &isnull);
        if (isnull) { roaring_bitmap_free(bm); st->hit_count = 0; return; }
        L = DatumGetInt32(d_L);
        if (L <= 0) { roaring_bitmap_free(bm); st->hit_count = 0; return; }
        Datum d_del = eval_nth_arg(st->arg_expr_states, 4, ectx, &isnull);
        if (!isnull) delta = DatumGetFloat8(d_del);
        Datum d_np = eval_nth_arg(st->arg_expr_states, 5, ectx, &isnull);
        if (!isnull) nprobe = DatumGetInt32(d_np);
        Datum d_c1 = eval_nth_arg(st->arg_expr_states, 6, ectx, &isnull);
        if (!isnull) c1_pool = DatumGetInt32(d_c1);
    }

    pm_handle_t* h = get_or_open_index(index_dir, sidecar_dir);
    validate_qbytes_len(h, L, fids, qbytes);
    pm_index_info_t iinfo;
    pm_get_info(h, &iinfo);
    st->last_tier_mode = iinfo.active_tier_mode;

    pm_query_spec_t qs;
    memset(&qs, 0, sizeof(qs));
    qs.L = (uint32_t)L;
    qs.q_vecs = (const float*)VARDATA_ANY(qbytes);
    qs.field_ids = fids; qs.set_ops = sops; qs.r_vals = rvals; qs.weights = wts;
    qs.agg_kind = PM_AGG_WSUM;
    qs.delta = delta;
    qs.split_lambda = 0.2;
    qs.nprobe = (uint32_t)nprobe;
    qs.c1_pool = (uint32_t)c1_pool;

    if (is_thresh) {
        Datum d_tau = ExecEvalExpr(st->limit_or_tau_state, ectx, &isnull);
        if (isnull) { roaring_bitmap_free(bm); st->hit_count = 0; return; }
        double tau = DatumGetFloat8(d_tau);
        st->last_tau = tau;
        qs.mode = PM_MODE_THRESHOLD;
        qs.tau = tau;
        qs.force_path1 = 1; /* Global unconditional 0-FP + >= 1-delta recall */

        ThreshVec tv;
        tv.cap = 256;
        tv.count = 0;
        tv.hits = (pm_hit_t*)palloc(sizeof(pm_hit_t) * tv.cap);
        uint32_t out_cnt = 0;
        int rc = pm_execute_query(h, &bmv, (aux.kind != PM_AUX_NONE) ? &aux : NULL,
                                  &qs, NULL, &out_cnt, thresh_collect_cb, &tv, &st->last_stats);
        roaring_bitmap_free(bm);
        if (rc != 0) {
            if (fids) pfree(fids);
            if (sops) pfree(sops);
            if (rvals) pfree(rvals);
            if (wts) pfree(wts);
            ereport(ERROR, (errmsg("CertVecScan Q-Thresh failed rc=%d", rc)));
        }

        g_backend_queries++;
        g_backend_nvme_bytes += st->last_stats.nvme_bytes_read;
        g_backend_nvme_b4_bytes += st->last_stats.nvme_b4_bytes;
        g_backend_nvme_t2_bytes += st->last_stats.nvme_t2_bytes;

        st->hits = tv.hits;
        st->hit_count = tv.count;
        st->hit_pos = 0;

        /* Cache exact scores namespaced by FULL query signature (incl. w0, aux, fids, sops, rvals, wts) for downstream AVG()! */
        uint64 qh = hash_thresh_key(index_dir, sidecar_dir, is_hybrid ? 1 : 0,
                                    VARDATA_ANY(qbytes), (size_t)VARSIZE_ANY_EXHDR(qbytes),
                                    w0_raw, aux_b_raw ? VARDATA_ANY(aux_b_raw) : NULL,
                                    aux_b_raw ? (size_t)VARSIZE_ANY_EXHDR(aux_b_raw) : 0,
                                    L, fids, sops, rvals, wts);
        if (fids) pfree(fids);
        if (sops) pfree(sops);
        if (rvals) pfree(rvals);
        if (wts) pfree(wts);
        reset_last_thresh_cache(qh, tv.count);
        for (uint32_t i = 0; i < tv.count; ++i) {
            int32 key = (int32)tv.hits[i].rid;
            bool found = false;
            ThreshScoreEntry* e = (ThreshScoreEntry*)hash_search(g_last_thresh_scores, &key, HASH_ENTER, &found);
            e->score = tv.hits[i].score;
        }
    } else {
        Datum d_lim = ExecEvalExpr(st->limit_or_tau_state, ectx, &isnull);
        int32 k = 10;
        if (!isnull) {
            Oid ltype = exprType((Node*)llast(((CustomScan*)st->css.ss.ps.plan)->custom_exprs));
            k = (ltype == INT8OID) ? (int32)DatumGetInt64(d_lim) : DatumGetInt32(d_lim);
        }
        if (k <= 0) { roaring_bitmap_free(bm); st->hit_count = 0; return; }
        st->last_k = k;
        qs.mode = PM_MODE_TOPK;
        qs.k = (uint32_t)k;

        st->hits = (pm_hit_t*)palloc0(sizeof(pm_hit_t) * (size_t)k);
        uint32_t out_cnt = (uint32_t)k;
        int rc = pm_execute_query(h, &bmv, (aux.kind != PM_AUX_NONE) ? &aux : NULL,
                                  &qs, st->hits, &out_cnt, NULL, NULL, &st->last_stats);
        roaring_bitmap_free(bm);
        if (fids) pfree(fids);
        if (sops) pfree(sops);
        if (rvals) pfree(rvals);
        if (wts) pfree(wts);
        if (rc != 0) ereport(ERROR, (errmsg("CertVecScan Q-TopK failed rc=%d", rc)));

        g_backend_queries++;
        g_backend_nvme_bytes += st->last_stats.nvme_bytes_read;
        g_backend_nvme_b4_bytes += st->last_stats.nvme_b4_bytes;
        g_backend_nvme_t2_bytes += st->last_stats.nvme_t2_bytes;

        st->hit_count = out_cnt;
        st->hit_pos = 0;
    }
}

static TupleTableSlot* certvec_exec_custom_scan(CustomScanState* node) {
    CertVecScanState* st = (CertVecScanState*)node;
    if (!st->executed) certvec_run_once(st);

    if (st->cv_mode != CV_MODE_THRESH && st->cv_mode != CV_MODE_HYBRID_THRESH && st->emitted_rows >= (uint32_t)st->last_k) return NULL;

    /* Advance to next duplicate child tuple or next distinct entity hit */
    pm_hit_t hit;
    TupleTableSlot* cslot = NULL;
    for (;;) {
        if (st->cur_dup_rem > 0) {
            hit = st->hits[st->hit_pos - 1];
            st->cur_dup_rem--;
            if (st->need_child_tuples && st->cur_dup_node) {
                ExecStoreMinimalTuple(st->cur_dup_node->tuple, st->child_tmp_slot, false);
                cslot = st->child_tmp_slot;
                st->cur_dup_node = st->cur_dup_node->next;
            }
            break;
        }
        if (st->hit_pos >= st->hit_count) return NULL;
        hit = st->hits[st->hit_pos++];
        uint32_t mult = 1;
        ChildTupleNode* first_nd = NULL;
        if (st->child_tuples) {
            int32 key = (int32)hit.rid;
            bool found = false;
            ChildTupleEntry* ent = (ChildTupleEntry*)hash_search(st->child_tuples, &key, HASH_FIND, &found);
            if (found) {
                mult = ent->dup_count;
                first_nd = ent->head;
            }
        }
        if (mult == 0) continue;
        st->cur_dup_rem = mult - 1;
        if (st->need_child_tuples && first_nd) {
            ExecStoreMinimalTuple(first_nd->tuple, st->child_tmp_slot, false);
            cslot = st->child_tmp_slot;
            st->cur_dup_node = first_nd->next;
        } else {
            st->cur_dup_node = NULL;
        }
        break;
    }

    TupleTableSlot* slot = node->ss.ss_ScanTupleSlot;
    ExecClearTuple(slot);
    for (int i = 0; i < st->n_out_cols; ++i) {
        int catt = st->out_to_child_attno[i];
        if (catt == -1) {
            slot->tts_values[i] = Float8GetDatum(hit.score);
            slot->tts_isnull[i] = false;
        } else if (catt == st->docid_child_attno) {
            slot->tts_values[i] = Int32GetDatum((int32)hit.rid);
            slot->tts_isnull[i] = false;
        } else if (cslot) {
            bool isnull = false;
            slot->tts_values[i] = slot_getattr(cslot, catt, &isnull);
            slot->tts_isnull[i] = isnull;
        } else {
            slot->tts_isnull[i] = true;
        }
    }
    ExecStoreVirtualTuple(slot);
    st->emitted_rows++;
    return slot;
}

static void certvec_end_custom_scan(CustomScanState* node) {
    CertVecScanState* st = (CertVecScanState*)node;
    if (node->custom_ps) ExecEndNode((PlanState*)linitial(node->custom_ps));
    if (st->child_tmp_slot) ExecDropSingleTupleTableSlot(st->child_tmp_slot);
    if (st->child_tuples) { hash_destroy(st->child_tuples); st->child_tuples = NULL; }
}

static void certvec_rescan_custom_scan(CustomScanState* node) {
    CertVecScanState* st = (CertVecScanState*)node;
    st->executed = false;
    st->hit_pos = 0;
    st->hit_count = 0;
    st->emitted_rows = 0;
    st->cur_dup_node = NULL;
    st->cur_dup_rem = 0;
    st->has_duplicates = false;
    if (st->hits) { pfree(st->hits); st->hits = NULL; }
    if (st->child_tmp_slot) { ExecDropSingleTupleTableSlot(st->child_tmp_slot); st->child_tmp_slot = NULL; }
    if (st->child_tuples) {
        HASH_SEQ_STATUS hseq;
        ChildTupleEntry* ent;
        hash_seq_init(&hseq, st->child_tuples);
        while ((ent = (ChildTupleEntry*)hash_seq_search(&hseq)) != NULL) {
            ChildTupleNode* nd = ent->head;
            while (nd) {
                ChildTupleNode* nxt = nd->next;
                if (nd->tuple) pfree(nd->tuple);
                pfree(nd);
                nd = nxt;
            }
        }
        hash_destroy(st->child_tuples);
        st->child_tuples = NULL;
    }
    if (node->custom_ps) ExecReScan((PlanState*)linitial(node->custom_ps));
}

static void certvec_explain_custom_scan(CustomScanState* node, List* ancestors, ExplainState* es) {
    CertVecScanState* st = (CertVecScanState*)node;
    const char* mname = (st->cv_mode == CV_MODE_HYBRID_THRESH) ? "Q-Thresh Hybrid (W3+W4, 0-FP)"
                      : (st->cv_mode == CV_MODE_THRESH ? "Q-Thresh (0-FP certified)"
                      : (st->cv_mode == CV_MODE_HYBRID_TOPK ? "Q-TopK Hybrid (W3)" : "Q-TopK"));
    const char* tname = (st->last_tier_mode == PM_TIER_DRAM_T1) ? "DRAM"
                      : (st->last_tier_mode == PM_TIER_SPLIT_B1B4 ? "Split" : "NVMe");
    char buf[256];
    if (es->analyze && st->executed) {
        const char* pname = (st->last_stats.path_used == 1) ? "Scan-Path"
                          : (st->last_stats.path_used == 31 ? "KL-Fallback" : "Probe-Path");
        double prn = (st->last_stats.c1_evaluated > 0)
            ? (100.0 * (1.0 - (double)st->last_stats.tier2_fetched / (double)st->last_stats.c1_evaluated))
            : 0.0;
        snprintf(buf, sizeof(buf),
                 "%s, tier=%s, path=%s, N_P=%llu, C1=%llu, T2_fetched=%llu (%.1f%% pruned), NVMe=%.1f KB",
                 mname, tname, pname,
                 (unsigned long long)st->last_stats.valid_filtered_docs,
                 (unsigned long long)st->last_stats.c1_evaluated,
                 (unsigned long long)st->last_stats.tier2_fetched,
                 prn, st->last_stats.nvme_bytes_read / 1024.0);
    } else {
        snprintf(buf, sizeof(buf), "%s, tier=%s, ABI=libpm_certvec.so (shared S3-FIFO + mmap)", mname, tname);
    }
    ExplainPropertyText("CertVec Execution", buf, es);
}

/* ============================================================================
 * 4. Explicit Set-Returning Functions (Empty-Bitmap Guarded!)
 * ============================================================================ */
static void emit_hits_to_tuplestore(FunctionCallInfo fcinfo, const pm_hit_t* hits, uint32_t count) {
    ReturnSetInfo* rsinfo = (ReturnSetInfo*)fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate* tupstore;
    MemoryContext per_query_ctx;
    MemoryContext old_ctx;

    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
        ereport(ERROR, (errmsg("set-valued function called in context that cannot accept a set")));
    if (!(rsinfo->allowedModes & SFRM_Materialize))
        ereport(ERROR, (errmsg("materialize mode required")));

    per_query_ctx = rsinfo->econtext->ecxt_per_query_memory;
    old_ctx = MemoryContextSwitchTo(per_query_ctx);
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
        ereport(ERROR, (errmsg("return type must be a row type (doc_id int4, score float8)")));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;
    MemoryContextSwitchTo(old_ctx);

    for (uint32_t i = 0; i < count; ++i) {
        Datum vals[2];
        bool  nulls[2] = {false, false};
        vals[0] = Int32GetDatum((int32)hits[i].rid);
        vals[1] = Float8GetDatum(hits[i].score);
        tuplestore_putvalues(tupstore, tupdesc, vals, nulls);
    }
}

PG_FUNCTION_INFO_V1(pm_certvec_hybrid_topk);
Datum pm_certvec_hybrid_topk(PG_FUNCTION_ARGS) {
    if (PG_ARGISNULL(0) || PG_ARGISNULL(5) || PG_ARGISNULL(6) || PG_ARGISNULL(7)) {
        emit_hits_to_tuplestore(fcinfo, NULL, 0);
        PG_RETURN_NULL();
    }
    char* index_dir = text_to_cstring(PG_GETARG_TEXT_PP(0));
    char* sidecar_dir = PG_ARGISNULL(1) ? NULL : text_to_cstring(PG_GETARG_TEXT_PP(1));
    pm_handle_t* h = get_or_open_index(index_dir, sidecar_dir);

    roaring_bitmap_t* bm = NULL;
    pm_bitmap_view_t bm_view;
    memset(&bm_view, 0, sizeof(bm_view));
    if (!PG_ARGISNULL(2)) {
        bytea* b = PG_GETARG_BYTEA_PP(2);
        bm = roaring_bitmap_portable_deserialize_safe(VARDATA_ANY(b), VARSIZE_ANY_EXHDR(b));
        if (!bm) ereport(ERROR, (errmsg("pg_certvec: invalid roaring bitmap")));
        if (roaring_bitmap_get_cardinality(bm) == 0) {
            roaring_bitmap_free(bm);
            emit_hits_to_tuplestore(fcinfo, NULL, 0);
            PG_RETURN_NULL();
        }
        bm_view.kind = PM_BM_ROARING_PTR;
        bm_view.data = bm;
    } else {
        bm_view.kind = PM_BM_NONE;
    }

    pm_aux_scores_t aux;
    memset(&aux, 0, sizeof(aux));
    if (!PG_ARGISNULL(3))
        parse_aux_bytea(PG_GETARG_BYTEA_PP(3), PG_ARGISNULL(4) ? 0.0f : PG_GETARG_FLOAT4(4), &aux);

    bytea* qbytes = PG_GETARG_BYTEA_PP(5);
    int32  L = PG_GETARG_INT32(6);
    int32  k = PG_GETARG_INT32(7);
    if (k <= 0 || L <= 0) {
        if (bm) roaring_bitmap_free(bm);
        emit_hits_to_tuplestore(fcinfo, NULL, 0);
        PG_RETURN_NULL();
    }
    double delta = PG_ARGISNULL(8) ? 1e-4 : PG_GETARG_FLOAT8(8);
    int32  nprobe = (PG_NARGS() > 9 && !PG_ARGISNULL(9)) ? PG_GETARG_INT32(9) : 16;
    int32  c1_pool = (PG_NARGS() > 10 && !PG_ARGISNULL(10)) ? PG_GETARG_INT32(10) : 600;

    uint32_t* fids_arr = (PG_NARGS() > 11 && !PG_ARGISNULL(11)) ? unpack_int4_array(PG_GETARG_ARRAYTYPE_P(11), L) : NULL;
    validate_qbytes_len(h, L, fids_arr, qbytes);
    pm_set_op_t* sops_arr = (PG_NARGS() > 12 && !PG_ARGISNULL(12)) ? unpack_setop_array(PG_GETARG_ARRAYTYPE_P(12), L) : NULL;
    uint32_t* rvals_arr = (PG_NARGS() > 13 && !PG_ARGISNULL(13)) ? unpack_int4_array(PG_GETARG_ARRAYTYPE_P(13), L) : NULL;
    float* wts_arr = (PG_NARGS() > 14 && !PG_ARGISNULL(14)) ? unpack_float4_array(PG_GETARG_ARRAYTYPE_P(14), L) : NULL;

    pm_query_spec_t qspec;
    memset(&qspec, 0, sizeof(qspec));
    qspec.L = (uint32_t)L;
    qspec.q_vecs = (const float*)VARDATA_ANY(qbytes);
    qspec.field_ids = fids_arr; qspec.set_ops = sops_arr;
    qspec.r_vals = rvals_arr;   qspec.weights = wts_arr;
    qspec.agg_kind = PM_AGG_WSUM; qspec.mode = PM_MODE_TOPK;
    qspec.k = (uint32_t)k; qspec.delta = delta; qspec.split_lambda = 0.2;
    qspec.nprobe = (uint32_t)nprobe; qspec.c1_pool = (uint32_t)c1_pool;

    pm_hit_t* hits = (pm_hit_t*)palloc0(sizeof(pm_hit_t) * (size_t)k);
    uint32_t out_cnt = (uint32_t)k;
    pm_query_stats_t st;
    int rc = pm_execute_query(h, &bm_view, &aux, &qspec, hits, &out_cnt, NULL, NULL, &st);
    if (bm) roaring_bitmap_free(bm);
    if (fids_arr) pfree(fids_arr);
    if (sops_arr) pfree(sops_arr);
    if (rvals_arr) pfree(rvals_arr);
    if (wts_arr) pfree(wts_arr);
    if (rc != 0) ereport(ERROR, (errmsg("pg_certvec_hybrid_topk failed with rc=%d", rc)));
    g_backend_queries++;
    g_backend_nvme_bytes += st.nvme_bytes_read;
    g_backend_nvme_b4_bytes += st.nvme_b4_bytes;
    g_backend_nvme_t2_bytes += st.nvme_t2_bytes;

    emit_hits_to_tuplestore(fcinfo, hits, out_cnt);
    pfree(hits);
    PG_RETURN_NULL();
}

PG_FUNCTION_INFO_V1(pm_certvec_topk);
Datum pm_certvec_topk(PG_FUNCTION_ARGS) {
    if (PG_ARGISNULL(0) || PG_ARGISNULL(3) || PG_ARGISNULL(4) || PG_ARGISNULL(5)) {
        emit_hits_to_tuplestore(fcinfo, NULL, 0);
        PG_RETURN_NULL();
    }
    char* index_dir = text_to_cstring(PG_GETARG_TEXT_PP(0));
    char* sidecar_dir = PG_ARGISNULL(1) ? NULL : text_to_cstring(PG_GETARG_TEXT_PP(1));
    pm_handle_t* h = get_or_open_index(index_dir, sidecar_dir);

    roaring_bitmap_t* bm = NULL;
    pm_bitmap_view_t bm_view;
    memset(&bm_view, 0, sizeof(bm_view));
    if (!PG_ARGISNULL(2)) {
        bytea* b = PG_GETARG_BYTEA_PP(2);
        bm = roaring_bitmap_portable_deserialize_safe(VARDATA_ANY(b), VARSIZE_ANY_EXHDR(b));
        if (!bm) ereport(ERROR, (errmsg("pg_certvec: invalid serialized roaring bitmap")));
        if (roaring_bitmap_get_cardinality(bm) == 0) {
            roaring_bitmap_free(bm);
            emit_hits_to_tuplestore(fcinfo, NULL, 0);
            PG_RETURN_NULL();
        }
        bm_view.kind = PM_BM_ROARING_PTR;
        bm_view.data = bm;
    } else {
        bm_view.kind = PM_BM_NONE;
    }

    bytea* qbytes = PG_GETARG_BYTEA_PP(3);
    int32  L = PG_GETARG_INT32(4);
    int32  k = PG_GETARG_INT32(5);
    if (k <= 0 || L <= 0) {
        if (bm) roaring_bitmap_free(bm);
        emit_hits_to_tuplestore(fcinfo, NULL, 0);
        PG_RETURN_NULL();
    }
    validate_qbytes_len(h, L, NULL, qbytes);
    double delta = PG_ARGISNULL(6) ? 1e-4 : PG_GETARG_FLOAT8(6);
    int32  nprobe = PG_ARGISNULL(7) ? 16 : PG_GETARG_INT32(7);
    int32  c1_pool = PG_ARGISNULL(8) ? 600 : PG_GETARG_INT32(8);

    pm_query_spec_t qspec;
    memset(&qspec, 0, sizeof(qspec));
    qspec.L = (uint32_t)L;
    qspec.q_vecs = (const float*)VARDATA_ANY(qbytes);
    qspec.agg_kind = PM_AGG_WSUM; qspec.mode = PM_MODE_TOPK;
    qspec.k = (uint32_t)k; qspec.delta = delta; qspec.split_lambda = 0.2;
    qspec.nprobe = (uint32_t)nprobe; qspec.c1_pool = (uint32_t)c1_pool;

    pm_hit_t* hits = (pm_hit_t*)palloc0(sizeof(pm_hit_t) * (size_t)k);
    uint32_t out_cnt = (uint32_t)k;
    pm_query_stats_t st;
    int rc = pm_execute_query(h, &bm_view, NULL, &qspec, hits, &out_cnt, NULL, NULL, &st);
    if (bm) roaring_bitmap_free(bm);
    if (rc != 0) ereport(ERROR, (errmsg("pg_certvec_topk failed with rc=%d", rc)));
    g_backend_queries++;
    g_backend_nvme_bytes += st.nvme_bytes_read;
    g_backend_nvme_b4_bytes += st.nvme_b4_bytes;
    g_backend_nvme_t2_bytes += st.nvme_t2_bytes;

    emit_hits_to_tuplestore(fcinfo, hits, out_cnt);
    pfree(hits);
    PG_RETURN_NULL();
}

PG_FUNCTION_INFO_V1(pm_certvec_thresh);
Datum pm_certvec_thresh(PG_FUNCTION_ARGS) {
    if (PG_ARGISNULL(0) || PG_ARGISNULL(3) || PG_ARGISNULL(4) || PG_ARGISNULL(5)) {
        emit_hits_to_tuplestore(fcinfo, NULL, 0);
        PG_RETURN_NULL();
    }
    char* index_dir = text_to_cstring(PG_GETARG_TEXT_PP(0));
    char* sidecar_dir = PG_ARGISNULL(1) ? NULL : text_to_cstring(PG_GETARG_TEXT_PP(1));
    pm_handle_t* h = get_or_open_index(index_dir, sidecar_dir);

    roaring_bitmap_t* bm = NULL;
    pm_bitmap_view_t bm_view;
    memset(&bm_view, 0, sizeof(bm_view));
    if (!PG_ARGISNULL(2)) {
        bytea* b = PG_GETARG_BYTEA_PP(2);
        bm = roaring_bitmap_portable_deserialize_safe(VARDATA_ANY(b), VARSIZE_ANY_EXHDR(b));
        if (!bm) ereport(ERROR, (errmsg("pg_certvec: invalid serialized roaring bitmap")));
        if (roaring_bitmap_get_cardinality(bm) == 0) {
            roaring_bitmap_free(bm);
            emit_hits_to_tuplestore(fcinfo, NULL, 0);
            PG_RETURN_NULL();
        }
        bm_view.kind = PM_BM_ROARING_PTR;
        bm_view.data = bm;
    } else {
        bm_view.kind = PM_BM_NONE;
    }

    bytea* qbytes = PG_GETARG_BYTEA_PP(3);
    int32  L = PG_GETARG_INT32(4);
    double tau = PG_GETARG_FLOAT8(5);
    double delta = PG_ARGISNULL(6) ? 1e-4 : PG_GETARG_FLOAT8(6);
    int32  nprobe = PG_ARGISNULL(7) ? 16 : PG_GETARG_INT32(7);

    pm_query_spec_t qspec;
    memset(&qspec, 0, sizeof(qspec));
    qspec.L = (uint32_t)L;
    qspec.q_vecs = (const float*)VARDATA_ANY(qbytes);
    qspec.agg_kind = PM_AGG_WSUM; qspec.mode = PM_MODE_THRESHOLD;
    qspec.tau = tau; qspec.delta = delta; qspec.split_lambda = 0.2;
    qspec.nprobe = (uint32_t)nprobe; qspec.force_path1 = 1;

    ThreshVec tv;
    tv.cap = 256; tv.count = 0;
    tv.hits = (pm_hit_t*)palloc(sizeof(pm_hit_t) * tv.cap);
    uint32_t out_cnt = 0;
    pm_query_stats_t st;
    int rc = pm_execute_query(h, &bm_view, NULL, &qspec, NULL, &out_cnt, thresh_collect_cb, &tv, &st);
    if (bm) roaring_bitmap_free(bm);
    if (rc != 0) ereport(ERROR, (errmsg("pg_certvec_thresh failed with rc=%d", rc)));

    emit_hits_to_tuplestore(fcinfo, tv.hits, tv.count);
    pfree(tv.hits);
    PG_RETURN_NULL();
}

PG_FUNCTION_INFO_V1(pm_certvec_info);
Datum pm_certvec_info(PG_FUNCTION_ARGS) {
    char* index_dir = text_to_cstring(PG_GETARG_TEXT_PP(0));
    char* sidecar_dir = PG_ARGISNULL(1) ? NULL : text_to_cstring(PG_GETARG_TEXT_PP(1));
    pm_handle_t* h = get_or_open_index(index_dir, sidecar_dir);
    pm_index_info_t info;
    pm_get_info(h, &info);
    char buf[512];
    snprintf(buf, sizeof(buf),
             "{\"n_docs\":%llu,\"n_fields\":%u,\"tier0_mb\":%.2f,\"b1_mb\":%.2f,\"b4_mb\":%.2f,\"shmem_cache_mb\":%.2f,\"tier_mode\":%d,\"tau1\":%llu,\"custom_scan\":true}",
             (unsigned long long)info.n_docs, info.n_fields,
             info.tier0_ram_bytes / 1048576.0, info.b1_ram_bytes / 1048576.0,
             info.b4_ram_bytes / 1048576.0, info.cache_ram_bytes / 1048576.0,
             info.active_tier_mode, (unsigned long long)info.calibrated_tau1);
    PG_RETURN_TEXT_P(cstring_to_text(buf));
}

PG_FUNCTION_INFO_V1(pm_certvec_cache_stats);
Datum pm_certvec_cache_stats(PG_FUNCTION_ARGS) {
    char* index_dir = text_to_cstring(PG_GETARG_TEXT_PP(0));
    char* sidecar_dir = PG_ARGISNULL(1) ? NULL : text_to_cstring(PG_GETARG_TEXT_PP(1));
    pm_handle_t* h = get_or_open_index(index_dir, sidecar_dir);
    pm_cache_stats_t cs;
    pm_get_cache_stats(h, &cs);
    uint64_t total_hits = cs.hits_b4 + cs.hits_t2;
    uint64_t total_acc = total_hits + cs.misses;
    double hit_rate = (total_acc > 0) ? ((double)total_hits / (double)total_acc) : 0.0;
    char buf[768];
    snprintf(buf, sizeof(buf),
             "{\"hits_b4\":%llu,\"hits_t2\":%llu,\"misses\":%llu,\"evictions\":%llu,"
             "\"hit_rate\":%.6f,\"resident_b4_mb\":%.3f,\"resident_t2_mb\":%.3f,\"capacity_mb\":%.3f,"
             "\"backend_queries\":%llu,\"backend_nvme_mb\":%.4f,\"backend_nvme_b4_mb\":%.4f,\"backend_nvme_t2_mb\":%.4f}",
             (unsigned long long)cs.hits_b4, (unsigned long long)cs.hits_t2,
             (unsigned long long)cs.misses, (unsigned long long)cs.evictions,
             hit_rate, cs.resident_b4_bytes / 1048576.0, cs.resident_t2_bytes / 1048576.0,
             cs.capacity_bytes / 1048576.0,
             (unsigned long long)g_backend_queries,
             g_backend_nvme_bytes / 1048576.0,
             g_backend_nvme_b4_bytes / 1048576.0,
             g_backend_nvme_t2_bytes / 1048576.0);
    PG_RETURN_TEXT_P(cstring_to_text(buf));
}

PG_FUNCTION_INFO_V1(pm_certvec_reset_cache_stats);
Datum pm_certvec_reset_cache_stats(PG_FUNCTION_ARGS) {
    char* index_dir = text_to_cstring(PG_GETARG_TEXT_PP(0));
    char* sidecar_dir = PG_ARGISNULL(1) ? NULL : text_to_cstring(PG_GETARG_TEXT_PP(1));
    pm_handle_t* h = get_or_open_index(index_dir, sidecar_dir);
    pm_reset_cache_stats(h);
    g_backend_queries = 0;
    g_backend_nvme_bytes = 0;
    g_backend_nvme_b4_bytes = 0;
    g_backend_nvme_t2_bytes = 0;
    PG_RETURN_VOID();
}

void _PG_init(void) {
    DefineCustomRealVariable("pg_certvec.thresh_selectivity",
                             "Estimated selectivity for declarative Q-Thresh CustomPath cost model.",
                             NULL, &g_thresh_selectivity, 0.02, 0.0001, 1.0,
                             PGC_USERSET, 0, NULL, NULL, NULL);
    DefineCustomIntVariable("pg_certvec.cache_mb",
                            "Shared Unified 4 KiB S3-FIFO page cache size in MB.",
                            NULL, &g_cache_mb, 256, 0, 131072,
                            PGC_POSTMASTER, 0, NULL, NULL, NULL);
    DefineCustomIntVariable("pg_certvec.tier_mode",
                            "Default tier mode (1=NVME, 2=SPLIT_B1B4, 3=DRAM_T1).",
                            NULL, &g_tier_mode, PM_TIER_SPLIT_B1B4, 0, 3,
                            PGC_USERSET, 0, NULL, NULL, NULL);
    DefineCustomIntVariable("pg_certvec.use_o_direct",
                            "Enable O_DIRECT on NVMe stores (1=on, 0=off).",
                            NULL, &g_use_o_direct, 1, 0, 1,
                            PGC_USERSET, 0, NULL, NULL, NULL);
    DefineCustomBoolVariable("pg_certvec.enable_custom_scan",
                             "Enable native CertVecScan CustomScan planner integration.",
                             NULL, &g_enable_custom_scan, true,
                             PGC_USERSET, 0, NULL, NULL, NULL);
    DefineCustomStringVariable("pg_certvec.default_index_dir",
                               "Default CertVec index directory.",
                               NULL, &g_default_index_dir, "",
                               PGC_USERSET, 0, NULL, NULL, NULL);
    DefineCustomStringVariable("pg_certvec.default_sidecar_dir",
                               "Default CertVec sidecar directory.",
                               NULL, &g_default_sidecar_dir, "",
                               PGC_USERSET, 0, NULL, NULL, NULL);

    RegisterCustomScanMethods(&certvec_scan_methods);

    prev_create_upper_paths_hook = create_upper_paths_hook;
    create_upper_paths_hook = pg_certvec_create_upper_paths;

    prev_set_rel_pathlist_hook = set_rel_pathlist_hook;
    set_rel_pathlist_hook = pg_certvec_set_rel_pathlist;

    if (process_shared_preload_libraries_in_progress) {
        prev_shmem_request_hook = shmem_request_hook;
        shmem_request_hook = pg_certvec_shmem_request;
        prev_shmem_startup_hook = shmem_startup_hook;
        shmem_startup_hook = pg_certvec_shmem_startup;
    }
}
