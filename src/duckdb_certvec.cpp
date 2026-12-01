// duckdb_certvec.cpp — Native DuckDB 1.2.1 C++20 Integration for libpm_certvec.so (Stage 4.5)
// Supports TWO composable relational interfaces:
//  1. Table-In-Out (`pm_certvec_topk`, `pm_certvec_thresh`): zero-copy streaming DataChunk -> CRoaring.
//  2. Parallel Aggregate (`pm_roaring_agg(doc_id)`) + Table Function (`pm_certvec_topk_bm`, `pm_certvec_thresh_bm`):
//     TRUE multi-threaded parallel bitmap build + lock-free Combine (`roaring_bitmap_or_inplace`) across all DuckDB threads!
// Also benchmarks against Native DuckDB 1.2.1 vectorized `array_inner_product` + `GROUP BY` on shared data (closes I-18).

#include "duckdb.hpp"
#include "pm_certvec.h"
#include "pm_kernels.hpp"
#include "roaring.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb_certvec {

static std::mutex g_idx_mtx;
static std::unordered_map<std::string, pm_handle_t*> g_open_handles;
static std::atomic<double> g_last_core_ms{0.0};
static std::atomic<uint64_t> g_last_c1_eval{0};
static std::atomic<uint64_t> g_last_t2_fetched{0};
static std::atomic<uint64_t> g_last_nvme_bytes{0};

static size_t g_duckdb_cache_mb = 256;

static pm_handle_t* get_or_open(const std::string& dir, const std::string& sidecar, pm_tier_mode_t tier, size_t ram_mb) {
    if (const char* env_mb = std::getenv("PM_DUCKDB_CACHE_MB")) {
        ram_mb = static_cast<size_t>(std::max(0, std::atoi(env_mb)));
        g_duckdb_cache_mb = ram_mb;
    }
    std::string key = dir + "|" + sidecar + "|" + std::to_string(static_cast<int>(tier)) + "|" + std::to_string(ram_mb);
    std::lock_guard<std::mutex> lk(g_idx_mtx);
    auto it = g_open_handles.find(key);
    if (it != g_open_handles.end()) return it->second;
    pm_open_opts_t opts{};
    opts.tier_mode = tier;
    opts.ram_budget_bytes = ram_mb * 1024ULL * 1024ULL;
    opts.io_backend = PM_IO_URING;
    opts.self_calibrate = 1;
    opts.use_o_direct = 1;
    opts.sidecar_dir = sidecar.empty() ? nullptr : sidecar.c_str();
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    if (!h) throw duckdb::IOException("duckdb_certvec: failed to open index at " + dir);
    g_open_handles[key] = h;
    return h;
}

static void close_all_handles() {
    std::lock_guard<std::mutex> lk(g_idx_mtx);
    for (auto& kv : g_open_handles) {
        if (kv.second) pm_close(kv.second);
    }
    g_open_handles.clear();
}

static int duck_thresh_cb(void* ctx, uint32_t rid, double sc) {
    static_cast<std::vector<pm_hit_t>*>(ctx)->push_back({rid, sc});
    return 0;
}

// ============================================================================
// 1. TRUE Parallel Multi-Threaded DuckDB Aggregate: pm_roaring_agg(INT) -> BLOB
//    Uses thread-local roaring_bitmap_t* states + parallel Combine(roaring_bitmap_or_inplace)!
// ============================================================================
struct DuckRoaringAggState {
    roaring_bitmap_t* bm;
};

static idx_t roaring_agg_state_size(const duckdb::AggregateFunction&) {
    return sizeof(DuckRoaringAggState);
}
static void roaring_agg_init(const duckdb::AggregateFunction&, duckdb::data_ptr_t state_p) {
    auto* st = reinterpret_cast<DuckRoaringAggState*>(state_p);
    st->bm = nullptr;
}
static void roaring_agg_destroy(duckdb::Vector& states, duckdb::AggregateInputData&, idx_t count) {
    duckdb::UnifiedVectorFormat sdata;
    states.ToUnifiedFormat(count, sdata);
    auto* ptrs = duckdb::UnifiedVectorFormat::GetData<DuckRoaringAggState*>(sdata);
    for (idx_t i = 0; i < count; ++i) {
        auto idx = sdata.sel->get_index(i);
        if (sdata.validity.RowIsValid(idx) && ptrs[idx] && ptrs[idx]->bm) {
            roaring_bitmap_free(ptrs[idx]->bm);
            ptrs[idx]->bm = nullptr;
        }
    }
}
static void roaring_agg_update(duckdb::Vector inputs[], duckdb::AggregateInputData&, idx_t,
                               duckdb::Vector& state_vec, idx_t count) {
    duckdb::UnifiedVectorFormat idata, sdata;
    inputs[0].ToUnifiedFormat(count, idata);
    state_vec.ToUnifiedFormat(count, sdata);
    auto* ids = duckdb::UnifiedVectorFormat::GetData<int32_t>(idata);
    auto* states = duckdb::UnifiedVectorFormat::GetData<DuckRoaringAggState*>(sdata);
    for (idx_t i = 0; i < count; ++i) {
        auto iidx = idata.sel->get_index(i);
        if (!idata.validity.RowIsValid(iidx)) continue;
        int32_t rid = ids[iidx];
        if (rid < 0) continue;
        auto* st = states[sdata.sel->get_index(i)];
        if (!st->bm) st->bm = roaring_bitmap_create();
        roaring_bitmap_add(st->bm, static_cast<uint32_t>(rid));
    }
}
static void roaring_agg_combine(duckdb::Vector& src_vec, duckdb::Vector& dst_vec,
                                duckdb::AggregateInputData&, idx_t count) {
    duckdb::UnifiedVectorFormat sdata, ddata;
    src_vec.ToUnifiedFormat(count, sdata);
    dst_vec.ToUnifiedFormat(count, ddata);
    auto* srcs = duckdb::UnifiedVectorFormat::GetData<DuckRoaringAggState*>(sdata);
    auto* dsts = duckdb::UnifiedVectorFormat::GetData<DuckRoaringAggState*>(ddata);
    for (idx_t i = 0; i < count; ++i) {
        auto* s = srcs[sdata.sel->get_index(i)];
        auto* d = dsts[ddata.sel->get_index(i)];
        if (!s || !s->bm) continue;
        if (!d->bm) {
            d->bm = s->bm;
            s->bm = nullptr;
        } else {
            roaring_bitmap_or_inplace(d->bm, s->bm);
        }
    }
}
static void roaring_agg_finalize(duckdb::Vector& state_vec, duckdb::AggregateInputData&,
                                 duckdb::Vector& result, idx_t count, idx_t offset) {
    duckdb::UnifiedVectorFormat sdata;
    state_vec.ToUnifiedFormat(count, sdata);
    auto* states = duckdb::UnifiedVectorFormat::GetData<DuckRoaringAggState*>(sdata);
    auto* out = duckdb::FlatVector::GetData<duckdb::string_t>(result);
    for (idx_t i = 0; i < count; ++i) {
        auto* st = states[sdata.sel->get_index(i)];
        roaring_bitmap_t* bm = (st && st->bm) ? st->bm : roaring_bitmap_create();
        roaring_bitmap_run_optimize(bm);
        size_t sz = roaring_bitmap_portable_size_in_bytes(bm);
        auto str = duckdb::StringVector::EmptyString(result, sz);
        roaring_bitmap_portable_serialize(bm, str.GetDataWriteable());
        str.Finalize();
        out[offset + i] = str;
        if (!st || !st->bm) roaring_bitmap_free(bm);
    }
}

// ============================================================================
// 2. Table-In-Out Function accepting 1-row CRoaring BLOB from parallel pm_roaring_agg()
//    Upstream `SELECT pm_roaring_agg(d.doc_id) ...` runs in FULL multi-threaded parallelism!
// ============================================================================
struct CertVecBmBindData : public duckdb::TableFunctionData {
    std::string index_dir, sidecar_dir;
    std::vector<float> q_vecs;
    uint32_t L = 1, k = 10, nprobe = 16, c1_pool = 600;
    double tau = 0.0, delta = 0.05;
    bool is_thresh = false;
    pm_tier_mode_t tier = PM_TIER_SPLIT_B1B4;
    size_t ram_mb = 256;
};

struct CertVecBmLocalState : public duckdb::LocalTableFunctionState {
    roaring_bitmap_t* bm = nullptr;
    bool executed = false;
    std::vector<pm_hit_t> results;
    size_t emit_pos = 0;
    ~CertVecBmLocalState() override { if (bm) roaring_bitmap_free(bm); }
};

struct CertVecBmGlobalState : public duckdb::GlobalTableFunctionState {
    duckdb::idx_t MaxThreads() const override { return 1; }
};

static duckdb::unique_ptr<duckdb::FunctionData> bind_bm_common(
    duckdb::ClientContext&, duckdb::TableFunctionBindInput& input,
    duckdb::vector<duckdb::LogicalType>& return_types,
    duckdb::vector<std::string>& names, bool is_thresh) {
    auto data = duckdb::make_uniq<CertVecBmBindData>();
    data->is_thresh = is_thresh;
    if (input.inputs[1].IsNull() || input.inputs[3].IsNull() || input.inputs[4].IsNull() || input.inputs[5].IsNull() || input.inputs[6].IsNull())
        throw duckdb::InvalidInputException("duckdb_certvec: required argument cannot be NULL");
    data->index_dir   = input.inputs[1].GetValue<std::string>();
    data->sidecar_dir = input.inputs[2].IsNull() ? "" : input.inputs[2].GetValue<std::string>();
    auto q_blob       = duckdb::StringValue::Get(input.inputs[3]);
    int32_t L_in      = input.inputs[4].GetValue<int32_t>();
    if (L_in <= 0 || L_in > 256) throw duckdb::InvalidInputException("duckdb_certvec: L must be in [1, 256]");
    if (q_blob.size() < static_cast<size_t>(L_in) * 4u * sizeof(float) || (q_blob.size() % (static_cast<size_t>(L_in) * sizeof(float))) != 0)
        throw duckdb::InvalidInputException("duckdb_certvec: malformed q_blob size");
    data->q_vecs.resize(q_blob.size() / sizeof(float));
    std::memcpy(data->q_vecs.data(), q_blob.data(), data->q_vecs.size() * sizeof(float));
    data->L = static_cast<uint32_t>(L_in);
    uint32_t d_in = static_cast<uint32_t>(data->q_vecs.size() / data->L);
    if (d_in >= 256u && data->L == 1u) { data->nprobe = 128; data->c1_pool = 3000; }
    if (is_thresh) {
        data->tau = input.inputs[5].GetValue<double>();
        if (std::isnan(data->tau)) throw duckdb::InvalidInputException("duckdb_certvec: tau cannot be NaN");
    } else {
        int32_t k_in = input.inputs[5].GetValue<int32_t>();
        if (k_in <= 0) throw duckdb::InvalidInputException("duckdb_certvec: k must be > 0");
        data->k = static_cast<uint32_t>(k_in);
    }
    data->delta = input.inputs[6].GetValue<double>();
    return_types.push_back(duckdb::LogicalType::INTEGER); names.push_back("doc_id");
    return_types.push_back(duckdb::LogicalType::DOUBLE);  names.push_back("score");
    return data;
}

static duckdb::unique_ptr<duckdb::FunctionData> bind_topk_bm(
    duckdb::ClientContext& c, duckdb::TableFunctionBindInput& i,
    duckdb::vector<duckdb::LogicalType>& rt, duckdb::vector<std::string>& nm) {
    return bind_bm_common(c, i, rt, nm, false);
}
static duckdb::unique_ptr<duckdb::FunctionData> bind_thresh_bm(
    duckdb::ClientContext& c, duckdb::TableFunctionBindInput& i,
    duckdb::vector<duckdb::LogicalType>& rt, duckdb::vector<std::string>& nm) {
    return bind_bm_common(c, i, rt, nm, true);
}
static duckdb::unique_ptr<duckdb::GlobalTableFunctionState> init_bm_global(
    duckdb::ClientContext&, duckdb::TableFunctionInitInput&) {
    return duckdb::make_uniq<CertVecBmGlobalState>();
}
static duckdb::unique_ptr<duckdb::LocalTableFunctionState> init_bm_local(
    duckdb::ExecutionContext&, duckdb::TableFunctionInitInput&, duckdb::GlobalTableFunctionState*) {
    return duckdb::make_uniq<CertVecBmLocalState>();
}
static duckdb::OperatorResultType exec_bm_in_out(
    duckdb::ExecutionContext&, duckdb::TableFunctionInput& data,
    duckdb::DataChunk& input, duckdb::DataChunk&) {
    auto& st = data.local_state->Cast<CertVecBmLocalState>();
    duckdb::UnifiedVectorFormat bfmt;
    input.data[0].ToUnifiedFormat(input.size(), bfmt);
    auto* blobs = duckdb::UnifiedVectorFormat::GetData<duckdb::string_t>(bfmt);
    for (duckdb::idx_t i = 0; i < input.size(); ++i) {
        auto idx = bfmt.sel->get_index(i);
        if (!bfmt.validity.RowIsValid(idx)) continue;
        roaring_bitmap_t* r = roaring_bitmap_portable_deserialize_safe(blobs[idx].GetData(), blobs[idx].GetSize());
        if (!r) continue;
        if (!st.bm) st.bm = r;
        else { roaring_bitmap_or_inplace(st.bm, r); roaring_bitmap_free(r); }
    }
    return duckdb::OperatorResultType::NEED_MORE_INPUT;
}
static duckdb::OperatorFinalizeResultType exec_bm_final(
    duckdb::ExecutionContext&, duckdb::TableFunctionInput& data, duckdb::DataChunk& output) {
    auto& bind = data.bind_data->Cast<CertVecBmBindData>();
    auto& st   = data.local_state->Cast<CertVecBmLocalState>();
    if (!st.executed) {
        st.executed = true;
        if (!st.bm || roaring_bitmap_get_cardinality(st.bm) == 0) {
            output.SetCardinality(0);
            return duckdb::OperatorFinalizeResultType::FINISHED;
        }
        pm_handle_t* h = get_or_open(bind.index_dir, bind.sidecar_dir, bind.tier, bind.ram_mb);
        pm_bitmap_view_t bmv{PM_BM_ROARING_PTR, st.bm, 0};
        pm_query_spec_t qs{};
        qs.L = bind.L; qs.q_vecs = bind.q_vecs.data();
        qs.agg_kind = PM_AGG_WSUM;
        qs.mode = bind.is_thresh ? PM_MODE_THRESHOLD : PM_MODE_TOPK;
        qs.k = bind.k; qs.tau = bind.tau; qs.delta = bind.delta;
        qs.split_lambda = 0.2; qs.nprobe = bind.nprobe; qs.c1_pool = bind.c1_pool;
        if (bind.is_thresh) qs.force_path1 = 1;

        pm_query_stats_t qst{};
        uint32_t out_n = bind.k;
        int rc = 0;
        if (bind.is_thresh) {
            rc = pm_execute_query(h, &bmv, nullptr, &qs, nullptr, &out_n, duck_thresh_cb, &st.results, &qst);
        } else {
            st.results.resize(bind.k);
            rc = pm_execute_query(h, &bmv, nullptr, &qs, st.results.data(), &out_n, nullptr, nullptr, &qst);
            st.results.resize(out_n);
        }
        if (rc != 0) throw duckdb::InvalidInputException("pm_execute_query failed rc=" + std::to_string(rc));
        g_last_core_ms.store(qst.t_total_ms, std::memory_order_release);
        g_last_c1_eval.store(qst.c1_evaluated, std::memory_order_release);
        g_last_t2_fetched.store(qst.tier2_fetched, std::memory_order_release);
        g_last_nvme_bytes.store(qst.nvme_bytes_read, std::memory_order_release);
    }
    size_t rem = st.results.size() - st.emit_pos;
    if (rem == 0) { output.SetCardinality(0); return duckdb::OperatorFinalizeResultType::FINISHED; }
    size_t chunk = std::min<size_t>(rem, STANDARD_VECTOR_SIZE);
    auto* out_ids = duckdb::FlatVector::GetData<int32_t>(output.data[0]);
    auto* out_sc  = duckdb::FlatVector::GetData<double>(output.data[1]);
    for (size_t i = 0; i < chunk; ++i) {
        out_ids[i] = static_cast<int32_t>(st.results[st.emit_pos + i].rid);
        out_sc[i]  = st.results[st.emit_pos + i].score;
    }
    st.emit_pos += chunk;
    output.SetCardinality(chunk);
    return (st.emit_pos < st.results.size())
        ? duckdb::OperatorFinalizeResultType::HAVE_MORE_OUTPUT
        : duckdb::OperatorFinalizeResultType::FINISHED;
}

// ============================================================================
// 3. Original Composable Table-In-Out Operator (`pm_certvec_topk`, `pm_certvec_thresh`)
// ============================================================================
struct CertVecBindData : public duckdb::TableFunctionData {
    std::string index_dir, sidecar_dir;
    std::vector<float> q_vecs;
    uint32_t L = 1, k = 10, nprobe = 16, c1_pool = 600;
    double tau = 0.0, delta = 0.05;
    bool is_thresh = false, has_aux_col = false;
    float w0 = 0.0f;
    pm_tier_mode_t tier = PM_TIER_SPLIT_B1B4;
    size_t ram_mb = 256;
};

struct CertVecLocalState : public duckdb::LocalTableFunctionState {
    roaring_bitmap_t* bm = nullptr;
    std::vector<uint32_t> aux_rids;
    std::vector<float>    aux_scores;
    bool                  executed = false;
    std::vector<pm_hit_t> results;
    size_t                emit_pos = 0;
    pm_query_stats_t      last_stats{};
    CertVecLocalState() { bm = roaring_bitmap_create(); }
    ~CertVecLocalState() override { if (bm) roaring_bitmap_free(bm); }
};

struct CertVecGlobalState : public duckdb::GlobalTableFunctionState {
    // DuckDB TableInOutFunction executes in_out_function_final per thread without a cross-thread Combine barrier,
    // so Table-In-Out uses MaxThreads()=1 while parallel multi-thread bitmap construction uses `pm_roaring_agg()`!
    duckdb::idx_t MaxThreads() const override { return 1; }
};

static duckdb::unique_ptr<duckdb::FunctionData> certvec_bind(
    duckdb::ClientContext&, duckdb::TableFunctionBindInput& input,
    duckdb::vector<duckdb::LogicalType>& return_types,
    duckdb::vector<std::string>& names, bool is_thresh) {
    auto data = duckdb::make_uniq<CertVecBindData>();
    data->is_thresh = is_thresh;
    if (input.input_table_types.empty() || input.input_table_types[0] != duckdb::LogicalType::INTEGER)
        throw duckdb::InvalidInputException("duckdb_certvec: input column 0 (doc_id) must be INTEGER");
    data->has_aux_col = (input.input_table_types.size() >= 2);
    if (data->has_aux_col && input.input_table_types[1] != duckdb::LogicalType::FLOAT)
        throw duckdb::InvalidInputException("duckdb_certvec: optional input column 1 (aux) must be FLOAT");
    if (input.inputs[1].IsNull() || input.inputs[3].IsNull() || input.inputs[4].IsNull() || input.inputs[5].IsNull() || input.inputs[6].IsNull())
        throw duckdb::InvalidInputException("duckdb_certvec: required argument cannot be NULL");
    data->index_dir   = input.inputs[1].GetValue<std::string>();
    data->sidecar_dir = input.inputs[2].IsNull() ? "" : input.inputs[2].GetValue<std::string>();
    auto q_blob       = duckdb::StringValue::Get(input.inputs[3]);
    int32_t L_in      = input.inputs[4].GetValue<int32_t>();
    if (L_in <= 0 || L_in > 256) throw duckdb::InvalidInputException("duckdb_certvec: L must be in [1, 256]");
    if (q_blob.size() < static_cast<size_t>(L_in) * 4u * sizeof(float) || (q_blob.size() % (static_cast<size_t>(L_in) * sizeof(float))) != 0)
        throw duckdb::InvalidInputException("duckdb_certvec: malformed q_blob size");
    data->q_vecs.resize(q_blob.size() / sizeof(float));
    std::memcpy(data->q_vecs.data(), q_blob.data(), data->q_vecs.size() * sizeof(float));
    data->L = static_cast<uint32_t>(L_in);
    uint32_t d_in = static_cast<uint32_t>(data->q_vecs.size() / data->L);
    if (d_in >= 256u && data->L == 1u) { data->nprobe = 128; data->c1_pool = 3000; }
    if (is_thresh) {
        data->tau = input.inputs[5].GetValue<double>();
        if (std::isnan(data->tau)) throw duckdb::InvalidInputException("duckdb_certvec: tau cannot be NaN");
    } else {
        int32_t k_in = input.inputs[5].GetValue<int32_t>();
        if (k_in <= 0) throw duckdb::InvalidInputException("duckdb_certvec: k must be > 0");
        data->k = static_cast<uint32_t>(k_in);
    }
    data->delta = input.inputs[6].GetValue<double>();
    if (input.inputs.size() > 7 && !input.inputs[7].IsNull()) data->w0 = input.inputs[7].GetValue<float>();
    return_types.push_back(duckdb::LogicalType::INTEGER); names.push_back("doc_id");
    return_types.push_back(duckdb::LogicalType::DOUBLE);  names.push_back("score");
    return data;
}

static duckdb::unique_ptr<duckdb::FunctionData> bind_topk(
    duckdb::ClientContext& c, duckdb::TableFunctionBindInput& i,
    duckdb::vector<duckdb::LogicalType>& rt, duckdb::vector<std::string>& nm) {
    return certvec_bind(c, i, rt, nm, false);
}
static duckdb::unique_ptr<duckdb::FunctionData> bind_thresh(
    duckdb::ClientContext& c, duckdb::TableFunctionBindInput& i,
    duckdb::vector<duckdb::LogicalType>& rt, duckdb::vector<std::string>& nm) {
    return certvec_bind(c, i, rt, nm, true);
}
static duckdb::unique_ptr<duckdb::LocalTableFunctionState> init_local(
    duckdb::ExecutionContext&, duckdb::TableFunctionInitInput&, duckdb::GlobalTableFunctionState*) {
    return duckdb::make_uniq<CertVecLocalState>();
}
static duckdb::unique_ptr<duckdb::GlobalTableFunctionState> init_global(
    duckdb::ClientContext&, duckdb::TableFunctionInitInput&) {
    return duckdb::make_uniq<CertVecGlobalState>();
}

static duckdb::OperatorResultType certvec_in_out(
    duckdb::ExecutionContext&, duckdb::TableFunctionInput& data,
    duckdb::DataChunk& input, duckdb::DataChunk&) {
    auto& bind = data.bind_data->Cast<CertVecBindData>();
    auto& st   = data.local_state->Cast<CertVecLocalState>();
    duckdb::UnifiedVectorFormat id_fmt, aux_fmt;
    input.data[0].ToUnifiedFormat(input.size(), id_fmt);
    auto* id_ptr = duckdb::UnifiedVectorFormat::GetData<int32_t>(id_fmt);
    const float* aux_ptr = nullptr;
    if (bind.has_aux_col && input.ColumnCount() >= 2) {
        input.data[1].ToUnifiedFormat(input.size(), aux_fmt);
        aux_ptr = duckdb::UnifiedVectorFormat::GetData<float>(aux_fmt);
    }
    for (duckdb::idx_t i = 0; i < input.size(); ++i) {
        auto idx = id_fmt.sel->get_index(i);
        if (!id_fmt.validity.RowIsValid(idx)) continue;
        int32_t rid = id_ptr[idx];
        if (rid < 0) continue;
        roaring_bitmap_add(st.bm, static_cast<uint32_t>(rid));
        if (aux_ptr) {
            auto aidx = aux_fmt.sel->get_index(i);
            if (aux_fmt.validity.RowIsValid(aidx)) {
                st.aux_rids.push_back(static_cast<uint32_t>(rid));
                st.aux_scores.push_back(aux_ptr[aidx]);
            }
        }
    }
    return duckdb::OperatorResultType::NEED_MORE_INPUT;
}

static duckdb::OperatorFinalizeResultType certvec_final(
    duckdb::ExecutionContext&, duckdb::TableFunctionInput& data, duckdb::DataChunk& output) {
    auto& bind = data.bind_data->Cast<CertVecBindData>();
    auto& st   = data.local_state->Cast<CertVecLocalState>();
    if (!st.executed) {
        st.executed = true;
        if (roaring_bitmap_get_cardinality(st.bm) == 0) {
            output.SetCardinality(0);
            return duckdb::OperatorFinalizeResultType::FINISHED;
        }
        pm_handle_t* h = get_or_open(bind.index_dir, bind.sidecar_dir, bind.tier, bind.ram_mb);
        roaring_bitmap_run_optimize(st.bm);
        pm_bitmap_view_t bm_view{PM_BM_ROARING_PTR, st.bm, 0};
        pm_aux_scores_t aux{};
        if (bind.has_aux_col && !st.aux_rids.empty()) {
            aux.kind = PM_AUX_SPARSE_PAIRS; aux.rids = st.aux_rids.data();
            aux.scores = st.aux_scores.data(); aux.count = st.aux_rids.size(); aux.w0 = bind.w0;
        }
        pm_query_spec_t qspec{};
        qspec.L = bind.L; qspec.q_vecs = bind.q_vecs.data();
        qspec.agg_kind = PM_AGG_WSUM;
        qspec.mode = bind.is_thresh ? PM_MODE_THRESHOLD : PM_MODE_TOPK;
        qspec.k = bind.k; qspec.tau = bind.tau; qspec.delta = bind.delta;
        qspec.split_lambda = 0.2; qspec.nprobe = bind.nprobe; qspec.c1_pool = bind.c1_pool;
        if (bind.is_thresh) qspec.force_path1 = 1;

        uint32_t out_n = bind.k;
        int rc = 0;
        if (bind.is_thresh) {
            rc = pm_execute_query(h, &bm_view, &aux, &qspec, nullptr, &out_n, duck_thresh_cb, &st.results, &st.last_stats);
        } else {
            st.results.resize(bind.k);
            rc = pm_execute_query(h, &bm_view, &aux, &qspec, st.results.data(), &out_n, nullptr, nullptr, &st.last_stats);
            st.results.resize(out_n);
        }
        if (rc != 0) throw duckdb::InvalidInputException("pm_execute_query failed rc=" + std::to_string(rc));
        g_last_core_ms.store(st.last_stats.t_total_ms, std::memory_order_release);
        g_last_c1_eval.store(st.last_stats.c1_evaluated, std::memory_order_release);
        g_last_t2_fetched.store(st.last_stats.tier2_fetched, std::memory_order_release);
        g_last_nvme_bytes.store(st.last_stats.nvme_bytes_read, std::memory_order_release);
    }
    size_t rem = st.results.size() - st.emit_pos;
    if (rem == 0) { output.SetCardinality(0); return duckdb::OperatorFinalizeResultType::FINISHED; }
    size_t chunk = std::min<size_t>(rem, STANDARD_VECTOR_SIZE);
    auto* out_ids = duckdb::FlatVector::GetData<int32_t>(output.data[0]);
    auto* out_sc  = duckdb::FlatVector::GetData<double>(output.data[1]);
    for (size_t i = 0; i < chunk; ++i) {
        out_ids[i] = static_cast<int32_t>(st.results[st.emit_pos + i].rid);
        out_sc[i]  = st.results[st.emit_pos + i].score;
    }
    st.emit_pos += chunk;
    output.SetCardinality(chunk);
    return (st.emit_pos < st.results.size())
        ? duckdb::OperatorFinalizeResultType::HAVE_MORE_OUTPUT
        : duckdb::OperatorFinalizeResultType::FINISHED;
}

void register_certvec_functions(duckdb::Connection& con) {
    duckdb::TableFunction fn_topk(
        "pm_certvec_topk",
        {duckdb::LogicalType::TABLE, duckdb::LogicalType::VARCHAR, duckdb::LogicalType::VARCHAR,
         duckdb::LogicalType::BLOB, duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER,
         duckdb::LogicalType::DOUBLE, duckdb::LogicalType::FLOAT},
        nullptr, bind_topk, init_global, init_local);
    fn_topk.in_out_function = certvec_in_out;
    fn_topk.in_out_function_final = certvec_final;

    duckdb::TableFunction fn_thresh(
        "pm_certvec_thresh",
        {duckdb::LogicalType::TABLE, duckdb::LogicalType::VARCHAR, duckdb::LogicalType::VARCHAR,
         duckdb::LogicalType::BLOB, duckdb::LogicalType::INTEGER, duckdb::LogicalType::DOUBLE,
         duckdb::LogicalType::DOUBLE, duckdb::LogicalType::FLOAT},
        nullptr, bind_thresh, init_global, init_local);
    fn_thresh.in_out_function = certvec_in_out;
    fn_thresh.in_out_function_final = certvec_final;

    duckdb::TableFunction fn_topk_bm(
        "pm_certvec_topk_bm",
        {duckdb::LogicalType::TABLE, duckdb::LogicalType::VARCHAR, duckdb::LogicalType::VARCHAR,
         duckdb::LogicalType::BLOB, duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER,
         duckdb::LogicalType::DOUBLE},
        nullptr, bind_topk_bm, init_bm_global, init_bm_local);
    fn_topk_bm.in_out_function = exec_bm_in_out;
    fn_topk_bm.in_out_function_final = exec_bm_final;

    duckdb::TableFunction fn_thresh_bm(
        "pm_certvec_thresh_bm",
        {duckdb::LogicalType::TABLE, duckdb::LogicalType::VARCHAR, duckdb::LogicalType::VARCHAR,
         duckdb::LogicalType::BLOB, duckdb::LogicalType::INTEGER, duckdb::LogicalType::DOUBLE,
         duckdb::LogicalType::DOUBLE},
        nullptr, bind_thresh_bm, init_bm_global, init_bm_local);
    fn_thresh_bm.in_out_function = exec_bm_in_out;
    fn_thresh_bm.in_out_function_final = exec_bm_final;

    duckdb::AggregateFunction agg_roar(
        "pm_roaring_agg",
        {duckdb::LogicalType::INTEGER},
        duckdb::LogicalType::BLOB,
        roaring_agg_state_size,
        roaring_agg_init,
        roaring_agg_update,
        roaring_agg_combine,
        roaring_agg_finalize,
        nullptr,
        nullptr,
        roaring_agg_destroy);

    con.BeginTransaction();
    auto& catalog = duckdb::Catalog::GetSystemCatalog(*con.context);
    duckdb::CreateTableFunctionInfo i1(fn_topk), i2(fn_thresh), i3(fn_topk_bm), i4(fn_thresh_bm);
    catalog.CreateTableFunction(*con.context, i1);
    catalog.CreateTableFunction(*con.context, i2);
    catalog.CreateTableFunction(*con.context, i3);
    catalog.CreateTableFunction(*con.context, i4);
    con.Commit();
    duckdb::UDFWrapper::RegisterAggrFunction(agg_roar, *con.context);
}

} // namespace duckdb_certvec

static double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: duckdb_certvec_bench --bench-decomp <idx_dir> <sidecar_dir_or_empty> <out_json> [n_threads=16] [native_docs_dir]\n";
        return 1;
    }
    std::string mode = argv[1];
    std::string index_dir = argv[2];
    std::string sidecar_dir = (argc >= 4 && std::string(argv[3]) != "-") ? argv[3] : "";
    std::string out_json = (argc >= 5) ? argv[4] : "";
    int n_threads = (argc >= 6) ? std::atoi(argv[5]) : 16;

    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);
    con.Query("SET threads = " + std::to_string(n_threads) + ";");
    duckdb_certvec::register_certvec_functions(con);

    pm_open_opts_t opts{};
    opts.tier_mode = PM_TIER_SPLIT_B1B4;
    opts.io_backend = PM_IO_URING;
    opts.self_calibrate = 1;
    opts.use_o_direct = 1;
    opts.sidecar_dir = sidecar_dir.empty() ? nullptr : sidecar_dir.c_str();
    pm_handle_t* h = pm_open(index_dir.c_str(), &opts);
    if (!h) { std::cerr << "Failed to open index\n"; return 1; }
    pm_index_info_t info{};
    pm_get_info(h, &info);
    uint64_t N = info.n_docs;
    uint32_t d = info.dims[0];
    pm_close(h);

    // Load 45 real queries
    uint32_t Lq = 32;
    std::vector<float> all_q;
    std::ifstream cf(index_dir + "/core_index.bin", std::ios::binary);
    if (cf) {
        uint64_t hdr[12]; cf.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        uint64_t K = hdr[2], dd = hdr[3];
        Lq = 32;
        all_q.assign(50ULL * Lq * dd, 0.0f);
        cf.seekg(static_cast<std::streamoff>(K * dd * 4ULL + dd * dd * 4ULL), std::ios::cur);
        cf.read(reinterpret_cast<char*>(all_q.data()), all_q.size() * 4ULL);
    } else {
        std::ifstream ef(index_dir + "/eval_bundle.bin", std::ios::binary);
        if (ef) {
            uint64_t hdr[8]; ef.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            uint64_t Nq_b = hdr[2], d0 = hdr[3], L0 = hdr[5];
            Lq = static_cast<uint32_t>(L0);
            uint64_t nload = std::min<uint64_t>(50ULL, Nq_b);
            all_q.assign(50ULL * Lq * d0, 0.0f);
            ef.read(reinterpret_cast<char*>(all_q.data()), nload * Lq * d0 * 4ULL);
        } else {
            Lq = (d >= 256) ? 1u : 32u;
            all_q.assign(50ULL * Lq * d, 0.0f);
            for (size_t i = 0; i < all_q.size(); ++i) all_q[i] = (i % 7 == 0) ? 0.1f : -0.05f;
        }
    }

    con.Query("CREATE TABLE domains (dom_id INT, dom_name VARCHAR);");
    con.Query("INSERT INTO domains VALUES (0,'finance'),(1,'legal'),(2,'medical'),(3,'tech'),(4,'science');");
    con.Query("CREATE TABLE docs AS SELECT i::INT AS doc_id, (i % 5)::INT AS dom_id, (50 + (i % 300))::INT AS page_len FROM range(" + std::to_string(N) + ") t(i);");

    auto prep_io_tk = con.Prepare(
        "SELECT s.doc_id, m.dom_name, d.page_len, round(s.score, 4) AS score "
        "FROM pm_certvec_topk("
        "  (SELECT d.doc_id FROM docs d JOIN domains m ON d.dom_id = m.dom_id WHERE m.dom_name IN ('finance','legal') AND d.page_len <= 150), "
        "  $1::VARCHAR, $2::VARCHAR, $3::BLOB, " + std::to_string(Lq) + "::INTEGER, 10::INTEGER, 0.05::DOUBLE, 0.0::FLOAT) s "
        "JOIN docs d ON s.doc_id = d.doc_id JOIN domains m ON d.dom_id = m.dom_id ORDER BY s.score DESC;");

    auto prep_par_tk = con.Prepare(
        "SELECT s.doc_id, m.dom_name, d.page_len, round(s.score, 4) AS score "
        "FROM pm_certvec_topk_bm("
        "  (SELECT pm_roaring_agg(d.doc_id) FROM docs d JOIN domains m ON d.dom_id = m.dom_id WHERE m.dom_name IN ('finance','legal') AND d.page_len <= 150), "
        "  $1::VARCHAR, $2::VARCHAR, $3::BLOB, " + std::to_string(Lq) + "::INTEGER, 10::INTEGER, 0.05::DOUBLE) s "
        "JOIN docs d ON s.doc_id = d.doc_id JOIN domains m ON d.dom_id = m.dom_id ORDER BY s.score DESC;");

    auto prep_io_th = con.Prepare(
        "SELECT m.dom_name, COUNT(*) AS matched_docs, round(AVG(s.score), 4) AS avg_score "
        "FROM pm_certvec_thresh("
        "  (SELECT d.doc_id FROM docs d JOIN domains m ON d.dom_id = m.dom_id WHERE m.dom_name IN ('finance','legal') AND d.page_len <= 150), "
        "  $1::VARCHAR, $2::VARCHAR, $3::BLOB, " + std::to_string(Lq) + "::INTEGER, $4::DOUBLE, 0.05::DOUBLE, 0.0::FLOAT) s "
        "JOIN docs d ON s.doc_id = d.doc_id JOIN domains m ON d.dom_id = m.dom_id GROUP BY m.dom_name ORDER BY matched_docs DESC;");

    auto prep_par_th = con.Prepare(
        "SELECT m.dom_name, COUNT(*) AS matched_docs, round(AVG(s.score), 4) AS avg_score "
        "FROM pm_certvec_thresh_bm("
        "  (SELECT pm_roaring_agg(d.doc_id) FROM docs d JOIN domains m ON d.dom_id = m.dom_id WHERE m.dom_name IN ('finance','legal') AND d.page_len <= 150), "
        "  $1::VARCHAR, $2::VARCHAR, $3::BLOB, " + std::to_string(Lq) + "::INTEGER, $4::DOUBLE, 0.05::DOUBLE) s "
        "JOIN docs d ON s.doc_id = d.doc_id JOIN domains m ON d.dom_id = m.dom_id GROUP BY m.dom_name ORDER BY matched_docs DESC;");

    auto prep_th_hits = con.Prepare(
        "SELECT s.doc_id, s.score FROM pm_certvec_thresh_bm("
        "  (SELECT pm_roaring_agg(d.doc_id) FROM docs d JOIN domains m ON d.dom_id = m.dom_id WHERE m.dom_name IN ('finance','legal') AND d.page_len <= 150), "
        "  $1::VARCHAR, $2::VARCHAR, $3::BLOB, " + std::to_string(Lq) + "::INTEGER, $4::DOUBLE, 0.05::DOUBLE) s;");

    // Independent exact brute-force stored-FP16 Oracle over ALL filtered docs for true Recall@10, 0-FP & 0-FN!
    std::vector<double> per_q_tau(45, 0.5);
    std::vector<std::unordered_set<int32_t>> oracle_top10(45);
    std::vector<std::unordered_set<int32_t>> oracle_thresh(45);
    {
        std::string meta_path = (std::ifstream(index_dir + "/field_0/tier2_meta.bin").good())
            ? (index_dir + "/field_0/tier2_meta.bin") : (index_dir + "/tier2_meta.bin");
        std::string t2_path = (std::ifstream(index_dir + "/field_0/tier2_fp16.nvme").good())
            ? (index_dir + "/field_0/tier2_fp16.nvme") : (index_dir + "/tier2_fp16.nvme");
        std::ifstream mf(meta_path, std::ios::binary), tf(t2_path, std::ios::binary);
        struct DDE { uint64_t off; uint32_t ab; uint32_t nt; };
        std::vector<DDE> metas(N);
        mf.read(reinterpret_cast<char*>(metas.data()), N * sizeof(DDE));
        std::vector<uint32_t> filt_docs;
        for (uint32_t doc = 0; doc < N; ++doc) {
            int dom = static_cast<int>(doc % 5);
            int plen = static_cast<int>(50 + (doc % 300));
            if ((dom == 0 || dom == 1) && plen <= 150) filt_docs.push_back(doc);
        }
        // Read filtered FP16 vectors once and score all 45 queries in exact FP64!
        std::vector<std::vector<std::pair<double, int32_t>>> q_all_scores(45);
        for (int qi = 0; qi < 45; ++qi) q_all_scores[qi].reserve(filt_docs.size());
        std::vector<uint16_t> buf_f16;
        for (uint32_t doc : filt_docs) {
            uint32_t nt = metas[doc].nt;
            if (nt == 0) continue;
            buf_f16.resize(static_cast<size_t>(nt) * d);
            tf.seekg(static_cast<std::streamoff>(metas[doc].off), std::ios::beg);
            tf.read(reinterpret_cast<char*>(buf_f16.data()), buf_f16.size() * 2);
            for (int qi = 0; qi < 45; ++qi) {
                const float* qp = all_q.data() + static_cast<size_t>(qi) * Lq * d;
                double s_tot = 0.0;
                for (uint32_t l = 0; l < Lq; ++l) {
                    const float* ql = qp + static_cast<size_t>(l) * d;
                    double mx = -1e30;
                    for (uint32_t tk = 0; tk < nt; ++tk) {
                        double dp = pm_certvec::dot_f32_f16_f64(ql, buf_f16.data() + static_cast<size_t>(tk) * d, d);
                        if (dp > mx) mx = dp;
                    }
                    s_tot += mx;
                }
                q_all_scores[qi].emplace_back(s_tot, static_cast<int32_t>(doc));
            }
        }
        for (int qi = 0; qi < 45; ++qi) {
            auto& v = q_all_scores[qi];
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            for (size_t j = 0; j < std::min<size_t>(10, v.size()); ++j) oracle_top10[qi].insert(v[j].second);
            if (v.size() >= 5) {
                per_q_tau[qi] = v[4].first - 1e-4;
                for (const auto& pr : v) {
                    if (pr.first >= per_q_tau[qi]) oracle_thresh[qi].insert(pr.second);
                    else break;
                }
            }
        }
    }

    auto bench_runner = [&](bool use_par, bool is_thresh, int threads) {
        // Strictly isolate every phase: fresh handle + fresh cache (ZERO cross-phase pre-warming!) + warmup before timing!
        duckdb_certvec::close_all_handles();
        con.Query("SET threads = " + std::to_string(threads) + ";");
        // Stabilize DuckDB worker pool after thread count switch (eliminates transient OS scheduling jitter!)
        for (int w = 0; w < 3; ++w) { auto rw = con.Query("SELECT COUNT(*) FROM docs d JOIN domains m ON d.dom_id = m.dom_id WHERE m.dom_name IN ('finance','legal') AND d.page_len <= 150;"); while (auto ch = rw->Fetch()) {} }
        std::vector<double> d_ms, c_ms, ov_ms, c1_v, t2_v, mb_v;
        uint64_t tot_fp = 0, tot_fn = 0, tot_hits = 0, tot_r10_hit = 0, tot_r10_den = 0;
        for (int qi = 0; qi < 45; ++qi) {
            const float* qp = all_q.data() + static_cast<size_t>(qi) * Lq * d;
            auto qb = duckdb::Value::BLOB(reinterpret_cast<const uint8_t*>(qp), static_cast<size_t>(Lq) * d * sizeof(float));
            duckdb_certvec::g_last_core_ms.store(0.0, std::memory_order_release);
            auto td0 = std::chrono::steady_clock::now();
            auto r = is_thresh
                ? (use_par ? prep_par_th->Execute(index_dir, sidecar_dir, qb, per_q_tau[qi])
                           : prep_io_th->Execute(index_dir, sidecar_dir, qb, per_q_tau[qi]))
                : (use_par ? prep_par_tk->Execute(index_dir, sidecar_dir, qb)
                           : prep_io_tk->Execute(index_dir, sidecar_dir, qb));
            if (r->HasError()) { std::cerr << "DuckDB query err: " << r->GetError() << "\n"; std::exit(1); }
            std::unordered_set<int32_t> ret_tk;
            while (auto ch = r->Fetch()) {
                if (!is_thresh && qi >= 5) {
                    for (duckdb::idx_t rr = 0; rr < ch->size(); ++rr)
                        ret_tk.insert(ch->GetValue(0, rr).GetValue<int32_t>());
                }
            }
            double dm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            double cm = duckdb_certvec::g_last_core_ms.load(std::memory_order_acquire);
            if (qi >= 5) {
                d_ms.push_back(dm); c_ms.push_back(cm); ov_ms.push_back(std::max(0.0, dm - cm));
                c1_v.push_back(static_cast<double>(duckdb_certvec::g_last_c1_eval.load()));
                t2_v.push_back(static_cast<double>(duckdb_certvec::g_last_t2_fetched.load()));
                mb_v.push_back(static_cast<double>(duckdb_certvec::g_last_nvme_bytes.load()) / 1048576.0);
                if (!is_thresh) {
                    for (int32_t gt : oracle_top10[qi]) {
                        tot_r10_den++;
                        if (ret_tk.count(gt)) tot_r10_hit++;
                    }
                }
                if (is_thresh && use_par) {
                    auto rh = prep_th_hits->Execute(index_dir, sidecar_dir, qb, per_q_tau[qi]);
                    std::unordered_set<int32_t> ret_ids;
                    while (auto ch = rh->Fetch()) {
                        for (duckdb::idx_t rr = 0; rr < ch->size(); ++rr) {
                            int32_t id = ch->GetValue(0, rr).GetValue<int32_t>();
                            ret_ids.insert(id);
                            tot_hits++;
                            // Strict 0-slack check against independent exact brute-force stored-FP16 Oracle!
                            if (!oracle_thresh[qi].count(id)) tot_fp++;
                        }
                    }
                    for (int32_t tid : oracle_thresh[qi]) {
                        if (!ret_ids.count(tid)) tot_fn++;
                    }
                }
            }
        }
        struct Res { double e2e, core, ov, c1_avg, t2_avg, mb_avg; uint64_t fp, fn, hits, r10_hit, r10_den; };
        auto avg = [](const std::vector<double>& x) { double s = 0; for (double v : x) s += v; return x.empty() ? 0.0 : s / x.size(); };
        return Res{median_val(d_ms), median_val(c_ms), median_val(ov_ms), avg(c1_v), avg(t2_v), avg(mb_v), tot_fp, tot_fn, tot_hits, tot_r10_hit, tot_r10_den};
    };

    auto io1_tk  = bench_runner(false, false, 1);
    auto io1_th  = bench_runner(false, true,  1);
    auto par16_tk = bench_runner(true, false, n_threads);
    auto par16_th = bench_runner(true, true,  n_threads);
    duckdb_certvec::close_all_handles();

    // Native DuckDB 1.2.1 vectorized SQL baseline on BOTH Docs 768D (d=768, L=1) AND LoTTE 200k (d=128, L=32)!
    double native_1t_ms = -1.0, native_16t_ms = -1.0;
    uint64_t native_chunks = 0;
    {
        std::string meta_path = (std::ifstream(index_dir + "/field_0/tier2_meta.bin").good())
            ? (index_dir + "/field_0/tier2_meta.bin") : (index_dir + "/tier2_meta.bin");
        std::string t2_path = (std::ifstream(index_dir + "/field_0/tier2_fp16.nvme").good())
            ? (index_dir + "/field_0/tier2_fp16.nvme") : (index_dir + "/tier2_fp16.nvme");
        std::ifstream mf(meta_path, std::ios::binary);
        std::ifstream tf(t2_path, std::ios::binary);
        if (mf && tf && (d == 768 || d == 128)) {
            struct DDE { uint64_t off; uint32_t ab; uint32_t nt; };
            std::vector<DDE> metas(N);
            mf.read(reinterpret_cast<char*>(metas.data()), N * sizeof(DDE));
            con.Query("CREATE TABLE chunks_native (doc_id INT, dom_id INT, page_len INT, vec FLOAT[" + std::to_string(d) + "]);");
            duckdb::Appender app(con, "chunks_native");
            std::vector<uint16_t> raw_f16;
            duckdb::vector<duckdb::Value> arr_vals(d);
            for (uint32_t doc = 0; doc < N; ++doc) {
                int dom = static_cast<int>(doc % 5);
                int plen = static_cast<int>(50 + (doc % 300));
                if (!((dom == 0 || dom == 1) && plen <= 150)) continue;
                uint32_t nt = metas[doc].nt;
                raw_f16.resize(static_cast<size_t>(nt) * d);
                tf.seekg(static_cast<std::streamoff>(metas[doc].off), std::ios::beg);
                tf.read(reinterpret_cast<char*>(raw_f16.data()), raw_f16.size() * 2);
                for (uint32_t c = 0; c < nt; ++c) {
                    for (uint32_t j = 0; j < d; ++j) {
                        float fv = pm_certvec::f16_to_f32_scalar(raw_f16[static_cast<size_t>(c) * d + j]);
                        arr_vals[j] = duckdb::Value::FLOAT(fv);
                    }
                    app.BeginRow();
                    app.Append<int32_t>(static_cast<int32_t>(doc));
                    app.Append<int32_t>(dom);
                    app.Append<int32_t>(plen);
                    app.Append(duckdb::Value::ARRAY(duckdb::LogicalType::FLOAT, arr_vals));
                    app.EndRow();
                    native_chunks++;
                }
            }
            app.Close();
            auto run_native = [&](int thr) {
                con.Query("SET threads = " + std::to_string(thr) + ";");
                std::vector<double> ms;
                if (Lq == 1) {
                    auto prep_n = con.Prepare(
                        "SELECT doc_id, MAX(array_inner_product(vec, $1::FLOAT[" + std::to_string(d) + "])) AS score "
                        "FROM chunks_native GROUP BY doc_id ORDER BY score DESC LIMIT 10;");
                    for (int qi = 0; qi < 12; ++qi) {
                        const float* qp = all_q.data() + static_cast<size_t>(qi) * d;
                        duckdb::vector<duckdb::Value> qv(d);
                        for (uint32_t j = 0; j < d; ++j) qv[j] = duckdb::Value::FLOAT(qp[j]);
                        auto qarr = duckdb::Value::ARRAY(duckdb::LogicalType::FLOAT, qv);
                        auto t0 = std::chrono::steady_clock::now();
                        auto r = prep_n->Execute(qarr);
                        if (r->HasError()) { std::cerr << "Native DuckDB err: " << r->GetError() << "\n"; return -1.0; }
                        while (auto ch = r->Fetch()) {}
                        double dm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        if (qi >= 2) ms.push_back(dm);
                    }
                } else {
                    // Exact MaxSim SQL: sum_{l=0..Lq-1} MAX(array_inner_product(vec, q_l))
                    std::string sum_expr;
                    for (uint32_t l = 0; l < Lq; ++l) {
                        if (l > 0) sum_expr += " + ";
                        sum_expr += "MAX(array_inner_product(vec, $" + std::to_string(l + 1) + "::FLOAT[" + std::to_string(d) + "]))";
                    }
                    auto prep_n = con.Prepare(
                        "SELECT doc_id, (" + sum_expr + ") AS score FROM chunks_native GROUP BY doc_id ORDER BY score DESC LIMIT 10;");
                    for (int qi = 0; qi < 7; ++qi) {
                        duckdb::vector<duckdb::Value> params;
                        params.reserve(Lq);
                        for (uint32_t l = 0; l < Lq; ++l) {
                            const float* ql = all_q.data() + (static_cast<size_t>(qi) * Lq + l) * d;
                            duckdb::vector<duckdb::Value> qv(d);
                            for (uint32_t j = 0; j < d; ++j) qv[j] = duckdb::Value::FLOAT(ql[j]);
                            params.push_back(duckdb::Value::ARRAY(duckdb::LogicalType::FLOAT, qv));
                        }
                        auto t0 = std::chrono::steady_clock::now();
                        auto r = prep_n->Execute(params);
                        if (r->HasError()) { std::cerr << "Native DuckDB MaxSim err: " << r->GetError() << "\n"; return -1.0; }
                        while (auto ch = r->Fetch()) {}
                        double dm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        if (qi >= 2) ms.push_back(dm);
                    }
                }
                return median_val(ms);
            };
            native_1t_ms = run_native(1);
            native_16t_ms = run_native(n_threads);
        }
    }

    double io1_r10 = (io1_tk.r10_den > 0) ? (static_cast<double>(io1_tk.r10_hit) / io1_tk.r10_den) : 1.0;
    double par16_r10 = (par16_tk.r10_den > 0) ? (static_cast<double>(par16_tk.r10_hit) / par16_tk.r10_den) : 1.0;
    double th_full_rec = (par16_th.hits + par16_th.fn > 0)
        ? (static_cast<double>(par16_th.hits - par16_th.fp) / static_cast<double>(par16_th.hits - par16_th.fp + par16_th.fn)) : 1.0;
    std::cout << "[DuckDB R6] N=" << N << " d=" << d << " threads=" << n_threads
              << "\n  TableInOut(1t)   TopK: e2e=" << io1_tk.e2e << "ms core=" << io1_tk.core << "ms ov=" << io1_tk.ov << "ms R@10=" << io1_r10
              << " | Thresh: e2e=" << io1_th.e2e << "ms core=" << io1_th.core << "ms ov=" << io1_th.ov << "ms"
              << "\n  ParAgg(" << n_threads << "t)     TopK: e2e=" << par16_tk.e2e << "ms core=" << par16_tk.core << "ms ov=" << par16_tk.ov << "ms R@10=" << par16_r10
              << " | Thresh: e2e=" << par16_th.e2e << "ms core=" << par16_th.core << "ms ov=" << par16_th.ov << "ms"
              << " c1=" << par16_th.c1_avg << " t2=" << par16_th.t2_avg << " FP=" << par16_th.fp << " FN=" << par16_th.fn << "/" << par16_th.hits << " full_rec=" << th_full_rec
              << "\n  NativeDuckDB(pre-filtered " << native_chunks << " chunks): 1t=" << native_1t_ms << "ms, " << n_threads << "t=" << native_16t_ms << "ms\n";

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        jf << "{\n"
           << "  \"host\": \"duckdb_1.2.1\", \"index_dir\": \"" << index_dir << "\", \"n_docs\": " << N << ", \"d\": " << d
           << ", \"par_threads\": " << n_threads << ", \"cache_mb\": " << duckdb_certvec::g_duckdb_cache_mb << ",\n"
           << "  \"table_in_out_1t\": {\n"
           << "    \"topk\": {\"e2e_p50_ms\": " << io1_tk.e2e << ", \"core_p50_ms\": " << io1_tk.core << ", \"host_ov_ms\": " << io1_tk.ov << ", \"nvme_mb_q\": " << io1_tk.mb_avg << ", \"recall10\": " << io1_r10 << "},\n"
           << "    \"thresh\": {\"e2e_p50_ms\": " << io1_th.e2e << ", \"core_p50_ms\": " << io1_th.core << ", \"host_ov_ms\": " << io1_th.ov << ", \"nvme_mb_q\": " << io1_th.mb_avg << "}\n"
           << "  },\n"
           << "  \"parallel_agg_mt\": {\n"
           << "    \"topk\": {\"e2e_p50_ms\": " << par16_tk.e2e << ", \"core_p50_ms\": " << par16_tk.core << ", \"host_ov_ms\": " << par16_tk.ov << ", \"nvme_mb_q\": " << par16_tk.mb_avg << ", \"recall10\": " << par16_r10 << "},\n"
           << "    \"thresh\": {\"e2e_p50_ms\": " << par16_th.e2e << ", \"core_p50_ms\": " << par16_th.core << ", \"host_ov_ms\": " << par16_th.ov
           << ", \"nvme_mb_q\": " << par16_th.mb_avg << ", \"c1_avg\": " << par16_th.c1_avg << ", \"t2_avg\": " << par16_th.t2_avg
           << ", \"t2_pruned_pct\": " << (par16_th.c1_avg > 0 ? 100.0 * (1.0 - par16_th.t2_avg / par16_th.c1_avg) : 0.0)
           << ", \"false_positives\": " << par16_th.fp << ", \"false_negatives\": " << par16_th.fn << ", \"total_hits\": " << par16_th.hits << ", \"full_set_recall\": " << th_full_rec << "}\n"
           << "  },\n"
           << "  \"native_duckdb_prefiltered\": {\"chunks\": " << native_chunks << ", \"e2e_1t_p50_ms\": " << native_1t_ms << ", \"e2e_mt_p50_ms\": " << native_16t_ms << "}\n"
           << "}\n";
    }
    return 0;
}
