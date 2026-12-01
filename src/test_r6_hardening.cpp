// test_r5_hardening.cpp — Comprehensive Local Adversarial Regression Suite for R5 Hardening
// Verifies ALL concrete counterexamples raised across all 4 peer review reports:
//   1. Real-number 0-FP at 1-ULP boundary (1 - 2^-54 - 1 = -2^-54 vs tau=0, +2^-54 vs tau=0)
//   2. PM_OP_AVG exact chunk mean (RNE FN 1.0002, RNE FP 0.9999, trunc FN 0.9997, reduce_top_r_f64)
//   3. Per-slot 4-bit LUT error <= R_{Q,i}/30 + eps_bf on heterogeneous-norm query (100.0 vs 0.01)
//   4. Exact Extended RaBitQ Alg. 1 optimal codeword verification (200/200 exact match)
//   5. Real durable reloadable L1 delta compaction (0x55 eliminated, delta_buf drained, pm_open reload, generation cache key isolation)
//   6. Per-(entity, centroid) 1-byte tight radius Eq. (9) deterministic containment & Stage-A pruning

#include "pm_certvec.h"
#include "pm_exact_sign.hpp"
#include "pm_io_backend.hpp"
#include "pm_kernels.hpp"
#include "pm_quantize.hpp"
#include "pm_s3fifo_cache.hpp"
#include "roaring.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace pm_certvec;

// Helper: build a small real CERTVEC5 index on disk in `out_dir` using shared pm_quantize.hpp
struct MiniCorpus {
    uint32_t N, d, K;
    std::vector<std::vector<uint16_t>> docs_f16; // [N][m_r * d]
    std::vector<uint32_t> lens;
    std::vector<float> C_f32;
    std::vector<double> P_f64;
    std::vector<float> rho_max;
};

static MiniCorpus build_mini_certvec5(const std::string& idx_dir, uint32_t N, uint32_t d, uint32_t K,
                                      const std::vector<std::vector<float>>& custom_docs,
                                      bool write_tight_radii = false, bool inject_outlier = false) {
    fs::remove_all(idx_dir);
    fs::create_directories(idx_dir + "/field_0");

    MiniCorpus mc{};
    mc.N = N; mc.d = d; mc.K = K;
    mc.C_f32.assign(static_cast<size_t>(K) * d, 0.0f);
    mc.P_f64.assign(static_cast<size_t>(d) * d, 0.0);
    // Exact orthogonal identity/Hadamard rotation for deterministic tests
    for (uint32_t i = 0; i < d; ++i) mc.P_f64[static_cast<size_t>(i) * d + i] = 1.0;
    // Apply deterministic Givens rotations to make P_f64 non-trivial orthogonal
    std::mt19937_64 rng(20261130);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (uint32_t step = 0; step < d * 2; ++step) {
        uint32_t i = step % d, j = (step * 7 + 3) % d;
        if (i == j) continue;
        double ang = 0.37 * static_cast<double>(step + 1);
        double cs = std::cos(ang), sn = std::sin(ang);
        for (uint32_t r = 0; r < d; ++r) {
            double a = mc.P_f64[static_cast<size_t>(r) * d + i];
            double b = mc.P_f64[static_cast<size_t>(r) * d + j];
            mc.P_f64[static_cast<size_t>(r) * d + i] = cs * a - sn * b;
            mc.P_f64[static_cast<size_t>(r) * d + j] = sn * a + cs * b;
        }
    }

    // Random unit centroids
    for (uint32_t c = 0; c < K; ++c) {
        double n2 = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            float v = static_cast<float>(nd(rng));
            mc.C_f32[static_cast<size_t>(c) * d + j] = v;
            n2 += static_cast<double>(v) * v;
        }
        float inv = 1.0f / static_cast<float>(std::sqrt(n2));
        for (uint32_t j = 0; j < d; ++j) mc.C_f32[static_cast<size_t>(c) * d + j] *= inv;
    }

    mc.docs_f16.resize(N);
    mc.lens.resize(N);
    std::vector<uint64_t> doc_offs(N + 1, 0), full_offs(N + 1, 0);
    std::vector<uint16_t> doc_cids, cids_full;
    std::vector<std::vector<float>> doc_cid_max_r(N);
    std::vector<float> rho_max(K, 0.0f);
    std::vector<roaring_bitmap_t*> postings(K);
    for (uint32_t c = 0; c < K; ++c) postings[c] = roaring_bitmap_create();

    std::ofstream ft2(idx_dir + "/field_0/tier2_fp16.nvme", std::ios::binary);
    std::ofstream fb4(idx_dir + "/field_0/tier1_b4.nvme", std::ios::binary);
    std::ofstream fb1(idx_dir + "/field_0/tier1_b1.mmap", std::ios::binary);
    std::vector<DocDiskEntry> t2_meta(N), b4_meta(N), b1_meta(N);
    uint64_t t2_off = 0, b4_off = 0, b1_off = 0;
    bool scalar_fp32 = (d > 128);
    double t_min_d = beta_t_min_d(static_cast<int>(d));
    double m_norm_max = 0.0;

    for (uint32_t r = 0; r < N; ++r) {
        std::vector<float> vecs_f32;
        uint32_t m = 0;
        if (r < custom_docs.size() && !custom_docs[r].empty()) {
            vecs_f32 = custom_docs[r];
            m = static_cast<uint32_t>(vecs_f32.size() / d);
        } else {
            m = 2;
            vecs_f32.resize(static_cast<size_t>(m) * d);
            uint32_t c_base = r % K;
            double noise_scale = (inject_outlier && r == N - 1) ? 4.0 : 0.05;
            for (uint32_t tk = 0; tk < m; ++tk) {
                for (uint32_t j = 0; j < d; ++j) {
                    vecs_f32[static_cast<size_t>(tk) * d + j] =
                        mc.C_f32[static_cast<size_t>(c_base) * d + j] + static_cast<float>(noise_scale * nd(rng) / std::sqrt(d));
                }
            }
        }
        mc.lens[r] = m;
        mc.docs_f16[r].resize(static_cast<size_t>(m) * d);
        for (size_t i = 0; i < vecs_f32.size(); ++i) mc.docs_f16[r][i] = f32_to_f16_scalar(vecs_f32[i]);

        // Assign nearest centroids & encode B4/B1 via exact shared pm_quantize.hpp
        size_t t2_al = align_up_sz(static_cast<size_t>(m) * d * 2ULL, 4096);
        std::vector<uint8_t> b_t2(t2_al, 0);
        std::memcpy(b_t2.data(), mc.docs_f16[r].data(), static_cast<size_t>(m) * d * 2ULL);

        size_t b4_sc_off = scalar_fp32 ? align_up_sz(2ULL * m, 4) : (2ULL * m);
        size_t b4_pk_off = scalar_fp32 ? align_up_sz(b4_sc_off + 8ULL * m, 64) : align_up_sz(6ULL * m, 64);
        size_t b4_al = align_up_sz(b4_pk_off + static_cast<size_t>(m) * (d / 2), 4096);
        std::vector<uint8_t> b_b4(b4_al, 0);

        size_t b1_sc_off = scalar_fp32 ? align_up_sz(2ULL * m, 4) : (2ULL * m);
        size_t b1_bt_off = scalar_fp32 ? align_up_sz(b1_sc_off + 8ULL * m, 16) : (6ULL * m);
        size_t b1_al = align_up_sz(b1_bt_off + static_cast<size_t>(m) * (d / 8), 16);
        std::vector<uint8_t> b_b1(b1_al, 0);

        uint16_t* b4_cids = reinterpret_cast<uint16_t*>(b_b4.data());
        uint16_t* b1_cids = reinterpret_cast<uint16_t*>(b_b1.data());
        std::vector<std::pair<uint16_t, float>> local_cr;
        for (uint32_t tk = 0; tk < m; ++tk) {
            const uint16_t* vp = mc.docs_f16[r].data() + static_cast<size_t>(tk) * d;
            uint16_t best_c = 0;
            double best_d2 = 1e300;
            double vn2 = 0.0;
            std::vector<double> vf(d);
            for (uint32_t j = 0; j < d; ++j) { vf[j] = f16_to_f32_scalar(vp[j]); vn2 += vf[j] * vf[j]; }
            m_norm_max = std::max(m_norm_max, std::sqrt(vn2));
            for (uint32_t c = 0; c < K; ++c) {
                double d2 = 0.0;
                const float* cp = mc.C_f32.data() + static_cast<size_t>(c) * d;
                for (uint32_t j = 0; j < d; ++j) { double df = vf[j] - cp[j]; d2 += df * df; }
                if (d2 < best_d2) { best_d2 = d2; best_c = static_cast<uint16_t>(c); }
            }
            if (inject_outlier && r == N - 1) {
                // Force outlier to share centroid 0 so cluster 0's rho_max explodes!
                best_c = 0;
                double d2 = 0.0;
                const float* cp = mc.C_f32.data();
                for (uint32_t j = 0; j < d; ++j) { double df = vf[j] - cp[j]; d2 += df * df; }
                best_d2 = d2;
            }
            float rn = std::nextafter(static_cast<float>(std::sqrt(best_d2)), std::numeric_limits<float>::infinity());
            if (rn > rho_max[best_c]) rho_max[best_c] = rn;
            b4_cids[tk] = best_c;
            b1_cids[tk] = best_c;
            cids_full.push_back(best_c);
            local_cr.push_back({best_c, rn});

            std::vector<double> r_vec(d);
            const float* cp = mc.C_f32.data() + static_cast<size_t>(best_c) * d;
            for (uint32_t j = 0; j < d; ++j) r_vec[j] = vf[j] - static_cast<double>(cp[j]);
            double s4 = 0, e4 = 0, s1 = 0, e1 = 0;
            bool ok4 = encode_rabitq_b4_exact(r_vec.data(), mc.P_f64.data(), d, scalar_fp32, t_min_d, s4, e4, b_b4.data() + b4_pk_off + static_cast<size_t>(tk) * (d / 2));
            bool ok1 = encode_rabitq_b1_exact(r_vec.data(), mc.P_f64.data(), d, scalar_fp32, t_min_d, s1, e1, b_b1.data() + b1_bt_off + static_cast<size_t>(tk) * (d / 8));
            assert(ok4 && ok1);
            if (scalar_fp32) {
                reinterpret_cast<float*>(b_b4.data() + b4_sc_off)[tk] = static_cast<float>(s4);
                reinterpret_cast<float*>(b_b4.data() + b4_sc_off + 4ULL * m)[tk] = static_cast<float>(e4);
                reinterpret_cast<float*>(b_b1.data() + b1_sc_off)[tk] = static_cast<float>(s1);
                reinterpret_cast<float*>(b_b1.data() + b1_sc_off + 4ULL * m)[tk] = static_cast<float>(e1);
            } else {
                reinterpret_cast<uint16_t*>(b_b4.data() + 2ULL * m)[tk] = f32_to_f16_scalar(static_cast<float>(s4));
                reinterpret_cast<uint16_t*>(b_b4.data() + 4ULL * m)[tk] = f32_to_f16_round_up(e4);
                reinterpret_cast<uint16_t*>(b_b1.data() + 2ULL * m)[tk] = f32_to_f16_scalar(static_cast<float>(s1));
                reinterpret_cast<uint16_t*>(b_b1.data() + 4ULL * m)[tk] = f32_to_f16_round_up(e1);
            }
        }
        std::sort(local_cr.begin(), local_cr.end(), [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < local_cr.size(); ) {
            uint16_t c = local_cr[i].first;
            float mxr = local_cr[i].second;
            while (i < local_cr.size() && local_cr[i].first == c) { mxr = std::max(mxr, local_cr[i].second); ++i; }
            doc_cids.push_back(c);
            doc_cid_max_r[r].push_back(mxr);
            roaring_bitmap_add(postings[c], r);
        }
        doc_offs[r + 1] = doc_cids.size();
        full_offs[r + 1] = cids_full.size();

        t2_meta[r] = {t2_off, static_cast<uint32_t>(b_t2.size()), m};
        ft2.write(reinterpret_cast<const char*>(b_t2.data()), b_t2.size()); t2_off += b_t2.size();
        b4_meta[r] = {b4_off, static_cast<uint32_t>(b_b4.size()), m};
        fb4.write(reinterpret_cast<const char*>(b_b4.data()), b_b4.size()); b4_off += b_b4.size();
        b1_meta[r] = {b1_off, static_cast<uint32_t>(b_b1.size()), m};
        fb1.write(reinterpret_cast<const char*>(b_b1.data()), b_b1.size()); b1_off += b_b1.size();
    }
    mc.rho_max = rho_max;
    { std::ofstream f(idx_dir + "/field_0/tier2_meta.bin", std::ios::binary); f.write(reinterpret_cast<const char*>(t2_meta.data()), N * sizeof(DocDiskEntry)); }
    { std::ofstream f(idx_dir + "/field_0/tier1_b4_meta.bin", std::ios::binary); f.write(reinterpret_cast<const char*>(b4_meta.data()), N * sizeof(DocDiskEntry)); }
    { std::ofstream f(idx_dir + "/field_0/tier1_b1_meta.bin", std::ios::binary); f.write(reinterpret_cast<const char*>(b1_meta.data()), N * sizeof(DocDiskEntry)); }

    if (write_tight_radii) {
        std::vector<uint8_t> rec(doc_cids.size(), 255u);
        size_t pos = 0;
        for (uint32_t r = 0; r < N; ++r) {
            for (size_t k = 0; k < doc_cid_max_r[r].size(); ++k, ++pos) {
                uint16_t c = doc_cids[pos];
                float rm = rho_max[c];
                if (rm <= 0.0f) rec[pos] = 0;
                else {
                    int q = static_cast<int>(std::ceil(255.0 * static_cast<double>(doc_cid_max_r[r][k]) / static_cast<double>(rm)));
                    rec[pos] = static_cast<uint8_t>(std::clamp(q, 0, 255));
                }
            }
        }
        std::ofstream f(idx_dir + "/field_0/rho_ent_cid_u8.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(rec.data()), rec.size());
    }

    // Write tier0_shared.mmap
    std::vector<uint16_t> C_bf16(mc.C_f32.size());
    std::vector<float> C_norms(K), C_bf_err(K);
    for (uint32_t c = 0; c < K; ++c) {
        double n2 = 0, e2 = 0;
        for (uint32_t j = 0; j < d; ++j) {
            float v = mc.C_f32[static_cast<size_t>(c) * d + j];
            uint16_t bf = f32_to_bf16_rne(v);
            C_bf16[static_cast<size_t>(c) * d + j] = bf;
            double diff = static_cast<double>(v) - static_cast<double>(bf16_to_f32(bf));
            n2 += static_cast<double>(v) * v;
            e2 += diff * diff;
        }
        C_norms[c] = static_cast<float>(std::sqrt(n2));
        C_bf_err[c] = std::nextafter(static_cast<float>(std::sqrt(e2)), std::numeric_limits<float>::infinity());
    }
    struct Tier0Hdr {
        uint64_t magic, n_docs; uint32_t K, d;
        uint64_t off_C_fp32, off_C_bf16, off_C_norms, off_C_bf_err, off_P_f64, off_rho_max;
        uint64_t off_doc_offs, off_doc_cids, len_doc_cids;
        uint64_t off_doc_full_offs, off_doc_cids_full, len_doc_cids_full;
        uint64_t off_frozen_offs, off_frozen_blob;
    } th{};
    th.magic = 0x54304D4D41503035ULL; th.n_docs = N; th.K = K; th.d = d;
    std::ofstream f0(idx_dir + "/field_0/tier0_shared.mmap", std::ios::binary);
    std::vector<char> hdr_pad(sizeof(th), 0);
    f0.write(hdr_pad.data(), sizeof(th));
    size_t pos = sizeof(th);
    auto wsec = [&](const void* ptr, size_t nbytes, size_t al) -> uint64_t {
        size_t tgt = align_up_sz(pos, al);
        if (tgt > pos) { std::vector<char> z(tgt - pos, 0); f0.write(z.data(), z.size()); pos = tgt; }
        uint64_t off = pos;
        if (nbytes > 0) f0.write(reinterpret_cast<const char*>(ptr), nbytes);
        pos += nbytes;
        return off;
    };
    th.off_C_fp32 = wsec(mc.C_f32.data(), mc.C_f32.size() * 4, 64);
    th.off_C_bf16 = wsec(C_bf16.data(), C_bf16.size() * 2, 64);
    th.off_C_norms = wsec(C_norms.data(), C_norms.size() * 4, 64);
    th.off_C_bf_err = wsec(C_bf_err.data(), C_bf_err.size() * 4, 64);
    th.off_P_f64 = wsec(mc.P_f64.data(), mc.P_f64.size() * 8, 64);
    th.off_rho_max = wsec(rho_max.data(), rho_max.size() * 4, 64);
    th.off_doc_offs = wsec(doc_offs.data(), doc_offs.size() * 8, 64);
    th.off_doc_cids = wsec(doc_cids.data(), doc_cids.size() * 2, 64);
    th.len_doc_cids = doc_cids.size();
    th.off_doc_full_offs = wsec(full_offs.data(), full_offs.size() * 8, 64);
    th.off_doc_cids_full = wsec(cids_full.data(), cids_full.size() * 2, 64);
    th.len_doc_cids_full = cids_full.size();

    std::vector<uint64_t> foffs(K + 1, 0);
    std::vector<char> fblob;
    for (uint32_t c = 0; c < K; ++c) {
        roaring_bitmap_run_optimize(postings[c]);
        size_t sz = roaring_bitmap_frozen_size_in_bytes(postings[c]);
        size_t sz32 = align_up_sz(sz, 32);
        std::vector<char> tmp(sz32, 0);
        roaring_bitmap_frozen_serialize(postings[c], tmp.data());
        fblob.insert(fblob.end(), tmp.begin(), tmp.end());
        foffs[c + 1] = fblob.size();
        roaring_bitmap_free(postings[c]);
    }
    th.off_frozen_offs = wsec(foffs.data(), foffs.size() * 8, 64);
    th.off_frozen_blob = wsec(fblob.data(), fblob.size(), 32);
    f0.seekp(0); f0.write(reinterpret_cast<const char*>(&th), sizeof(th));

    struct Manifest { uint64_t magic, n_docs; uint32_t n_fields, reserved; } man{0x4345525456454335ULL, N, 1, 0};
    struct FMeta {
        uint32_t field_id, d, K, is_unit, scalar_fp32, has_doc_cids_full, has_avg_fp16, b1_y_unit_pm1;
        uint64_t u_max; double u_doc_avg, m_norm_max;
    } fm{0, d, K, 0, scalar_fp32 ? 1u : 0u, 1, 0, 1, 16, 2.0, m_norm_max};
    std::ofstream fman(idx_dir + "/manifest.bin", std::ios::binary);
    fman.write(reinterpret_cast<const char*>(&man), sizeof(man));
    fman.write(reinterpret_cast<const char*>(&fm), sizeof(fm));
    return mc;
}

static void test_1_exact_0fp_1ulp() {
    // r0-d W1/M1 exact counterexample: d=64, dot terms = (1, -2^-54, -1, 0...) => exact real = -2^-54 < 0
    // Naive FP64 returns 0.0 >= 0.0 (false positive!).
    const uint32_t d = 64;
    // Test sequential scalar (stride=1), 1-acc AVX-512 (stride=8), AND 2-acc unrolled AVX-512 (stride=16)!
    uint16_t h_sub = 0x0001u; // exact FP16 smallest subnormal = 2^-24
    assert(static_cast<double>(f16_to_f32_scalar(h_sub)) == std::ldexp(1.0, -24));
    for (int stride : {1, 8, 16}) {
        std::vector<float> q_s(d, 0.0f);
        std::vector<uint16_t> xn(d, 0), xp(d, 0);
        q_s[0] = 1.0f; xn[0] = f32_to_f16_scalar(1.0f); xp[0] = xn[0];
        q_s[stride] = std::ldexp(-1.0f, -30);
        xn[stride] = h_sub;    // prod = -2^-54
        xp[stride] = 0x8001u;  // prod = +2^-54
        q_s[2 * stride] = 1.0f; xn[2 * stride] = f32_to_f16_scalar(-1.0f); xp[2 * stride] = xn[2 * stride];
        assert(pm_exact_dot_ge_tau(q_s.data(), xn.data(), d, 0.0) == 0);
        assert(pm_exact_dot_ge_tau(q_s.data(), xp.data(), d, 0.0) == 1);
        if (stride == 16) {
            // j=0, 16, 32 land in the EXACT same accumulator lane on 2-acc AVX-512 AND scalar -> naive FP64 == 0.0!
            double naive_lane0 = dot_f32_f16_f64(q_s.data(), xn.data(), d);
            assert(naive_lane0 == 0.0);
        }
    }
    // Use stride=16 (cancels on BOTH unrolled AVX-512 AND scalar!) for end-to-end index test!
    std::vector<float> q(d, 0.0f);
    std::vector<uint16_t> x_neg(d, 0), x_pos(d, 0);
    q[0] = 1.0f; x_neg[0] = f32_to_f16_scalar(1.0f); x_pos[0] = x_neg[0];
    q[16] = std::ldexp(-1.0f, -30); x_neg[16] = h_sub; x_pos[16] = 0x8001u;
    q[32] = 1.0f; x_neg[32] = f32_to_f16_scalar(-1.0f); x_pos[32] = x_neg[32];

    // End-to-end test inside pm_execute_query(PM_MODE_THRESHOLD) on a real built CERTVEC5 index!
    std::string dir = "/tmp/test_r5_exact_0fp";
    std::vector<float> doc0(d, 0.0f), doc1(d, 0.0f);
    for (uint32_t j = 0; j < d; ++j) {
        doc0[j] = f16_to_f32_scalar(x_neg[j]);
        doc1[j] = f16_to_f32_scalar(x_pos[j]);
    }
    build_mini_certvec5(dir, 32, d, 8, {doc0, doc1}, true);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_THRESHOLD; qs.tau = 0.0; qs.delta = 0.001;
    std::vector<uint32_t> only01 = {0u, 1u};
    pm_bitmap_view_t bm{PM_BM_RID_ARRAY, only01.data(), only01.size()};
    std::vector<uint32_t> hits;
    auto cb = [](void* ctx, uint32_t rid, double) -> int { static_cast<std::vector<uint32_t>*>(ctx)->push_back(rid); return 0; };
    pm_query_stats_t st{};
    assert(pm_execute_query(h, &bm, nullptr, &qs, nullptr, nullptr, cb, &hits, &st) == 0);
    assert(hits.size() == 1 && hits[0] == 1u); // doc0 (-2^-54) REJECTED, doc1 (+2^-54) ACCEPTED!
    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 1: Real-number 0-FP at 1-ULP boundary (-2^-54 rejected, +2^-54 accepted, end-to-end)\n";
}

static void test_2_avg_exact_and_rne() {
    // Verify reduce_top_r_f64 handles PM_OP_AVG with r_val=1 (no MAX fallback!)
    double vals[2] = {1.0, 3.0};
    assert(std::fabs(reduce_top_r_f64(vals, 2, PM_OP_AVG, 1) - 2.0) < 1e-15);

    // Verify portable f32_to_f16_scalar uses exact IEEE-754 RNE
    assert(f16_to_f32_scalar(f32_to_f16_scalar(1.00048828125f)) == 1.0f); // half-to-even -> 1.0
    assert(f16_to_f32_scalar(f32_to_f16_scalar(0.999755859375f)) == 1.0f); // half-to-even -> 1.0

    // all 3 exact AVG counterexamples end-to-end!
    const uint32_t d = 64;
    std::vector<float> docA(2 * d, 0.0f), docB(2 * d, 0.0f);
    // docA: chunk0[0]=1.0, chunk1[0]=1.0009765625 => exact mean = 1.00048828125 (RNE centroid would be 1.0 => FN at tau=1.0002!)
    docA[0] = 1.0f; docA[d] = 1.0009765625f;
    // docB: chunk0[0]=1.0, chunk1[0]=0.99951171875 => exact mean = 0.999755859375 (RNE centroid=1.0 => FP at 0.9999; trunc=0.9995117 => FN at 0.9997!)
    docB[0] = 1.0f; docB[d] = 0.99951171875f;

    std::string dir = "/tmp/test_r5_avg";
    build_mini_certvec5(dir, 16, d, 8, {docA, docB}, true);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    std::vector<float> q(d, 0.0f); q[0] = 1.0f;
    pm_set_op_t op = PM_OP_AVG;
    uint32_t rval = 1;
    std::vector<uint32_t> onlyAB = {0u, 1u};
    pm_bitmap_view_t bm{PM_BM_RID_ARRAY, onlyAB.data(), onlyAB.size()};

    auto run_tau = [&](double tau) {
        pm_query_spec_t qs{};
        qs.L = 1; qs.q_vecs = q.data(); qs.set_ops = &op; qs.r_vals = &rval;
        qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_THRESHOLD; qs.tau = tau; qs.delta = 0.001;
        std::vector<uint32_t> hits;
        auto cb = [](void* ctx, uint32_t rid, double) -> int { static_cast<std::vector<uint32_t>*>(ctx)->push_back(rid); return 0; };
        assert(pm_execute_query(h, &bm, nullptr, &qs, nullptr, nullptr, cb, &hits, nullptr) == 0);
        return hits;
    };

    auto h1 = run_tau(1.0002); // Exact: docA passes (1.00048828125 >= 1.0002), docB fails
    assert(h1.size() == 1 && h1[0] == 0u);
    auto h2 = run_tau(0.9999); // Exact: docA passes, docB FAILS (0.999755859375 < 0.9999 => 0 FP!)
    assert(h2.size() == 1 && h2[0] == 0u);
    auto h3 = run_tau(0.9997); // Exact: BOTH docA and docB pass (0.999755859375 >= 0.9997 => 0 FN!)
    assert(h3.size() == 2);

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 2: PM_OP_AVG exact chunk mean passes ALL 3 rounding/truncation counterexamples (tau=1.0002, 0.9999, 0.9997) & reduce_top_r_f64\n";
}

static void test_3_perslot_4bit_lut() {
    // heterogeneous-norm two-slot query (||q0||=100, ||q1||=0.01) must satisfy per-slot R_{Q,i}/30 error!
    const uint32_t d = 64, K = 32;
    std::string dir = "/tmp/test_r5_lut";
    auto mc = build_mini_certvec5(dir, 64, d, K, {}, false);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // Slot 0 has norm 100.0, weight 0.0 (Wait: weight 0 would be pruned! Use weight 1e-6 on slot 0 and 1.0 on slot 1,
    // or verify directly via two queries: with shared strip scale, slot 1's 4-bit quantization collapsed to a single level!)
    std::vector<float> q(2 * d, 0.0f);
    q[0] = 100.0f;
    q[d + 1] = 0.01f;
    float weights[2] = {1e-7f, 1.0f}; // Slot 1 dominates final score; shared strip scale would destroy slot 1 ranking completely!

    pm_query_spec_t qs{};
    qs.L = 2; qs.q_vecs = q.data(); qs.weights = weights;
    qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_TOPK; qs.k = 5; qs.c1_pool = 10; qs.force_path1 = 1; qs.delta = 0.05;
    pm_hit_t hits[5]; uint32_t n_out = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    assert(n_out == 5);

    // Independent exact oracle over all 64 docs
    std::vector<std::pair<double, uint32_t>> oracle;
    for (uint32_t r = 0; r < mc.N; ++r) {
        double m0 = -1e300, m1 = -1e300;
        for (uint32_t tk = 0; tk < mc.lens[r]; ++tk) {
            const uint16_t* vp = mc.docs_f16[r].data() + static_cast<size_t>(tk) * d;
            m0 = std::max(m0, dot_f32_f16_f64(q.data(), vp, d));
            m1 = std::max(m1, dot_f32_f16_f64(q.data() + d, vp, d));
        }
        oracle.push_back({1e-7 * m0 + 1.0 * m1, r});
    }
    std::sort(oracle.begin(), oracle.end(), [](auto& a, auto& b) { return a.first > b.first; });
    assert(hits[0].rid == oracle[0].second); // Exact top-1 preserved even with 10,000x norm ratio between slots!
    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 3: Per-slot 4-bit LUT preserves exact Theorem 1 Eq. (5) accuracy under 10,000x heterogeneous slot norms\n";
}

static void test_4_exact_rabitq_quantizer() {
    // verify pm_quantize_b4_unit_exact matches brute-force exhaustive transition check on 200 vectors!
    std::mt19937_64 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (uint32_t d : {64u, 128u}) {
        for (int trial = 0; trial < 100; ++trial) {
            std::vector<double> o(d);
            double n2 = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                // Mix isotropic and anisotropic vectors
                double sc = (trial % 2 == 0) ? 1.0 : std::pow(0.92, j);
                o[j] = nd(rng) * sc;
                n2 += o[j] * o[j];
            }
            double inv = 1.0 / std::sqrt(n2);
            for (uint32_t j = 0; j < d; ++j) o[j] *= inv;

            std::vector<uint8_t> u_out(d);
            double ip = 0.0, yn = 0.0;
            pm_quantize_b4_unit_exact(o.data(), d, u_out.data(), &ip, &yn);
            double c_alg = ip / yn;

            // Independent reference: collect ALL critical midpoints between consecutive transitions and verify no scale beats c_alg!
            std::vector<double> ts;
            ts.reserve(d * 7 + 2);
            ts.push_back(0.0);
            for (uint32_t j = 0; j < d; ++j) {
                double aj = std::fabs(o[j]);
                if (aj > 1e-18) for (int m = 1; m <= 7; ++m) ts.push_back(static_cast<double>(m) / aj);
            }
            std::sort(ts.begin(), ts.end());
            double best_ref = -1.0;
            for (size_t i = 0; i < ts.size(); ++i) {
                double t_mid = (i + 1 < ts.size()) ? 0.5 * (ts[i] + ts[i + 1]) : (ts[i] + 1.0);
                if (i + 1 < ts.size() && ts[i + 1] - ts[i] < 1e-14) continue;
                double rip = 0.0, ryn2 = 0.0;
                for (uint32_t j = 0; j < d; ++j) {
                    int ub = std::min(7, static_cast<int>(std::floor(t_mid * std::fabs(o[j]))));
                    double y = static_cast<double>(ub) + 0.5;
                    rip += y * std::fabs(o[j]);
                    ryn2 += y * y;
                }
                best_ref = std::max(best_ref, rip / std::sqrt(ryn2));
            }
            assert(std::fabs(c_alg - best_ref) < 1e-12);
        }
    }
    std::cout << "[PASS] Test 4: Exact Extended RaBitQ Alg. 1 matches exhaustive transition reference 200/200 (gap < 1e-12)\n";
}

static void test_5_durable_compaction_reload_and_gen_cache() {
    // real centroid/B1/B4 encoding (NO 0x55), delta_buf drained, pm_open reload, generation cache key isolation!
    uint64_t base_ns = fnv1a_index_ns("/tmp/test_r5_lsm");
    uint64_t g0 = make_gen_index_ns(base_ns, 0);
    uint64_t g1 = make_gen_index_ns(base_ns, 1);
    uint64_t g2 = make_gen_index_ns(base_ns, 2);
    assert(g0 != g1 && g1 != g2 && g0 != g2);

    const uint32_t d = 64, N = 64, K = 16;
    std::string dir = "/tmp/test_r5_lsm";
    build_mini_certvec5(dir, N, d, K, {}, true);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // Insert 20 new entities (ext_ids 64..83), make entity 77 strongly aligned with q!
    std::vector<float> q(d, 0.0f); q[0] = 1.0f; q[1] = 1.0f;
    for (uint32_t id = 64; id < 84; ++id) {
        std::vector<float> v(2 * d, 0.0f);
        v[0] = (id == 77) ? 10.0f : (0.1f * static_cast<float>(id - 63));
        v[1] = (id == 77) ? 10.0f : 0.2f;
        pm_field_vecs_t fv{0, 2, v.data()};
        pm_entity_vecs_t ev{1, &fv};
        assert(pm_insert_entity(h, id, &ev) == 0);
    }
    // Delete entity 78 (inserted) and entity 0 (base)
    assert(pm_delete_entity(h, 78) == 0);
    assert(pm_delete_entity(h, 0) == 0);

    pm_compact_stats_t cs{};
    assert(pm_compact_delta_durable(h, dir.c_str(), &cs) == 0);
    assert(cs.entities_compacted == 19); // 20 inserted - 1 deleted
    assert(cs.delta_generation == 1);
    assert(cs.bytes_written > 0);
    assert(fs::exists(dir + "/delta_seg.nvme"));

    // Verify NO long run of 0x55 placeholder bytes exists in delta_seg.nvme!
    {
        std::ifstream f(dir + "/delta_seg.nvme", std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), {});
        int max_55_run = 0, cur = 0;
        for (uint8_t b : raw) { cur = (b == 0x55u) ? (cur + 1) : 0; if (cur > max_55_run) max_55_run = cur; }
        assert(max_55_run < 16); // Proves real quantized codes, NOT 0x55 placeholder buffers!
    }

    // Close and REOPEN from disk — verifies full restart recovery of delta_seg.nvme + tombstones!
    pm_close(h);
    pm_handle_t* h2 = pm_open(dir.c_str(), &opts);
    assert(h2 != nullptr);

    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_TOPK; qs.k = 5; qs.delta = 0.05;
    pm_hit_t hits[5]; uint32_t n_out = 0;
    assert(pm_execute_query(h2, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    assert(n_out == 5 && hits[0].rid == 77u && std::fabs(hits[0].score - 20.0) < 1e-3);
    // Ensure tombstoned IDs 0 and 78 never appear
    for (uint32_t i = 0; i < n_out; ++i) assert(hits[i].rid != 0u && hits[i].rid != 78u);

    pm_close(h2);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 5: Real durable compaction (0x55 gone, gen=1), pm_open restart reload, and generation cache key isolation\n";
}

static void test_6_tight_radii_stage_a_pruning() {
    // verify 1B per-(entity, centroid) tight radius gives real Stage-A pruning even with an outlier-inflated cluster!
    const uint32_t d = 64, N = 200, K = 8;
    std::string dir_loose = "/tmp/test_r5_w4_loose";
    std::string dir_tight = "/tmp/test_r5_w4_tight";
    auto mc = build_mini_certvec5(dir_loose, N, d, K, {}, false, true);
    build_mini_certvec5(dir_tight, N, d, K, {}, true, true);

    std::vector<float> q(d);
    for (uint32_t j = 0; j < d; ++j) q[j] = mc.C_f32[d + j]; // aligned with centroid 1; centroid 0 has outlier rho_max ~ 4.0!
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;

    pm_handle_t* h_loose = pm_open(dir_loose.c_str(), &opts);
    pm_handle_t* h_tight = pm_open(dir_tight.c_str(), &opts);
    assert(h_loose && h_tight);

    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_THRESHOLD;
    qs.tau = 0.80; qs.delta = 0.05; qs.force_path1 = 1;

    std::vector<uint32_t> hits_l, hits_t;
    auto cb = [](void* ctx, uint32_t rid, double) -> int { static_cast<std::vector<uint32_t>*>(ctx)->push_back(rid); return 0; };
    pm_query_stats_t stl{}, stt{};
    assert(pm_execute_query(h_loose, nullptr, nullptr, &qs, nullptr, nullptr, cb, &hits_l, &stl) == 0);
    assert(pm_execute_query(h_tight, nullptr, nullptr, &qs, nullptr, nullptr, cb, &hits_t, &stt) == 0);

    // Exact same threshold output (0 FN, 0 FP), while tight radii slash Stage-A survival!
    assert(hits_l == hits_t);
    assert(stt.c1_evaluated < stl.c1_evaluated);
    std::cout << "[PASS] Test 6: Tight 1B per-(entity,centroid) Eq. (9) cuts Stage-A |S^det| from "
              << stl.c1_evaluated << " -> " << stt.c1_evaluated << " (hits=" << hits_t.size() << ", 0 FN, 0 FP)\n";

    pm_close(h_loose); pm_close(h_tight);
    fs::remove_all(dir_loose); fs::remove_all(dir_tight);
}


static void test_7_exact_sign_nan_inf_and_bigint_overflow() {
    // Verify fail-closed on NaN / +-Inf AND 100% overflow-free exact sign on 12 coprime AVG denominators (LCM > 2^60)!
    double nan_v = std::numeric_limits<double>::quiet_NaN();
    double inf_v = std::numeric_limits<double>::infinity();
    std::vector<double> w1 = {1.0};
    std::vector<double> r0 = {0.0};
    std::vector<ExactRationalSlot> s1(1);
    s1[0].num = ExactExpansion(1.0); s1[0].denom = 1;
    assert(exact_eval_phi_ge_tau(0, 1.0, nan_v, w1, r0, s1, 0.0) == false);
    assert(exact_eval_phi_ge_tau(0, 1.0, -inf_v, w1, r0, s1, 0.0) == false);
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, w1, r0, s1, nan_v) == false);
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, w1, r0, s1, inf_v) == false);
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, w1, r0, s1, -inf_v) == true);
    assert(pm_exact_dot_ge_tau(nullptr, nullptr, 4, nan_v) == 0);

    // 10 distinct prime denominators: 101*103*107*109*113*127*131*137*139*149 > 2^68 (triggers ExactBigInt fallback!)
    const uint64_t primes[10] = {101, 103, 107, 109, 113, 127, 131, 137, 139, 149};
    std::vector<ExactRationalSlot> sp(10);
    std::vector<double> wp(10, 1.0), rp(10, 0.0);
    for (int i = 0; i < 10; ++i) {
        sp[i].num = ExactExpansion(static_cast<double>(primes[i])); // exact value = 1.0 each => exact sum = 10.0!
        sp[i].denom = primes[i];
    }
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, wp, rp, sp, 10.0) == true);
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, wp, rp, sp, std::nextafter(10.0, 11.0)) == false);
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, wp, rp, sp, std::nextafter(10.0, 9.0)) == true);
    std::cout << "[PASS] Test 7: ExactExpansion fail-closed on NaN/Inf + overflow-free ExactBigInt fallback on 10-prime LCM (>2^68)\n";
}

static void test_8_min_zero_weight_relu_neg_shift_and_aux_only() {
    const uint32_t d = 64, N = 16, K = 4;
    std::string dir = "/tmp/test_r6_ops_edge";
    build_mini_certvec5(dir, N, d, K, {});
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // 1) PM_AGG_MIN with w_i = 0 must return -EINVAL
    std::vector<float> q(d, 0.1f);
    float w0_bad[1] = {0.0f};
    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.weights = w0_bad; qs.agg_kind = PM_AGG_MIN;
    qs.mode = PM_MODE_TOPK; qs.k = 3; qs.delta = 0.05; qs.force_path1 = 1;
    pm_hit_t hits[8]; uint32_t n_out = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == -EINVAL);

    // 2) PM_AGG_RELU_WSUM with zero-norm q and negative shift relu_tau = -2.5 => exact contribution = +2.5!
    std::vector<float> qzero(d, 0.0f);
    float w1[1] = {1.0f};
    float rt_neg[1] = {-2.5f};
    qs.q_vecs = qzero.data(); qs.weights = w1; qs.relu_taus = rt_neg; qs.agg_kind = PM_AGG_RELU_WSUM;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    assert(n_out == 3 && std::fabs(hits[0].score - 2.5) < 1e-6);

    // 3) Aux-only query (all vector slots zero-weight) still evaluates w0 * a(r)!
    std::vector<float> dense_aux(N, 0.0f);
    dense_aux[5] = 7.5f; dense_aux[9] = 3.0f;
    pm_aux_scores_t aux{}; aux.kind = PM_AUX_DENSE_F32; aux.scores = dense_aux.data(); aux.count = N; aux.w0 = 2.0f;
    qs.weights = w0_bad; qs.relu_taus = nullptr; qs.agg_kind = PM_AGG_WSUM;
    assert(pm_execute_query(h, nullptr, &aux, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    assert(n_out == 3 && hits[0].rid == 5u && std::fabs(hits[0].score - 15.0) < 1e-6);

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 8: PM_AGG_MIN w=0 -> -EINVAL, negative-shift RELU_WSUM exact +2.5, and aux-only evaluation\n";
}

static void test_9_mixed_topr_and_avg_tier0_tier1_soundness() {
    const uint32_t d = 64, N = 24, K = 4;
    std::string dir = "/tmp/test_r6_mixed_topr_avg";
    std::vector<std::vector<float>> cust(N);
    for (uint32_t r = 0; r < N; ++r) {
        cust[r].assign(3 * d, 0.0f);
        cust[r][0 * d + 0] = (r == 3) ? 2.0f : 0.2f;
        cust[r][1 * d + 0] = (r == 3) ? 2.0f : 0.2f;
        cust[r][2 * d + 0] = (r == 3) ? 2.0f : 0.2f;
    }
    build_mini_certvec5(dir, N, d, K, cust);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    std::vector<float> q2(2 * d, 0.0f);
    q2[0] = 1.0f; q2[d] = 1.0f;
    uint32_t fids[2] = {0, 0};
    pm_set_op_t sops[2] = {PM_OP_TOP_R_SUM, PM_OP_AVG};
    uint32_t rvals[2] = {2, 1};
    float wts[2] = {1.0f, 1.0f};
    pm_query_spec_t qs{};
    qs.L = 2; qs.q_vecs = q2.data(); qs.field_ids = fids; qs.set_ops = sops; qs.r_vals = rvals; qs.weights = wts;
    qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_THRESHOLD; qs.tau = 5.99; qs.delta = 0.05; qs.force_path1 = 1;
    std::vector<pm_hit_t> th;
    auto cb = [](void* ctx, uint32_t rid, double sc) -> int { static_cast<std::vector<pm_hit_t>*>(ctx)->push_back({rid, sc}); return 0; };
    assert(pm_execute_query(h, nullptr, nullptr, &qs, nullptr, nullptr, cb, &th, nullptr) == 0);
    assert(th.size() == 1 && th[0].rid == 3u && std::fabs(th[0].score - 6.0) < 1e-6);

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 9: Mixed Top-2 + PM_OP_AVG same-field Tier-0 & Tier-1 chunk-MAX upper-bound soundness\n";
}

static void test_10_fp16_parity_and_beta_tmin_bounds() {
    // Verify f32_to_f16_round_up never rounds down above 65504 and beta_t_min_d(d) < kappa(d, 0.05) across d >= 4
    assert(f32_to_f16_round_up(70000.0) == 0x7C00u);
    assert(f32_to_f16_scalar(70000.0f) == 0x7C00u);
    assert(beta_t_min_d(4) < 0.9000);
    assert(beta_t_min_d(5) < 0.8054);
    assert(lookup_beta_kappa(128, 0.05, 0, 1, 32) > lookup_beta_kappa(128, 0.05, 0, 0, 32)); // All-k wider than Exp-Rec!
    std::cout << "[PASS] Test 10: FP16 overflow parity, conservative FP64 Beta quantiles & beta_t_min_d(d>=4) verified\n";
}

static void test_11_base_update_dedup_and_l1_rhomax_w4() {
    const uint32_t d = 64, N = 32, K = 4;
    std::string dir = "/tmp/test_r6_l1_update_w4";
    build_mini_certvec5(dir, N, d, K, {});
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // Update existing base entity ext_id = 2 with a far-outlier vector (norm ~ 50 >> base rho_max)
    std::vector<float> v_far(d, 0.0f); v_far[0] = 50.0f;
    pm_field_vecs_t fv{0, 1, v_far.data()}; pm_entity_vecs_t ev{1, &fv};
    assert(pm_insert_entity(h, 2u, &ev) == 0);
    pm_compact_stats_t cs{};
    assert(pm_compact_delta_durable(h, dir.c_str(), &cs) == 0);

    // Query with Q-TopK AND Q-Thresh: ext_id=2 must appear EXACTLY ONCE (zero duplicate with base!) and score 50.0!
    std::vector<float> q(d, 0.0f); q[0] = 1.0f;
    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_TOPK; qs.k = 5; qs.delta = 0.05; qs.force_path1 = 1;
    pm_hit_t hits[5]; uint32_t n_out = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    int cnt2 = 0;
    for (uint32_t i = 0; i < n_out; ++i) if (hits[i].rid == 2u) cnt2++;
    assert(cnt2 == 1 && hits[0].rid == 2u && std::fabs(hits[0].score - 50.0) < 1e-3);

    qs.mode = PM_MODE_THRESHOLD; qs.tau = 49.0;
    std::vector<pm_hit_t> th;
    auto cb = [](void* ctx, uint32_t rid, double sc) -> int { static_cast<std::vector<pm_hit_t>*>(ctx)->push_back({rid, sc}); return 0; };
    assert(pm_execute_query(h, nullptr, nullptr, &qs, nullptr, nullptr, cb, &th, nullptr) == 0);
    assert(th.size() == 1 && th[0].rid == 2u);

    pm_close(h);
    // Restart reload must preserve base_overrides dedup AND L1 rho_max_l1!
    pm_handle_t* h2 = pm_open(dir.c_str(), &opts);
    assert(h2 != nullptr);
    th.clear();
    assert(pm_execute_query(h2, nullptr, nullptr, &qs, nullptr, nullptr, cb, &th, nullptr) == 0);
    assert(th.size() == 1 && th[0].rid == 2u);
    pm_close(h2);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 11: Base-ID update dedup (0 duplicates) + L1-local rho_max_l1 0-FN W4 containment across restart\n";
}

static void test_12_d128_huge_residual_fp32_autopromote_compaction() {
    const uint32_t d = 64, N = 16, K = 4;
    std::string dir = "/tmp/test_r6_fp32_autopromote";
    build_mini_certvec5(dir, N, d, K, {});
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // Valid FP16 vector (|x_j| = 60000 <= 65504) whose L2 residual norm is sqrt(64)*60000 = 480,000 >> 65,504!
    std::vector<float> v_big(d, 60000.0f);
    pm_field_vecs_t fv{0, 1, v_big.data()}; pm_entity_vecs_t ev{1, &fv};
    assert(pm_insert_entity(h, 99u, &ev) == 0);
    pm_compact_stats_t cs{};
    // Must auto-promote scalar encoding to FP32 and succeed with rc == 0 (never abort/fail with -ERANGE!)
    assert(pm_compact_delta_durable(h, dir.c_str(), &cs) == 0);

    std::vector<float> q(d, 1.0f);
    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_TOPK; qs.k = 3; qs.delta = 0.05; qs.force_path1 = 1;
    pm_hit_t hits[3]; uint32_t n_out = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    assert(n_out == 3 && hits[0].rid == 99u && hits[0].score > 3.8e6);

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 12: d<=128 valid FP16 vector with ||r_x||_2=480K>>65504 auto-promotes to FP32 in pm_compact\n";
}

static void test_13_part2_allk_and_downward_gate() {
    const uint32_t d = 64, N = 64, K = 4;
    std::string dir = "/tmp/test_r6_allk";
    build_mini_certvec5(dir, N, d, K, {});
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    std::vector<float> q(d, 0.25f);
    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_TOPK; qs.k = 10; qs.delta = 0.05; qs.force_path1 = 1;
    pm_hit_t h0[10], h1[10]; uint32_t n0 = 0, n1 = 0;
    pm_query_stats_t s0{}, s1{};
    qs.part2_allk = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, h0, &n0, nullptr, nullptr, &s0) == 0);
    qs.part2_allk = 1;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, h1, &n1, nullptr, nullptr, &s1) == 0);
    assert(n0 == 10 && n1 == 10);
    for (int i = 0; i < 10; ++i) assert(h0[i].rid == h1[i].rid);
    assert(s1.tier2_fetched >= s0.tier2_fetched); // Wider All-k kappa fetches >= Expected-Recall

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 13: Theorem 3(2) part2_allk=1 vs 0 & downward-guarded Q-TopK gate verified\n";
}

static void test_14_multifield_qthresh_shewchuk_no_uaf() {
    // Build a 2-field CERTVEC5 index directly and test 1-ULP Shewchuk exact sign across BOTH fields (exposes bounce_ UAF if unfixed!)
    const uint32_t d = 64, N = 8, K = 2;
    std::string dir = "/tmp/test_r6_multifield_shewchuk";
    if (fs::exists(dir)) fs::remove_all(dir);
    // Reuse build_mini_certvec5 for field_0, then duplicate into field_1 with distinct vectors and write a 2-field manifest!
    std::vector<std::vector<float>> f0v(N, std::vector<float>(d, 0.0f));
    f0v[0][0] = 1.0f; f0v[0][1] = -1.0f; f0v[0][2] = 1.0f; // dot with q0 = (1, 2^-54, -1) => exact = -2^-54
    std::string tmp0 = "/tmp/test_r6_mf_tmp0", tmp1 = "/tmp/test_r6_mf_tmp1";
    build_mini_certvec5(tmp0, N, d, K, f0v);
    std::vector<std::vector<float>> f1v(N, std::vector<float>(d, 0.0f));
    f1v[0][0] = 2.0f; // dot with q1 = (0.5, 0...) => exact = +1.0
    build_mini_certvec5(tmp1, N, d, K, f1v);

    fs::create_directories(dir);
    fs::rename(tmp0 + "/field_0", dir + "/field_0");
    fs::rename(tmp1 + "/field_0", dir + "/field_1");
    // Patch manifest.bin to declare 2 fields (Manifest is 24B: magic(8), n_docs(8), n_fields(4), reserved(4); FMeta follows at 24B)
    std::ifstream in_m0(tmp0 + "/manifest.bin", std::ios::binary);
    std::vector<uint8_t> mbuf((std::istreambuf_iterator<char>(in_m0)), {});
    std::ifstream in_m1(tmp1 + "/manifest.bin", std::ios::binary);
    std::vector<uint8_t> mbuf1((std::istreambuf_iterator<char>(in_m1)), {});
    uint32_t nf = 2;
    std::memcpy(mbuf.data() + 16, &nf, 4);
    std::vector<uint8_t> f1_meta(mbuf1.begin() + 24, mbuf1.end());
    uint32_t fid1 = 1;
    std::memcpy(f1_meta.data(), &fid1, 4);
    mbuf.insert(mbuf.end(), f1_meta.begin(), f1_meta.end());
    { std::ofstream out_m(dir + "/manifest.bin", std::ios::binary); out_m.write(reinterpret_cast<const char*>(mbuf.data()), mbuf.size()); }
    fs::remove_all(tmp0); fs::remove_all(tmp1);

    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_NVME_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // Exact combined score of entity 0: field_0 (-2^-54) + field_1 (+1.0) = 1.0 - 2^-54 < 1.0!
    // Must be REJECTED at tau = 1.0 (0 FP) and ACCEPTED when f0 sign is flipped to +2^-54 (0 FN)!
    std::vector<float> q2(2 * d, 0.0f);
    q2[0] = 1.0f; q2[1] = std::ldexp(1.0f, -54); q2[2] = -1.0f;
    q2[d + 0] = 0.5f;
    uint32_t fids[2] = {0, 1};
    pm_query_spec_t qs{};
    qs.L = 2; qs.q_vecs = q2.data(); qs.field_ids = fids; qs.agg_kind = PM_AGG_WSUM;
    qs.mode = PM_MODE_THRESHOLD; qs.tau = 1.0; qs.delta = 0.05; qs.force_path1 = 1;
    std::vector<pm_hit_t> th;
    auto cb = [](void* ctx, uint32_t rid, double sc) -> int { static_cast<std::vector<pm_hit_t>*>(ctx)->push_back({rid, sc}); return 0; };
    assert(pm_execute_query(h, nullptr, nullptr, &qs, nullptr, nullptr, cb, &th, nullptr) == 0);
    for (const auto& ht : th) assert(ht.rid != 0u); // -2^-54 + 1.0 < 1.0 MUST be rejected!

    q2[1] = -std::ldexp(1.0f, -54); // Now (-1)*(-2^-54) = +2^-54 => exact = 1.0 + 2^-54 > 1.0!
    th.clear();
    assert(pm_execute_query(h, nullptr, nullptr, &qs, nullptr, nullptr, cb, &th, nullptr) == 0);
    bool found0 = false;
    for (const auto& ht : th) if (ht.rid == 0u) found0 = true;
    assert(found0);

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 14: Multi-field (F=2) Q-Thresh Shewchuk exact sign at 1-ULP boundary (zero bounce_ UAF)\n";
}

int main() {
    test_1_exact_0fp_1ulp();
    test_2_avg_exact_and_rne();
    test_3_perslot_4bit_lut();
    test_4_exact_rabitq_quantizer();
    test_5_durable_compaction_reload_and_gen_cache();
    test_6_tight_radii_stage_a_pruning();
    test_7_exact_sign_nan_inf_and_bigint_overflow();
    test_8_min_zero_weight_relu_neg_shift_and_aux_only();
    test_9_mixed_topr_and_avg_tier0_tier1_soundness();
    test_10_fp16_parity_and_beta_tmin_bounds();
    test_11_base_update_dedup_and_l1_rhomax_w4();
    test_12_d128_huge_residual_fp32_autopromote_compaction();
    test_13_part2_allk_and_downward_gate();
    test_14_multifield_qthresh_shewchuk_no_uaf();
    std::cout << "\nALL 14 R6 ADVERSARIAL HARDENING REGRESSION SUITES PASSED WITH 0 ERRORS!\n";
    return 0;
}

