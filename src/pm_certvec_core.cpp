// pm_certvec_core.cpp — Generalized Certified Out-of-Core Vector-Collection & Composite SQL Core Library
// Implements the audited Layer 2 `pm_certvec.h` C ABI, Theorems 1–5, and Hardware-Complete Lemma 3.1.
// Zero-duplication mmap(MAP_SHARED) + roaring_bitmap_frozen_view + shared Unified 4 KiB S3-FIFO Cache.

#include "pm_certvec.h"
#include "beta_quantiles_gen.hpp"
#include "pm_exact_sign.hpp"
#include "pm_io_backend.hpp"
#include "pm_kernels.hpp"
#include "pm_quantize.hpp"
#include "pm_s3fifo_cache.hpp"

#include "roaring.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <queue>
#include <shared_mutex>
#include <string>
#include <sys/stat.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#include <time.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef ARCH_REQ_XCOMP_PERM
#define ARCH_REQ_XCOMP_PERM 0x1023
#endif
#ifndef XFEATURE_XTILEDATA
#define XFEATURE_XTILEDATA 18
#endif

namespace pm_certvec {

static inline double monotonic_ns() noexcept {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<double>(ts.tv_sec) * 1e9 + static_cast<double>(ts.tv_nsec);
}

struct HeapItem {
    double   score;
    uint32_t rid;
    double   err = 0.0; // Certified Higham FP64 error radius for downward-guarded Q-TopK gate (Lemma 1)
};
// Min-heap comparator: returns true if 'a' is STRICTLY BETTER than 'b', so worst item sits at top!
struct HeapMinCmp {
    bool operator()(const HeapItem& a, const HeapItem& b) const noexcept {
        if (a.score != b.score) return a.score > b.score;
        return a.rid < b.rid;
    }
};
static inline bool is_better_hit(const HeapItem& cand, const HeapItem& top) noexcept {
    if (cand.score != top.score) return cand.score > top.score;
    return cand.rid < top.rid;
}

static inline const roaring_bitmap_t* open_frozen_view_padded(const char* ptr, size_t slot_len) noexcept {
    // Builder 32B-aligns each frozen slot with trailing zero padding (0..31 bytes).
    // CRoaring stores FROZEN_COOKIE at the exact end of the serialized payload and validates
    // exact container-zone byte sums, so trimming trailing zero pad [0..31] recovers the exact view!
    if (!ptr || slot_len < 4) return nullptr;
    for (size_t trim = 0; trim < 32 && slot_len >= 4 + trim; ++trim) {
        const roaring_bitmap_t* rv = roaring_bitmap_frozen_view(ptr, slot_len - trim);
        if (rv != nullptr) return rv;
    }
    return nullptr;
}

static bool file_exists(const std::string& p) noexcept {
    struct stat st{};
    return stat(p.c_str(), &st) == 0;
}

static bool init_amx_if_available(bool disable_amx) noexcept {
#if defined(__AMX_BF16__) && defined(__linux__)
    if (disable_amx) return false;
    return (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0);
#else
    (void)disable_amx;
    return false;
#endif
}

struct TileCfg {
    uint8_t  palette_id, start_row, reserved_0[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
};

static inline void ensure_amx_thread(bool amx_enabled) noexcept {
#if defined(__AMX_BF16__) && defined(__linux__)
    thread_local bool configured = false;
    if (!amx_enabled || configured) return;
    TileCfg cfg{};
    cfg.palette_id = 1;
    for (int i = 0; i < 8; ++i) { cfg.rows[i] = 16; cfg.colsb[i] = 64; }
    _tile_loadconfig(&cfg);
    configured = true;
#else
    (void)amx_enabled;
#endif
}

// Atomic max for double (used by pm_insert_entity to maintain monotonic M_norm_max per Lemma 3.1!)
static inline void atomic_max_double(std::atomic<double>& target, double val) noexcept {
    double cur = target.load(std::memory_order_acquire);
    while (cur < val && !target.compare_exchange_weak(cur, val, std::memory_order_release, std::memory_order_acquire)) {}
}

// ============================================================================
// Binary Manifest & Shared Field Index Layout (CERTVEC5 + Legacy v4 Adapter)
// ============================================================================
constexpr uint64_t kCertVec5Magic = 0x4345525456454335ULL; // "CERTVEC5"
constexpr uint64_t kTier0MapMagic = 0x54304D4D41503035ULL; // "T0MMAP05"
constexpr uint64_t kMNormMagicV4  = 0x4D4E4F524D303034ULL;

struct CertVec5Manifest {
    uint64_t magic;
    uint64_t n_docs;
    uint32_t n_fields;
    uint32_t reserved;
};

struct CertVec5FieldMeta {
    uint32_t field_id;
    uint32_t d;
    uint32_t K;
    uint32_t is_unit;
    uint32_t scalar_fp32;     // 1 for d >= 256, 0 for d <= 128
    uint32_t has_doc_cids_full;
    uint32_t has_avg_fp16;
    uint32_t b1_y_unit_pm1;   // 1 => y in {-1,+1}, 0 => legacy v4 y in {-0.5,+0.5}
    uint64_t u_max;
    double   u_doc_avg;
    double   m_norm_max;
};

struct Tier0MmapHeader {
    uint64_t magic;
    uint64_t n_docs;
    uint32_t K;
    uint32_t d;
    uint64_t off_C_fp32;
    uint64_t off_C_bf16;
    uint64_t off_C_norms;
    uint64_t off_C_bf_err;
    uint64_t off_P_f64;
    uint64_t off_rho_max;
    uint64_t off_doc_offs;
    uint64_t off_doc_cids;
    uint64_t len_doc_cids;
    uint64_t off_doc_full_offs; // 0 if absent
    uint64_t off_doc_cids_full; // 0 if absent
    uint64_t len_doc_cids_full;
    uint64_t off_frozen_offs;   // [K+1] uint64 byte offsets from off_frozen_blob
    uint64_t off_frozen_blob;   // 32-byte aligned frozen CRoaring views!
};

struct FieldIndex {
    uint32_t field_id = 0;
    uint64_t n_docs = 0;
    uint32_t d = 128;
    uint32_t K = 0;
    bool     is_unit = true;
    bool     scalar_fp32 = false;
    bool     b1_y_unit_pm1 = true;
    bool     has_doc_cids_full = false;
    bool     has_avg_fp16 = false;
    uint64_t u_max = 1;
    double   u_doc_avg = 73.0;
    std::atomic<double> m_norm_max{1.005};

    // Either zero-copy mmap-backed (CERTVEC5 / PG shared) OR heap-owned (legacy v4 fallback)
    MappedReadFile tier0_mmap;
    MappedReadFile avg_fp16_mmap;
    MappedReadFile sidecar_rho_mmap;
    MappedReadFile sidecar_rho_ec_mmap;
    MappedReadFile sidecar_frozen_mmap;

    const float*    C_fp32 = nullptr;
    const uint16_t* C_bf16 = nullptr;
    const float*    C_norms = nullptr;
    const float*    C_bf_err = nullptr;
    const double*   P_f64 = nullptr;
    const float*    rho_max = nullptr;         // [K], deterministic max residual norm per centroid
    const uint8_t*  rho_ent_cid_u8 = nullptr;  // [len_doc_cids], optional 1B upward-quantized per-(entity,centroid) tight radius
    const uint64_t* doc_offs = nullptr;
    const uint16_t* doc_cids = nullptr;
    const uint64_t* doc_full_offs = nullptr;
    const uint16_t* doc_cids_full = nullptr;
    const uint16_t* avg_fp16 = nullptr; // [n_docs * d]

    // Frozen CRoaring views (pointing into mmap — zero duplication across 48 PG processes!)
    std::vector<const roaring_bitmap_t*> frozen_postings;
    // Heap-owned buffers only used when opening legacy v4 without sidecars
    AlignedBuf<float>    owned_C_fp32;
    AlignedBuf<uint16_t> owned_C_bf16;
    std::vector<float>   owned_C_norms, owned_C_bf_err, owned_rho_max;
    std::vector<double>  owned_P_f64;
    std::vector<uint64_t> owned_doc_offs;
    std::vector<uint16_t> owned_doc_cids;
    std::vector<roaring_bitmap_t*> owned_postings;

    SharedDiskStore tier1_b1;
    SharedDiskStore tier1_b4;
    SharedDiskStore tier2_fp16;
    bool has_b1 = false;
    uint64_t tier0_ram_bytes = 0;

    ~FieldIndex() {
        for (auto* r : owned_postings) if (r) roaring_bitmap_free(r);
        // Note: frozen_postings created via roaring_bitmap_frozen_view ARE lightweight heap wrappers
        // pointing into mmap buffer; CRoaring requires roaring_bitmap_free() on the view struct
        // (which frees the small wrapper without touching the mmap buffer).
        for (auto* r : frozen_postings) if (r) roaring_bitmap_free(r);
    }

    const roaring_bitmap_t* posting(uint32_t cid) const noexcept {
        if (!frozen_postings.empty()) return frozen_postings[cid];
        return owned_postings[cid];
    }

    bool load_certvec5_field(const std::string& fdir, const CertVec5FieldMeta& fm, uint64_t N,
                             uint16_t fid_base, bool map_b1, bool map_b4, bool use_o_direct,
                             uint64_t index_ns = 0, const std::string& sidecar_fdir = "") {
        field_id = fm.field_id;
        n_docs = N;
        d = fm.d;
        K = fm.K;
        is_unit = (fm.is_unit != 0);
        scalar_fp32 = (fm.scalar_fp32 != 0);
        b1_y_unit_pm1 = (fm.b1_y_unit_pm1 != 0);
        has_doc_cids_full = (fm.has_doc_cids_full != 0);
        has_avg_fp16 = (fm.has_avg_fp16 != 0);
        u_max = fm.u_max;
        u_doc_avg = fm.u_doc_avg;
        m_norm_max.store(fm.m_norm_max, std::memory_order_relaxed);

        if (!tier0_mmap.open_mmap(fdir + "/tier0_shared.mmap")) return false;
        tier0_ram_bytes = tier0_mmap.len;
        const auto* h = reinterpret_cast<const Tier0MmapHeader*>(tier0_mmap.ptr);
        if (h->magic != kTier0MapMagic || h->K != K || h->d != d || h->n_docs != N) return false;

        C_fp32   = reinterpret_cast<const float*>(tier0_mmap.ptr + h->off_C_fp32);
        C_bf16   = reinterpret_cast<const uint16_t*>(tier0_mmap.ptr + h->off_C_bf16);
        // Recompute strictly upward-rounded C_norms = max(||c||_2, ||bf16(c)||_2) and C_bf_err at load time (<2ms)
        // so both newly built and existing B200 indexes satisfy Lemma 1 & Eq. (5)/(9) even at r_x = 0!
        owned_C_norms.resize(K);
        owned_C_bf_err.resize(K);
        for (uint32_t c = 0; c < K; ++c) {
            double n2 = 0.0, n2_bf = 0.0, e2 = 0.0;
            const float* cf_row = C_fp32 + static_cast<size_t>(c) * d;
            const uint16_t* bf_row = C_bf16 + static_cast<size_t>(c) * d;
            for (uint32_t j = 0; j < d; ++j) {
                double cf = static_cast<double>(cf_row[j]);
                double bf = static_cast<double>(bf16_to_f32(bf_row[j]));
                double diff = cf - bf;
                n2 += cf * cf;
                n2_bf += bf * bf;
                e2 += diff * diff;
            }
            owned_C_norms[c] = std::nextafter(static_cast<float>(std::sqrt(std::max(n2, n2_bf))), std::numeric_limits<float>::infinity());
            owned_C_bf_err[c] = std::nextafter(static_cast<float>(std::sqrt(e2)), std::numeric_limits<float>::infinity());
        }
        C_norms  = owned_C_norms.data();
        C_bf_err = owned_C_bf_err.data();
        P_f64    = reinterpret_cast<const double*>(tier0_mmap.ptr + h->off_P_f64);
        rho_max  = reinterpret_cast<const float*>(tier0_mmap.ptr + h->off_rho_max);
        doc_offs = reinterpret_cast<const uint64_t*>(tier0_mmap.ptr + h->off_doc_offs);
        doc_cids = reinterpret_cast<const uint16_t*>(tier0_mmap.ptr + h->off_doc_cids);
        if (has_doc_cids_full && h->off_doc_full_offs > 0) {
            doc_full_offs = reinterpret_cast<const uint64_t*>(tier0_mmap.ptr + h->off_doc_full_offs);
            doc_cids_full = reinterpret_cast<const uint16_t*>(tier0_mmap.ptr + h->off_doc_cids_full);
        }

        const uint64_t* foffs = reinterpret_cast<const uint64_t*>(tier0_mmap.ptr + h->off_frozen_offs);
        const char* fblob = reinterpret_cast<const char*>(tier0_mmap.ptr + h->off_frozen_blob);
        frozen_postings.resize(K, nullptr);
        for (uint32_t c = 0; c < K; ++c) {
            size_t len = static_cast<size_t>(foffs[c + 1] - foffs[c]);
            frozen_postings[c] = open_frozen_view_padded(fblob + foffs[c], len);
            if (!frozen_postings[c]) {
                std::cerr << "[CERTVEC5 ERROR] Failed to open frozen_view for field=" << field_id << " cid=" << c << " slot_len=" << len << "\n";
                return false;
            }
        }
        // Note: dead avg_fp16.mmap is intentionally NOT mapped (PM_OP_AVG evaluates exact FP16 Tier-2 arithmetic mean).

        // Optional 1-byte per-(entity, centroid) tight deterministic radius sidecar for Eq. (9)
        {
            uint64_t need_len = doc_offs[n_docs];
            std::string p1 = fdir + "/rho_ent_cid_u8.bin";
            std::string p2 = (!sidecar_fdir.empty()) ? (sidecar_fdir + "/rho_ent_cid_u8.bin") : std::string();
            const std::string& rpath = file_exists(p1) ? p1 : p2;
            if (!rpath.empty() && file_exists(rpath) && sidecar_rho_ec_mmap.open_mmap(rpath)) {
                if (sidecar_rho_ec_mmap.len == need_len) {
                    rho_ent_cid_u8 = sidecar_rho_ec_mmap.ptr;
                    tier0_ram_bytes += sidecar_rho_ec_mmap.len;
                }
            }
        }

        if (!tier2_fp16.open_store(fdir + "/tier2_fp16.nvme", fdir + "/tier2_meta.bin",
                                   static_cast<uint16_t>(fid_base + 1), 1, false, use_o_direct, index_ns)) return false;
        if (!tier1_b4.open_store(fdir + "/tier1_b4.nvme", fdir + "/tier1_b4_meta.bin",
                                 static_cast<uint16_t>(fid_base + 0), 0, map_b4, use_o_direct, index_ns)) return false;
        if (map_b1 && file_exists(fdir + "/tier1_b1.mmap")) {
            has_b1 = tier1_b1.open_store(fdir + "/tier1_b1.mmap", fdir + "/tier1_b1_meta.bin",
                                         static_cast<uint16_t>(fid_base + 2), 0, true, false, index_ns);
        }
        return true;
    }

    // Zero-copy backward-compatible loader for frozen Stage 3 v4 single-segment indexes!
    bool load_legacy_v4(const std::string& dir, const std::string& sidecar_dir,
                        uint16_t fid_base, bool map_b1, bool map_b4, bool use_o_direct, uint64_t index_ns = 0) {
        std::ifstream f(dir + "/core_index.bin", std::ios::binary);
        if (!f) return false;
        uint64_t hdr[12];
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        n_docs = hdr[1]; K = static_cast<uint32_t>(hdr[2]); d = static_cast<uint32_t>(hdr[3]);
        uint64_t Nq = hdr[4], Lq = hdr[5], n_cl = hdr[6], S_REP = hdr[7];
        uint64_t len_dc = hdr[8], len_inv = hdr[9];
        is_unit = (hdr[10] != 0);
        scalar_fp32 = false;
        b1_y_unit_pm1 = false; // Legacy v4 tier1_b1.ram stores y in {-0.5, +0.5}

        owned_C_fp32.resize(static_cast<size_t>(K) * d);
        f.read(reinterpret_cast<char*>(owned_C_fp32.data()), owned_C_fp32.size() * 4);
        std::vector<float> P_f32(static_cast<size_t>(d) * d);
        f.read(reinterpret_cast<char*>(P_f32.data()), P_f32.size() * 4);
        owned_P_f64.resize(static_cast<size_t>(d) * d);
        for (size_t i = 0; i < P_f32.size(); ++i) owned_P_f64[i] = static_cast<double>(P_f32[i]);

        // Skip Q_32, Q_rot, doms
        f.seekg(static_cast<std::streamoff>(Nq * Lq * d * 4ULL * 2ULL + n_docs), std::ios::cur);
        owned_doc_offs.resize(n_docs + 1);
        f.read(reinterpret_cast<char*>(owned_doc_offs.data()), owned_doc_offs.size() * 8);
        u_max = 1;
        for (uint64_t di = 0; di < n_docs; ++di) u_max = std::max(u_max, owned_doc_offs[di + 1] - owned_doc_offs[di]);
        u_doc_avg = (n_docs > 0) ? (static_cast<double>(len_dc) / static_cast<double>(n_docs)) : 73.0;
        owned_doc_cids.resize(len_dc);
        f.read(reinterpret_cast<char*>(owned_doc_cids.data()), len_dc * 2);

        // Skip retired pm_rep + b3_rep
        f.seekg(static_cast<std::streamoff>(n_cl * 2 + n_cl * S_REP * 2 + n_cl * S_REP * 8 + n_cl * 2 + n_cl * S_REP * 2), std::ios::cur);

        // Load sidecar frozen postings FIRST (zero-duplication mmap; avoids allocating 700MB+ inv_docs!)
        bool loaded_frozen = false;
        if (!sidecar_dir.empty() && file_exists(sidecar_dir + "/frozen_postings.mmap")) {
            if (sidecar_frozen_mmap.open_mmap(sidecar_dir + "/frozen_postings.mmap")) {
                const uint64_t* fhdr = reinterpret_cast<const uint64_t*>(sidecar_frozen_mmap.ptr);
                if (fhdr[0] == 0x46524F5A454E3035ULL && fhdr[1] == K) {
                    const uint64_t* foffs = fhdr + 2;
                    const char* fblob = reinterpret_cast<const char*>(sidecar_frozen_mmap.ptr + fhdr[2 + K + 1]);
                    frozen_postings.resize(K, nullptr);
                    bool all_ok = true;
                    for (uint32_t c = 0; c < K; ++c) {
                        frozen_postings[c] = open_frozen_view_padded(fblob + foffs[c], static_cast<size_t>(foffs[c + 1] - foffs[c]));
                        if (!frozen_postings[c]) { all_ok = false; break; }
                    }
                    if (all_ok) {
                        loaded_frozen = true;
                        tier0_ram_bytes += sidecar_frozen_mmap.len;
                    } else {
                        for (auto* r : frozen_postings) if (r) roaring_bitmap_free(r);
                        frozen_postings.clear();
                    }
                }
            }
        }
        if (!loaded_frozen) {
            std::vector<uint64_t> inv_offs(K + 1);
            f.read(reinterpret_cast<char*>(inv_offs.data()), (K + 1) * 8);
            std::vector<uint32_t> inv_docs(len_inv);
            f.read(reinterpret_cast<char*>(inv_docs.data()), len_inv * 4);
            owned_postings.resize(K, nullptr);
            uint64_t rbytes = 0;
            #pragma omp parallel for schedule(dynamic, 64) reduction(+:rbytes)
            for (uint32_t c = 0; c < K; ++c) {
                uint64_t s = inv_offs[c], e = inv_offs[c + 1];
                roaring_bitmap_t* r = roaring_bitmap_of_ptr(static_cast<size_t>(e - s), inv_docs.data() + s);
                roaring_bitmap_run_optimize(r);
                owned_postings[c] = r;
                rbytes += static_cast<uint64_t>(roaring_bitmap_portable_size_in_bytes(r));
            }
            tier0_ram_bytes += rbytes;
        }

        owned_C_norms.resize(K);
        owned_C_bf_err.resize(K);
        owned_C_bf16.resize(static_cast<size_t>(K) * d);
        for (uint32_t c = 0; c < K; ++c) {
            double n2 = 0.0, n2_bf = 0.0, e2 = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                float cf = owned_C_fp32[static_cast<size_t>(c) * d + j];
                uint16_t bf = f32_to_bf16_rne(cf);
                owned_C_bf16[static_cast<size_t>(c) * d + j] = bf;
                double bfv = static_cast<double>(bf16_to_f32(bf));
                double diff = static_cast<double>(cf) - bfv;
                n2 += static_cast<double>(cf) * cf;
                n2_bf += bfv * bfv;
                e2 += diff * diff;
            }
            owned_C_norms[c] = std::nextafter(static_cast<float>(std::sqrt(std::max(n2, n2_bf))), std::numeric_limits<float>::infinity());
            owned_C_bf_err[c] = std::nextafter(static_cast<float>(std::sqrt(e2)), std::numeric_limits<float>::infinity());
        }

        // Exact M_norm from m_norm.bin
        {
            std::ifstream fn(dir + "/m_norm.bin", std::ios::binary);
            if (fn) {
                struct { uint64_t magic, n, tot; double mx, p99, med; } mh{};
                fn.read(reinterpret_cast<char*>(&mh), sizeof(mh));
                if (mh.magic == kMNormMagicV4 && mh.mx > 0.0) m_norm_max.store(mh.mx, std::memory_order_relaxed);
            }
        }

        // Load sidecar rho_max if present; else conservative deterministic upper bound (m_norm_max + C_norms[c])
        if (!sidecar_dir.empty() && file_exists(sidecar_dir + "/rho_max.bin") && sidecar_rho_mmap.open_mmap(sidecar_dir + "/rho_max.bin")) {
            rho_max = reinterpret_cast<const float*>(sidecar_rho_mmap.ptr);
        } else {
            owned_rho_max.resize(K);
            double mn = m_norm_max.load(std::memory_order_relaxed);
            for (uint32_t c = 0; c < K; ++c) owned_rho_max[c] = static_cast<float>(mn + owned_C_norms[c]);
            rho_max = owned_rho_max.data();
        }

        C_fp32 = owned_C_fp32.data();
        C_bf16 = owned_C_bf16.data();
        C_norms = owned_C_norms.data();
        C_bf_err = owned_C_bf_err.data();
        P_f64 = owned_P_f64.data();
        doc_offs = owned_doc_offs.data();
        doc_cids = owned_doc_cids.data();
        tier0_ram_bytes += owned_C_fp32.size() * 4 + owned_C_bf16.size() * 2 + owned_doc_offs.size() * 8 + owned_doc_cids.size() * 2;

        // Optional 1-byte per-(entity, centroid) tight deterministic radius sidecar for legacy v4 Eq. (9)
        if (!sidecar_dir.empty() && file_exists(sidecar_dir + "/rho_ent_cid_u8.bin") &&
            sidecar_rho_ec_mmap.open_mmap(sidecar_dir + "/rho_ent_cid_u8.bin")) {
            if (sidecar_rho_ec_mmap.len == owned_doc_cids.size()) {
                rho_ent_cid_u8 = sidecar_rho_ec_mmap.ptr;
                tier0_ram_bytes += sidecar_rho_ec_mmap.len;
            }
        }

        if (!tier2_fp16.open_store(dir + "/tier2_fp16.nvme", dir + "/tier2_meta.bin",
                                   static_cast<uint16_t>(fid_base + 1), 1, false, use_o_direct, index_ns)) return false;
        if (!tier1_b4.open_store(dir + "/tier1_b4.nvme", dir + "/tier1_meta.bin",
                                 static_cast<uint16_t>(fid_base + 0), 0, map_b4, use_o_direct, index_ns)) return false;
        if (map_b1 && file_exists(dir + "/tier1_b1.ram")) {
            has_b1 = tier1_b1.open_store(dir + "/tier1_b1.ram", dir + "/tier1_b1_meta.bin",
                                         static_cast<uint16_t>(fid_base + 2), 0, true, false, index_ns);
        }
        return true;
    }
};

// ============================================================================
// Live Zero-Remap Dynamic LSM Delta Buffer, Reloadable Immutable L1 Delta Segment & Tombstones
// ============================================================================
constexpr uint64_t kDeltaSegMagicR5 = 0x44454C5441523502ULL; // "DELTAR5\x02"

struct DeltaEntity {
    uint32_t ext_id = 0;
    uint64_t insert_seq = 0;
    std::vector<std::vector<uint16_t>> field_vecs_f16; // [F][n_vecs * d_f]
    std::vector<uint32_t>              field_n_vecs;
    // Real quantized Tier-0 / Tier-1 state populated on durable compaction (ZERO 0x55 placeholders!)
    std::vector<std::vector<uint16_t>> field_cids;     // [F][n_vecs] nearest centroids in base K_f
    std::vector<std::vector<float>>    field_b4_s;     // [F][n_vecs] exact B4 scales
    std::vector<std::vector<float>>    field_b4_eta;   // [F][n_vecs] exact B4 residual norms
    std::vector<std::vector<uint8_t>>  field_b4_codes; // [F][n_vecs * d_f/2] real Extended RaBitQ 4-bit codes
    std::vector<std::vector<float>>    field_b1_s;     // [F][n_vecs] exact B1 scales
    std::vector<std::vector<float>>    field_b1_eta;   // [F][n_vecs] exact B1 residual norms
    std::vector<std::vector<uint8_t>>  field_b1_codes; // [F][n_vecs * d_f/8] real 1-bit codes
};

// Immutable, generation-tagged, reloadable on-disk L1 delta segment (held via std::shared_ptr across NVMe I/O)
// Supports real indexed Tier-0 (CRoaring inv_postings + L1-local rho_max) -> Tier-1 (B1/B4 Lemma 1 bounds) -> Tier-2 FP64/Shewchuk!
struct CompactedDeltaSegment {
    uint64_t generation = 0;
    uint32_t n_fields = 0;
    std::vector<DeltaEntity> entities;
    std::unordered_map<uint32_t, uint32_t> ext_to_pos; // O(1) lookup from ext_id -> entities[pos]
    roaring_bitmap_t* delta_bm = nullptr;
    // Per-field real CRoaring inverted posting lists L_f^Delta(c) mapping centroid -> local entity ext_ids
    std::vector<std::unordered_map<uint16_t, roaring_bitmap_t*>> inv_postings;
    // Per-field L1-local centroid residual radii rho_max_l1[f][c] guaranteeing Eq. (9) 0-FN on compacted L1 inserts!
    std::vector<std::vector<float>> rho_max_l1;
    // Base-segment ext_ids (< n_docs) overridden by this compacted segment (prevents duplicate base+L1 emission!)
    std::unordered_set<uint32_t> base_overrides;

    ~CompactedDeltaSegment() {
        if (delta_bm) roaring_bitmap_free(delta_bm);
        for (auto& fmap : inv_postings) {
            for (auto& kv : fmap) if (kv.second) roaring_bitmap_free(kv.second);
        }
    }

    void rebuild_postings(const std::vector<std::unique_ptr<FieldIndex>>& fields, uint64_t base_n_docs) {
        if (delta_bm) { roaring_bitmap_free(delta_bm); delta_bm = nullptr; }
        for (auto& fmap : inv_postings) {
            for (auto& kv : fmap) if (kv.second) roaring_bitmap_free(kv.second);
        }
        inv_postings.assign(n_fields, {});
        rho_max_l1.resize(n_fields);
        for (uint32_t f = 0; f < n_fields && f < fields.size(); ++f) {
            rho_max_l1[f].assign(fields[f]->K, 0.0f);
        }
        ext_to_pos.clear();
        ext_to_pos.reserve(entities.size() * 2 + 16);
        base_overrides.clear();
        delta_bm = roaring_bitmap_create();
        for (uint32_t pos = 0; pos < static_cast<uint32_t>(entities.size()); ++pos) {
            const auto& de = entities[pos];
            ext_to_pos[de.ext_id] = pos;
            if (de.ext_id < base_n_docs) base_overrides.insert(de.ext_id);
            roaring_bitmap_add(delta_bm, de.ext_id);
            for (uint32_t f = 0; f < n_fields && f < de.field_cids.size() && f < fields.size(); ++f) {
                const auto& fi = *fields[f];
                uint32_t d = fi.d;
                uint32_t m = de.field_n_vecs[f];
                for (uint32_t tk = 0; tk < m && tk < de.field_cids[f].size(); ++tk) {
                    uint16_t cid = de.field_cids[f][tk];
                    auto& bm = inv_postings[f][cid];
                    if (!bm) bm = roaring_bitmap_create();
                    roaring_bitmap_add(bm, de.ext_id);
                    // Compute exact upward-rounded residual norm ||x - c||_2 for L1-local Eq. (9) radius!
                    const uint16_t* vp = de.field_vecs_f16[f].data() + static_cast<size_t>(tk) * d;
                    const float* cp = fi.C_fp32 + static_cast<size_t>(cid) * d;
                    double rn2 = 0.0;
                    for (uint32_t j = 0; j < d; ++j) {
                        double df = static_cast<double>(f16_to_f32_scalar(vp[j])) - static_cast<double>(cp[j]);
                        rn2 += df * df;
                    }
                    float rn = std::nextafter(static_cast<float>(std::sqrt(rn2)), std::numeric_limits<float>::infinity());
                    if (cid < rho_max_l1[f].size() && rn > rho_max_l1[f][cid]) rho_max_l1[f][cid] = rn;
                }
            }
        }
        roaring_bitmap_run_optimize(delta_bm);
        for (auto& fmap : inv_postings) {
            for (auto& kv : fmap) if (kv.second) roaring_bitmap_run_optimize(kv.second);
        }
    }

    static std::shared_ptr<CompactedDeltaSegment> load_from_file(
        const std::string& path, uint32_t expected_fields, uint64_t base_n_docs,
        const std::vector<std::unique_ptr<FieldIndex>>& fields,
        std::unordered_set<uint32_t>& out_tombstones) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return nullptr;
        uint64_t hdr[6] = {0, 0, 0, 0, 0, 0};
        in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!in || hdr[0] != kDeltaSegMagicR5 || hdr[2] != expected_fields) return nullptr;
        auto seg = std::make_shared<CompactedDeltaSegment>();
        seg->generation = hdr[1];
        seg->n_fields = static_cast<uint32_t>(hdr[2]);
        uint64_t n_ent = hdr[3];
        uint64_t n_tombs = hdr[4];
        uint64_t bm_bytes = hdr[5];

        if (n_tombs > 0) {
            std::vector<uint32_t> tv(n_tombs);
            in.read(reinterpret_cast<char*>(tv.data()), static_cast<std::streamsize>(n_tombs * sizeof(uint32_t)));
            if (!in) return nullptr;
            for (uint32_t id : tv) out_tombstones.insert(id);
        }
        if (bm_bytes > 0) {
            std::vector<char> bm_buf(bm_bytes);
            in.read(bm_buf.data(), static_cast<std::streamsize>(bm_bytes));
            if (!in) return nullptr;
        }

        seg->entities.resize(n_ent);
        for (uint64_t e = 0; e < n_ent; ++e) {
            auto& de = seg->entities[e];
            in.read(reinterpret_cast<char*>(&de.ext_id), sizeof(uint32_t));
            de.field_n_vecs.resize(expected_fields);
            in.read(reinterpret_cast<char*>(de.field_n_vecs.data()), static_cast<std::streamsize>(expected_fields * sizeof(uint32_t)));
            if (!in) return nullptr;
            de.field_vecs_f16.resize(expected_fields);
            de.field_cids.resize(expected_fields);
            de.field_b4_s.resize(expected_fields);
            de.field_b4_eta.resize(expected_fields);
            de.field_b4_codes.resize(expected_fields);
            de.field_b1_s.resize(expected_fields);
            de.field_b1_eta.resize(expected_fields);
            de.field_b1_codes.resize(expected_fields);
            for (uint32_t f = 0; f < expected_fields; ++f) {
                uint32_t m = de.field_n_vecs[f];
                if (m == 0) continue;
                uint32_t d = fields[f]->d;
                de.field_vecs_f16[f].resize(static_cast<size_t>(m) * d);
                de.field_cids[f].resize(m);
                de.field_b4_s[f].resize(m);
                de.field_b4_eta[f].resize(m);
                de.field_b4_codes[f].resize(static_cast<size_t>(m) * (d / 2u));
                de.field_b1_s[f].resize(m);
                de.field_b1_eta[f].resize(m);
                de.field_b1_codes[f].resize(static_cast<size_t>(m) * (d / 8u));
                in.read(reinterpret_cast<char*>(de.field_vecs_f16[f].data()), static_cast<std::streamsize>(de.field_vecs_f16[f].size() * 2));
                in.read(reinterpret_cast<char*>(de.field_cids[f].data()), static_cast<std::streamsize>(m * 2));
                in.read(reinterpret_cast<char*>(de.field_b4_s[f].data()), static_cast<std::streamsize>(m * 4));
                in.read(reinterpret_cast<char*>(de.field_b4_eta[f].data()), static_cast<std::streamsize>(m * 4));
                in.read(reinterpret_cast<char*>(de.field_b4_codes[f].data()), static_cast<std::streamsize>(de.field_b4_codes[f].size()));
                in.read(reinterpret_cast<char*>(de.field_b1_s[f].data()), static_cast<std::streamsize>(m * 4));
                in.read(reinterpret_cast<char*>(de.field_b1_eta[f].data()), static_cast<std::streamsize>(m * 4));
                in.read(reinterpret_cast<char*>(de.field_b1_codes[f].data()), static_cast<std::streamsize>(de.field_b1_codes[f].size()));
                if (!in) return nullptr;
                // Maintain monotonic m_norm_max across restarts
                double mx = 0.0;
                for (uint32_t tk = 0; tk < m; ++tk) {
                    double n2 = 0.0;
                    const uint16_t* vp = de.field_vecs_f16[f].data() + static_cast<size_t>(tk) * d;
                    for (uint32_t j = 0; j < d; ++j) {
                        double fv = static_cast<double>(f16_to_f32_scalar(vp[j]));
                        n2 += fv * fv;
                    }
                    mx = std::max(mx, std::sqrt(n2));
                }
                atomic_max_double(fields[f]->m_norm_max, mx);
            }
        }
        seg->rebuild_postings(fields, base_n_docs);
        return seg;
    }
};

// ============================================================================
// Field LUT Builder (Exact FP32 for L=1; Per-Slot Scaled 4-bit L2 Nibble LUT for L>1)
// ============================================================================
struct FieldLUT {
    uint32_t K = 0;
    uint32_t L = 0; // active slots targeting this field
    bool     exact_f32_only = false; // L == 1 fast path: 64 KB exact FP32 LUT!
    uint32_t lut_bits = 4;           // 4 = 4-bit L2 nibble LUT (default), 8 = 8-bit ablation (I-22)
    uint32_t l_strip = 32;           // strip width (32 for 4-bit; 16 or 32 for 8-bit I-22 ablation)
    AlignedBuf<float>   S_bf16; // [K * L_pad] (exact BF16 dot products)
    AlignedBuf<uint8_t> S4;     // [(K+1) * 16 * n_strips] (4-bit quantized per slot, packed 2 nibbles/byte)
    AlignedBuf<uint8_t> S8;     // [(K+1) * l_strip * n_strips] (8-bit ablation for I-22)
    std::vector<float>  slot_min, slot_scale; // Per-slot min & scale (exact Theorem 1 Eq. (5) R_{Q,i}/30 bound!)
    std::vector<uint32_t> slot_indices; // indices into PreparedQuerySlot[] targeting this field
};

static void build_field_lut(const FieldIndex& fi, const std::vector<PreparedQuerySlot>& all_slots,
                            const std::vector<uint32_t>& slot_ids, bool amx_enabled, FieldLUT& out) {
    out.K = fi.K;
    out.L = static_cast<uint32_t>(slot_ids.size());
    out.slot_indices = slot_ids;
    if (out.L == 0) return;

    out.exact_f32_only = (out.L == 1);
    uint32_t n_strips = (out.L + 31u) / 32u;
    uint32_t L_pad = out.exact_f32_only ? 1u : (n_strips * 32u);
    out.S_bf16.resize(static_cast<size_t>(fi.K) * L_pad);
    float* S = out.S_bf16.data();

    if (out.exact_f32_only) {
        const auto& qs = all_slots[slot_ids[0]];
        const uint16_t* qbf = qs.q_bf16.data();
        for (uint32_t c = 0; c < fi.K; ++c) {
            S[c] = dot_bf16_pair(fi.C_bf16 + static_cast<size_t>(c) * fi.d, qbf, fi.d);
        }
        return;
    }

    ensure_amx_thread(amx_enabled);
    out.lut_bits = 4;
    out.l_strip = 32;
    if (const char* lb = std::getenv("PM_LUT_BITS")) {
        if (std::atoi(lb) == 8) out.lut_bits = 8;
    }
    if (const char* ls = std::getenv("PM_L_STRIP")) {
        int v = std::atoi(ls);
        if (v == 16 || v == 32) out.l_strip = static_cast<uint32_t>(v);
    }
    out.S4.resize(static_cast<size_t>(n_strips) * (fi.K + 1u) * 16u);
    if (out.lut_bits == 8) {
        uint32_t n_s8 = (out.L + out.l_strip - 1u) / out.l_strip;
        out.S8.resize(static_cast<size_t>(n_s8) * (fi.K + 1u) * out.l_strip);
    }
    out.slot_min.assign(out.L, 0.0f);
    out.slot_scale.assign(out.L, 1.0f);

    for (uint32_t st = 0; st < n_strips; ++st) {
        uint32_t base_t = st * 32u;
        uint32_t cnt = std::min<uint32_t>(32u, out.L - base_t);
        alignas(64) std::vector<uint16_t> Q_bf(32ULL * fi.d, 0);
        for (uint32_t t = 0; t < cnt; ++t) {
            std::memcpy(Q_bf.data() + static_cast<size_t>(t) * fi.d,
                        all_slots[slot_ids[base_t + t]].q_bf16.data(),
                        fi.d * sizeof(uint16_t));
        }

        float smin[32], smax[32];
        for (uint32_t t = 0; t < 32u; ++t) {
            smin[t] = std::numeric_limits<float>::infinity();
            smax[t] = -std::numeric_limits<float>::infinity();
        }

#if defined(__AMX_BF16__) && defined(__linux__)
        if (amx_enabled && (fi.K % 32 == 0) && (fi.d % 32 == 0)) {
            uint32_t n_kb = fi.d / 32u;
            std::vector<uint32_t> Q_pack(static_cast<size_t>(n_kb) * 2 * 16 * 16, 0);
            for (uint32_t kb = 0; kb < n_kb; ++kb) {
                for (uint32_t k = 0; k < 16; ++k) {
                    uint32_t d0 = kb * 32 + 2 * k, d1 = d0 + 1;
                    for (uint32_t j = 0; j < 16; ++j) {
                        uint32_t v0 = static_cast<uint32_t>(Q_bf[static_cast<size_t>(j) * fi.d + d0])
                                    | (static_cast<uint32_t>(Q_bf[static_cast<size_t>(j) * fi.d + d1]) << 16);
                        uint32_t v1 = static_cast<uint32_t>(Q_bf[static_cast<size_t>(16 + j) * fi.d + d0])
                                    | (static_cast<uint32_t>(Q_bf[static_cast<size_t>(16 + j) * fi.d + d1]) << 16);
                        Q_pack[((kb * 2 + 0) * 16 + k) * 16 + j] = v0;
                        Q_pack[((kb * 2 + 1) * 16 + k) * 16 + j] = v1;
                    }
                }
            }
            for (uint32_t c = 0; c < fi.K; c += 32) {
                _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                const uint8_t* cp0 = reinterpret_cast<const uint8_t*>(fi.C_bf16 + static_cast<size_t>(c) * fi.d);
                const uint8_t* cp1 = reinterpret_cast<const uint8_t*>(fi.C_bf16 + static_cast<size_t>(c + 16) * fi.d);
                int stride_c = static_cast<int>(fi.d * 2);
                for (uint32_t kb = 0; kb < n_kb; ++kb) {
                    _tile_loadd(4, cp0 + kb * 64, stride_c);
                    _tile_loadd(5, cp1 + kb * 64, stride_c);
                    _tile_loadd(6, &Q_pack[(kb * 2 + 0) * 256], 64);
                    _tile_loadd(7, &Q_pack[(kb * 2 + 1) * 256], 64);
                    _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7);
                    _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7);
                }
                alignas(64) float blk0[256], blk1[256], blk2[256], blk3[256];
                _tile_stored(0, blk0, 64); _tile_stored(1, blk1, 64);
                _tile_stored(2, blk2, 64); _tile_stored(3, blk3, 64);
                for (uint32_t r = 0; r < 16; ++r) {
                    float* dst0 = S + static_cast<size_t>(c + r) * L_pad + base_t;
                    float* dst1 = S + static_cast<size_t>(c + 16 + r) * L_pad + base_t;
                    std::memcpy(dst0,      blk0 + r * 16, 64);
                    std::memcpy(dst0 + 16, blk1 + r * 16, 64);
                    std::memcpy(dst1,      blk2 + r * 16, 64);
                    std::memcpy(dst1 + 16, blk3 + r * 16, 64);
                    for (uint32_t t = 0; t < cnt; ++t) {
                        float lo_v = std::min(dst0[t], dst1[t]);
                        float hi_v = std::max(dst0[t], dst1[t]);
                        if (lo_v < smin[t]) smin[t] = lo_v;
                        if (hi_v > smax[t]) smax[t] = hi_v;
                    }
                }
            }
        } else
#endif
        {
            for (uint32_t c = 0; c < fi.K; ++c) {
                const uint16_t* cbf = fi.C_bf16 + static_cast<size_t>(c) * fi.d;
                float* dst = S + static_cast<size_t>(c) * L_pad + base_t;
                for (uint32_t t = 0; t < cnt; ++t) {
                    float v = dot_bf16_pair(cbf, Q_bf.data() + static_cast<size_t>(t) * fi.d, fi.d);
                    dst[t] = v;
                    if (v < smin[t]) smin[t] = v;
                    if (v > smax[t]) smax[t] = v;
                }
                for (uint32_t t = cnt; t < 32u; ++t) dst[t] = 0.0f;
            }
        }

        // Per-slot min & scale (exact Theorem 1 Eq. (5) R_{Q,i}/30 bound even for heterogeneous-norm queries!)
        float inv4[32], inv8[32];
        for (uint32_t t = 0; t < cnt; ++t) {
            float range = smax[t] - smin[t];
            if (!(range > 0.0f)) {
                out.slot_min[base_t + t] = smin[t];
                out.slot_scale[base_t + t] = 0.0f;
                inv4[t] = 0.0f;
                inv8[t] = 0.0f;
            } else {
                out.slot_min[base_t + t] = smin[t];
                out.slot_scale[base_t + t] = range / 15.0f;
                inv4[t] = 15.0f / range;
                inv8[t] = 255.0f / range;
            }
        }
        for (uint32_t t = cnt; t < 32u; ++t) { smin[t] = 0.0f; inv4[t] = 0.0f; inv8[t] = 0.0f; }

        uint8_t* s4_strip = out.S4.data() + static_cast<size_t>(st) * (fi.K + 1u) * 16u;
        for (uint32_t c = 0; c < fi.K; ++c) {
            const float* src = S + static_cast<size_t>(c) * L_pad + base_t;
            uint8_t* dst = s4_strip + static_cast<size_t>(c) * 16u;
            for (uint32_t b = 0; b < 16u; ++b) {
                uint32_t t0 = 2u * b, t1 = 2u * b + 1u;
                int q0 = (t0 < cnt) ? std::clamp<int>(static_cast<int>(std::lrintf((src[t0] - smin[t0]) * inv4[t0])), 0, 15) : 0;
                int q1 = (t1 < cnt) ? std::clamp<int>(static_cast<int>(std::lrintf((src[t1] - smin[t1]) * inv4[t1])), 0, 15) : 0;
                dst[b] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        }
        if (out.lut_bits == 8) {
            uint32_t sub_strips = (cnt + out.l_strip - 1u) / out.l_strip;
            uint32_t base_s8 = base_t / out.l_strip;
            for (uint32_t ss = 0; ss < sub_strips; ++ss) {
                uint32_t s_off = ss * out.l_strip;
                uint32_t s_cnt = std::min<uint32_t>(out.l_strip, cnt - s_off);
                uint8_t* s8_blk = out.S8.data() + static_cast<size_t>(base_s8 + ss) * (fi.K + 1u) * out.l_strip;
                for (uint32_t c = 0; c < fi.K; ++c) {
                    const float* src = S + static_cast<size_t>(c) * L_pad + base_t + s_off;
                    uint8_t* dst = s8_blk + static_cast<size_t>(c) * out.l_strip;
                    for (uint32_t t = 0; t < s_cnt; ++t) {
                        uint32_t lt = s_off + t;
                        dst[t] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lrintf((src[t] - smin[lt]) * inv8[lt])), 0, 255));
                    }
                    for (uint32_t t = s_cnt; t < out.l_strip; ++t) dst[t] = 0;
                }
            }
        }
    }
}

// Fast K0_4b / Exact-FP32 Tier-0 Entity Scoring (arbitrary L, multi-field, Top-r / Max / Avg, exact s_aux)
static double score_entity_tier0(const std::vector<std::unique_ptr<FieldIndex>>& fields,
                                 const std::vector<FieldLUT>& fluts,
                                 const std::vector<PreparedQuerySlot>& slots,
                                 pm_agg_kind_t agg_kind, double w0, double s_aux,
                                 uint32_t rid) noexcept {
    double g_vals[256];
    const size_t L = slots.size();
    for (size_t i = 0; i < L; ++i) g_vals[i] = 0.0;

    for (size_t f = 0; f < fields.size(); ++f) {
        const auto& flut = fluts[f];
        if (flut.L == 0) continue;
        const auto& fi = *fields[f];

        // Check whether any slot on this field requires r > 1 (non-deduplicated doc_cids_full!)
        bool need_full = false;
        for (uint32_t sid : flut.slot_indices) {
            if (slots[sid].r_val > 1) { need_full = true; break; }
        }
        const uint64_t* offs = (need_full && fi.has_doc_cids_full) ? fi.doc_full_offs : fi.doc_offs;
        const uint16_t* cids = (need_full && fi.has_doc_cids_full) ? fi.doc_cids_full : fi.doc_cids;
        uint64_t cs = offs[rid], ce = offs[rid + 1];
        uint32_t m = static_cast<uint32_t>(ce - cs);

        if (m == 0) {
            for (uint32_t sid : flut.slot_indices) g_vals[sid] = (agg_kind == PM_AGG_MIN) ? -std::numeric_limits<double>::infinity() : 0.0;
            continue;
        }

        if (flut.exact_f32_only) {
            uint32_t sid = flut.slot_indices[0];
            const auto& qs = slots[sid];
            const float* S = flut.S_bf16.data();
            if (qs.set_op == PM_OP_MAX || qs.r_val <= 1) {
                float best = -std::numeric_limits<float>::infinity();
                for (uint64_t p = cs; p < ce; ++p) {
                    float v = S[cids[p]];
                    if (v > best) best = v;
                }
                g_vals[sid] = static_cast<double>(best);
            } else {
                std::vector<double> tmp(m);
                for (uint32_t i = 0; i < m; ++i) tmp[i] = static_cast<double>(S[cids[cs + i]]);
                // Thm. 3 / Eq. (9): ALWAYS coerce PM_OP_AVG -> PM_OP_MAX during Tier-0 deterministic upper-bound pruning
                // (prevents multiplicity loss when has_doc_cids_full=false) and enable Higham FP64 upward guard (`is_ub=true`)!
                pm_set_op_t ub_op = (qs.set_op == PM_OP_AVG) ? PM_OP_MAX : qs.set_op;
                g_vals[sid] = reduce_top_r_f64(tmp.data(), m, ub_op, qs.r_val, 0.0, true);
            }
            continue;
        }

        // L > 1 fast 4-bit L2 nibble LUT path (or 8-bit L_strip=16/32 ablation for I-22!)
        if (!need_full) {
            if (flut.lut_bits == 8) {
                uint32_t n_s8 = (flut.L + flut.l_strip - 1u) / flut.l_strip;
                for (uint32_t s8 = 0; s8 < n_s8; ++s8) {
                    uint32_t base_t = s8 * flut.l_strip;
                    uint32_t cnt = std::min<uint32_t>(flut.l_strip, flut.L - base_t);
                    const uint8_t* tab = flut.S8.data() + static_cast<size_t>(s8) * (fi.K + 1u) * flut.l_strip;
                    uint8_t mx[32];
                    std::memset(mx, 0, 32);
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if (flut.l_strip == 16u) {
                        __m128i vm = _mm_setzero_si128();
                        for (uint64_t p = cs; p < ce; ++p)
                            vm = _mm_max_epu8(vm, _mm_loadu_si128(reinterpret_cast<const __m128i*>(tab + static_cast<size_t>(cids[p]) * 16u)));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(mx), vm);
                    } else {
                        __m256i vm = _mm256_setzero_si256();
                        for (uint64_t p = cs; p < ce; ++p)
                            vm = _mm256_max_epu8(vm, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tab + static_cast<size_t>(cids[p]) * 32u)));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(mx), vm);
                    }
#else
                    for (uint64_t p = cs; p < ce; ++p) {
                        const uint8_t* row = tab + static_cast<size_t>(cids[p]) * flut.l_strip;
                        for (uint32_t t = 0; t < cnt; ++t) if (row[t] > mx[t]) mx[t] = row[t];
                    }
#endif
                    for (uint32_t t = 0; t < cnt; ++t) {
                        uint32_t lt = base_t + t;
                        float smin_t = flut.slot_min[lt];
                        float ssc_t = (flut.slot_scale[lt] * 15.0f) / 255.0f;
                        g_vals[flut.slot_indices[lt]] = static_cast<double>(smin_t + ssc_t * static_cast<float>(mx[t]));
                    }
                }
            } else {
                uint32_t n_strips = (flut.L + 31u) / 32u;
                for (uint32_t st = 0; st < n_strips; ++st) {
                    uint32_t base_t = st * 32u;
                    uint32_t cnt = std::min<uint32_t>(32u, flut.L - base_t);
                    const uint8_t* s4 = flut.S4.data() + static_cast<size_t>(st) * (fi.K + 1u) * 16u;
                    uint8_t lo_max[16], hi_max[16];
                    std::memset(lo_max, 0, 16);
                    std::memset(hi_max, 0, 16);
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    __m128i m0f = _mm_set1_epi8(0x0F);
                    __m128i vlo = _mm_setzero_si128(), vhi = _mm_setzero_si128();
                    for (uint64_t p = cs; p < ce; ++p) {
                        __m128i row = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s4 + static_cast<size_t>(cids[p]) * 16u));
                        vlo = _mm_max_epu8(vlo, _mm_and_si128(row, m0f));
                        vhi = _mm_max_epu8(vhi, _mm_and_si128(_mm_srli_epi16(row, 4), m0f));
                    }
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(lo_max), vlo);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(hi_max), vhi);
#else
                    for (uint64_t p = cs; p < ce; ++p) {
                        const uint8_t* row = s4 + static_cast<size_t>(cids[p]) * 16u;
                        for (int b = 0; b < 16; ++b) {
                            uint8_t l = row[b] & 0x0Fu, h = row[b] >> 4;
                            if (l > lo_max[b]) lo_max[b] = l;
                            if (h > hi_max[b]) hi_max[b] = h;
                        }
                    }
#endif
                    for (uint32_t t = 0; t < cnt; ++t) {
                        uint32_t lt = base_t + t;
                        uint8_t qv = (t & 1u) ? hi_max[t >> 1] : lo_max[t >> 1];
                        g_vals[flut.slot_indices[lt]] = static_cast<double>(flut.slot_min[lt] + flut.slot_scale[lt] * static_cast<float>(qv));
                    }
                }
            }
        } else {
            uint32_t L_pad = ((flut.L + 31u) / 32u) * 32u;
            const float* S = flut.S_bf16.data();
            std::vector<double> tmp(m);
            for (uint32_t local_t = 0; local_t < flut.L; ++local_t) {
                uint32_t sid = flut.slot_indices[local_t];
                for (uint32_t i = 0; i < m; ++i) tmp[i] = static_cast<double>(S[static_cast<size_t>(cids[cs + i]) * L_pad + local_t]);
                g_vals[sid] = reduce_top_r_f64(tmp.data(), m, slots[sid].set_op, slots[sid].r_val);
            }
        }
    }
    return eval_phi_f64(agg_kind, w0, s_aux, slots, g_vals);
}

// Path I Q-Thresh Deterministic Tier-0 Upper Bound using per-centroid rho_max_f[c] (Major-01 closure!)
// Inverted outer-centroid / vectorized-inner loop with ZERO per-doc heap allocation for PM_OP_MAX!
static double score_entity_tier0_det_ub(const std::vector<std::unique_ptr<FieldIndex>>& fields,
                                        const std::vector<FieldLUT>& fluts,
                                        const std::vector<PreparedQuerySlot>& slots,
                                        pm_agg_kind_t agg_kind, double w0, double s_aux,
                                        uint32_t rid) noexcept {
    double g_vals[256];
    for (size_t i = 0; i < slots.size(); ++i) g_vals[i] = 0.0;

    for (size_t f = 0; f < fields.size(); ++f) {
        const auto& flut = fluts[f];
        if (flut.L == 0) continue;
        const auto& fi = *fields[f];
        bool need_full = false;
        for (uint32_t sid : flut.slot_indices) if (slots[sid].r_val > 1) { need_full = true; break; }
        const uint64_t* offs = (need_full && fi.has_doc_cids_full) ? fi.doc_full_offs : fi.doc_offs;
        const uint16_t* cids = (need_full && fi.has_doc_cids_full) ? fi.doc_cids_full : fi.doc_cids;
        uint64_t cs = offs[rid], ce = offs[rid + 1];
        uint32_t m = static_cast<uint32_t>(ce - cs);
        if (m == 0) {
            for (uint32_t sid : flut.slot_indices) g_vals[sid] = (agg_kind == PM_AGG_MIN) ? -std::numeric_limits<double>::infinity() : 0.0;
            continue;
        }
        uint32_t L_pad = flut.exact_f32_only ? 1u : (((flut.L + 31u) / 32u) * 32u);
        const float* S = flut.S_bf16.data();
        if (!need_full) {
            // Fast stack-only MAX path (zero heap allocation, sequential S[cid] row scan!)
            double dmax[256];
            for (uint32_t lt = 0; lt < flut.L; ++lt) dmax[lt] = -std::numeric_limits<double>::infinity();
            for (uint64_t p = cs; p < ce; ++p) {
                uint32_t cid = cids[p];
                const float* row = S + static_cast<size_t>(cid) * L_pad;
                double cn = static_cast<double>(fi.C_norms[cid]);
                double cbe = static_cast<double>(fi.C_bf_err[cid]);
                constexpr double kU64 = 1.1102230246251565e-16;
                double rmax = static_cast<double>(fi.rho_max[cid]);
                if (fi.rho_ent_cid_u8 != nullptr) {
                    // Tight per-(entity, centroid) 1-byte upward-rounded radius <= rho_max[cid]
                    rmax = (static_cast<double>(fi.rho_ent_cid_u8[p]) / 255.0) * rmax * (1.0 + 4.0 * kU64);
                }
                for (uint32_t lt = 0; lt < flut.L; ++lt) {
                    const auto& qs = slots[flut.slot_indices[lt]];
                    double cip = static_cast<double>(row[lt]);
                    double rterm = qs.q_norm_f64 * rmax;
                    double eps_det = 32.0 * kU64 * (std::fabs(cip) + std::fabs(rterm) + 1.0);
                    double ub = cip + cn * qs.q_bf_err + qs.q_bf_norm * (cbe + qs.gamma_d * cn) + qs.eps0 + rterm + eps_det;
                    if (qs.use_cap && ub > qs.cap_val) ub = qs.cap_val;
                    if (ub > dmax[lt]) dmax[lt] = ub;
                }
            }
            for (uint32_t lt = 0; lt < flut.L; ++lt) g_vals[flut.slot_indices[lt]] = dmax[lt];
        } else {
            std::vector<double> tmp(m);
            for (uint32_t local_t = 0; local_t < flut.L; ++local_t) {
                uint32_t sid = flut.slot_indices[local_t];
                const auto& qs = slots[sid];
                for (uint32_t i = 0; i < m; ++i) {
                    uint32_t cid = cids[cs + i];
                    double cip = static_cast<double>(S[static_cast<size_t>(cid) * L_pad + local_t]);
                    double cn = static_cast<double>(fi.C_norms[cid]);
                    double rterm = qs.q_norm_f64 * static_cast<double>(fi.rho_max[cid]);
                    constexpr double kU64 = 1.1102230246251565e-16;
                    double eps_bf = cn * qs.q_bf_err + qs.q_bf_norm * (static_cast<double>(fi.C_bf_err[cid]) + qs.gamma_d * cn) + qs.eps0;
                    double ub = cip + eps_bf + rterm + 32.0 * kU64 * (std::fabs(cip) + std::fabs(rterm) + 1.0);
                    if (qs.use_cap && ub > qs.cap_val) ub = qs.cap_val;
                    tmp[i] = ub;
                }
                // Thm. 3 / Eq. (9): ALWAYS coerce PM_OP_AVG -> PM_OP_MAX during Tier-0 deterministic upper-bound pruning
                // (prevents multiplicity loss when has_doc_cids_full=false) and enable Higham FP64 upward guard (`is_ub=true`)!
                pm_set_op_t ub_op = (qs.set_op == PM_OP_AVG) ? PM_OP_MAX : qs.set_op;
                g_vals[sid] = reduce_top_r_f64(tmp.data(), m, ub_op, qs.r_val, 0.0, true);
            }
        }
    }
    return eval_phi_f64(agg_kind, w0, s_aux, slots, g_vals, true);
}

// ============================================================================
// Stage B: Per-Query Packed Field Constants + Hoisted 32 KB L1d B1 Nibble LUT
// Built ONCE per query per active field — eliminates all per-doc/per-token setup!
// ============================================================================
struct FieldQueryPack {
    uint32_t L = 0;
    uint32_t L_pad = 0;
    bool     any_topr = false;
    bool     any_cap = false;
    bool     has_b1_nib = false;

    // Contiguous 64B-aligned per-slot FP64 arrays (for 4-wide __m256d exact-FP64 Lemma 3.1!)
    AlignedBuf<double>  half_dq;          // 0.5 * delta_q (for B4)
    AlignedBuf<double>  b1_dq;            // scale_mul * delta_q (for B1)
    AlignedBuf<int32_t> sum_qi8;          // exact int32 sum(q_i8)
    AlignedBuf<double>  qbfe_plus_g;      // q_bf_err + gamma_d * q_bf_norm
    AlignedBuf<double>  qbfn;             // q_bf_norm
    AlignedBuf<double>  qi8_plus_256u;    // q_i8_err + 256 * u * q_norm
    AlignedBuf<double>  kw1_plus_256u;    // (kappa_w1 + 256 * u) * q_norm
    AlignedBuf<double>  kw2_plus_256u;    // (kappa_w2 + 256 * u) * q_norm
    AlignedBuf<double>  ksg_plus_256u;    // (kappa_single + 256 * u) * q_norm
    AlignedBuf<double>  eps0;             // qs.eps0
    AlignedBuf<double>  cap_val;          // qs.cap_val (or +inf)

    // Hoisted 32 KB L1d-resident 1-bit nibble LUT for d == 128 && L <= 32 && !scalar_fp32 && !any_topr
    alignas(64) int16_t b1_nib[32][16][32];
    alignas(64) double  qb1s_d[32], qb1e_d[32];

    void init(const FieldIndex& fi, const FieldLUT& flut, const std::vector<PreparedQuerySlot>& slots, bool build_b1_lut) {
        L = flut.L;
        if (L == 0) return;
        L_pad = ((L + 3u) / 4u) * 4u;
        any_topr = false;
        any_cap = false;
        for (uint32_t lt = 0; lt < L; ++lt) {
            const auto& qs = slots[flut.slot_indices[lt]];
            if (qs.r_val > 1) any_topr = true;
            if (qs.use_cap) any_cap = true;
        }

        constexpr double kUnitRoundoff = 5.9604644775390625e-8; // 2^-24
        const double scale_mul = fi.b1_y_unit_pm1 ? 1.0 : 0.5;

        half_dq.resize(L_pad);       b1_dq.resize(L_pad);
        sum_qi8.resize(L_pad);       qbfe_plus_g.resize(L_pad);
        qbfn.resize(L_pad);          qi8_plus_256u.resize(L_pad);
        kw1_plus_256u.resize(L_pad); kw2_plus_256u.resize(L_pad);
        ksg_plus_256u.resize(L_pad); eps0.resize(L_pad);
        cap_val.resize(L_pad);

        for (uint32_t lt = 0; lt < L_pad; ++lt) {
            if (lt < L) {
                const auto& qs = slots[flut.slot_indices[lt]];
                half_dq[lt]       = 0.5 * qs.delta_q;
                b1_dq[lt]         = scale_mul * qs.delta_q;
                sum_qi8[lt]       = qs.sum_qi8;
                qbfe_plus_g[lt]   = qs.q_bf_err + qs.gamma_d * qs.q_bf_norm;
                qbfn[lt]          = qs.q_bf_norm;
                qi8_plus_256u[lt] = qs.q_i8_err + 256.0 * kUnitRoundoff * qs.q_norm_f64;
                kw1_plus_256u[lt] = (qs.kappa_w1 + 256.0 * kUnitRoundoff) * qs.q_norm_f64;
                kw2_plus_256u[lt] = (qs.kappa_w2 + 256.0 * kUnitRoundoff) * qs.q_norm_f64;
                ksg_plus_256u[lt] = (qs.kappa_single + 256.0 * kUnitRoundoff) * qs.q_norm_f64;
                eps0[lt]          = qs.eps0;
                cap_val[lt]       = qs.use_cap ? qs.cap_val : std::numeric_limits<double>::infinity();
            } else {
                half_dq[lt] = b1_dq[lt] = qbfe_plus_g[lt] = qbfn[lt] = qi8_plus_256u[lt] = 0.0;
                kw1_plus_256u[lt] = kw2_plus_256u[lt] = ksg_plus_256u[lt] = eps0[lt] = 0.0;
                sum_qi8[lt] = 0;
                cap_val[lt] = std::numeric_limits<double>::infinity();
            }
        }

        has_b1_nib = false;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        if (build_b1_lut && fi.is_unit && fi.d == 128 && L <= 32 && !fi.scalar_fp32 && !any_topr) {
            has_b1_nib = true;
            const double y_val = fi.b1_y_unit_pm1 ? 1.0 : 0.5;
            const double y_norm_up = fi.b1_y_unit_pm1
                ? static_cast<double>(std::nextafter(std::sqrt(128.0f), std::numeric_limits<float>::infinity()))
                : static_cast<double>(std::nextafter(0.5f * std::sqrt(128.0f), std::numeric_limits<float>::infinity()));
            const double sc_mult = fi.b1_y_unit_pm1 ? 12.0 : 6.0;
            for (uint32_t t = 0; t < 32; ++t) {
                qb1s_d[t] = 0.0;
                qb1e_d[t] = 0.0;
            }
            for (uint32_t lt = 0; lt < L; ++lt) {
                const auto& qs = slots[flut.slot_indices[lt]];
                double sc = std::max(1e-12, (sc_mult * qs.q_norm_f64) / 30000.0);
                qb1s_d[lt] = sc;
                // 32 nibbles * 0.5 * sc = 16 * sc exact nibble-quantization error + 256*u32*||q||*||y|| upward margin
                qb1e_d[lt] = std::nextafter(16.0 * sc + 256.0 * kUnitRoundoff * qs.q_norm_f64 * y_norm_up,
                                            std::numeric_limits<double>::infinity());
            }
            for (int g = 0; g < 32; ++g) {
                for (int mask = 0; mask < 16; ++mask) {
                    int16_t* dst = b1_nib[g][mask];
                    for (uint32_t lt = 0; lt < L; ++lt) {
                        const double* qr = slots[flut.slot_indices[lt]].q_rot_f64.data() + g * 4;
                        double s = ((mask & 1) ? y_val : -y_val) * qr[0] + ((mask & 2) ? y_val : -y_val) * qr[1]
                                 + ((mask & 4) ? y_val : -y_val) * qr[2] + ((mask & 8) ? y_val : -y_val) * qr[3];
                        dst[lt] = static_cast<int16_t>(std::clamp<long>(std::lrint(s / qb1s_d[lt]), -30000, 30000));
                    }
                    for (uint32_t lt = L; lt < 32; ++lt) dst[lt] = 0;
                }
            }
        }
#else
        (void)build_b1_lut;
#endif
    }
};

// ============================================================================
// Stage B: Hardware-Complete Tier-1 (B1 / B4) Certified UB & Tier-2 Exact FP16 Verification
// Zero per-doc heap allocation for PM_OP_MAX; hoisted B1 L1d LUT + 4-wide __m256d FP64 SIMD!
// ============================================================================
static double compute_field_tier1_b1_ub(const FieldIndex& fi, const FieldLUT& flut,
                                        const FieldQueryPack& pack,
                                        const std::vector<PreparedQuerySlot>& slots,
                                        const uint8_t* buf, uint32_t m, bool split_wave1,
                                        bool uncertified_approx, pm_agg_kind_t agg_kind,
                                        double* out_g_vals) noexcept {
    if (m == 0) {
        double mv = (agg_kind == PM_AGG_MIN) ? -std::numeric_limits<double>::infinity() : 0.0;
        for (uint32_t sid : flut.slot_indices) out_g_vals[sid] = mv;
        return 0.0;
    }
    const uint16_t* cids = reinterpret_cast<const uint16_t*>(buf);
    const float*    sc_f32 = nullptr;
    const float*    et_f32 = nullptr;
    const uint16_t* sc_f16 = nullptr;
    const uint16_t* et_f16 = nullptr;
    const uint8_t*  bits = nullptr;
    if (fi.scalar_fp32) {
        size_t off_sc = align_up_sz(2ULL * m, 4);
        sc_f32 = reinterpret_cast<const float*>(buf + off_sc);
        et_f32 = reinterpret_cast<const float*>(buf + off_sc + 4ULL * m);
        size_t off_bits = align_up_sz(off_sc + 8ULL * m, 16);
        bits = buf + off_bits;
    } else {
        sc_f16 = reinterpret_cast<const uint16_t*>(buf + 2ULL * m);
        et_f16 = reinterpret_cast<const uint16_t*>(buf + 4ULL * m);
        bits = buf + 6ULL * m;
    }

    const uint32_t bit_stride = fi.d / 8u;
    const uint32_t L_pad = flut.exact_f32_only ? 1u : (((flut.L + 31u) / 32u) * 32u);

    // Ultra-fast HOISTED 32 KB L1d-resident 1-bit nibble-LUT path for unit-norm d == 128 && L <= 32!
    // Uses exact int16 nibble LUT dot products + exact __m256d FP64 accumulation (100% Lemma 1 FP64 compliant)
    // and is enabled identically for BOTH certified CertVec AND uncertified_approx (zero SIMD handicap)!
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX2__)
    if (pack.has_b1_nib && fi.is_unit) {
        alignas(64) double dmax[32];
        for (uint32_t lt = 0; lt < 32; ++lt) dmax[lt] = -std::numeric_limits<double>::infinity();
        const double* k_qn_arr_nib = split_wave1 ? pack.kw1_plus_256u.data() : pack.ksg_plus_256u.data();
        for (uint32_t tk = 0; tk < m; ++tk) {
            const uint8_t* s = bits + static_cast<size_t>(tk) * 16u;
            __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
            for (int b = 0; b < 16; ++b) {
                uint8_t byte = s[b];
                a0 = _mm512_add_epi16(a0, _mm512_load_si512(pack.b1_nib[2 * b + 0][byte & 0x0F]));
                a1 = _mm512_add_epi16(a1, _mm512_load_si512(pack.b1_nib[2 * b + 1][byte >> 4]));
            }
            alignas(64) int16_t sum_i16[32];
            _mm512_store_si512(sum_i16, _mm512_add_epi16(a0, a1));
            uint32_t cid = cids[tk];
            const float* cs = flut.S_bf16.data() + static_cast<size_t>(cid) * L_pad;
            double s_st = static_cast<double>(f16_to_f32_scalar(sc_f16[tk]));
            double e_st = static_cast<double>(f16_to_f32_scalar(et_f16[tk]));
            double cn = static_cast<double>(fi.C_norms[cid]);
            double cbe = static_cast<double>(fi.C_bf_err[cid]);
            double abs_s = std::fabs(s_st);
            const __m256d vs_st = _mm256_set1_pd(s_st);
            const __m256d veta = _mm256_set1_pd(e_st);
            const __m256d vabs_s = _mm256_set1_pd(abs_s);
            const __m256d vcn = _mm256_set1_pd(cn);
            const __m256d vcbe = _mm256_set1_pd(cbe);
            const __m256d vabs_m = _mm256_set1_pd(-0.0);
            for (uint32_t lt = 0; lt < flut.L; lt += 4) {
                alignas(32) double d4[4] = {
                    static_cast<double>(sum_i16[lt + 0]), static_cast<double>(sum_i16[lt + 1]),
                    static_cast<double>(sum_i16[lt + 2]), static_cast<double>(sum_i16[lt + 3])
                };
                __m256d vdot_y = _mm256_mul_pd(_mm256_load_pd(d4), _mm256_load_pd(pack.qb1s_d + lt));
                __m256d vcs = _mm256_cvtps_pd(_mm_loadu_ps(cs + lt));
                __m256d ub;
                if (uncertified_approx) {
                    ub = _mm256_fmadd_pd(vs_st, vdot_y, vcs);
                } else {
                    __m256d vabs_cs = _mm256_andnot_pd(vabs_m, vcs);
                    __m256d vabs_sdot = _mm256_andnot_pd(vabs_m, _mm256_mul_pd(vs_st, vdot_y));
                    __m256d veps_cs = _mm256_mul_pd(_mm256_set1_pd(32.0 * 1.1102230246251565e-16),
                                                    _mm256_add_pd(_mm256_add_pd(vabs_cs, vabs_sdot), _mm256_set1_pd(1.0)));
                    ub = _mm256_add_pd(_mm256_add_pd(vcs, veps_cs),
                         _mm256_fmadd_pd(vs_st, vdot_y,
                         _mm256_fmadd_pd(veta, _mm256_load_pd(k_qn_arr_nib + lt),
                         _mm256_fmadd_pd(vabs_s, _mm256_load_pd(pack.qb1e_d + lt),
                         _mm256_fmadd_pd(vcn, _mm256_load_pd(pack.qbfe_plus_g.data() + lt),
                         _mm256_fmadd_pd(vcbe, _mm256_load_pd(pack.qbfn.data() + lt),
                                         _mm256_load_pd(pack.eps0.data() + lt)))))));
                    if (pack.any_cap) ub = _mm256_min_pd(ub, _mm256_load_pd(pack.cap_val.data() + lt));
                }
                _mm256_store_pd(dmax + lt, _mm256_max_pd(_mm256_load_pd(dmax + lt), ub));
            }
        }
        for (uint32_t lt = 0; lt < flut.L; ++lt) out_g_vals[flut.slot_indices[lt]] = dmax[lt];
        return 0.0;
    }
#endif
    const double y_norm_up = fi.b1_y_unit_pm1
        ? static_cast<double>(std::nextafter(std::sqrt(static_cast<float>(fi.d)), std::numeric_limits<float>::infinity()))
        : static_cast<double>(std::nextafter(0.5f * std::sqrt(static_cast<float>(fi.d)), std::numeric_limits<float>::infinity()));
    const double scale_mul = fi.b1_y_unit_pm1 ? 1.0 : 0.5;
    const double* k_qn_arr = split_wave1 ? pack.kw1_plus_256u.data() : pack.ksg_plus_256u.data();
    (void)k_qn_arr;

    alignas(64) uint8_t b_unpacked[1024];
    alignas(64) double dmax[256];
    std::vector<double> tok_ubs;
    if (!pack.any_topr) {
        for (uint32_t lt = 0; lt < pack.L_pad; ++lt) dmax[lt] = -std::numeric_limits<double>::infinity();
    } else {
        tok_ubs.resize(static_cast<size_t>(flut.L) * m);
    }

    for (uint32_t tk = 0; tk < m; ++tk) {
        uint32_t cid = cids[tk];
        double s_st = fi.scalar_fp32 ? static_cast<double>(sc_f32[tk]) : static_cast<double>(f16_to_f32_scalar(sc_f16[tk]));
        double e_st = fi.scalar_fp32 ? static_cast<double>(et_f32[tk]) : static_cast<double>(f16_to_f32_scalar(et_f16[tk]));
        b1_unpack_bits_once(bits + static_cast<size_t>(tk) * bit_stride, fi.d, b_unpacked);
        const float* cs = flut.S_bf16.data() + static_cast<size_t>(cid) * L_pad;
        double cn = static_cast<double>(fi.C_norms[cid]);
        double cbe = static_cast<double>(fi.C_bf_err[cid]);
        double abs_s_yn = std::fabs(s_st) * y_norm_up;
        (void)cn; (void)cbe; (void)abs_s_yn;

        uint32_t lt = 0;
#if defined(__AVX2__)
        const __m256d vs_st = _mm256_set1_pd(s_st);
        const __m256d veta = _mm256_set1_pd(e_st);
        const __m256d vabs_syn = _mm256_set1_pd(abs_s_yn);
        const __m256d vcn = _mm256_set1_pd(cn);
        const __m256d vcbe = _mm256_set1_pd(cbe);
        for (; lt + 4 <= flut.L; lt += 4) {
            const auto& q0 = slots[flut.slot_indices[lt + 0]];
            const auto& q1 = slots[flut.slot_indices[lt + 1]];
            const auto& q2 = slots[flut.slot_indices[lt + 2]];
            const auto& q3 = slots[flut.slot_indices[lt + 3]];
            int32_t d4[4];
            u8_i8_exact_dot4(b_unpacked, q0.q_i8_linear.data(), q1.q_i8_linear.data(), q2.q_i8_linear.data(), q3.q_i8_linear.data(), fi.d, d4);
            alignas(32) double cent4[4] = {
                static_cast<double>(2LL * d4[0] - pack.sum_qi8[lt + 0]),
                static_cast<double>(2LL * d4[1] - pack.sum_qi8[lt + 1]),
                static_cast<double>(2LL * d4[2] - pack.sum_qi8[lt + 2]),
                static_cast<double>(2LL * d4[3] - pack.sum_qi8[lt + 3])
            };
            __m256d vdot_y = _mm256_mul_pd(_mm256_load_pd(cent4), _mm256_load_pd(pack.b1_dq.data() + lt));
            __m256d vcs    = _mm256_cvtps_pd(_mm_loadu_ps(cs + lt));
            __m256d ub;
            if (uncertified_approx) {
                ub = _mm256_fmadd_pd(vs_st, vdot_y, vcs);
            } else {
                const __m256d vabs_m = _mm256_set1_pd(-0.0);
                __m256d vabs_cs = _mm256_andnot_pd(vabs_m, vcs);
                __m256d vabs_sdot = _mm256_andnot_pd(vabs_m, _mm256_mul_pd(vs_st, vdot_y));
                __m256d veps_cs = _mm256_mul_pd(_mm256_set1_pd(32.0 * 1.1102230246251565e-16),
                                                _mm256_add_pd(_mm256_add_pd(vabs_cs, vabs_sdot), _mm256_set1_pd(1.0)));
                ub = _mm256_add_pd(_mm256_add_pd(vcs, veps_cs),
                     _mm256_fmadd_pd(vs_st, vdot_y,
                     _mm256_fmadd_pd(veta, _mm256_load_pd(k_qn_arr + lt),
                     _mm256_fmadd_pd(vabs_syn, _mm256_load_pd(pack.qi8_plus_256u.data() + lt),
                     _mm256_fmadd_pd(vcn, _mm256_load_pd(pack.qbfe_plus_g.data() + lt),
                     _mm256_fmadd_pd(vcbe, _mm256_load_pd(pack.qbfn.data() + lt),
                                     _mm256_load_pd(pack.eps0.data() + lt)))))));
                if (pack.any_cap) ub = _mm256_min_pd(ub, _mm256_load_pd(pack.cap_val.data() + lt));
            }
            if (!pack.any_topr) {
                _mm256_store_pd(dmax + lt, _mm256_max_pd(_mm256_load_pd(dmax + lt), ub));
            } else {
                alignas(32) double u4[4];
                _mm256_store_pd(u4, ub);
                for (int k = 0; k < 4; ++k) tok_ubs[static_cast<size_t>(lt + k) * m + tk] = u4[k];
            }
        }
#endif
        for (; lt < flut.L; ++lt) {
            const auto& qs = slots[flut.slot_indices[lt]];
            int32_t dot_b = u8_i8_exact_dot(b_unpacked, qs.q_i8_linear.data(), fi.d);
            double exact_dot_y = static_cast<double>(2LL * dot_b - qs.sum_qi8) * (scale_mul * qs.delta_q);
            double ub = uncertified_approx
                ? (static_cast<double>(cs[lt]) + s_st * exact_dot_y)
                : lemma31_pair_ub(cs[lt], fi.C_norms[cid], fi.C_bf_err[cid], s_st, e_st, exact_dot_y, y_norm_up, split_wave1 ? qs.kappa_w1 : qs.kappa_single, qs);
            if (!pack.any_topr) { if (ub > dmax[lt]) dmax[lt] = ub; }
            else tok_ubs[static_cast<size_t>(lt) * m + tk] = ub;
        }
    }
    if (!pack.any_topr) {
        for (uint32_t lt = 0; lt < flut.L; ++lt) out_g_vals[flut.slot_indices[lt]] = dmax[lt];
    } else {
        for (uint32_t lt = 0; lt < flut.L; ++lt) {
            uint32_t sid = flut.slot_indices[lt];
            // Thm. 3: PM_OP_AVG uses chunk-MAX upper bound during Tier-1 pruning so r_i^eff = 1 holds even when mixed with Top-r on the same field.
            pm_set_op_t ub_op = (slots[sid].set_op == PM_OP_AVG) ? PM_OP_MAX : slots[sid].set_op;
            out_g_vals[sid] = reduce_top_r_f64(tok_ubs.data() + static_cast<size_t>(lt) * m, m, ub_op, slots[sid].r_val, 0.0, true);
        }
    }
    return 0.0;
}

static double compute_field_tier1_b4_ub(const FieldIndex& fi, const FieldLUT& flut,
                                        const FieldQueryPack& pack,
                                        const std::vector<PreparedQuerySlot>& slots,
                                        const uint8_t* buf, uint32_t m, bool split_wave2,
                                        bool uncertified_approx, pm_agg_kind_t agg_kind,
                                        double* out_g_vals) noexcept {
    if (m == 0) {
        double mv = (agg_kind == PM_AGG_MIN) ? -std::numeric_limits<double>::infinity() : 0.0;
        for (uint32_t sid : flut.slot_indices) out_g_vals[sid] = mv;
        return 0.0;
    }
    const uint16_t* cids = reinterpret_cast<const uint16_t*>(buf);
    const float*    sc_f32 = nullptr;
    const float*    et_f32 = nullptr;
    const uint16_t* sc_f16 = nullptr;
    const uint16_t* et_f16 = nullptr;
    const uint8_t*  packed = nullptr;
    if (fi.scalar_fp32) {
        size_t off_sc = align_up_sz(2ULL * m, 4);
        sc_f32 = reinterpret_cast<const float*>(buf + off_sc);
        et_f32 = reinterpret_cast<const float*>(buf + off_sc + 4ULL * m);
        size_t off_pk = align_up_sz(off_sc + 8ULL * m, 64);
        packed = buf + off_pk;
    } else {
        sc_f16 = reinterpret_cast<const uint16_t*>(buf + 2ULL * m);
        et_f16 = reinterpret_cast<const uint16_t*>(buf + 4ULL * m);
        size_t off_pk = align_up_sz(6ULL * m, 64);
        packed = buf + off_pk;
    }

    const uint32_t nib_stride = fi.d / 2u;
    const uint32_t L_pad = flut.exact_f32_only ? 1u : (((flut.L + 31u) / 32u) * 32u);
    const double* k_qn_arr = split_wave2 ? pack.kw2_plus_256u.data() : pack.ksg_plus_256u.data();
    (void)k_qn_arr;

    alignas(64) uint8_t u_eo[1024];
    alignas(64) double dmax[256];
    std::vector<double> tok_ubs;
    if (!pack.any_topr) {
        for (uint32_t lt = 0; lt < pack.L_pad; ++lt) dmax[lt] = -std::numeric_limits<double>::infinity();
    } else {
        tok_ubs.resize(static_cast<size_t>(flut.L) * m);
    }

    for (uint32_t tk = 0; tk < m; ++tk) {
        uint32_t cid = cids[tk];
        double s_st = fi.scalar_fp32 ? static_cast<double>(sc_f32[tk]) : static_cast<double>(f16_to_f32_scalar(sc_f16[tk]));
        double e_st = fi.scalar_fp32 ? static_cast<double>(et_f32[tk]) : static_cast<double>(f16_to_f32_scalar(et_f16[tk]));
        double y_norm_up = b4_unpack_and_ynorm_once(packed + static_cast<size_t>(tk) * nib_stride, fi.d, u_eo);
        const float* cs = flut.S_bf16.data() + static_cast<size_t>(cid) * L_pad;
        double cn = static_cast<double>(fi.C_norms[cid]);
        double cbe = static_cast<double>(fi.C_bf_err[cid]);
        double abs_s_yn = std::fabs(s_st) * y_norm_up;
        (void)cn; (void)cbe; (void)abs_s_yn;

        uint32_t lt = 0;
#if defined(__AVX2__)
        const __m256d vs_st = _mm256_set1_pd(s_st);
        const __m256d veta = _mm256_set1_pd(e_st);
        const __m256d vabs_syn = _mm256_set1_pd(abs_s_yn);
        const __m256d vcn = _mm256_set1_pd(cn);
        const __m256d vcbe = _mm256_set1_pd(cbe);
        for (; lt + 4 <= flut.L; lt += 4) {
            const auto& q0 = slots[flut.slot_indices[lt + 0]];
            const auto& q1 = slots[flut.slot_indices[lt + 1]];
            const auto& q2 = slots[flut.slot_indices[lt + 2]];
            const auto& q3 = slots[flut.slot_indices[lt + 3]];
            int32_t d4[4];
            u8_i8_exact_dot4(u_eo, q0.q_i8_eo.data(), q1.q_i8_eo.data(), q2.q_i8_eo.data(), q3.q_i8_eo.data(), fi.d, d4);
            alignas(32) double cent4[4] = {
                static_cast<double>(2LL * d4[0] - 15LL * pack.sum_qi8[lt + 0]),
                static_cast<double>(2LL * d4[1] - 15LL * pack.sum_qi8[lt + 1]),
                static_cast<double>(2LL * d4[2] - 15LL * pack.sum_qi8[lt + 2]),
                static_cast<double>(2LL * d4[3] - 15LL * pack.sum_qi8[lt + 3])
            };
            __m256d vdot_y = _mm256_mul_pd(_mm256_load_pd(cent4), _mm256_load_pd(pack.half_dq.data() + lt));
            __m256d vcs    = _mm256_cvtps_pd(_mm_loadu_ps(cs + lt));
            __m256d ub;
            if (uncertified_approx) {
                ub = _mm256_fmadd_pd(vs_st, vdot_y, vcs);
            } else {
                const __m256d vabs_m = _mm256_set1_pd(-0.0);
                __m256d vabs_cs = _mm256_andnot_pd(vabs_m, vcs);
                __m256d vabs_sdot = _mm256_andnot_pd(vabs_m, _mm256_mul_pd(vs_st, vdot_y));
                __m256d veps_cs = _mm256_mul_pd(_mm256_set1_pd(32.0 * 1.1102230246251565e-16),
                                                _mm256_add_pd(_mm256_add_pd(vabs_cs, vabs_sdot), _mm256_set1_pd(1.0)));
                ub = _mm256_add_pd(_mm256_add_pd(vcs, veps_cs),
                     _mm256_fmadd_pd(vs_st, vdot_y,
                     _mm256_fmadd_pd(veta, _mm256_load_pd(k_qn_arr + lt),
                     _mm256_fmadd_pd(vabs_syn, _mm256_load_pd(pack.qi8_plus_256u.data() + lt),
                     _mm256_fmadd_pd(vcn, _mm256_load_pd(pack.qbfe_plus_g.data() + lt),
                     _mm256_fmadd_pd(vcbe, _mm256_load_pd(pack.qbfn.data() + lt),
                                     _mm256_load_pd(pack.eps0.data() + lt)))))));
                if (pack.any_cap) ub = _mm256_min_pd(ub, _mm256_load_pd(pack.cap_val.data() + lt));
            }
            if (!pack.any_topr) {
                _mm256_store_pd(dmax + lt, _mm256_max_pd(_mm256_load_pd(dmax + lt), ub));
            } else {
                alignas(32) double u4[4];
                _mm256_store_pd(u4, ub);
                for (int k = 0; k < 4; ++k) tok_ubs[static_cast<size_t>(lt + k) * m + tk] = u4[k];
            }
        }
#endif
        for (; lt < flut.L; ++lt) {
            const auto& qs = slots[flut.slot_indices[lt]];
            int32_t dot_u = u8_i8_exact_dot(u_eo, qs.q_i8_eo.data(), fi.d);
            double exact_dot_y = static_cast<double>(2LL * dot_u - 15LL * qs.sum_qi8) * (0.5 * qs.delta_q);
            double ub = uncertified_approx
                ? (static_cast<double>(cs[lt]) + s_st * exact_dot_y)
                : lemma31_pair_ub(cs[lt], fi.C_norms[cid], fi.C_bf_err[cid], s_st, e_st, exact_dot_y, y_norm_up, split_wave2 ? qs.kappa_w2 : qs.kappa_single, qs);
            if (!pack.any_topr) { if (ub > dmax[lt]) dmax[lt] = ub; }
            else tok_ubs[static_cast<size_t>(lt) * m + tk] = ub;
        }
    }
    if (!pack.any_topr) {
        for (uint32_t lt = 0; lt < flut.L; ++lt) out_g_vals[flut.slot_indices[lt]] = dmax[lt];
    } else {
        for (uint32_t lt = 0; lt < flut.L; ++lt) {
            uint32_t sid = flut.slot_indices[lt];
            // Thm. 3: PM_OP_AVG uses chunk-MAX upper bound during Tier-1 pruning so r_i^eff = 1 holds even when mixed with Top-r on the same field.
            pm_set_op_t ub_op = (slots[sid].set_op == PM_OP_AVG) ? PM_OP_MAX : slots[sid].set_op;
            out_g_vals[sid] = reduce_top_r_f64(tok_ubs.data() + static_cast<size_t>(lt) * m, m, ub_op, slots[sid].r_val, 0.0, true);
        }
    }
    return 0.0;
}

// Exact Tier-2 scoring over stored FP16 chunks (ALWAYS exact FP64 chunk arithmetic mean for PM_OP_AVG — never avg_fp16!).
// When out_slot_err != nullptr (PM_MODE_THRESHOLD), also computes certified Higham FP64 rounding error radius per slot.
static void compute_field_tier2_exact(const FieldIndex& fi, const FieldLUT& flut,
                                      const std::vector<PreparedQuerySlot>& slots,
                                      const uint8_t* buf, uint32_t m, uint32_t /*rid*/,
                                      pm_agg_kind_t agg_kind, double* out_g_vals,
                                      double* out_slot_err = nullptr) noexcept {
    const uint16_t* x_f16 = reinterpret_cast<const uint16_t*>(buf);
    const double empty_val = (agg_kind == PM_AGG_MIN) ? -std::numeric_limits<double>::infinity() : 0.0;
    const double g64_d = higham_gamma64(fi.d);
    constexpr double kU64 = 1.1102230246251565e-16;

    bool all_max = (out_slot_err == nullptr);
    if (all_max) {
        for (uint32_t sid : flut.slot_indices) if (slots[sid].set_op != PM_OP_MAX || slots[sid].r_val > 1) { all_max = false; break; }
    }
    if (all_max && m > 0) {
        double dmax[256];
        for (uint32_t lt = 0; lt < flut.L; ++lt) dmax[lt] = -std::numeric_limits<double>::infinity();
        for (uint32_t tk = 0; tk < m; ++tk) {
            const uint16_t* xp = x_f16 + static_cast<size_t>(tk) * fi.d;
            uint32_t lt = 0;
            for (; lt + 4 <= flut.L; lt += 4) {
                double d4[4];
                dot4_f32_f16_f64(slots[flut.slot_indices[lt + 0]].q_f32.data(),
                                 slots[flut.slot_indices[lt + 1]].q_f32.data(),
                                 slots[flut.slot_indices[lt + 2]].q_f32.data(),
                                 slots[flut.slot_indices[lt + 3]].q_f32.data(), xp, fi.d, d4);
                for (int k = 0; k < 4; ++k) if (d4[k] > dmax[lt + k]) dmax[lt + k] = d4[k];
            }
            for (; lt < flut.L; ++lt) {
                double v = dot_f32_f16_f64(slots[flut.slot_indices[lt]].q_f32.data(), xp, fi.d);
                if (v > dmax[lt]) dmax[lt] = v;
            }
        }
        for (uint32_t lt = 0; lt < flut.L; ++lt) out_g_vals[flut.slot_indices[lt]] = dmax[lt];
        return;
    }

    for (uint32_t lt = 0; lt < flut.L; ++lt) {
        uint32_t sid = flut.slot_indices[lt];
        const auto& qs = slots[sid];
        if (m == 0) {
            out_g_vals[sid] = empty_val;
            if (out_slot_err) out_slot_err[sid] = 0.0;
            continue;
        }
        std::vector<double> tmp(m);
        double max_dot_err = 0.0;
        double sum_abs_all = 0.0;
        for (uint32_t tk = 0; tk < m; ++tk) {
            const uint16_t* xp = x_f16 + static_cast<size_t>(tk) * fi.d;
            if (out_slot_err) {
                double asum = 0.0;
                tmp[tk] = dot_f32_f16_f64_with_abs(qs.q_f32.data(), xp, fi.d, f16_to_f32_scalar, asum);
                double derr = g64_d * asum;
                if (derr > max_dot_err) max_dot_err = derr;
                sum_abs_all += asum + std::fabs(tmp[tk]);
            } else {
                tmp[tk] = dot_f32_f16_f64(qs.q_f32.data(), xp, fi.d);
            }
        }
        double val = reduce_top_r_f64(tmp.data(), m, qs.set_op, qs.r_val, empty_val);
        out_g_vals[sid] = val;
        if (out_slot_err) {
            if (qs.set_op == PM_OP_MAX || (qs.set_op != PM_OP_AVG && qs.r_val <= 1)) {
                out_slot_err[sid] = max_dot_err + 4.0 * kU64 * (std::fabs(val) + 1.0);
            } else if (qs.set_op == PM_OP_AVG) {
                double gm = higham_gamma64(m + 2);
                out_slot_err[sid] = (g64_d + gm) * (sum_abs_all / static_cast<double>(m)) + 8.0 * kU64 * (std::fabs(val) + 1.0);
            } else {
                uint32_t take = std::min(qs.r_val, m);
                double gr = higham_gamma64(take + 2);
                double mult = (qs.set_op == PM_OP_TOP_R_MEAN) ? (1.0 / static_cast<double>(take)) : 1.0;
                out_slot_err[sid] = (static_cast<double>(take) * max_dot_err + gr * sum_abs_all) * mult + 8.0 * kU64 * (std::fabs(val) + 1.0);
            }
        }
    }
}

// Compute conservative Higham FP64 error radius for eval_phi_f64 given per-slot errors.
static inline double eval_phi_f64_err_bound(
    pm_agg_kind_t agg, double w0, double s_aux,
    const std::vector<PreparedQuerySlot>& slots,
    const double* g_vals, const double* slot_errs) noexcept {
    constexpr double kU64 = 1.1102230246251565e-16;
    if (agg == PM_AGG_MIN) {
        double max_e = 0.0;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (!std::isfinite(g_vals[i])) continue;
            double e = slots[i].weight * slot_errs[i] + 4.0 * kU64 * (std::fabs(slots[i].weight * g_vals[i]) + 1.0);
            if (e > max_e) max_e = e;
        }
        return max_e;
    }
    double tot_err = 4.0 * kU64 * (std::fabs(w0 * s_aux) + 1.0);
    double abs_acc = std::fabs(w0 * s_aux);
    for (size_t i = 0; i < slots.size(); ++i) {
        if (!std::isfinite(g_vals[i])) return std::numeric_limits<double>::infinity();
        double term_mag = std::fabs(slots[i].weight * (agg == PM_AGG_RELU_WSUM ? (g_vals[i] - slots[i].relu_tau) : g_vals[i]));
        abs_acc += term_mag;
        tot_err += slots[i].weight * slot_errs[i];
        if (agg == PM_AGG_RELU_WSUM) tot_err += 4.0 * kU64 * slots[i].weight * (std::fabs(g_vals[i]) + std::fabs(slots[i].relu_tau) + 1.0);
    }
    tot_err += static_cast<double>(slots.size() + 6) * 8.0 * kU64 * (abs_acc + 1.0);
    return tot_err;
}

// Slow-path Shewchuk exact real-number verification: returns true iff exact S(Q, r) >= tau in R!
// Invoked ONLY when |ex_f64 - tau| <= err_bound (1-ULP boundary zone -> ~0% runtime overhead!).
static bool verify_entity_thresh_exact_shewchuk(
    const std::vector<PreparedQuerySlot>& slots,
    const std::vector<const uint16_t*>& field_ptrs,
    const std::vector<uint32_t>& field_lens,
    const std::vector<uint32_t>& field_dims,
    pm_agg_kind_t agg_kind, double w0, double s_aux, double tau) {
    const size_t L = slots.size();
    std::vector<double> weights(L), relu_taus(L);
    std::vector<ExactRationalSlot> slot_vals(L);
    bool neg_inf_sent = (agg_kind == PM_AGG_MIN);
    for (size_t sid = 0; sid < L; ++sid) {
        const auto& qs = slots[sid];
        weights[sid] = qs.weight;
        relu_taus[sid] = qs.relu_tau;
        uint32_t f = qs.field_id;
        uint32_t m = (f < field_lens.size()) ? field_lens[f] : 0u;
        const uint16_t* xp = (f < field_ptrs.size()) ? field_ptrs[f] : nullptr;
        uint32_t d = field_dims[f];
        std::vector<ExactExpansion> chunk_dots;
        chunk_dots.reserve(m);
        for (uint32_t tk = 0; tk < m; ++tk) {
            chunk_dots.push_back(exact_dot_f32_f16_expansion(
                qs.q_f32.data(), xp + static_cast<size_t>(tk) * d, d, f16_to_f32_scalar));
        }
        slot_vals[sid] = exact_reduce_slot(chunk_dots, static_cast<int>(qs.set_op), qs.r_val, neg_inf_sent);
    }
    return exact_eval_phi_ge_tau(static_cast<int>(agg_kind), w0, s_aux, weights, relu_taus, slot_vals, tau);
}

// ============================================================================
// Auxiliary Score Lookup Helper (Dense / Sparse / None)
// ============================================================================
struct AuxLookup {
    pm_aux_kind_t kind = PM_AUX_NONE;
    const float*  dense = nullptr;
    size_t        dense_count = 0;
    double        w0 = 0.0;
    double        def_val = 0.0;
    std::unordered_map<uint32_t, float> sparse_map;
    std::vector<std::pair<uint32_t, float>> sparse_vec;

    bool init(const pm_aux_scores_t* aux) {
        if (!aux || aux->kind == PM_AUX_NONE) { kind = PM_AUX_NONE; w0 = 0.0; return true; }
        if (!std::isfinite(aux->w0) || !std::isfinite(aux->default_val)) return false;
        kind = aux->kind;
        w0 = static_cast<double>(aux->w0);
        def_val = static_cast<double>(aux->default_val);
        if (kind == PM_AUX_DENSE_F32) {
            if (!aux->scores && aux->count > 0) return false;
            dense = aux->scores;
            dense_count = aux->count;
        } else if (kind == PM_AUX_SPARSE_PAIRS && aux->rids && aux->scores) {
            sparse_map.reserve(aux->count * 2 + 16);
            sparse_vec.reserve(aux->count);
            for (size_t i = 0; i < aux->count; ++i) {
                if (!std::isfinite(aux->scores[i])) return false;
                sparse_map[aux->rids[i]] = aux->scores[i];
                sparse_vec.emplace_back(aux->rids[i], aux->scores[i]);
            }
        }
        return true;
    }
    inline double get(uint32_t rid) const noexcept {
        if (kind == PM_AUX_NONE) return 0.0;
        if (kind == PM_AUX_DENSE_F32) {
            if (!dense || rid >= dense_count) return def_val;
            double v = static_cast<double>(dense[rid]);
            return std::isfinite(v) ? v : def_val;
        }
        auto it = sparse_map.find(rid);
        return (it != sparse_map.end()) ? static_cast<double>(it->second) : def_val;
    }
};

// ============================================================================
// Filter Bitmap Abstraction (CRoaring / Frozen / RID Array / Dense Bitset / None)
// ============================================================================
struct FilterGuard {
    const roaring_bitmap_t* bm = nullptr;
    roaring_bitmap_t*       owned = nullptr;
    bool                    unfiltered = false;
    uint64_t                n_docs = 0;
    uint64_t                n_valid = 0;
    uint64_t                n_valid_base = 0; // Strictly clamped to base segment [0, N) for KL selectivity!

    bool init(const pm_bitmap_view_t* v, uint64_t N) {
        n_docs = N;
        if (!v || v->kind == PM_BM_NONE || v->data == nullptr) {
            unfiltered = true;
            n_valid = N;
            n_valid_base = N;
            return true;
        }
        if (v->kind == PM_BM_ROARING_PTR) {
            bm = static_cast<const roaring_bitmap_t*>(v->data);
            n_valid = roaring_bitmap_get_cardinality(bm);
            n_valid_base = roaring_bitmap_range_cardinality(bm, 0, N);
            return true;
        }
        if (v->kind == PM_BM_FROZEN_ROARING) {
            owned = const_cast<roaring_bitmap_t*>(roaring_bitmap_frozen_view(static_cast<const char*>(v->data), v->len));
            bm = owned;
            n_valid = roaring_bitmap_get_cardinality(bm);
            n_valid_base = roaring_bitmap_range_cardinality(bm, 0, N);
            return true;
        }
        if (v->kind == PM_BM_RID_ARRAY) {
            owned = roaring_bitmap_of_ptr(v->len, static_cast<const uint32_t*>(v->data));
            roaring_bitmap_run_optimize(owned);
            bm = owned;
            n_valid = roaring_bitmap_get_cardinality(bm);
            n_valid_base = roaring_bitmap_range_cardinality(bm, 0, N);
            return true;
        }
        if (v->kind == PM_BM_BITSET64) {
            owned = roaring_bitmap_create();
            const uint64_t* words = static_cast<const uint64_t*>(v->data);
            for (size_t w = 0; w < v->len; ++w) {
                uint64_t bits = words[w];
                uint32_t base = static_cast<uint32_t>(w * 64ULL);
                while (bits) {
                    uint32_t tz = static_cast<uint32_t>(__builtin_ctzll(bits));
                    uint32_t rid = base + tz;
                    roaring_bitmap_add(owned, rid);
                    bits &= bits - 1ULL;
                }
            }
            roaring_bitmap_run_optimize(owned);
            bm = owned;
            n_valid = roaring_bitmap_get_cardinality(bm);
            n_valid_base = roaring_bitmap_range_cardinality(bm, 0, N);
            return true;
        }
        return false;
    }

    inline bool contains(uint32_t rid) const noexcept {
        if (unfiltered) return rid < n_docs;
        return roaring_bitmap_contains(bm, rid);
    }

    ~FilterGuard() { if (owned) roaring_bitmap_free(owned); }
};

} // namespace pm_certvec

// ============================================================================
// Main Handle Definition (`struct pm_handle`)
// ============================================================================
struct pm_handle {
    std::string index_dir;
    uint64_t    n_docs = 0;
    uint32_t    n_fields = 0;
    std::vector<std::unique_ptr<pm_certvec::FieldIndex>> fields;

    pm_certvec::UnifiedS3FifoCache unified_cache;
    pm_tier_mode_t  active_tier = PM_TIER_SPLIT_B1B4;
    pm_io_backend_t io_backend = PM_IO_URING;
    bool            amx_enabled = false;
    bool            use_o_direct = true;

    // Startup hardware self-calibration parameters (Theorem 4A / Eq. 6)
    double   calibrated_alpha_k0_ns = 0.65;
    double   calibrated_alpha_bm_ns = 1.50;
    double   calibrated_ov_ms = 0.90;
    uint64_t calibrated_tau1_base = 25000;
    uint32_t calibrated_qd = 64;

    // Live Zero-Remap Dynamic Delta state (protected by shared_mutex: concurrent reads, exclusive writes;
    // compact_mtx serializes concurrent durable compactions!)
    mutable std::shared_mutex lsm_mtx;
    std::mutex compact_mtx;
    uint64_t base_index_ns = 0;
    uint64_t delta_generation = 0;
    uint64_t next_insert_seq = 1;
    std::vector<pm_certvec::DeltaEntity> delta_buf;
    std::shared_ptr<const pm_certvec::CompactedDeltaSegment> compacted_seg;
    std::unordered_set<uint32_t> tombstones;
    std::unordered_set<uint32_t> base_overrides; // ext_id < n_docs superseded by delta_buf or compacted_seg
    std::unordered_map<uint32_t, size_t> delta_ext_to_idx;

    void run_self_calibration() {
        if (fields.empty() || n_docs == 0) return;
        const auto& f0 = *fields[0];
        uint32_t sample_docs = static_cast<uint32_t>(std::min<uint64_t>(n_docs, 8192ULL));
        // 1. Measure host alpha_lut (ns/cid) via 4-bit LUT scan probe
        std::vector<uint8_t> dummy_lut((static_cast<size_t>(f0.K) + 1u) * 16u, 7u);
        uint64_t total_cids = 0;
        double t0 = pm_certvec::monotonic_ns();
        volatile uint32_t sink = 0;
        for (int rep = 0; rep < 4; ++rep) {
            for (uint32_t d = 0; d < sample_docs; ++d) {
                uint64_t cs = f0.doc_offs[d], ce = f0.doc_offs[d + 1];
                total_cids += (ce - cs);
                uint8_t mx = 0;
                for (uint64_t p = cs; p < ce; ++p) {
                    uint8_t v = dummy_lut[static_cast<size_t>(f0.doc_cids[p]) * 16u];
                    if (v > mx) mx = v;
                }
                sink += mx;
            }
        }
        double elapsed_ns = pm_certvec::monotonic_ns() - t0;
        if (total_cids > 0 && elapsed_ns > 1e3) {
            calibrated_alpha_k0_ns = std::clamp(elapsed_ns / static_cast<double>(total_cids), 0.20, 4.00);
        }
        // 2. Measure host alpha_bm (ns/posting-entry) via CRoaring intersection micro-probe over sample postings
        roaring_bitmap_t* probe_bm = roaring_bitmap_create();
        uint32_t step = std::max<uint32_t>(1u, static_cast<uint32_t>(n_docs / std::max<uint64_t>(1ULL, n_docs / 20ULL)));
        for (uint32_t r = 0; r < n_docs; r += step) roaring_bitmap_add(probe_bm, r);
        roaring_bitmap_run_optimize(probe_bm);
        uint32_t n_probe_c = std::min<uint32_t>(f0.K, 128u);
        uint64_t bm_entries = 0;
        double t1 = pm_certvec::monotonic_ns();
        for (uint32_t c = 0; c < n_probe_c; ++c) {
            const auto* rbm = f0.posting(c);
            bm_entries += roaring_bitmap_get_cardinality(rbm);
            sink += static_cast<uint32_t>(roaring_bitmap_and_cardinality(rbm, probe_bm));
        }
        double bm_ns = pm_certvec::monotonic_ns() - t1;
        roaring_bitmap_free(probe_bm);
        (void)sink;
        if (bm_entries > 0 && bm_ns > 1e2) {
            calibrated_alpha_bm_ns = std::clamp(bm_ns / static_cast<double>(bm_entries), 0.15, 25.0);
        }
        calibrated_tau1_base = compute_dynamic_tau1(16, 32);
    }

    uint64_t compute_dynamic_tau1(uint32_t nprobe, uint32_t n_active_q) const noexcept {
        if (fields.empty() || n_docs == 0) return 16384;
        double u_bar = 0.0;
        double lam_probe = 0.0;
        for (const auto& fp : fields) {
            u_bar += fp->u_doc_avg;
            double mp = std::min<double>(static_cast<double>(fp->K), static_cast<double>(n_active_q) * static_cast<double>(nprobe) * 0.85);
            lam_probe += (mp * fp->u_doc_avg * static_cast<double>(n_docs)) / static_cast<double>(std::max<uint32_t>(1u, fp->K));
        }
        double lam_ratio = lam_probe / static_cast<double>(n_docs);
        double exp_neg_lam = std::exp(-lam_ratio);
        if (exp_neg_lam <= 0.08) return n_docs + 1;
        // Exact Eq. (6): n* = min(N, (alpha_bm * Lambda_probe) / (alpha_lut * u_bar * exp(-Lambda_probe / N)))
        double tau = (calibrated_alpha_bm_ns * lam_probe) / (std::max(1.0, u_bar) * calibrated_alpha_k0_ns * exp_neg_lam);
        return static_cast<uint64_t>(std::clamp(tau, 8192.0, static_cast<double>(n_docs) + 1.0));
    }
};

// Thread-local I/O reader pool (reuses io_uring ring & dynamic 256 KB bounce buffer per thread!)
static pm_certvec::ThreadPageReader& get_thread_reader(pm_io_backend_t backend, uint32_t qd) {
    thread_local pm_certvec::ThreadPageReader reader;
    thread_local bool initialized = false;
    thread_local pm_io_backend_t last_backend = PM_IO_PREAD_POOL;
    if (!initialized || last_backend != backend) {
        reader.init(backend, qd, 256);
        initialized = true;
        last_backend = backend;
    }
    return reader;
}

extern "C" {

size_t pm_s3fifo_required_shmem_bytes(size_t cache_data_bytes) {
    pm_certvec::S3GlobalHeader hdr{};
    return pm_certvec::compute_s3fifo_layout(cache_data_bytes, hdr);
}

pm_handle_t* pm_open(const char* index_dir, const pm_open_opts_t* opts_in) {
    if (!index_dir) return nullptr;
    pm_open_opts_t opts{};
    if (opts_in) opts = *opts_in;
    else {
        opts.tier_mode = PM_TIER_SPLIT_B1B4;
        opts.io_backend = PM_IO_URING;
        opts.self_calibrate = 1;
        opts.use_o_direct = 1;
    }

    auto h = std::make_unique<pm_handle>();
    h->index_dir = index_dir;
    h->io_backend = opts.io_backend;
    h->use_o_direct = (opts.use_o_direct != 0);
    h->amx_enabled = pm_certvec::init_amx_if_available(opts.disable_amx != 0);

    std::string dir(index_dir);
    std::string sc_dir = opts.sidecar_dir ? std::string(opts.sidecar_dir) : std::string();

    bool is_certvec5 = pm_certvec::file_exists(dir + "/manifest.bin");
    bool is_legacy_v4 = (!is_certvec5 && pm_certvec::file_exists(dir + "/core_index.bin"));
    if (!is_certvec5 && !is_legacy_v4) return nullptr;

    // Inspect total B1/B4 sizes first for Theorem 5 KKT tier selection!
    uint64_t total_b1_bytes = 0, total_b4_bytes = 0;
    std::vector<pm_certvec::CertVec5FieldMeta> fmetas;
    if (is_certvec5) {
        std::ifstream fm(dir + "/manifest.bin", std::ios::binary);
        pm_certvec::CertVec5Manifest man{};
        fm.read(reinterpret_cast<char*>(&man), sizeof(man));
        if (man.magic != pm_certvec::kCertVec5Magic || man.n_fields == 0) return nullptr;
        h->n_docs = man.n_docs;
        h->n_fields = man.n_fields;
        fmetas.resize(man.n_fields);
        fm.read(reinterpret_cast<char*>(fmetas.data()), man.n_fields * sizeof(pm_certvec::CertVec5FieldMeta));
        for (uint32_t f = 0; f < man.n_fields; ++f) {
            struct stat st{};
            std::string fdir = dir + "/field_" + std::to_string(f);
            if (stat((fdir + "/tier1_b1.mmap").c_str(), &st) == 0) total_b1_bytes += static_cast<uint64_t>(st.st_size);
            if (stat((fdir + "/tier1_b4.nvme").c_str(), &st) == 0) total_b4_bytes += static_cast<uint64_t>(st.st_size);
        }
    } else {
        h->n_fields = 1;
        struct stat st{};
        if (stat((dir + "/tier1_b1.ram").c_str(), &st) == 0) total_b1_bytes = static_cast<uint64_t>(st.st_size);
        if (stat((dir + "/tier1_b4.nvme").c_str(), &st) == 0) total_b4_bytes = static_cast<uint64_t>(st.st_size);
    }

    // Compute canonical index namespace hash (generation-mixed once compacted delta_seg.nvme is loaded!)
    char resolved_buf[PATH_MAX];
    const char* canon = ::realpath(dir.c_str(), resolved_buf);
    uint64_t base_index_ns = pm_certvec::fnv1a_index_ns(canon ? canon : dir.c_str());
    h->base_index_ns = base_index_ns;

    // Peek generation from persisted delta_seg.nvme (if present) BEFORE opening disk stores so PageKey is generation-isolated!
    std::string persisted_delta_path;
    if (pm_certvec::file_exists(dir + "/delta_seg.nvme")) persisted_delta_path = dir + "/delta_seg.nvme";
    else if (!sc_dir.empty() && pm_certvec::file_exists(sc_dir + "/delta_seg.nvme")) persisted_delta_path = sc_dir + "/delta_seg.nvme";
    if (!persisted_delta_path.empty()) {
        std::ifstream din(persisted_delta_path, std::ios::binary);
        uint64_t dhdr[2] = {0, 0};
        if (din.read(reinterpret_cast<char*>(dhdr), sizeof(dhdr)) && dhdr[0] == pm_certvec::kDeltaSegMagicR5) {
            h->delta_generation = dhdr[1];
        }
    }
    uint64_t index_ns = pm_certvec::make_gen_index_ns(base_index_ns, h->delta_generation);

    // Parse optional cache eviction/partition policy knobs (0=S3FIFO, 1=T2_ONLY, 2=B4_ONLY, 3=LRU, 4=STATIC_SPLIT)
    int cache_pol_env = 0;
    if (const char* cp = std::getenv("PM_CACHE_POLICY")) cache_pol_env = std::atoi(cp);
    uint32_t evict_pol = pm_certvec::CACHE_POL_S3FIFO;
    uint32_t static_b4_pct = 50;
    if (cache_pol_env == 3) evict_pol = pm_certvec::CACHE_POL_LRU;
    else if (cache_pol_env == 4) {
        evict_pol = pm_certvec::CACHE_POL_STATIC_SPLIT;
        if (const char* sp = std::getenv("PM_STATIC_B4_PCT")) static_b4_pct = static_cast<uint32_t>(std::clamp(std::atoi(sp), 0, 100));
    }

    // Theorem 4 Continuous KKT Tier & Unified S3-FIFO Cache Selection (explicit API option, no hidden env dependency)
    bool map_b1 = false, map_b4 = false;
    size_t cache_budget = 0;
    uint32_t max_field_dim = 0;
    for (size_t f = 0; f < fmetas.size(); ++f) max_field_dim = std::max(max_field_dim, fmetas[f].d);
    if (opts.tier_mode == PM_TIER_AUTO_KKT && opts.ram_budget_bytes > 0) {
        double m_rem_star = static_cast<double>(total_b4_bytes) - (160.0 / 440.0) * static_cast<double>(total_b1_bytes);
        bool prefer_skew_unified = (opts.prefer_unified_cache != 0) || (std::getenv("PM_AUTO_SKEW_UNIFIED") != nullptr);
        // At high dimension (d >= 512), 1-bit B1 eliminates 80%-85% of expensive CPU 4-bit scoring work,
        // so keeping Split (B1 pinned + remaining RAM to unified B4+T2 S3-FIFO) dominates dropping B1 even when B4 fits!
        if (max_field_dim >= 512u && total_b1_bytes > 0 && opts.ram_budget_bytes >= total_b1_bytes) {
            h->active_tier = PM_TIER_SPLIT_B1B4;
            map_b1 = true;
            cache_budget = opts.ram_budget_bytes - total_b1_bytes;
        } else if (opts.ram_budget_bytes >= total_b4_bytes && total_b4_bytes > 0 && !prefer_skew_unified) {
            h->active_tier = PM_TIER_DRAM_T1;
            map_b4 = true;
            cache_budget = opts.ram_budget_bytes - total_b4_bytes;
        } else if (static_cast<double>(opts.ram_budget_bytes) >= m_rem_star && total_b4_bytes > 0) {
            h->active_tier = PM_TIER_NVME_T1;
            cache_budget = opts.ram_budget_bytes;
        } else if (total_b1_bytes > 0 && opts.ram_budget_bytes >= total_b1_bytes) {
            h->active_tier = PM_TIER_SPLIT_B1B4;
            map_b1 = true;
            cache_budget = opts.ram_budget_bytes - total_b1_bytes;
        } else {
            h->active_tier = PM_TIER_NVME_T1;
            cache_budget = opts.ram_budget_bytes;
        }
    } else {
        h->active_tier = (opts.tier_mode == PM_TIER_AUTO_KKT) ? PM_TIER_SPLIT_B1B4 : opts.tier_mode;
        map_b1 = (h->active_tier == PM_TIER_SPLIT_B1B4);
        map_b4 = (h->active_tier == PM_TIER_DRAM_T1);
        cache_budget = opts.ram_budget_bytes;
        if (std::getenv("PM_EXPLICIT_RAM_SUBTRACT") && opts.ram_budget_bytes > 0) {
            if (map_b1) cache_budget = (opts.ram_budget_bytes > total_b1_bytes) ? (opts.ram_budget_bytes - total_b1_bytes) : 0;
            if (map_b4) cache_budget = (opts.ram_budget_bytes > total_b4_bytes) ? (opts.ram_budget_bytes - total_b4_bytes) : 0;
        }
    }

    h->fields.resize(h->n_fields);
    if (is_certvec5) {
        for (uint32_t f = 0; f < h->n_fields; ++f) {
            h->fields[f] = std::make_unique<pm_certvec::FieldIndex>();
            std::string sc_fdir = sc_dir.empty() ? std::string() : (sc_dir + "/field_" + std::to_string(f));
            if (!h->fields[f]->load_certvec5_field(dir + "/field_" + std::to_string(f), fmetas[f], h->n_docs,
                                                   static_cast<uint16_t>(f * 4u), map_b1, map_b4, h->use_o_direct, index_ns, sc_fdir)) {
                return nullptr;
            }
        }
    } else {
        h->fields[0] = std::make_unique<pm_certvec::FieldIndex>();
        if (!h->fields[0]->load_legacy_v4(dir, sc_dir, 0, map_b1, map_b4, h->use_o_direct, index_ns)) return nullptr;
        h->n_docs = h->fields[0]->n_docs;
    }

    // Reload persisted immutable L1 delta segment if present (crash-safe restart recovery)
    if (!persisted_delta_path.empty()) {
        auto loaded_seg = pm_certvec::CompactedDeltaSegment::load_from_file(
            persisted_delta_path, h->n_fields, h->n_docs, h->fields, h->tombstones);
        if (loaded_seg) {
            h->delta_generation = loaded_seg->generation;
            h->base_overrides = loaded_seg->base_overrides;
            h->compacted_seg = std::move(loaded_seg);
        }
    }

    if (h->active_tier == PM_TIER_SPLIT_B1B4 && !h->fields[0]->has_b1) {
        h->active_tier = PM_TIER_NVME_T1;
    }

    // Initialize Unified 4 KiB Page Cache (caller-provided PG Shared Memory OR local heap)
    if (opts.shared_cache_mem && opts.shared_cache_bytes >= 64 * 16 * 4096ULL) {
        h->unified_cache.attach_region(opts.shared_cache_mem, opts.shared_cache_bytes, false, evict_pol, static_b4_pct);
    } else if (cache_budget >= 64 * 16 * 4096ULL) {
        h->unified_cache.init_heap(cache_budget, evict_pol, static_b4_pct);
    }

    if (opts.self_calibrate) h->run_self_calibration();
    return h.release();
}

int pm_execute_query(
    pm_handle_t*            h,
    const pm_bitmap_view_t* filter_bm,
    const pm_aux_scores_t*  aux_scores,
    const pm_query_spec_t*  qspec,
    pm_hit_t*               topk_out,
    uint32_t*               out_count,
    pm_emit_cb_t            thresh_cb,
    void*                   thresh_ctx,
    pm_query_stats_t*       stats_out) {
    if (!h || !qspec || !qspec->q_vecs || qspec->L == 0 || qspec->L > 256u) return -EINVAL;
    if (qspec->mode == PM_MODE_TOPK && (!topk_out || !out_count || qspec->k == 0)) return -EINVAL;
    if (qspec->mode == PM_MODE_THRESHOLD && !thresh_cb && (!topk_out || !out_count)) return -EINVAL;
    if (qspec->mode == PM_MODE_THRESHOLD && std::isnan(qspec->tau)) return -EINVAL;

    // Strict input validation: reject negative weights (and w_i <= 0 for PM_AGG_MIN) + non-finite inputs with -EINVAL!
    if (qspec->weights) {
        for (uint32_t i = 0; i < qspec->L; ++i) {
            if (!std::isfinite(qspec->weights[i])) return -EINVAL;
            if (qspec->agg_kind == PM_AGG_MIN) {
                if (qspec->weights[i] <= 0.0f) return -EINVAL;
            } else {
                if (qspec->weights[i] < 0.0f) return -EINVAL;
            }
        }
    }
    if (qspec->relu_taus) {
        for (uint32_t i = 0; i < qspec->L; ++i) {
            if (!std::isfinite(qspec->relu_taus[i])) return -EINVAL;
        }
    }

    double t_start = pm_certvec::monotonic_ns();
    pm_query_stats_t st{};

    pm_certvec::FilterGuard filt;
    if (!filt.init(filter_bm, h->n_docs)) return -EINVAL;
    st.valid_filtered_docs = filt.n_valid;

    pm_certvec::AuxLookup aux;
    if (!aux.init(aux_scores)) return -EINVAL;

    // Build active query slots (validating finiteness; NEVER dropping negative-shift RELU_WSUM slots or tiny nonzero vectors!)
    double delta = (qspec->delta > 0.0 && qspec->delta < 0.5) ? qspec->delta : 0.05;
    double split_lam = (qspec->split_lambda > 0.01 && qspec->split_lambda < 0.99) ? qspec->split_lambda : 0.2;
    int part2_k = (qspec->part2_allk && qspec->mode == PM_MODE_TOPK) ? static_cast<int>(qspec->k) : 1;

    struct RawSlot {
        uint32_t    orig_i;
        uint32_t    fid;
        const float* ptr;
        pm_set_op_t op;
        uint32_t    r;
        double      w;
        double      rtau;
    };
    std::vector<RawSlot> raw_slots;
    raw_slots.reserve(qspec->L);
    int r_eff_total = 0;
    size_t q_off = 0;
    bool any_r_gt_1 = false;
    for (uint32_t i = 0; i < qspec->L; ++i) {
        uint32_t fid = qspec->field_ids ? qspec->field_ids[i] : 0u;
        if (fid >= h->n_fields) return -EINVAL;
        uint32_t d = h->fields[fid]->d;
        if (d == 0 || d > 1024u) return -EINVAL;
        const float* qp = qspec->q_vecs + q_off;
        q_off += d;
        double n2 = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            if (!std::isfinite(qp[j])) return -EINVAL;
            n2 += static_cast<double>(qp[j]) * qp[j];
        }
        double w = qspec->weights ? static_cast<double>(qspec->weights[i]) : 1.0;
        double rtau = qspec->relu_taus ? static_cast<double>(qspec->relu_taus[i]) : 0.0;
        const bool additive_outer = (qspec->agg_kind != PM_AGG_MIN);
        if (additive_outer && w == 0.0) continue;
        // Only prune exact zero-norm padding when it contributes identically 0 (NOT when RELU_WSUM has relu_tau < 0!).
        if (additive_outer && n2 == 0.0 && !(qspec->agg_kind == PM_AGG_RELU_WSUM && rtau < 0.0)) continue;
        pm_set_op_t op = qspec->set_ops ? qspec->set_ops[i] : PM_OP_MAX;
        uint32_t rv = (op == PM_OP_TOP_R_SUM || op == PM_OP_TOP_R_MEAN)
            ? std::max<uint32_t>(1u, qspec->r_vals ? qspec->r_vals[i] : 1u) : 1u;
        if (rv > 1) any_r_gt_1 = true;
        raw_slots.push_back({i, fid, qp, op, rv, w, rtau});
        r_eff_total += static_cast<int>((op == PM_OP_AVG) ? 1u : rv);
    }
    if (raw_slots.empty()) {
        // Aux-only fallback: evaluate w0 * a(r) exactly over filtered entities instead of silently returning 0 rows!
        if (aux.kind != PM_AUX_NONE && aux.w0 != 0.0) {
            std::priority_queue<pm_certvec::HeapItem, std::vector<pm_certvec::HeapItem>, pm_certvec::HeapMinCmp> pq_aux;
            std::vector<pm_hit_t> th_aux;
            auto eval_aux_rid = [&](uint32_t rid) {
                double sc = aux.w0 * aux.get(rid);
                if (qspec->mode == PM_MODE_THRESHOLD) {
                    pm_certvec::ExactExpansion ex;
                    ex.add_prod(aux.w0, aux.get(rid));
                    ex.add_exact(-qspec->tau);
                    if (ex.sign() >= 0) th_aux.push_back({rid, sc});
                } else {
                    pm_certvec::HeapItem it{sc, rid, 0.0};
                    if (pq_aux.size() < qspec->k) pq_aux.push(it);
                    else if (pm_certvec::is_better_hit(it, pq_aux.top())) { pq_aux.pop(); pq_aux.push(it); }
                }
            };
            if (filt.unfiltered) {
                for (uint32_t r = 0; r < h->n_docs; ++r) eval_aux_rid(r);
            } else {
                roaring_uint32_iterator_t it;
                roaring_iterator_init(filt.bm, &it);
                while (it.has_value) { eval_aux_rid(it.current_value); roaring_uint32_iterator_advance(&it); }
            }
            if (qspec->mode == PM_MODE_THRESHOLD) {
                std::sort(th_aux.begin(), th_aux.end(), [](const pm_hit_t& a, const pm_hit_t& b) {
                    return (a.score != b.score) ? (a.score > b.score) : (a.rid < b.rid);
                });
                uint32_t em = 0;
                if (thresh_cb) { for (const auto& ht : th_aux) { if (thresh_cb(thresh_ctx, ht.rid, ht.score) != 0) break; em++; } }
                else if (topk_out && out_count) {
                    uint32_t cap = *out_count;
                    for (size_t i = 0; i < th_aux.size() && i < cap; ++i) { topk_out[i] = th_aux[i]; em++; }
                }
                if (out_count) *out_count = em;
            } else {
                uint32_t cnt = static_cast<uint32_t>(pq_aux.size());
                for (int i = static_cast<int>(cnt) - 1; i >= 0; --i) { topk_out[i] = {pq_aux.top().rid, pq_aux.top().score}; pq_aux.pop(); }
                if (out_count) *out_count = cnt;
            }
        } else {
            if (out_count) *out_count = 0;
        }
        st.t_total_ms = (pm_certvec::monotonic_ns() - t_start) * 1e-6;
        if (stats_out) *stats_out = st;
        return 0;
    }

    // Prepare FP64-rotated Lemma 3.1 hardware state per active query slot
    std::vector<pm_certvec::PreparedQuerySlot> slots(raw_slots.size());
    std::vector<std::vector<uint32_t>> field_slot_ids(h->n_fields);
    for (size_t i = 0; i < raw_slots.size(); ++i) {
        const auto& rs = raw_slots[i];
        const auto& fi = *h->fields[rs.fid];
        slots[i].init(static_cast<uint32_t>(i), rs.fid, fi.d, rs.ptr, fi.P_f64,
                      rs.op, rs.r, rs.w, rs.rtau, fi.is_unit,
                      fi.m_norm_max.load(std::memory_order_acquire),
                      delta, split_lam, part2_k, r_eff_total);
        field_slot_ids[rs.fid].push_back(static_cast<uint32_t>(i));
    }

    // Snapshot live LSM tombstones, pin immutable compacted L1 delta segment via shared_ptr, and evaluate
    // the small in-memory delta_buf under a brief shared_lock before releasing lsm_mtx for NVMe I/O!
    std::priority_queue<pm_certvec::HeapItem, std::vector<pm_certvec::HeapItem>, pm_certvec::HeapMinCmp> exact_heap;
    std::vector<pm_hit_t> thresh_hits;
    std::unordered_set<uint32_t> local_tombs;
    std::shared_ptr<const pm_certvec::CompactedDeltaSegment> seg_snap;

    std::vector<uint32_t> field_dims(h->n_fields, 0);
    for (uint32_t f = 0; f < h->n_fields; ++f) field_dims[f] = h->fields[f]->d;

    auto eval_delta_entity = [&](const pm_certvec::DeltaEntity& de) {
        if (!local_tombs.empty() && local_tombs.count(de.ext_id)) return;
        if (!filt.unfiltered && !roaring_bitmap_contains(filt.bm, de.ext_id)) return;
        const size_t L = slots.size();
        std::vector<double> g_vals(L, 0.0), slot_errs(L, 0.0);
        const bool is_thresh = (qspec->mode == PM_MODE_THRESHOLD);
        double empty_v = (qspec->agg_kind == PM_AGG_MIN) ? -std::numeric_limits<double>::infinity() : 0.0;
        for (size_t sid = 0; sid < L; ++sid) {
            const auto& qs = slots[sid];
            uint32_t f = qs.field_id;
            uint32_t m = de.field_n_vecs[f];
            if (m == 0) { g_vals[sid] = empty_v; slot_errs[sid] = 0.0; continue; }
            std::vector<double> tmp(m);
            const uint16_t* vptr = de.field_vecs_f16[f].data();
            const double g64_d = pm_certvec::higham_gamma64(qs.d);
            constexpr double kU64 = 1.1102230246251565e-16;
            double max_derr = 0.0, sum_abs_all = 0.0;
            for (uint32_t tk = 0; tk < m; ++tk) {
                double asum = 0.0;
                tmp[tk] = pm_certvec::dot_f32_f16_f64_with_abs(qs.q_f32.data(), vptr + static_cast<size_t>(tk) * qs.d, qs.d, pm_certvec::f16_to_f32_scalar, asum);
                double de_err = g64_d * asum;
                if (de_err > max_derr) max_derr = de_err;
                sum_abs_all += asum + std::fabs(tmp[tk]);
            }
            g_vals[sid] = pm_certvec::reduce_top_r_f64(tmp.data(), m, qs.set_op, qs.r_val, empty_v);
            if (qs.set_op == PM_OP_AVG) {
                slot_errs[sid] = (g64_d + pm_certvec::higham_gamma64(m + 2)) * (sum_abs_all / static_cast<double>(m)) + 8.0 * kU64 * (std::fabs(g_vals[sid]) + 1.0);
            } else if (qs.set_op == PM_OP_MAX || qs.r_val <= 1) {
                slot_errs[sid] = max_derr + 4.0 * kU64 * (std::fabs(g_vals[sid]) + 1.0);
            } else {
                uint32_t take = std::min(qs.r_val, m);
                double mult = (qs.set_op == PM_OP_TOP_R_MEAN) ? (1.0 / static_cast<double>(take)) : 1.0;
                slot_errs[sid] = (static_cast<double>(take) * max_derr + pm_certvec::higham_gamma64(take + 2) * sum_abs_all) * mult + 8.0 * kU64 * (std::fabs(g_vals[sid]) + 1.0);
            }
        }
        double a_val = aux.get(de.ext_id);
        double ex = pm_certvec::eval_phi_f64(qspec->agg_kind, aux.w0, a_val, slots, g_vals.data(), false);
        double err_b = pm_certvec::eval_phi_f64_err_bound(qspec->agg_kind, aux.w0, a_val, slots, g_vals.data(), slot_errs.data());
        if (is_thresh) {
            bool pass = false;
            if (ex - err_b >= qspec->tau) pass = true;
            else if (ex + err_b < qspec->tau) pass = false;
            else {
                std::vector<const uint16_t*> fptrs(h->n_fields, nullptr);
                for (uint32_t f = 0; f < h->n_fields; ++f) {
                    if (!de.field_vecs_f16[f].empty()) fptrs[f] = de.field_vecs_f16[f].data();
                }
                pass = pm_certvec::verify_entity_thresh_exact_shewchuk(
                    slots, fptrs, de.field_n_vecs, field_dims, qspec->agg_kind, aux.w0, a_val, qspec->tau);
            }
            if (pass) thresh_hits.push_back({de.ext_id, ex});
        } else {
            pm_certvec::HeapItem item{ex, de.ext_id, err_b};
            if (exact_heap.size() < qspec->k) exact_heap.push(item);
            else if (pm_certvec::is_better_hit(item, exact_heap.top())) { exact_heap.pop(); exact_heap.push(item); }
        }
    };

    std::unordered_set<uint32_t> delta_override_ids;
    std::unordered_set<uint32_t> local_base_skip; // tombstones U base_overrides (prevents duplicate base+delta emission!)
    {
        std::shared_lock<std::shared_mutex> lsm_rlock(h->lsm_mtx);
        if (!h->tombstones.empty()) local_tombs = h->tombstones;
        local_base_skip = local_tombs;
        for (uint32_t bid : h->base_overrides) local_base_skip.insert(bid);
        seg_snap = h->compacted_seg;
        if (!h->delta_buf.empty()) {
            for (const auto& de : h->delta_buf) {
                delta_override_ids.insert(de.ext_id);
                if (de.ext_id < h->n_docs) local_base_skip.insert(de.ext_id);
                eval_delta_entity(de);
            }
        }
    }

    // Build per-field centroid LUTs (exact FP32 for L_f==1; 4-bit L2 LUT + AMX/AVX-512 for L_f>1)
    double t_lut0 = pm_certvec::monotonic_ns();
    std::vector<pm_certvec::FieldLUT> fluts(h->n_fields);
    for (uint32_t f = 0; f < h->n_fields; ++f) {
        if (!field_slot_ids[f].empty()) {
            pm_certvec::build_field_lut(*h->fields[f], slots, field_slot_ids[f], h->amx_enabled, fluts[f]);
        }
    }
    st.t_lut_ms = (pm_certvec::monotonic_ns() - t_lut0) * 1e-6;

    // ========================================================================
    // STAGE A: Rotation-Independent Adaptive Dual-Path Filtering (C_1 \perp P)
    // ========================================================================
    double t_t0 = pm_certvec::monotonic_ns();
    uint32_t nprobe = (qspec->nprobe > 0) ? qspec->nprobe : 16u;
    uint32_t c1_cap = (qspec->c1_pool > 0) ? qspec->c1_pool : 600u;
    if (qspec->mode == PM_MODE_TOPK && c1_cap < qspec->k) c1_cap = qspec->k;

    uint64_t tau1 = h->compute_dynamic_tau1(nprobe, static_cast<uint32_t>(slots.size()));
    // Global Q-Thresh defaults safely to Path I deterministic containment unless force_path3 is explicitly requested!
    bool use_path1 = (qspec->mode == PM_MODE_THRESHOLD) ? true : (filt.n_valid_base <= tau1);
    if (qspec->force_path1) use_path1 = true;
    else if (qspec->force_path3) use_path1 = false;

    std::vector<uint32_t> c1_rids;

    // Helper lambda: run exact Path I scan over all valid filtered entities in B_P!
    auto run_path1 = [&]() {
        c1_rids.clear();
        if (qspec->mode == PM_MODE_THRESHOLD) {
            // Path I Q-Thresh: Deterministic Tier-0 rho_max_f[c] residual-radius pruning!
            // Guarantees global unconditional recall >= 1 - delta and 100% precision!
            auto eval_det = [&](uint32_t rid) {
                if (rid >= h->n_docs) return;
                if (!local_base_skip.empty() && local_base_skip.count(rid)) return;
                double ub_t0 = pm_certvec::score_entity_tier0_det_ub(h->fields, fluts, slots,
                                                                     qspec->agg_kind, aux.w0, aux.get(rid), rid);
                if (ub_t0 >= qspec->tau) c1_rids.push_back(rid);
            };
            if (filt.unfiltered) {
                for (uint32_t rid = 0; rid < static_cast<uint32_t>(h->n_docs); ++rid) eval_det(rid);
            } else {
                roaring_uint32_iterator_t it;
                roaring_iterator_init(filt.bm, &it);
                while (it.has_value) { eval_det(it.current_value); roaring_uint32_iterator_advance(&it); }
            }
            return;
        }
        // Path I Q-TopK: exact zero-imputation K0_4b / FP32-LUT scan keeping top-C1
        std::priority_queue<pm_certvec::HeapItem, std::vector<pm_certvec::HeapItem>, pm_certvec::HeapMinCmp> pq;
        auto eval_doc = [&](uint32_t rid) {
            if (rid >= h->n_docs) return;
            if (!local_base_skip.empty() && local_base_skip.count(rid)) return;
            double sc = pm_certvec::score_entity_tier0(h->fields, fluts, slots,
                                                       qspec->agg_kind, aux.w0, aux.get(rid), rid);
            pm_certvec::HeapItem item{sc, rid, 0.0};
            if (pq.size() < c1_cap) pq.push(item);
            else if (pm_certvec::is_better_hit(item, pq.top())) { pq.pop(); pq.push(item); }
        };
        if (filt.unfiltered) {
            for (uint32_t rid = 0; rid < static_cast<uint32_t>(h->n_docs); ++rid) eval_doc(rid);
        } else {
            roaring_uint32_iterator_t it;
            roaring_iterator_init(filt.bm, &it);
            while (it.has_value) { eval_doc(it.current_value); roaring_uint32_iterator_advance(&it); }
        }
        c1_rids.resize(pq.size());
        for (int i = static_cast<int>(pq.size()) - 1; i >= 0; --i) { c1_rids[i] = pq.top().rid; pq.pop(); }
    };

    if (use_path1) {
        st.path_used = 1;
        run_path1();
    } else {
        st.path_used = 3;
        // Path III: Select top-nprobe centroids per active query vector across all fields
        struct ProbedCent {
            uint32_t field_id;
            uint32_t slot_id;
            uint32_t cid;
            float    score;
            float    gain; // score - min_probed_score for this slot
        };
        std::vector<ProbedCent> probed;
        probed.reserve(slots.size() * nprobe);

        // Deduplicated vector postings per field for Theorem 4B multi-field KL circuit breaker
        std::vector<std::unordered_set<uint32_t>> uniq_cids_per_field(h->n_fields);
        std::vector<std::vector<uint32_t>> uniq_list_per_field(h->n_fields);

        for (uint32_t f = 0; f < h->n_fields; ++f) {
            const auto& flut = fluts[f];
            if (flut.L == 0) continue;
            const auto& fi = *h->fields[f];
            uint32_t np = std::min(nprobe, fi.K);
            uint32_t L_pad = flut.exact_f32_only ? 1u : (((flut.L + 31u) / 32u) * 32u);
            const float* S = flut.S_bf16.data();
            std::vector<std::pair<float, uint32_t>> topc(np);

            for (uint32_t lt = 0; lt < flut.L; ++lt) {
                uint32_t sid = flut.slot_indices[lt];
                // Single-pass top-np min-heap over K centroids
                uint32_t hsz = 0;
                float min_v = -std::numeric_limits<float>::infinity();
                auto cmp = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
                    return a.first > b.first;
                };
                for (uint32_t c = 0; c < fi.K; ++c) {
                    float v = S[static_cast<size_t>(c) * L_pad + lt];
                    if (hsz < np) {
                        topc[hsz++] = {v, c};
                        if (hsz == np) { std::make_heap(topc.begin(), topc.end(), cmp); min_v = topc[0].first; }
                    } else if (v > min_v) {
                        std::pop_heap(topc.begin(), topc.end(), cmp);
                        topc[np - 1] = {v, c};
                        std::push_heap(topc.begin(), topc.end(), cmp);
                        min_v = topc[0].first;
                    }
                }
                float boundary = (hsz > 0) ? min_v : 0.0f;
                for (uint32_t p = 0; p < hsz; ++p) {
                    uint32_t cid = topc[p].second;
                    probed.push_back({f, sid, cid, topc[p].first, std::max(0.0f, topc[p].first - boundary)});
                    if (uniq_cids_per_field[f].insert(cid).second) uniq_list_per_field[f].push_back(cid);
                }
            }
        }

        // Theorem 2 Multi-Field KL Circuit Breaker (base-segment clamped n_valid_base so delta inserts never inflate sigma!)
        double sigma = (h->n_docs > 0) ? (static_cast<double>(filt.n_valid_base) / static_cast<double>(h->n_docs)) : 1.0;
        uint64_t R_tot = 0, L_tot = 0;
        uint64_t W_max_multi = 0;
        uint64_t M_p_total = 0;
        for (uint32_t f = 0; f < h->n_fields; ++f) M_p_total += uniq_list_per_field[f].size();
        const double cb_gamma = 0.08;
        double cb_delta = 1e-3;
        if (const char* env_cbd = std::getenv("PM_CB_DELTA")) {
            double v = std::atof(env_cbd);
            if (v > 0.0 && v < 1.0) cb_delta = v;
        }
        const double cb_thresh = std::log(std::max(1.0, static_cast<double>(M_p_total)) / cb_delta);
        bool cb_tripped = false;

        if (!filt.unfiltered && filt.n_valid_base > 0 && sigma < 1.0 && M_p_total > 0) {
            std::vector<uint64_t> m_f(h->n_fields, 0);
            uint64_t max_len = 0;
            for (uint32_t f = 0; f < h->n_fields; ++f) max_len = std::max<uint64_t>(max_len, uniq_list_per_field[f].size());
            for (uint64_t step = 0; step < max_len && !cb_tripped; ++step) {
                for (uint32_t f = 0; f < h->n_fields; ++f) {
                    if (step >= uniq_list_per_field[f].size()) continue;
                    const auto* rbm = h->fields[f]->posting(uniq_list_per_field[f][step]);
                    R_tot += roaring_bitmap_get_cardinality(rbm);
                    L_tot += roaring_bitmap_and_cardinality(rbm, filt.bm);
                    m_f[f]++;
                    W_max_multi = 0;
                    for (uint32_t ff = 0; ff < h->n_fields; ++ff) {
                        W_max_multi += std::min<uint64_t>(m_f[ff], h->fields[ff]->u_max);
                    }
                    if (R_tot > 0 && W_max_multi > 0) {
                        double p_hat = static_cast<double>(L_tot) / static_cast<double>(R_tot);
                        if (p_hat < cb_gamma * sigma) {
                            double n_eff = static_cast<double>(R_tot) / static_cast<double>(W_max_multi);
                            double kl = (p_hat > 0.0 ? p_hat * std::log(p_hat / sigma) : 0.0)
                                      + (p_hat < 1.0 ? (1.0 - p_hat) * std::log((1.0 - p_hat) / (1.0 - sigma)) : 0.0);
                            if (n_eff * kl > cb_thresh) {
                                cb_tripped = true;
                                break;
                            }
                        }
                    }
                }
            }
        } else {
            for (uint32_t f = 0; f < h->n_fields; ++f) {
                for (uint32_t cid : uniq_list_per_field[f]) {
                    const auto* rbm = h->fields[f]->posting(cid);
                    uint64_t rc = roaring_bitmap_get_cardinality(rbm);
                    R_tot += rc;
                    L_tot += filt.unfiltered ? rc : roaring_bitmap_and_cardinality(rbm, filt.bm);
                }
            }
        }

        const bool empty_union = (!filt.unfiltered && filt.n_valid > 0 && L_tot == 0);
        if ((cb_tripped || empty_union) && !qspec->force_path3) {
            if (cb_tripped) st.cb_tripped = 1;
            if (empty_union) st.empty_union_fallback = 1;
            st.path_used = 31;
            run_path1();
        } else {
            double rho_surv = (R_tot > 0 && sigma > 0.0) ? ((static_cast<double>(L_tot) / static_cast<double>(R_tot)) / sigma) : 1.0;
            st.rule2_rho_surv = rho_surv;
            double lam_obs = (filt.n_valid > 0) ? (static_cast<double>(L_tot) / static_cast<double>(filt.n_valid)) : 0.0;
            double est_union = static_cast<double>(filt.n_valid) * (1.0 - std::exp(-lam_obs));

            const uint64_t tau_short = 32768ULL;
            bool trigger_stage0a = (!qspec->disable_stage0a)
                                && (!any_r_gt_1)
                                && (qspec->agg_kind == PM_AGG_WSUM)
                                && (qspec->mode == PM_MODE_TOPK)
                                && (est_union > static_cast<double>(tau_short));

            std::vector<uint32_t> cand_list;
            if (trigger_stage0a) {
                // Correlation-Gated Single-Pass 64K-Container Pre-Filter using float acc[65536] (256 KiB, zero int32 overflow & zero weight-floor collapse!)
                st.stage0a_used = 1;
                uint64_t base_c0 = std::max<uint64_t>(8ULL * c1_cap, 16384ULL);
                if (const char* env_c0 = std::getenv("PM_S0A_C0")) {
                    uint64_t ov = std::strtoull(env_c0, nullptr, 10);
                    if (ov > 0) base_c0 = ov;
                }
                uint64_t c0_cap = (rho_surv >= 0.5)
                    ? base_c0
                    : std::min<uint64_t>(static_cast<uint64_t>(est_union),
                                         static_cast<uint64_t>(std::ceil(static_cast<double>(base_c0) / std::max(rho_surv, 0.1))));
                st.rule2_c0_cap = static_cast<uint32_t>(std::min<uint64_t>(c0_cap, 0xFFFFFFFFULL));

                std::vector<std::vector<std::pair<uint32_t, float>>> slot_postings(slots.size());
                for (const auto& pc : probed) {
                    slot_postings[pc.slot_id].emplace_back(pc.cid, pc.gain + 1e-6f);
                }

                struct SlotPostIter {
                    roaring_uint32_iterator_t it;
                    float qg;
                };
                std::vector<std::vector<SlotPostIter>> slot_iters(slots.size());
                for (size_t sid = 0; sid < slots.size(); ++sid) {
                    const auto& plist = slot_postings[sid];
                    slot_iters[sid].resize(plist.size());
                    const auto& fi = *h->fields[slots[sid].field_id];
                    for (size_t p = 0; p < plist.size(); ++p) {
                        roaring_iterator_init(fi.posting(plist[p].first), &slot_iters[sid][p].it);
                        slot_iters[sid][p].qg = plist[p].second;
                    }
                }
                roaring_uint32_iterator_t filt_it{};
                if (!filt.unfiltered) roaring_iterator_init(filt.bm, &filt_it);
                alignas(64) uint64_t filt_blk[1024];

                uint32_t n_blocks = static_cast<uint32_t>((h->n_docs + 65535ULL) / 65536ULL);
                std::vector<float>    acc(65536, 0.0f);
                std::vector<float>    q_max(65536, -1.0f);
                std::vector<uint16_t> touched_q; touched_q.reserve(4096);
                std::vector<uint16_t> touched_b; touched_b.reserve(16384);
                std::vector<uint8_t>  in_b(65536, 0);

                std::priority_queue<std::pair<float, uint32_t>,
                                    std::vector<std::pair<float, uint32_t>>,
                                    std::greater<std::pair<float, uint32_t>>> top_c0;

                for (uint32_t blk = 0; blk < n_blocks; ++blk) {
                    uint32_t lo_start = blk << 16;
                    uint32_t hi_end = static_cast<uint32_t>(std::min<uint64_t>(h->n_docs, static_cast<uint64_t>(blk + 1u) << 16));
                    if (!filt.unfiltered) {
                        if (!filt_it.has_value) break;
                        if (filt_it.current_value >= hi_end) continue;
                        std::memset(filt_blk, 0, sizeof(filt_blk));
                        uint32_t fcnt = 0;
                        while (filt_it.has_value && filt_it.current_value < hi_end) {
                            uint16_t lo = static_cast<uint16_t>(filt_it.current_value & 0xFFFFu);
                            filt_blk[lo >> 6] |= (1ULL << (lo & 63u));
                            fcnt++;
                            roaring_uint32_iterator_advance(&filt_it);
                        }
                        if (fcnt == 0) continue;
                    }

                    for (size_t sid = 0; sid < slots.size(); ++sid) {
                        auto& siters = slot_iters[sid];
                        if (siters.empty()) continue;
                        float wf = static_cast<float>(slots[sid].weight);

                        for (auto& spi : siters) {
                            auto& it = spi.it;
                            if (!it.has_value) continue;
                            if (it.current_value < lo_start) roaring_uint32_iterator_move_equalorlarger(&it, lo_start);
                            float qg = spi.qg;
                            if (filt.unfiltered) {
                                while (it.has_value && it.current_value < hi_end) {
                                    uint16_t lo = static_cast<uint16_t>(it.current_value & 0xFFFFu);
                                    if (q_max[lo] < 0.0f) touched_q.push_back(lo);
                                    if (qg > q_max[lo]) q_max[lo] = qg;
                                    roaring_uint32_iterator_advance(&it);
                                }
                            } else {
                                while (it.has_value && it.current_value < hi_end) {
                                    uint16_t lo = static_cast<uint16_t>(it.current_value & 0xFFFFu);
                                    if ((filt_blk[lo >> 6] >> (lo & 63u)) & 1ULL) {
                                        if (q_max[lo] < 0.0f) touched_q.push_back(lo);
                                        if (qg > q_max[lo]) q_max[lo] = qg;
                                    }
                                    roaring_uint32_iterator_advance(&it);
                                }
                            }
                        }
                        for (uint16_t lo : touched_q) {
                            if (!in_b[lo]) { in_b[lo] = 1; touched_b.push_back(lo); }
                            acc[lo] += wf * q_max[lo];
                            q_max[lo] = -1.0f;
                        }
                        touched_q.clear();
                    }

                    if (aux.kind != PM_AUX_NONE && aux.w0 != 0.0) {
                        float w0f = static_cast<float>(aux.w0);
                        for (uint16_t lo : touched_b) {
                            acc[lo] += w0f * static_cast<float>(aux.get(lo_start + lo));
                        }
                    }

                    for (uint16_t lo : touched_b) {
                        uint32_t rid = lo_start + lo;
                        float sc = acc[lo];
                        acc[lo] = 0.0f;
                        in_b[lo] = 0;
                        if (!local_base_skip.empty() && local_base_skip.count(rid)) continue;
                        if (top_c0.size() < c0_cap) top_c0.emplace(sc, rid);
                        else if (sc > top_c0.top().first) { top_c0.pop(); top_c0.emplace(sc, rid); }
                    }
                    touched_b.clear();
                }

                // Also inject top-C1 sparse s_aux entities so purely lexical-dominant hybrid docs never vanish
                std::unordered_set<uint32_t> seen_c0;
                cand_list.reserve(top_c0.size() + c1_cap);
                while (!top_c0.empty()) {
                    uint32_t r = top_c0.top().second; top_c0.pop();
                    if (seen_c0.insert(r).second) cand_list.push_back(r);
                }
                // Inject top-C1 signed w0 * s_aux entities (supports BOTH w0 > 0 lexical boost AND w0 < 0 penalty avoidance!)
                if (aux.kind == PM_AUX_SPARSE_PAIRS && aux.w0 != 0.0) {
                    auto sv = aux.sparse_vec;
                    size_t take = std::min<size_t>(sv.size(), c1_cap);
                    double w0_sign = aux.w0;
                    std::partial_sort(sv.begin(), sv.begin() + take, sv.end(),
                                      [w0_sign](const auto& a, const auto& b) { return (w0_sign * a.second) > (w0_sign * b.second); });
                    for (size_t i = 0; i < take; ++i) {
                        uint32_t r = sv[i].first;
                        if (filt.contains(r) && seen_c0.insert(r).second) cand_list.push_back(r);
                    }
                } else if (aux.kind == PM_AUX_DENSE_F32 && aux.w0 != 0.0) {
                    std::priority_queue<std::pair<double, uint32_t>, std::vector<std::pair<double, uint32_t>>, std::greater<std::pair<double, uint32_t>>> top_aux;
                    auto push_aux = [&](uint32_t r) {
                        double sc = aux.w0 * static_cast<double>(aux.dense[r]);
                        if (top_aux.size() < c1_cap) top_aux.emplace(sc, r);
                        else if (sc > top_aux.top().first) { top_aux.pop(); top_aux.emplace(sc, r); }
                    };
                    if (filt.unfiltered) {
                        for (uint32_t r = 0; r < static_cast<uint32_t>(h->n_docs); ++r) push_aux(r);
                    } else {
                        roaring_uint32_iterator_t ait;
                        roaring_iterator_init(filt.bm, &ait);
                        while (ait.has_value) { push_aux(ait.current_value); roaring_uint32_iterator_advance(&ait); }
                    }
                    while (!top_aux.empty()) {
                        uint32_t r = top_aux.top().second; top_aux.pop();
                        if (seen_c0.insert(r).second) cand_list.push_back(r);
                    }
                }
                st.stage0a_shortlist = cand_list.size();
            } else {
                // Direct filtered CRoaring union (small/medium |U| or Q-Thresh or r > 1 — zero Prop. 2 risk!)
                roaring_bitmap_t* u_bm = roaring_bitmap_create();
                for (uint32_t f = 0; f < h->n_fields; ++f) {
                    for (uint32_t cid : uniq_list_per_field[f]) {
                        const auto* rbm = h->fields[f]->posting(cid);
                        if (filt.unfiltered) {
                            roaring_bitmap_or_inplace(u_bm, rbm);
                        } else {
                            roaring_bitmap_t* tmp = roaring_bitmap_and(rbm, filt.bm);
                            roaring_bitmap_or_inplace(u_bm, tmp);
                            roaring_bitmap_free(tmp);
                        }
                    }
                }
                if (aux.kind == PM_AUX_SPARSE_PAIRS && aux.w0 != 0.0) {
                    for (const auto& [r, sc] : aux.sparse_vec) {
                        (void)sc;
                        if (filt.contains(r)) roaring_bitmap_add(u_bm, r);
                    }
                } else if (aux.kind == PM_AUX_DENSE_F32 && aux.w0 != 0.0) {
                    std::priority_queue<std::pair<double, uint32_t>, std::vector<std::pair<double, uint32_t>>, std::greater<std::pair<double, uint32_t>>> top_aux;
                    auto push_aux = [&](uint32_t r) {
                        double sc = aux.w0 * static_cast<double>(aux.dense[r]);
                        if (top_aux.size() < c1_cap) top_aux.emplace(sc, r);
                        else if (sc > top_aux.top().first) { top_aux.pop(); top_aux.emplace(sc, r); }
                    };
                    if (filt.unfiltered) {
                        for (uint32_t r = 0; r < static_cast<uint32_t>(h->n_docs); ++r) push_aux(r);
                    } else {
                        roaring_uint32_iterator_t ait;
                        roaring_iterator_init(filt.bm, &ait);
                        while (ait.has_value) { push_aux(ait.current_value); roaring_uint32_iterator_advance(&ait); }
                    }
                    while (!top_aux.empty()) { roaring_bitmap_add(u_bm, top_aux.top().second); top_aux.pop(); }
                }
                uint64_t u_card = roaring_bitmap_get_cardinality(u_bm);
                cand_list.resize(static_cast<size_t>(u_card));
                roaring_bitmap_to_uint32_array(u_bm, cand_list.data());
                roaring_bitmap_free(u_bm);
            }

            // Stage-0b: Zero-imputation full forward K0_4b / FP32-LUT scoring on cand_list -> C_1
            if (qspec->mode == PM_MODE_THRESHOLD) {
                for (uint32_t rid : cand_list) {
                    if (rid >= h->n_docs) continue;
                    if (!local_base_skip.empty() && local_base_skip.count(rid)) continue;
                    double ub_t0 = pm_certvec::score_entity_tier0_det_ub(h->fields, fluts, slots,
                                                                         qspec->agg_kind, aux.w0, aux.get(rid), rid);
                    if (ub_t0 >= qspec->tau) c1_rids.push_back(rid);
                }
            } else {
                std::priority_queue<pm_certvec::HeapItem, std::vector<pm_certvec::HeapItem>, pm_certvec::HeapMinCmp> pq;
                for (uint32_t rid : cand_list) {
                    if (rid >= h->n_docs) continue;
                    if (!local_base_skip.empty() && local_base_skip.count(rid)) continue;
                    double sc = pm_certvec::score_entity_tier0(h->fields, fluts, slots,
                                                               qspec->agg_kind, aux.w0, aux.get(rid), rid);
                    pm_certvec::HeapItem item{sc, rid, 0.0};
                    if (pq.size() < c1_cap) pq.push(item);
                    else if (pm_certvec::is_better_hit(item, pq.top())) { pq.pop(); pq.push(item); }
                }
                c1_rids.resize(pq.size());
                for (int i = static_cast<int>(pq.size()) - 1; i >= 0; --i) { c1_rids[i] = pq.top().rid; pq.pop(); }
            }
        }
    }
    st.t_tier0_ms = (pm_certvec::monotonic_ns() - t_t0) * 1e-6;
    st.c1_evaluated = c1_rids.size();
    {
        // Deterministic FNV-1a hash of Stage A candidate IDs (verifies bit-identical Stage A between CertVec and InvK0!)
        uint64_t ch = 1469598103934665603ULL;
        for (uint32_t r : c1_rids) {
            ch ^= static_cast<uint64_t>(r);
            ch *= 1099511628211ULL;
        }
        st.c1_hash = ch;
    }

    // ========================================================================
    // STAGE B: Distribution-Free Certified Out-of-Core Reranking + Unified Page Cache
    // Modes via qspec->uncertified_approx:
    //   0 = Full Certified CertVec (Stage B Wave-1/Wave-2 + Tier-2 exact FP64)
    //   1 = Approx-B4 (single-wave uncertified 4-bit point estimate, no B1, no T2)
    //   2 = Approx-B1->Approx-B4 (two-wave uncertified: B1 point-estimate filter -> B4 point-estimate, no T2)
    //   3 = InvK0_Matched (100% identical Stage A + unpruned exact FP64 Tier-2 reranking of ALL c1_rids)
    // ========================================================================
    auto& reader = get_thread_reader(h->io_backend, h->calibrated_qd);
    auto* cache_ptr = h->unified_cache.enabled() ? &h->unified_cache : nullptr;
    int cache_pol_env = 0;
    if (const char* cp = std::getenv("PM_CACHE_POLICY")) cache_pol_env = std::atoi(cp);
    auto* cache_ptr_b4 = (cache_pol_env == 1) ? nullptr : cache_ptr;
    auto* cache_ptr_t2 = (cache_pol_env == 2) ? nullptr : cache_ptr;

    std::vector<uint32_t> active_fields;
    for (uint32_t f = 0; f < h->n_fields; ++f) if (fluts[f].L > 0) active_fields.push_back(f);

    const bool is_approx_b4    = (qspec->uncertified_approx == 1);
    const bool is_approx_2wave = (qspec->uncertified_approx == 2);
    const bool is_invk0_match  = (qspec->uncertified_approx == 3);
    const bool is_uncertified  = (is_approx_b4 || is_approx_2wave);

    bool use_split = (h->active_tier == PM_TIER_SPLIT_B1B4 && !is_approx_b4 && !is_invk0_match);
    for (uint32_t f : active_fields) if (!h->fields[f]->has_b1) use_split = false;

    std::vector<pm_certvec::FieldQueryPack> fpacks(h->n_fields);
    for (uint32_t f : active_fields) {
        fpacks[f].init(*h->fields[f], fluts[f], slots, use_split);
    }

    const size_t wave_sz = 64;
    const size_t n_slots = slots.size();
    std::vector<double> doc_g_flat(std::max<size_t>(wave_sz, qspec->k) * n_slots, 0.0);
    std::vector<double> doc_err_flat(std::max<size_t>(wave_sz, qspec->k) * n_slots, 0.0);

    auto fetch_and_verify_tier2 = [&](const std::vector<uint32_t>& batch_rids) {
        if (batch_rids.empty()) return;
        double tt2 = pm_certvec::monotonic_ns();
        int nb = static_cast<int>(batch_rids.size());
        const bool is_thresh = (qspec->mode == PM_MODE_THRESHOLD);
        if (static_cast<size_t>(nb) * n_slots > doc_g_flat.size()) {
            doc_g_flat.resize(static_cast<size_t>(nb) * n_slots);
            doc_err_flat.resize(static_cast<size_t>(nb) * n_slots);
        }
        std::fill(doc_g_flat.begin(), doc_g_flat.begin() + static_cast<size_t>(nb) * n_slots, 0.0);
        if (is_thresh) std::fill(doc_err_flat.begin(), doc_err_flat.begin() + static_cast<size_t>(nb) * n_slots, 0.0);

        // Retain raw FP16 payloads safely across multi-field queries (prevents bounce_ overwrite UAF on F >= 2!)
        const bool need_copy_multi = is_thresh && (active_fields.size() >= 2);
        std::vector<std::vector<const uint8_t*>> field_batch_ptrs(h->n_fields);
        std::vector<std::vector<uint8_t>> field_t2_copies(need_copy_multi ? h->n_fields : 0);
        std::vector<const uint8_t*> ptrs;
        for (uint32_t f : active_fields) {
            const auto& fi = *h->fields[f];
            pm_certvec::ThreadPageReader::BatchStats bst{};
            reader.fetch_entities(fi.tier2_fp16, cache_ptr_t2, batch_rids.data(), nb, ptrs, bst);
            st.nvme_bytes_read += bst.nvme_bytes;
            st.nvme_t2_bytes += bst.nvme_bytes;
            st.cache_hits_t2 += bst.cache_hits;
            st.cache_misses += bst.cache_misses;
            if (is_thresh) {
                if (need_copy_multi) {
                    size_t tot_b = 0;
                    for (int i = 0; i < nb; ++i) tot_b += static_cast<size_t>(fi.tier2_fp16.meta[batch_rids[i]].n_toks) * fi.d * 2ULL;
                    field_t2_copies[f].resize(tot_b);
                    field_batch_ptrs[f].resize(static_cast<size_t>(nb));
                    size_t coff = 0;
                    for (int i = 0; i < nb; ++i) {
                        size_t eb = static_cast<size_t>(fi.tier2_fp16.meta[batch_rids[i]].n_toks) * fi.d * 2ULL;
                        if (eb > 0) std::memcpy(field_t2_copies[f].data() + coff, ptrs[i], eb);
                        field_batch_ptrs[f][i] = field_t2_copies[f].data() + coff;
                        coff += eb;
                    }
                } else {
                    field_batch_ptrs[f] = ptrs;
                }
            }
            for (int i = 0; i < nb; ++i) {
                uint32_t rid = batch_rids[i];
                uint32_t m = fi.tier2_fp16.meta[rid].n_toks;
                // Compute Higham error radius for BOTH Q-Thresh (Shewchuk gate) AND Q-TopK (downward-guarded theta_k)!
                pm_certvec::compute_field_tier2_exact(
                    fi, fluts[f], slots, ptrs[i], m, rid, qspec->agg_kind,
                    doc_g_flat.data() + static_cast<size_t>(i) * n_slots,
                    doc_err_flat.data() + static_cast<size_t>(i) * n_slots);
            }
        }
        for (int i = 0; i < nb; ++i) {
            uint32_t rid = batch_rids[i];
            double a_val = aux.get(rid);
            double ex = pm_certvec::eval_phi_f64(qspec->agg_kind, aux.w0, a_val, slots,
                                                 doc_g_flat.data() + static_cast<size_t>(i) * n_slots, false);
            double err_b = pm_certvec::eval_phi_f64_err_bound(
                qspec->agg_kind, aux.w0, a_val, slots,
                doc_g_flat.data() + static_cast<size_t>(i) * n_slots,
                doc_err_flat.data() + static_cast<size_t>(i) * n_slots);
            if (is_thresh) {
                bool pass = false;
                if (ex - err_b >= qspec->tau) {
                    pass = true;
                } else if (ex + err_b < qspec->tau) {
                    pass = false;
                } else {
                    std::vector<const uint16_t*> fptrs(h->n_fields, nullptr);
                    std::vector<uint32_t> flens(h->n_fields, 0);
                    for (uint32_t f : active_fields) {
                        flens[f] = h->fields[f]->tier2_fp16.meta[rid].n_toks;
                        fptrs[f] = reinterpret_cast<const uint16_t*>(field_batch_ptrs[f][i]);
                    }
                    pass = pm_certvec::verify_entity_thresh_exact_shewchuk(
                        slots, fptrs, flens, field_dims, qspec->agg_kind, aux.w0, a_val, qspec->tau);
                }
                if (pass) thresh_hits.push_back({rid, ex});
            } else {
                pm_certvec::HeapItem item{ex, rid, err_b};
                if (exact_heap.size() < qspec->k) exact_heap.push(item);
                else if (pm_certvec::is_better_hit(item, exact_heap.top())) { exact_heap.pop(); exact_heap.push(item); }
            }
        }
        st.tier2_fetched += static_cast<uint64_t>(nb);
        st.t_t2_ms += (pm_certvec::monotonic_ns() - tt2) * 1e-6;
    };

    if (is_invk0_match) {
        // Unpruned Exact Stage B Oracle (InvK0) on bit-identical Stage A candidates `c1_rids`!
        for (size_t off = 0; off < c1_rids.size(); off += wave_sz) {
            size_t wn = std::min(wave_sz, c1_rids.size() - off);
            std::vector<uint32_t> batch(c1_rids.begin() + off, c1_rids.begin() + off + wn);
            fetch_and_verify_tier2(batch);
        }
    } else if (is_approx_2wave && use_split && qspec->mode == PM_MODE_TOPK) {
        // Uncertified Two-Wave Baseline (Approx-B1 -> Approx-B4, zero Tier-2 reads) for I-07!
        // Evaluates B1 point estimates on all c1_rids, keeps top C_w1 (default max(4*k, c1/6)) for B4 point-estimate rerank!
        double tb1 = pm_certvec::monotonic_ns();
        std::vector<double> b1_g(n_slots, 0.0);
        std::vector<std::pair<double, uint32_t>> b1_scores;
        b1_scores.reserve(c1_rids.size());
        for (uint32_t rid : c1_rids) {
            std::fill(b1_g.begin(), b1_g.end(), 0.0);
            for (uint32_t f : active_fields) {
                const auto& fi = *h->fields[f];
                const auto& e = fi.tier1_b1.meta[rid];
                const uint8_t* ptr = fi.tier1_b1.ram_map.ptr + e.offset;
                pm_certvec::compute_field_tier1_b1_ub(fi, fluts[f], fpacks[f], slots, ptr, e.n_toks, true, true, qspec->agg_kind, b1_g.data());
            }
            double s1 = pm_certvec::eval_phi_f64(qspec->agg_kind, aux.w0, aux.get(rid), slots, b1_g.data(), false);
            b1_scores.emplace_back(s1, rid);
        }
        size_t cw1 = std::min<size_t>(b1_scores.size(), std::max<size_t>(static_cast<size_t>(qspec->k) * 4ULL, b1_scores.size() / 10ULL));
        if (const char* env_cw1 = std::getenv("PM_APPROX_CW1")) {
            size_t ov = std::strtoull(env_cw1, nullptr, 10);
            if (ov > 0) cw1 = std::min(b1_scores.size(), ov);
        }
        std::partial_sort(b1_scores.begin(), b1_scores.begin() + cw1, b1_scores.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        st.t_b1_ms += (pm_certvec::monotonic_ns() - tb1) * 1e-6;
        st.wave1_survivors = cw1;

        std::vector<uint32_t> surv(cw1);
        for (size_t i = 0; i < cw1; ++i) surv[i] = b1_scores[i].second;
        std::vector<const uint8_t*> b4_ptrs;
        for (size_t off = 0; off < surv.size(); off += wave_sz) {
            size_t nb = std::min(wave_sz, surv.size() - off);
            const uint32_t* rptr = surv.data() + off;
            double tb4 = pm_certvec::monotonic_ns();
            std::fill(doc_g_flat.begin(), doc_g_flat.begin() + nb * n_slots, 0.0);
            for (uint32_t f : active_fields) {
                const auto& fi = *h->fields[f];
                pm_certvec::ThreadPageReader::BatchStats bst{};
                reader.fetch_entities(fi.tier1_b4, cache_ptr_b4, rptr, static_cast<int>(nb), b4_ptrs, bst);
                st.nvme_bytes_read += bst.nvme_bytes;
                st.nvme_b4_bytes += bst.nvme_bytes;
                st.cache_hits_b4 += bst.cache_hits;
                st.cache_misses += bst.cache_misses;
                for (size_t i = 0; i < nb; ++i) {
                    uint32_t rid = rptr[i];
                    uint32_t m = fi.tier1_b4.meta[rid].n_toks;
                    pm_certvec::compute_field_tier1_b4_ub(fi, fluts[f], fpacks[f], slots, b4_ptrs[i], m,
                                                          false, true, qspec->agg_kind,
                                                          doc_g_flat.data() + i * n_slots);
                }
            }
            st.t_b4_ms += (pm_certvec::monotonic_ns() - tb4) * 1e-6;
            for (size_t i = 0; i < nb; ++i) {
                uint32_t rid = rptr[i];
                double s2 = pm_certvec::eval_phi_f64(qspec->agg_kind, aux.w0, aux.get(rid), slots, doc_g_flat.data() + i * n_slots, false);
                pm_certvec::HeapItem item{s2, rid};
                if (exact_heap.size() < qspec->k) exact_heap.push(item);
                else if (pm_certvec::is_better_hit(item, exact_heap.top())) { exact_heap.pop(); exact_heap.push(item); }
            }
        }
    } else {
        // 3. Seed exact_heap with first k candidates in Q-TopK (unless uncertified approx ablation)
        size_t start_idx = 0;
        if (qspec->mode == PM_MODE_TOPK && !is_uncertified && !c1_rids.empty()) {
            size_t seed_n = std::min<size_t>(c1_rids.size(), qspec->k);
            std::vector<uint32_t> seed_batch(c1_rids.begin(), c1_rids.begin() + seed_n);
            fetch_and_verify_tier2(seed_batch);
            start_idx = seed_n;
        }

        // 4. Interleaved Certified Wave-1 (B1 RAM) -> Wave-2 (B4 RAM/NVMe+Cache) -> Wave-3 (Tier-2 FP16)
        std::vector<uint32_t> w1_surv;
        std::vector<const uint8_t*> b4_ptrs;
        std::vector<uint32_t> t2_batch;
        w1_surv.reserve(wave_sz);
        t2_batch.reserve(wave_sz);
        std::vector<double> b1_g(n_slots, 0.0);

        for (size_t off = start_idx; off < c1_rids.size(); off += wave_sz) {
            size_t wn = std::min(wave_sz, c1_rids.size() - off);
            // Downward-guarded Q-TopK gate (theta_k - err_k <= exact real S(Q, r*_(k))) preserving Lemma 1!
            double gate = (qspec->mode == PM_MODE_THRESHOLD)
                ? qspec->tau
                : ((exact_heap.size() >= qspec->k) ? (exact_heap.top().score - exact_heap.top().err) : -std::numeric_limits<double>::infinity());

            const uint32_t* rptr = nullptr;
            size_t nb = 0;
            if (use_split) {
                double tb1 = pm_certvec::monotonic_ns();
                w1_surv.clear();
                for (size_t i = 0; i < wn; ++i) {
                    uint32_t rid = c1_rids[off + i];
                    std::fill(b1_g.begin(), b1_g.end(), 0.0);
                    for (uint32_t f : active_fields) {
                        const auto& fi = *h->fields[f];
                        const auto& e = fi.tier1_b1.meta[rid];
                        const uint8_t* ptr = fi.tier1_b1.ram_map.ptr + e.offset;
                        pm_certvec::compute_field_tier1_b1_ub(fi, fluts[f], fpacks[f], slots, ptr, e.n_toks, true, false, qspec->agg_kind, b1_g.data());
                    }
                    double ub1 = pm_certvec::eval_phi_f64(qspec->agg_kind, aux.w0, aux.get(rid), slots, b1_g.data(), true);
                    if (ub1 >= gate) w1_surv.push_back(rid);
                }
                st.t_b1_ms += (pm_certvec::monotonic_ns() - tb1) * 1e-6;
                st.wave1_survivors += w1_surv.size();
                if (w1_surv.empty()) continue;
                rptr = w1_surv.data();
                nb = w1_surv.size();
            } else {
                rptr = c1_rids.data() + off;
                nb = wn;
                st.wave1_survivors += nb;
            }

            double tb4 = pm_certvec::monotonic_ns();
            std::fill(doc_g_flat.begin(), doc_g_flat.begin() + nb * n_slots, 0.0);
            for (uint32_t f : active_fields) {
                const auto& fi = *h->fields[f];
                pm_certvec::ThreadPageReader::BatchStats bst{};
                reader.fetch_entities(fi.tier1_b4, cache_ptr_b4, rptr, static_cast<int>(nb), b4_ptrs, bst);
                st.nvme_bytes_read += bst.nvme_bytes;
                st.nvme_b4_bytes += bst.nvme_bytes;
                st.cache_hits_b4 += bst.cache_hits;
                st.cache_misses += bst.cache_misses;
                for (size_t i = 0; i < nb; ++i) {
                    uint32_t rid = rptr[i];
                    uint32_t m = fi.tier1_b4.meta[rid].n_toks;
                    pm_certvec::compute_field_tier1_b4_ub(fi, fluts[f], fpacks[f], slots, b4_ptrs[i], m,
                                                          use_split, is_uncertified, qspec->agg_kind,
                                                          doc_g_flat.data() + i * n_slots);
                }
            }
            st.t_b4_ms += (pm_certvec::monotonic_ns() - tb4) * 1e-6;

            t2_batch.clear();
            for (size_t i = 0; i < nb; ++i) {
                uint32_t rid = rptr[i];
                double ub2 = pm_certvec::eval_phi_f64(qspec->agg_kind, aux.w0, aux.get(rid), slots, doc_g_flat.data() + i * n_slots, !is_uncertified);
                if (is_uncertified && qspec->mode == PM_MODE_TOPK) {
                    pm_certvec::HeapItem item{ub2, rid};
                    if (exact_heap.size() < qspec->k) exact_heap.push(item);
                    else if (pm_certvec::is_better_hit(item, exact_heap.top())) { exact_heap.pop(); exact_heap.push(item); }
                } else if (ub2 >= gate) {
                    t2_batch.push_back(rid);
                }
            }
            if (!is_uncertified) fetch_and_verify_tier2(t2_batch);
        }
    }

    // 4b. Indexed Execution over Pinned Immutable Compacted L1 Delta Segment (Tier-0 -> Tier-1 B1/B4 -> Tier-2 FP64/Shewchuk)!
    // Uses persisted CRoaring inv_postings, L1-local rho_max_l1 (0-FN Eq. 9), and quantized B1/B4 Lemma 1 bounds — ZERO linear FP64 scan!
    if (seg_snap && !seg_snap->entities.empty()) {
        std::vector<uint32_t> l1_cands;
        const bool is_thresh_l1 = (qspec->mode == PM_MODE_THRESHOLD);
        if (is_thresh_l1 || seg_snap->entities.size() <= 4096u || use_path1) {
            // Tier-0 over compacted L1 entities via L1-local rho_max_l1 (Q-Thresh) or LUT centroid score (Q-TopK)
            for (uint32_t pos = 0; pos < static_cast<uint32_t>(seg_snap->entities.size()); ++pos) {
                const auto& de = seg_snap->entities[pos];
                if (!local_tombs.empty() && local_tombs.count(de.ext_id)) continue;
                if (!delta_override_ids.empty() && delta_override_ids.count(de.ext_id)) continue;
                if (!filt.unfiltered && !roaring_bitmap_contains(filt.bm, de.ext_id)) continue;
                if (is_thresh_l1) {
                    // Deterministic Eq. (9) containment using L1-local rho_max_l1[f][cid]!
                    std::vector<double> g0(n_slots, 0.0);
                    for (uint32_t f : active_fields) {
                        const auto& fi = *h->fields[f];
                        const auto& flut = fluts[f];
                        uint32_t m = de.field_n_vecs[f];
                        if (m == 0) {
                            for (uint32_t sid : flut.slot_indices) g0[sid] = (qspec->agg_kind == PM_AGG_MIN) ? -std::numeric_limits<double>::infinity() : 0.0;
                            continue;
                        }
                        uint32_t L_pad = flut.exact_f32_only ? 1u : (((flut.L + 31u) / 32u) * 32u);
                        const float* S = flut.S_bf16.data();
                        for (uint32_t lt = 0; lt < flut.L; ++lt) {
                            uint32_t sid = flut.slot_indices[lt];
                            const auto& qs = slots[sid];
                            std::vector<double> tv(m);
                            for (uint32_t tk = 0; tk < m; ++tk) {
                                uint32_t cid = de.field_cids[f][tk];
                                double cip = static_cast<double>(S[static_cast<size_t>(cid) * L_pad + lt]);
                                double cn = static_cast<double>(fi.C_norms[cid]);
                                double cbe = static_cast<double>(fi.C_bf_err[cid]);
                                double rm = (cid < seg_snap->rho_max_l1[f].size()) ? static_cast<double>(seg_snap->rho_max_l1[f][cid]) : static_cast<double>(fi.rho_max[cid]);
                                constexpr double kU64 = 1.1102230246251565e-16;
                                double rterm = qs.q_norm_f64 * rm;
                                double ub = cip + cn * qs.q_bf_err + qs.q_bf_norm * (cbe + qs.gamma_d * cn) + qs.eps0 + rterm + 32.0 * kU64 * (std::fabs(cip) + std::fabs(rterm) + 1.0);
                                if (qs.use_cap && ub > qs.cap_val) ub = qs.cap_val;
                                tv[tk] = ub;
                            }
                            pm_set_op_t ub_op = (qs.set_op == PM_OP_AVG) ? PM_OP_MAX : qs.set_op;
                            g0[sid] = pm_certvec::reduce_top_r_f64(tv.data(), m, ub_op, qs.r_val, 0.0, true);
                        }
                    }
                    double ub0 = pm_certvec::eval_phi_f64(qspec->agg_kind, aux.w0, aux.get(de.ext_id), slots, g0.data(), true);
                    if (ub0 >= qspec->tau) l1_cands.push_back(pos);
                } else {
                    l1_cands.push_back(pos);
                }
            }
        } else {
            // Large L1 segment (>4096 entities): probe persisted CRoaring inv_postings[f][cid] intersected with filt.bm!
            roaring_bitmap_t* u_l1 = roaring_bitmap_create();
            for (uint32_t f : active_fields) {
                const auto& flut = fluts[f];
                const auto& fi = *h->fields[f];
                uint32_t L_pad = flut.exact_f32_only ? 1u : (((flut.L + 31u) / 32u) * 32u);
                const float* S = flut.S_bf16.data();
                uint32_t np = std::min<uint32_t>(nprobe, fi.K);
                std::unordered_set<uint32_t> probed_c;
                for (uint32_t lt = 0; lt < flut.L; ++lt) {
                    std::vector<std::pair<float, uint32_t>> topc(np);
                    uint32_t hsz = 0;
                    auto cmp = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) { return a.first > b.first; };
                    for (uint32_t c = 0; c < fi.K; ++c) {
                        float v = S[static_cast<size_t>(c) * L_pad + lt];
                        if (hsz < np) { topc[hsz++] = {v, c}; if (hsz == np) std::make_heap(topc.begin(), topc.end(), cmp); }
                        else if (v > topc[0].first) { std::pop_heap(topc.begin(), topc.end(), cmp); topc[np - 1] = {v, c}; std::push_heap(topc.begin(), topc.end(), cmp); }
                    }
                    for (uint32_t p = 0; p < hsz; ++p) probed_c.insert(topc[p].second);
                }
                for (uint32_t c : probed_c) {
                    auto it = seg_snap->inv_postings[f].find(static_cast<uint16_t>(c));
                    if (it != seg_snap->inv_postings[f].end() && it->second) {
                        if (filt.unfiltered) roaring_bitmap_or_inplace(u_l1, it->second);
                        else {
                            roaring_bitmap_t* inter = roaring_bitmap_and(it->second, filt.bm);
                            roaring_bitmap_or_inplace(u_l1, inter);
                            roaring_bitmap_free(inter);
                        }
                    }
                }
            }
            roaring_uint32_iterator_t it;
            roaring_iterator_init(u_l1, &it);
            while (it.has_value) {
                uint32_t eid = it.current_value;
                roaring_uint32_iterator_advance(&it);
                if (!local_tombs.empty() && local_tombs.count(eid)) continue;
                if (!delta_override_ids.empty() && delta_override_ids.count(eid)) continue;
                auto pit = seg_snap->ext_to_pos.find(eid);
                if (pit != seg_snap->ext_to_pos.end()) l1_cands.push_back(pit->second);
            }
            roaring_bitmap_free(u_l1);
        }

        // Certified Tier-1 (B1 -> B4) verification over L1 candidates before touching exact FP16!
        std::vector<double> g_l1(n_slots, 0.0);
        for (uint32_t pos : l1_cands) {
            const auto& de = seg_snap->entities[pos];
            double gate_l1 = is_thresh_l1
                ? qspec->tau
                : ((exact_heap.size() >= qspec->k) ? (exact_heap.top().score - exact_heap.top().err) : -std::numeric_limits<double>::infinity());
            bool pass_t1 = true;
            if (std::isfinite(gate_l1) && de.field_b4_codes.size() == h->n_fields) {
                // Wave-1 B1 check using persisted L1 1-bit codes
                std::fill(g_l1.begin(), g_l1.end(), 0.0);
                for (uint32_t f : active_fields) {
                    const auto& fi = *h->fields[f];
                    const auto& flut = fluts[f];
                    uint32_t m = de.field_n_vecs[f];
                    if (m == 0) {
                        for (uint32_t sid : flut.slot_indices) g_l1[sid] = (qspec->agg_kind == PM_AGG_MIN) ? -std::numeric_limits<double>::infinity() : 0.0;
                        continue;
                    }
                    uint32_t L_pad = flut.exact_f32_only ? 1u : (((flut.L + 31u) / 32u) * 32u);
                    const float* S = flut.S_bf16.data();
                    double y_norm_b1 = static_cast<double>(std::nextafter(std::sqrt(static_cast<float>(fi.d)), std::numeric_limits<float>::infinity()));
                    for (uint32_t lt = 0; lt < flut.L; ++lt) {
                        uint32_t sid = flut.slot_indices[lt];
                        const auto& qs = slots[sid];
                        std::vector<double> tv(m);
                        for (uint32_t tk = 0; tk < m; ++tk) {
                            uint32_t cid = de.field_cids[f][tk];
                            const uint8_t* bits = de.field_b1_codes[f].data() + static_cast<size_t>(tk) * (fi.d / 8u);
                            int32_t dot_b = pm_certvec::b1_exact_dot_bits(bits, qs.q_i8_linear.data(), fi.d);
                            double exact_dot_y = static_cast<double>(2LL * dot_b - qs.sum_qi8) * qs.delta_q;
                            tv[tk] = pm_certvec::lemma31_pair_ub(S[static_cast<size_t>(cid) * L_pad + lt], fi.C_norms[cid], fi.C_bf_err[cid],
                                                                 static_cast<double>(de.field_b1_s[f][tk]), static_cast<double>(de.field_b1_eta[f][tk]),
                                                                 exact_dot_y, y_norm_b1, qs.kappa_w1, qs);
                        }
                        pm_set_op_t ub_op = (qs.set_op == PM_OP_AVG) ? PM_OP_MAX : qs.set_op;
                        g_l1[sid] = pm_certvec::reduce_top_r_f64(tv.data(), m, ub_op, qs.r_val, 0.0, true);
                    }
                }
                double ub1 = pm_certvec::eval_phi_f64(qspec->agg_kind, aux.w0, aux.get(de.ext_id), slots, g_l1.data(), true);
                if (ub1 < gate_l1) {
                    pass_t1 = false;
                } else {
                    // Wave-2 B4 check using persisted L1 4-bit codes
                    std::fill(g_l1.begin(), g_l1.end(), 0.0);
                    for (uint32_t f : active_fields) {
                        const auto& fi = *h->fields[f];
                        const auto& flut = fluts[f];
                        uint32_t m = de.field_n_vecs[f];
                        if (m == 0) {
                            for (uint32_t sid : flut.slot_indices) g_l1[sid] = (qspec->agg_kind == PM_AGG_MIN) ? -std::numeric_limits<double>::infinity() : 0.0;
                            continue;
                        }
                        uint32_t L_pad = flut.exact_f32_only ? 1u : (((flut.L + 31u) / 32u) * 32u);
                        const float* S = flut.S_bf16.data();
                        uint8_t u_eo[1024];
                        for (uint32_t lt = 0; lt < flut.L; ++lt) {
                            uint32_t sid = flut.slot_indices[lt];
                            const auto& qs = slots[sid];
                            std::vector<double> tv(m);
                            for (uint32_t tk = 0; tk < m; ++tk) {
                                uint32_t cid = de.field_cids[f][tk];
                                const uint8_t* pk = de.field_b4_codes[f].data() + static_cast<size_t>(tk) * (fi.d / 2u);
                                double y_norm_up = pm_certvec::b4_unpack_and_ynorm_once(pk, fi.d, u_eo);
                                int32_t dot_u = pm_certvec::u8_i8_exact_dot(u_eo, qs.q_i8_eo.data(), fi.d);
                                double exact_dot_y = static_cast<double>(2LL * dot_u - 15LL * qs.sum_qi8) * (0.5 * qs.delta_q);
                                tv[tk] = pm_certvec::lemma31_pair_ub(S[static_cast<size_t>(cid) * L_pad + lt], fi.C_norms[cid], fi.C_bf_err[cid],
                                                                     static_cast<double>(de.field_b4_s[f][tk]), static_cast<double>(de.field_b4_eta[f][tk]),
                                                                     exact_dot_y, y_norm_up, qs.kappa_w2, qs);
                            }
                            pm_set_op_t ub_op = (qs.set_op == PM_OP_AVG) ? PM_OP_MAX : qs.set_op;
                            g_l1[sid] = pm_certvec::reduce_top_r_f64(tv.data(), m, ub_op, qs.r_val, 0.0, true);
                        }
                    }
                    double ub2 = pm_certvec::eval_phi_f64(qspec->agg_kind, aux.w0, aux.get(de.ext_id), slots, g_l1.data(), true);
                    if (ub2 < gate_l1) pass_t1 = false;
                }
            }
            if (pass_t1) eval_delta_entity(de);
        }
    }

    // 5. Emit deterministic final outputs!
    if (qspec->mode == PM_MODE_THRESHOLD) {
        std::sort(thresh_hits.begin(), thresh_hits.end(), [](const pm_hit_t& a, const pm_hit_t& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.rid < b.rid;
        });
        uint32_t emitted = 0;
        if (thresh_cb) {
            for (const auto& hit : thresh_hits) {
                if (thresh_cb(thresh_ctx, hit.rid, hit.score) != 0) break;
                emitted++;
            }
        } else if (topk_out && out_count) {
            uint32_t cap = *out_count;
            for (size_t i = 0; i < thresh_hits.size() && i < cap; ++i) {
                topk_out[i] = thresh_hits[i];
                emitted++;
            }
        }
        if (out_count) *out_count = emitted;
    } else {
        uint32_t cnt = static_cast<uint32_t>(exact_heap.size());
        for (int i = static_cast<int>(cnt) - 1; i >= 0; --i) {
            topk_out[i] = {exact_heap.top().rid, exact_heap.top().score};
            exact_heap.pop();
        }
        *out_count = cnt;
    }

    st.t_total_ms = (pm_certvec::monotonic_ns() - t_start) * 1e-6;
    if (stats_out) *stats_out = st;
    return 0;
}

int pm_insert_entity(pm_handle_t* h, uint32_t ext_id, const pm_entity_vecs_t* vecs) {
    if (!h || !vecs) return -EINVAL;
    std::unique_lock<std::shared_mutex> wlock(h->lsm_mtx);
    pm_certvec::DeltaEntity de;
    de.ext_id = ext_id;
    de.insert_seq = h->next_insert_seq++;
    de.field_vecs_f16.resize(h->n_fields);
    de.field_n_vecs.assign(h->n_fields, 0);

    for (uint32_t i = 0; i < vecs->n_fields; ++i) {
        const auto& fv = vecs->fields[i];
        if (fv.field_id >= h->n_fields || !fv.vecs_f32) return -EINVAL;
        uint32_t f = fv.field_id;
        uint32_t d = h->fields[f]->d;
        de.field_n_vecs[f] = fv.n_vecs;
        de.field_vecs_f16[f].resize(static_cast<size_t>(fv.n_vecs) * d);
        double max_norm_ins = 0.0;
        for (uint32_t tk = 0; tk < fv.n_vecs; ++tk) {
            double n2 = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                float val = fv.vecs_f32[static_cast<size_t>(tk) * d + j];
                if (!std::isfinite(val) || std::fabs(val) > 65504.0f) return -ERANGE;
                uint16_t h16 = pm_certvec::f32_to_f16_scalar(val);
                de.field_vecs_f16[f][static_cast<size_t>(tk) * d + j] = h16;
                double f16v = static_cast<double>(pm_certvec::f16_to_f32_scalar(h16));
                n2 += f16v * f16v;
            }
            max_norm_ins = std::max(max_norm_ins, std::sqrt(n2));
        }
        if (fv.n_vecs > 0) {
            // Monotonic atomic_max preserves Lemma 1 cap_f soundness across dynamic inserts!
            pm_certvec::atomic_max_double(h->fields[f]->m_norm_max, max_norm_ins);
        }
    }
    h->tombstones.erase(ext_id);
    if (ext_id < h->n_docs) h->base_overrides.insert(ext_id);
    auto it = h->delta_ext_to_idx.find(ext_id);
    if (it != h->delta_ext_to_idx.end()) {
        h->delta_buf[it->second] = std::move(de);
    } else {
        h->delta_ext_to_idx[ext_id] = h->delta_buf.size();
        h->delta_buf.push_back(std::move(de));
    }
    return 0;
}

int pm_delete_entity(pm_handle_t* h, uint32_t ext_id) {
    if (!h) return -EINVAL;
    std::unique_lock<std::shared_mutex> wlock(h->lsm_mtx);
    h->tombstones.insert(ext_id);
    return 0;
}

int pm_compact_delta(pm_handle_t* h) {
    if (!h) return -EINVAL;
    std::unique_lock<std::shared_mutex> wlock(h->lsm_mtx);
    std::vector<pm_certvec::DeltaEntity> kept;
    kept.reserve(h->delta_buf.size());
    h->delta_ext_to_idx.clear();
    for (auto& de : h->delta_buf) {
        if (!h->tombstones.count(de.ext_id)) {
            h->delta_ext_to_idx[de.ext_id] = kept.size();
            kept.push_back(std::move(de));
        }
    }
    h->delta_buf = std::move(kept);
    return 0;
}

// Helper: assign a single FP16 vector to its exact nearest centroid in field `fi` (minimum L2 distance)
static inline uint16_t assign_nearest_centroid(const pm_certvec::FieldIndex& fi, const float* x_f32) noexcept {
    uint32_t best_c = 0;
    float best_d2 = std::numeric_limits<float>::infinity();
    const uint32_t d = fi.d;
    const uint32_t K = fi.K;
    for (uint32_t c = 0; c < K; ++c) {
        const float* cp = fi.C_fp32 + static_cast<size_t>(c) * d;
        float d2 = 0.0f;
        for (uint32_t j = 0; j < d; ++j) {
            float diff = x_f32[j] - cp[j];
            d2 += diff * diff;
        }
        if (d2 < best_d2) { best_d2 = d2; best_c = c; }
    }
    return static_cast<uint16_t>(best_c);
}

int pm_compact_delta_durable(pm_handle_t* h, const char* delta_dir, pm_compact_stats_t* out) {
    if (!h || !delta_dir) return -EINVAL;
    std::lock_guard<std::mutex> compact_guard(h->compact_mtx); // Serialize concurrent compactions cleanly!
    double t_all0 = pm_certvec::monotonic_ns();
    pm_compact_stats_t cs{};

    // Step 1: Under brief exclusive lock, merge surviving compacted_seg + delta_buf entities (excluding tombstones)
    // and capture snap_seq + tombstones without blocking readers during CPU encoding & NVMe write!
    auto new_seg = std::make_shared<pm_certvec::CompactedDeltaSegment>();
    new_seg->n_fields = h->n_fields;
    std::vector<uint32_t> tomb_vec;
    uint64_t snap_seq = 0;
    uint64_t new_gen = 0;
    {
        std::unique_lock<std::shared_mutex> wlock(h->lsm_mtx);
        snap_seq = h->next_insert_seq - 1;
        new_gen = h->delta_generation + 1;
        new_seg->generation = new_gen;
        tomb_vec.assign(h->tombstones.begin(), h->tombstones.end());
        std::sort(tomb_vec.begin(), tomb_vec.end());

        std::unordered_set<uint32_t> seen_ids;
        seen_ids.reserve(h->delta_buf.size() + (h->compacted_seg ? h->compacted_seg->entities.size() : 0) + 16);
        // Newer delta_buf overrides older compacted_seg for the same ext_id
        for (const auto& de : h->delta_buf) {
            if (h->tombstones.count(de.ext_id)) continue;
            seen_ids.insert(de.ext_id);
            new_seg->entities.push_back(de);
        }
        if (h->compacted_seg) {
            for (const auto& de : h->compacted_seg->entities) {
                if (h->tombstones.count(de.ext_id) || seen_ids.count(de.ext_id)) continue;
                seen_ids.insert(de.ext_id);
                new_seg->entities.push_back(de);
            }
        }
    }

    // Step 2: REAL centroid assignment + Haar rotation + exact Extended RaBitQ B1/B4 encoding (ZERO 0x55 placeholders!)
    double t_enc0 = pm_certvec::monotonic_ns();
    const size_t n_ent = new_seg->entities.size();
    std::atomic<int> enc_err{0};
    #pragma omp parallel for schedule(dynamic, 16)
    for (size_t e = 0; e < n_ent; ++e) {
        if (enc_err.load(std::memory_order_relaxed) != 0) continue;
        auto& de = new_seg->entities[e];
        // Skip re-encoding entities already carrying valid real B4/B1 codes from an earlier compacted generation!
        bool already_encoded = (de.field_cids.size() == h->n_fields && de.field_b4_codes.size() == h->n_fields && de.field_b1_codes.size() == h->n_fields);
        if (already_encoded) {
            for (uint32_t f = 0; f < h->n_fields; ++f) {
                if (de.field_n_vecs[f] > 0 && de.field_b4_codes[f].empty()) { already_encoded = false; break; }
            }
        }
        if (already_encoded) continue;

        de.field_cids.resize(h->n_fields);
        de.field_b4_s.resize(h->n_fields);
        de.field_b4_eta.resize(h->n_fields);
        de.field_b4_codes.resize(h->n_fields);
        de.field_b1_s.resize(h->n_fields);
        de.field_b1_eta.resize(h->n_fields);
        de.field_b1_codes.resize(h->n_fields);

        for (uint32_t f = 0; f < h->n_fields; ++f) {
            uint32_t m = de.field_n_vecs[f];
            if (m == 0) continue;
            const auto& fi = *h->fields[f];
            uint32_t d = fi.d;
            double t_min_d = pm_certvec::beta_t_min_d(static_cast<int>(d));
            de.field_cids[f].resize(m);
            de.field_b4_s[f].resize(m);
            de.field_b4_eta[f].resize(m);
            de.field_b4_codes[f].resize(static_cast<size_t>(m) * (d / 2u));
            de.field_b1_s[f].resize(m);
            de.field_b1_eta[f].resize(m);
            de.field_b1_codes[f].resize(static_cast<size_t>(m) * (d / 8u));

            std::vector<float> xf32(d);
            std::vector<double> r_vec(d);
            for (uint32_t tk = 0; tk < m; ++tk) {
                const uint16_t* vf16 = de.field_vecs_f16[f].data() + static_cast<size_t>(tk) * d;
                for (uint32_t j = 0; j < d; ++j) xf32[j] = pm_certvec::f16_to_f32_scalar(vf16[j]);
                uint16_t cid = assign_nearest_centroid(fi, xf32.data());
                de.field_cids[f][tk] = cid;
                const float* cvec = fi.C_fp32 + static_cast<size_t>(cid) * d;
                for (uint32_t j = 0; j < d; ++j) r_vec[j] = static_cast<double>(xf32[j]) - static_cast<double>(cvec[j]);

                double s4 = 0.0, e4 = 0.0, s1 = 0.0, e1 = 0.0;
                // Auto-promote to FP32 scalar encoding if d <= 128 residual norm overflows FP16 (>65504),
                // since DeltaEntity stores float scalars natively (closes §2.1 vs §4.1 dynamic-range gap!).
                bool ok4 = pm_certvec::encode_rabitq_b4_exact(
                    r_vec.data(), fi.P_f64, d, fi.scalar_fp32, t_min_d, s4, e4,
                    de.field_b4_codes[f].data() + static_cast<size_t>(tk) * (d / 2u));
                if (!ok4 && !fi.scalar_fp32) {
                    ok4 = pm_certvec::encode_rabitq_b4_exact(
                        r_vec.data(), fi.P_f64, d, true, t_min_d, s4, e4,
                        de.field_b4_codes[f].data() + static_cast<size_t>(tk) * (d / 2u));
                }
                bool ok1 = pm_certvec::encode_rabitq_b1_exact(
                    r_vec.data(), fi.P_f64, d, fi.scalar_fp32, t_min_d, s1, e1,
                    de.field_b1_codes[f].data() + static_cast<size_t>(tk) * (d / 8u));
                if (!ok1 && !fi.scalar_fp32) {
                    ok1 = pm_certvec::encode_rabitq_b1_exact(
                        r_vec.data(), fi.P_f64, d, true, t_min_d, s1, e1,
                        de.field_b1_codes[f].data() + static_cast<size_t>(tk) * (d / 8u));
                }
                if (!ok4 || !ok1) { enc_err.store(-ERANGE, std::memory_order_relaxed); break; }
                de.field_b4_s[f][tk] = static_cast<float>(s4);
                de.field_b4_eta[f][tk] = static_cast<float>(e4);
                de.field_b1_s[f][tk] = static_cast<float>(s1);
                de.field_b1_eta[f][tk] = static_cast<float>(e1);
            }
        }
    }
    if (enc_err.load() != 0) return enc_err.load();
    cs.encode_ms = (pm_certvec::monotonic_ns() - t_enc0) * 1e-6;

    // Re-capture tombstones right before persisting so any delete executed during encoding is persisted (zero resurrection!)
    {
        std::shared_lock<std::shared_mutex> rlock(h->lsm_mtx);
        tomb_vec.assign(h->tombstones.begin(), h->tombstones.end());
        std::sort(tomb_vec.begin(), tomb_vec.end());
    }

    // Step 3: Build real run-optimized CRoaring delta_bm, per-centroid inv_postings L_f^Delta(c), and L1-local rho_max_l1!
    double t_rm0 = pm_certvec::monotonic_ns();
    new_seg->rebuild_postings(h->fields, h->n_docs);
    size_t bm_bytes = roaring_bitmap_portable_size_in_bytes(new_seg->delta_bm);
    std::vector<char> bm_ser(bm_bytes);
    roaring_bitmap_portable_serialize(new_seg->delta_bm, bm_ser.data());
    cs.roaring_merge_ms = (pm_certvec::monotonic_ns() - t_rm0) * 1e-6;

    // Step 4: Serialize complete reloadable L1 delta segment using unique temp path & EINTR-safe write loop!
    double t_wr0 = pm_certvec::monotonic_ns();
    std::string seg_tmp = std::string(delta_dir) + "/delta_seg.nvme.tmp." + std::to_string(::getpid()) + "." + std::to_string(new_gen);
    std::string seg_fin = std::string(delta_dir) + "/delta_seg.nvme";
    int fd = ::open(seg_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -errno;

    std::vector<uint8_t> buf;
    buf.reserve(4 * 1024 * 1024);
    uint64_t total_written = 0;
    auto flush_buf = [&]() -> int {
        size_t off = 0;
        while (off < buf.size()) {
            ssize_t w;
            do { w = ::write(fd, buf.data() + off, buf.size() - off); } while (w < 0 && errno == EINTR);
            if (w < 0) return -errno;
            off += static_cast<size_t>(w);
            total_written += static_cast<uint64_t>(w);
        }
        buf.clear();
        return 0;
    };
    auto append_raw = [&](const void* p, size_t n) -> int {
        if (n == 0) return 0;
        const uint8_t* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
        if (buf.size() >= 4 * 1024 * 1024) return flush_buf();
        return 0;
    };

    uint64_t hdr[6] = {
        pm_certvec::kDeltaSegMagicR5,
        new_gen,
        h->n_fields,
        static_cast<uint64_t>(n_ent),
        static_cast<uint64_t>(tomb_vec.size()),
        static_cast<uint64_t>(bm_bytes)
    };
    int rc = append_raw(hdr, sizeof(hdr));
    if (rc == 0 && !tomb_vec.empty()) rc = append_raw(tomb_vec.data(), tomb_vec.size() * sizeof(uint32_t));
    if (rc == 0 && bm_bytes > 0) rc = append_raw(bm_ser.data(), bm_bytes);
    for (const auto& de : new_seg->entities) {
        if (rc != 0) break;
        rc = append_raw(&de.ext_id, sizeof(uint32_t));
        if (rc == 0) rc = append_raw(de.field_n_vecs.data(), de.field_n_vecs.size() * sizeof(uint32_t));
        for (uint32_t f = 0; f < h->n_fields && rc == 0; ++f) {
            if (de.field_n_vecs[f] == 0) continue;
            if (rc == 0) rc = append_raw(de.field_vecs_f16[f].data(), de.field_vecs_f16[f].size() * 2);
            if (rc == 0) rc = append_raw(de.field_cids[f].data(), de.field_cids[f].size() * 2);
            if (rc == 0) rc = append_raw(de.field_b4_s[f].data(), de.field_b4_s[f].size() * 4);
            if (rc == 0) rc = append_raw(de.field_b4_eta[f].data(), de.field_b4_eta[f].size() * 4);
            if (rc == 0) rc = append_raw(de.field_b4_codes[f].data(), de.field_b4_codes[f].size());
            if (rc == 0) rc = append_raw(de.field_b1_s[f].data(), de.field_b1_s[f].size() * 4);
            if (rc == 0) rc = append_raw(de.field_b1_eta[f].data(), de.field_b1_eta[f].size() * 4);
            if (rc == 0) rc = append_raw(de.field_b1_codes[f].data(), de.field_b1_codes[f].size());
        }
    }
    if (rc == 0) rc = flush_buf();
    cs.nvme_write_ms = (pm_certvec::monotonic_ns() - t_wr0) * 1e-6;

    // Step 5: Durable fdatasync/fsync + atomic rename + directory fsync!
    double t_fs0 = pm_certvec::monotonic_ns();
#ifdef __APPLE__
    if (rc == 0 && ::fsync(fd) != 0) rc = -errno;
#else
    if (rc == 0 && ::fdatasync(fd) != 0) rc = -errno;
#endif
    ::close(fd);
    if (rc == 0 && ::rename(seg_tmp.c_str(), seg_fin.c_str()) != 0) rc = -errno;
    if (rc == 0) {
        int dfd = ::open(delta_dir, O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) { ::fsync(dfd); ::close(dfd); }
    }
    cs.fsync_ms = (pm_certvec::monotonic_ns() - t_fs0) * 1e-6;

    // Step 6: Atomically publish new immutable L1 delta segment, bump generation, update live handle ns_fid, and drain compacted delta_buf!
    if (rc == 0) {
        std::unique_lock<std::shared_mutex> wlock(h->lsm_mtx);
        h->base_overrides = new_seg->base_overrides;
        h->compacted_seg = std::move(new_seg);
        h->delta_generation = new_gen;
        uint64_t new_ns = pm_certvec::make_gen_index_ns(h->base_index_ns, new_gen);
        for (uint32_t f = 0; f < h->n_fields; ++f) {
            h->fields[f]->tier1_b4.ns_fid = pm_certvec::make_ns_fid(new_ns, h->fields[f]->tier1_b4.file_id);
            h->fields[f]->tier2_fp16.ns_fid = pm_certvec::make_ns_fid(new_ns, h->fields[f]->tier2_fp16.file_id);
        }
        std::vector<pm_certvec::DeltaEntity> rem;
        h->delta_ext_to_idx.clear();
        for (auto& de : h->delta_buf) {
            if (de.insert_seq > snap_seq) {
                h->delta_ext_to_idx[de.ext_id] = rem.size();
                if (de.ext_id < h->n_docs) h->base_overrides.insert(de.ext_id);
                rem.push_back(std::move(de));
            }
        }
        h->delta_buf = std::move(rem);
    }

    cs.entities_compacted = n_ent;
    cs.bytes_written = total_written;
    cs.delta_generation = new_gen;
    cs.total_ms = (pm_certvec::monotonic_ns() - t_all0) * 1e-6;
    if (out) *out = cs;
    return rc;
}

int pm_get_cache_stats(const pm_handle_t* h, pm_cache_stats_t* out) {
    if (!h || !out) return -EINVAL;
    std::memset(out, 0, sizeof(*out));
    if (h->unified_cache.enabled()) {
        h->unified_cache.get_stats(out->hits_b4, out->hits_t2, out->misses, out->evictions);
        h->unified_cache.get_occupancy(out->resident_b4_bytes, out->resident_t2_bytes);
        out->capacity_bytes = h->unified_cache.data_capacity_bytes();
        out->policy_mode = static_cast<int>(h->unified_cache.policy_mode());
    }
    return 0;
}

void pm_reset_cache_stats(pm_handle_t* h) {
    if (h && h->unified_cache.enabled()) h->unified_cache.reset_stats();
}

void pm_set_page_trace(pm_handle_t* h, int enable) {
    if (h && h->unified_cache.enabled()) h->unified_cache.set_page_trace(enable != 0);
}

int pm_compute_offline_kkt_oracle(const pm_handle_t* h, uint64_t cap_pages, pm_kkt_oracle_t* out) {
    if (!h || !out) return -EINVAL;
    std::memset(out, 0, sizeof(*out));
    if (!h->unified_cache.enabled()) return -EINVAL;
    h->unified_cache.compute_offline_kkt_oracle(
        cap_pages, out->total_accesses, out->unique_pages, out->oracle_hits,
        out->oracle_b4_pages, out->oracle_t2_pages, out->b4_accesses, out->t2_accesses);
    return 0;
}

int pm_get_info(const pm_handle_t* h, pm_index_info_t* info) {
    if (!h || !info) return -EINVAL;
    std::memset(info, 0, sizeof(*info));
    info->n_docs = h->n_docs;
    info->n_fields = h->n_fields;
    uint64_t t0 = 0, b1 = 0, b4 = 0;
    for (uint32_t f = 0; f < h->n_fields && f < 8; ++f) {
        info->dims[f] = h->fields[f]->d;
        info->codebooks[f] = h->fields[f]->K;
        info->m_norm_max[f] = h->fields[f]->m_norm_max.load(std::memory_order_acquire);
        t0 += h->fields[f]->tier0_ram_bytes;
        if (h->fields[f]->has_b1) b1 += h->fields[f]->tier1_b1.file_bytes;
        if (h->fields[f]->tier1_b4.in_ram) b4 += h->fields[f]->tier1_b4.file_bytes;
    }
    info->tier0_ram_bytes = t0;
    info->b1_ram_bytes = b1;
    info->b4_ram_bytes = b4;
    info->cache_ram_bytes = h->unified_cache.total_ram_bytes();
    info->calibrated_tau1 = h->calibrated_tau1_base;
    info->calibrated_alpha_k0_ns = h->calibrated_alpha_k0_ns;
    info->active_tier_mode = static_cast<int>(h->active_tier);
    info->amx_enabled = h->amx_enabled ? 1 : 0;
    info->io_backend_active = static_cast<int>(h->io_backend);
    return 0;
}

void pm_close(pm_handle_t* h) {
    delete h;
}

void pm_quantize_b4_unit_exact(const double* o_p, uint32_t d, uint8_t* u_out, double* out_ip, double* out_ynorm) {
    double ip = 0.0, yn = 1.0;
    pm_certvec::quantize_b4_exact_unit(o_p, d, u_out, ip, yn);
    if (out_ip) *out_ip = ip;
    if (out_ynorm) *out_ynorm = yn;
}

int pm_exact_dot_ge_tau(const float* q_f32, const uint16_t* x_f16, uint32_t d, double tau) {
    if (!q_f32 || !x_f16 || std::isnan(tau)) return 0;
    if (!std::isfinite(tau)) return (tau < 0.0) ? 1 : 0;
    for (uint32_t j = 0; j < d; ++j) if (!std::isfinite(q_f32[j])) return 0;
    double asum = 0.0;
    double ex = pm_certvec::dot_f32_f16_f64_with_abs(q_f32, x_f16, d, pm_certvec::f16_to_f32_scalar, asum);
    double err_b = pm_certvec::higham_gamma64(d) * asum;
    if (ex - err_b >= tau) return 1;
    if (ex + err_b < tau) return 0;
    auto exp_val = pm_certvec::exact_dot_f32_f16_expansion(q_f32, x_f16, d, pm_certvec::f16_to_f32_scalar);
    exp_val.add_exact(-tau);
    int s = exp_val.sign();
    if (s == pm_certvec::ExactExpansion::kInvalidSign) return 0;
    return (s >= 0) ? 1 : 0;
}

} // extern "C"
