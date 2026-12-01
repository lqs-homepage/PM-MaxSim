// build_tight_radii.cpp — Builds read-only 1-byte per-(entity, centroid) tight deterministic radius sidecar
// (`rho_ent_cid_u8.bin`, aligned 1-to-1 with `doc_cids`) for ANY existing CERTVEC5 or legacy v4 index!
// Never modifies frozen base index directories; writes solely into the specified output sidecar directory.

#include "pm_io_backend.hpp"
#include "pm_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <omp.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace pm_certvec;

struct Tier0MmapHeader {
    uint64_t magic, n_docs; uint32_t K, d;
    uint64_t off_C_fp32, off_C_bf16, off_C_norms, off_C_bf_err, off_P_f64, off_rho_max;
    uint64_t off_doc_offs, off_doc_cids, len_doc_cids;
    uint64_t off_doc_full_offs, off_doc_cids_full, len_doc_cids_full;
    uint64_t off_frozen_offs, off_frozen_blob;
};

struct CertVec5Manifest { uint64_t magic, n_docs; uint32_t n_fields, reserved; };
struct CertVec5FieldMeta {
    uint32_t field_id, d, K, is_unit, scalar_fp32, has_doc_cids_full, has_avg_fp16, b1_y_unit_pm1;
    uint64_t u_max; double u_doc_avg, m_norm_max;
};

static int build_for_field(uint64_t N, uint32_t K, uint32_t d,
                           const float* C_fp32, const float* rho_max,
                           const uint64_t* doc_offs, const uint16_t* doc_cids,
                           const std::string& t2_nvme_path, const std::string& t2_meta_path,
                           const std::string& b4_nvme_path, const std::string& b4_meta_path,
                           const std::string& out_path) {
    MappedReadFile t2_meta_m, b4_meta_m;
    if (!t2_meta_m.open_mmap(t2_meta_path) || !b4_meta_m.open_mmap(b4_meta_path)) {
        std::cerr << "Failed to open meta files\n"; return 1;
    }
    const auto* t2_meta = reinterpret_cast<const DocDiskEntry*>(t2_meta_m.ptr);
    const auto* b4_meta = reinterpret_cast<const DocDiskEntry*>(b4_meta_m.ptr);

    int fd_t2 = ::open(t2_nvme_path.c_str(), O_RDONLY);
    int fd_b4 = ::open(b4_nvme_path.c_str(), O_RDONLY);
    if (fd_t2 < 0 || fd_b4 < 0) { std::cerr << "Failed to open nvme files\n"; return 1; }

    uint64_t total_cids = doc_offs[N];
    std::vector<uint8_t> out_u8(total_cids, 255u);
    double sum_ratio = 0.0;
    uint64_t cnt_ratio = 0;

    #pragma omp parallel for schedule(dynamic, 256) reduction(+:sum_ratio, cnt_ratio)
    for (uint64_t r = 0; r < N; ++r) {
        uint64_t cs = doc_offs[r], ce = doc_offs[r + 1];
        uint32_t ulen = static_cast<uint32_t>(ce - cs);
        uint32_t m = t2_meta[r].n_toks;
        if (ulen == 0 || m == 0) continue;

        std::vector<uint16_t> t2_buf(static_cast<size_t>(m) * d);
        std::vector<uint16_t> cids_tk(m);
        ssize_t r1 = ::pread(fd_t2, t2_buf.data(), t2_buf.size() * 2, static_cast<off_t>(t2_meta[r].offset));
        ssize_t r2 = ::pread(fd_b4, cids_tk.data(), static_cast<size_t>(m) * 2, static_cast<off_t>(b4_meta[r].offset));
        if (r1 != static_cast<ssize_t>(t2_buf.size() * 2) || r2 != static_cast<ssize_t>(m * 2)) continue;

        std::vector<float> local_max(ulen, 0.0f);
        for (uint32_t tk = 0; tk < m; ++tk) {
            uint16_t cid = cids_tk[tk];
            const uint16_t* vp = t2_buf.data() + static_cast<size_t>(tk) * d;
            const float* cp = C_fp32 + static_cast<size_t>(cid) * d;
            double rn2 = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                double df = static_cast<double>(f16_to_f32_scalar(vp[j])) - static_cast<double>(cp[j]);
                rn2 += df * df;
            }
            float rn = std::nextafter(static_cast<float>(std::sqrt(rn2)), std::numeric_limits<float>::infinity());
            // Find cid inside doc_cids[cs..ce)
            for (uint32_t p = 0; p < ulen; ++p) {
                if (doc_cids[cs + p] == cid) {
                    if (rn > local_max[p]) local_max[p] = rn;
                    break;
                }
            }
        }
        for (uint32_t p = 0; p < ulen; ++p) {
            uint16_t cid = doc_cids[cs + p];
            double rm = static_cast<double>(rho_max[cid]);
            if (rm <= 0.0) {
                out_u8[cs + p] = 0u;
            } else {
                double scaled = std::ceil(255.0 * static_cast<double>(local_max[p]) / rm);
                uint8_t qb = static_cast<uint8_t>(std::clamp(scaled, 0.0, 255.0));
                out_u8[cs + p] = qb;
                sum_ratio += static_cast<double>(qb) / 255.0;
                cnt_ratio += 1;
            }
        }
    }
    ::close(fd_t2); ::close(fd_b4);
    fs::create_directories(fs::path(out_path).parent_path());
    std::ofstream fout(out_path, std::ios::binary);
    fout.write(reinterpret_cast<const char*>(out_u8.data()), static_cast<std::streamsize>(out_u8.size()));
    std::cout << "[OK] Wrote " << out_path << " (" << out_u8.size() << " B, mean_tight_ratio="
              << (cnt_ratio ? (sum_ratio / cnt_ratio) : 1.0) << ")\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: build_tight_radii <index_dir> <out_sidecar_dir> [existing_v4_sidecar_dir]\n";
        return 1;
    }
    std::string dir = argv[1], out_dir = argv[2];
    std::string sc_in = (argc >= 4) ? argv[3] : "";
    if (fs::exists(dir + "/manifest.bin")) {
        std::ifstream fm(dir + "/manifest.bin", std::ios::binary);
        CertVec5Manifest man{}; fm.read(reinterpret_cast<char*>(&man), sizeof(man));
        std::vector<CertVec5FieldMeta> fms(man.n_fields);
        fm.read(reinterpret_cast<char*>(fms.data()), man.n_fields * sizeof(CertVec5FieldMeta));
        for (uint32_t f = 0; f < man.n_fields; ++f) {
            std::string fdir = dir + "/field_" + std::to_string(f);
            MappedReadFile t0;
            if (!t0.open_mmap(fdir + "/tier0_shared.mmap")) return 1;
            const auto* h = reinterpret_cast<const Tier0MmapHeader*>(t0.ptr);
            build_for_field(h->n_docs, h->K, h->d,
                            reinterpret_cast<const float*>(t0.ptr + h->off_C_fp32),
                            reinterpret_cast<const float*>(t0.ptr + h->off_rho_max),
                            reinterpret_cast<const uint64_t*>(t0.ptr + h->off_doc_offs),
                            reinterpret_cast<const uint16_t*>(t0.ptr + h->off_doc_cids),
                            fdir + "/tier2_fp16.nvme", fdir + "/tier2_meta.bin",
                            fdir + "/tier1_b4.nvme", fdir + "/tier1_b4_meta.bin",
                            out_dir + "/field_" + std::to_string(f) + "/rho_ent_cid_u8.bin");
        }
    } else if (fs::exists(dir + "/core_index.bin")) {
        std::ifstream f(dir + "/core_index.bin", std::ios::binary);
        uint64_t hdr[12]; f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        uint64_t N = hdr[1]; uint32_t K = static_cast<uint32_t>(hdr[2]), d = static_cast<uint32_t>(hdr[3]);
        uint64_t Nq = hdr[4], Lq = hdr[5], len_dc = hdr[8];
        std::vector<float> C_fp32(static_cast<size_t>(K) * d);
        f.read(reinterpret_cast<char*>(C_fp32.data()), C_fp32.size() * 4);
        f.seekg(static_cast<std::streamoff>(static_cast<size_t>(d) * d * 4ULL + Nq * Lq * d * 4ULL * 2ULL + N), std::ios::cur);
        std::vector<uint64_t> doc_offs(N + 1); f.read(reinterpret_cast<char*>(doc_offs.data()), doc_offs.size() * 8);
        std::vector<uint16_t> doc_cids(len_dc); f.read(reinterpret_cast<char*>(doc_cids.data()), len_dc * 2);
        MappedReadFile rm;
        std::string rm_path = (!sc_in.empty() && fs::exists(sc_in + "/rho_max.bin")) ? (sc_in + "/rho_max.bin") : (out_dir + "/rho_max.bin");
        if (!rm.open_mmap(rm_path)) { std::cerr << "Missing rho_max.bin at " << rm_path << "\n"; return 1; }
        build_for_field(N, K, d, C_fp32.data(), reinterpret_cast<const float*>(rm.ptr),
                        doc_offs.data(), doc_cids.data(),
                        dir + "/tier2_fp16.nvme", dir + "/tier2_meta.bin",
                        dir + "/tier1_b4.nvme", dir + "/tier1_meta.bin",
                        out_dir + "/rho_ent_cid_u8.bin");
    } else {
        std::cerr << "Unknown index format in " << dir << "\n"; return 1;
    }
    return 0;
}
