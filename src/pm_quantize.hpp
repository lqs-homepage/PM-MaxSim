#pragma once
// Exact Extended RaBitQ Quantizer (Gao et al., SIGMOD 2025, Lemma 3.1 / Algorithm 1)
// Shared 100% identically across:
//   1. certvec_builder_v5.cpp (offline index construction)
//   2. pm_certvec_core.cpp (durable reloadable L1 delta segment compaction)
//   3. verify_theory_s45.py (via C ABI exports in libpm_certvec.so / .dylib)
//
// Guarantees bit-for-bit exact optimal nearest normalized grid codeword over all critical
// scale transitions t = m / |o_p[j]| (m in {1..7} for B=4), closing proof-to-code alignment.

#include "pm_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace pm_certvec {

// Exact 4-bit Extended RaBitQ optimal codeword selection on rotated unit vector o_p in S^{d-1}.
// Grid: u_j in {0..15}, y_j = u_j - 7.5 in {-7.5, -6.5, ..., +6.5, +7.5}.
// By sign symmetry: |y_j| = u_bar_j + 0.5 with u_bar_j in {0..7}; transitions occur ONLY at t = m / |o_p[j]| (m = 1..7).
// Returns exact globally maximal cosine codeword u_out[0..d-1] in {0..15}, plus exact <o_p, y> and ||y||_2.
static inline void quantize_b4_exact_unit(
    const double* o_p, uint32_t d,
    uint8_t* u_out, double& out_ip, double& out_ynorm) {

    struct TransEvent {
        double   t;
        uint32_t j;
        uint8_t  m; // new u_bar value in 1..7
    };

    std::vector<double> a(d);
    std::vector<uint8_t> cur_ubar(d, 0);
    std::vector<TransEvent> events;
    events.reserve(static_cast<size_t>(d) * 7u);

    double ip = 0.0;
    for (uint32_t j = 0; j < d; ++j) {
        double aj = std::fabs(o_p[j]);
        a[j] = aj;
        ip += 0.5 * aj;
        if (aj > 1e-18) {
            double inv_a = 1.0 / aj;
            for (uint8_t m = 1; m <= 7; ++m) {
                events.push_back({static_cast<double>(m) * inv_a, j, m});
            }
        }
    }
    double yn2 = 0.25 * static_cast<double>(d);

    std::sort(events.begin(), events.end(), [](const TransEvent& x, const TransEvent& y) {
        if (x.t != y.t) return x.t < y.t;
        return x.j < y.j;
    });

    double best_c2 = (yn2 > 0.0) ? ((ip * ip) / yn2) : -1.0;
    size_t best_ev_end = 0;

    // Sweep every critical transition along t in (0, +inf), grouping exact tie transitions
    const size_t n_ev = events.size();
    for (size_t idx = 0; idx < n_ev; ) {
        double t_cur = events[idx].t;
        while (idx < n_ev && events[idx].t == t_cur) {
            uint32_t j = events[idx].j;
            uint8_t m = events[idx].m;
            // u_bar[j] advances from m-1 to m => y_abs advances from (m-0.5) to (m+0.5)
            // Delta(y_abs) = +1, Delta(y_abs^2) = (m+0.5)^2 - (m-0.5)^2 = 2*m
            ip += a[j];
            yn2 += 2.0 * static_cast<double>(m);
            ++idx;
        }
        double c2 = (ip * ip) / yn2;
        if (c2 > best_c2) {
            best_c2 = c2;
            best_ev_end = idx;
        }
    }

    // Reconstruct optimal u_bar at best_ev_end
    for (size_t idx = 0; idx < best_ev_end; ++idx) {
        cur_ubar[events[idx].j] = events[idx].m;
    }

    double exact_ip = 0.0;
    double exact_yn2 = 0.0;
    for (uint32_t j = 0; j < d; ++j) {
        uint8_t ub = cur_ubar[j];
        uint8_t u;
        if (o_p[j] >= 0.0) {
            u = static_cast<uint8_t>(8u + ub); // y = +0.5 .. +7.5
        } else {
            u = static_cast<uint8_t>(7u - ub); // y = -0.5 .. -7.5
        }
        u_out[j] = u;
        double y = static_cast<double>(u) - 7.5;
        exact_ip += y * o_p[j];
        exact_yn2 += y * y;
    }
    out_ip = exact_ip;
    out_ynorm = std::sqrt(std::max(exact_yn2, 1e-30));
}

// Full 4-bit Extended RaBitQ vector encoder with Lemma 1 finite-precision scalar inflation.
// Returns false on FP16 range overflow (>65504 for d <= 128).
static inline bool encode_rabitq_b4_exact(
    const double* r_vec, const double* P_f64, uint32_t d,
    bool scalar_fp32, double t_min_d,
    double& out_s, double& out_eta, uint8_t* out_packed) {
    double rho2 = 0.0;
    for (uint32_t j = 0; j < d; ++j) rho2 += r_vec[j] * r_vec[j];
    double rho = std::sqrt(rho2);
    if (rho == 0.0) {
        out_s = 0.0;
        out_eta = 0.0;
        std::memset(out_packed, 0, d / 2);
        return true;
    }
    double inv_rho = 1.0 / rho;
    std::vector<double> o_p(d, 0.0);
    for (uint32_t k = 0; k < d; ++k) {
        double ok = r_vec[k] * inv_rho;
        const double* prow = P_f64 + static_cast<size_t>(k) * d;
        for (uint32_t j = 0; j < d; ++j) o_p[j] += ok * prow[j];
    }

    std::vector<uint8_t> best_u(d, 7);
    double ip = 0.0, ynorm = 1.0;
    quantize_b4_exact_unit(o_p.data(), d, best_u.data(), ip, ynorm);
    if (!(ip > 0.0) || !std::isfinite(ip) || !std::isfinite(ynorm)) return false;

    double c_x = std::clamp(ip / ynorm, 1e-12, 1.0);
    double sx = rho / std::max(ip, 1e-30);
    double eta = rho * std::sqrt(std::max(0.0, 1.0 - c_x * c_x)) / c_x;

    // Higham FP64 orthogonal rotation bound: sqrt(d) * gamma_d^(64) <= 3.64e-12 for d <= 1024, dominated by 1e-11!
    constexpr double kEpsRot = 1e-11;
    if (!scalar_fp32) {
        uint16_t sh = f32_to_f16_scalar(static_cast<float>(sx));
        double sf = static_cast<double>(f16_to_f32_scalar(sh));
        double eta_req = eta + (std::fabs(sf - sx) * ynorm) / t_min_d + kEpsRot * rho / t_min_d;
        if (!std::isfinite(sx) || !std::isfinite(sf) || !std::isfinite(eta_req) || std::fabs(sx) > 65504.0 || eta_req > 65504.0) {
            return false;
        }
        out_s = sf;
        out_eta = static_cast<double>(f16_to_f32_scalar(f32_to_f16_round_up(eta_req)));
    } else {
        float sf = static_cast<float>(sx);
        double eta_req = eta + (std::fabs(static_cast<double>(sf) - sx) * ynorm) / t_min_d + kEpsRot * rho / t_min_d;
        if (!std::isfinite(sx) || !std::isfinite(sf) || !std::isfinite(eta_req)) return false;
        out_s = static_cast<double>(sf);
        out_eta = static_cast<double>(std::nextafter(static_cast<float>(eta_req), std::numeric_limits<float>::infinity()));
    }

    // Pack even in low nibble, odd in high nibble (matches b4_exact_dot_and_ynorm!)
    for (uint32_t b = 0; b < d / 2; ++b) {
        out_packed[b] = static_cast<uint8_t>((best_u[2 * b] & 0x0Fu) | ((best_u[2 * b + 1] & 0x0Fu) << 4));
    }
    return true;
}

// Full 1-bit Extended RaBitQ vector encoder (y_j in {-1, +1} or {-1/sqrt(d), +1/sqrt(d)}).
static inline bool encode_rabitq_b1_exact(
    const double* r_vec, const double* P_f64, uint32_t d,
    bool scalar_fp32, double t_min_d,
    double& out_s, double& out_eta, uint8_t* out_bits) {
    double rho2 = 0.0;
    for (uint32_t j = 0; j < d; ++j) rho2 += r_vec[j] * r_vec[j];
    double rho = std::sqrt(rho2);
    if (rho == 0.0) {
        out_s = 0.0;
        out_eta = 0.0;
        std::memset(out_bits, 0, d / 8);
        return true;
    }
    double inv_rho = 1.0 / rho;
    std::vector<double> o_p(d, 0.0);
    for (uint32_t k = 0; k < d; ++k) {
        double ok = r_vec[k] * inv_rho;
        const double* prow = P_f64 + static_cast<size_t>(k) * d;
        for (uint32_t j = 0; j < d; ++j) o_p[j] += ok * prow[j];
    }

    std::memset(out_bits, 0, d / 8);
    double ip = 0.0;
    for (uint32_t j = 0; j < d; ++j) {
        if (o_p[j] >= 0.0) {
            out_bits[j >> 3] |= static_cast<uint8_t>(1u << (j & 7u));
            ip += o_p[j];
        } else {
            ip -= o_p[j];
        }
    }
    if (!(ip > 0.0) || !std::isfinite(ip)) return false;
    double ynorm = std::sqrt(static_cast<double>(d));
    double c_x = std::clamp(ip / ynorm, 1e-12, 1.0);
    double sx = rho / std::max(ip, 1e-30);
    double eta = rho * std::sqrt(std::max(0.0, 1.0 - c_x * c_x)) / c_x;

    constexpr double kEpsRot = 1e-11;
    if (!scalar_fp32) {
        uint16_t sh = f32_to_f16_scalar(static_cast<float>(sx));
        double sf = static_cast<double>(f16_to_f32_scalar(sh));
        double eta_req = eta + (std::fabs(sf - sx) * ynorm) / t_min_d + kEpsRot * rho / t_min_d;
        if (!std::isfinite(sx) || !std::isfinite(sf) || !std::isfinite(eta_req) || std::fabs(sx) > 65504.0 || eta_req > 65504.0) {
            return false;
        }
        out_s = sf;
        out_eta = static_cast<double>(f16_to_f32_scalar(f32_to_f16_round_up(eta_req)));
    } else {
        float sf = static_cast<float>(sx);
        double eta_req = eta + (std::fabs(static_cast<double>(sf) - sx) * ynorm) / t_min_d + kEpsRot * rho / t_min_d;
        if (!std::isfinite(sx) || !std::isfinite(sf) || !std::isfinite(eta_req)) return false;
        out_s = static_cast<double>(sf);
        out_eta = static_cast<double>(std::nextafter(static_cast<float>(eta_req), std::numeric_limits<float>::infinity()));
    }
    return true;
}

} // namespace pm_certvec
