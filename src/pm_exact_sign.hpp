#pragma once
// Two-Phase Exact-Sign Certification (Higham FP64 Interval + Shewchuk Adaptive Expansion + Overflow-Free Exact BigInt Fallback)
// Guarantees 100% deterministic 0-FP and 0-boundary-FN in true real arithmetic R over stored FP16 vectors
// for the supported piecewise-linear rational algebra {WSUM, RELU_WSUM, MIN} (FP32 aux/weights, FP64 tau).
// Reference: J. R. Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates",
// Discrete & Computational Geometry 18(3):305-363, 1997; N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2002.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace pm_certvec {

// Non-overlapping Shewchuk floating-point expansion representing an exact real number as sum(e[i]).
// Fail-closed: if ANY non-finite value (NaN / +-Inf) or overflow occurs, `valid` becomes false and
// `sign()` returns kInvalidSign (-2) so threshold certification NEVER produces a false positive!
struct ExactExpansion {
    static constexpr int kInvalidSign = -2;
    std::vector<double> e;
    bool valid = true;

    ExactExpansion() { e.reserve(16); }
    explicit ExactExpansion(double x) {
        e.reserve(16);
        if (!std::isfinite(x)) { valid = false; return; }
        if (x != 0.0) e.push_back(x);
    }

    static inline void two_sum(double a, double b, double& x, double& y) noexcept {
        x = a + b;
        double bv = x - a;
        double av = x - bv;
        double br = b - bv;
        double ar = a - av;
        y = ar + br;
    }

    static inline void two_prod(double a, double b, double& x, double& y) noexcept {
        x = a * b;
        y = std::fma(a, b, -x);
    }

    inline void add_exact(double b) {
        if (!valid) return;
        if (!std::isfinite(b)) { valid = false; e.clear(); return; }
        if (b == 0.0) return;
        double q = b;
        size_t out_n = 0;
        for (size_t i = 0; i < e.size(); ++i) {
            double q_new, hh;
            two_sum(q, e[i], q_new, hh);
            if (!std::isfinite(q_new) || !std::isfinite(hh)) { valid = false; e.clear(); return; }
            q = q_new;
            if (hh != 0.0) e[out_n++] = hh;
        }
        if (q != 0.0) {
            if (out_n < e.size()) e[out_n++] = q;
            else { e.push_back(q); out_n = e.size(); }
        }
        e.resize(out_n);
    }

    inline void add_prod(double a, double b) {
        if (!valid) return;
        if (!std::isfinite(a) || !std::isfinite(b)) { valid = false; e.clear(); return; }
        if (a == 0.0 || b == 0.0) return;
        double p, err;
        two_prod(a, b, p, err);
        if (!std::isfinite(p) || !std::isfinite(err)) { valid = false; e.clear(); return; }
        add_exact(err);
        add_exact(p);
    }

    inline void add_expansion(const ExactExpansion& other) {
        if (!valid || !other.valid) { valid = false; e.clear(); return; }
        for (double v : other.e) add_exact(v);
    }

    inline void sub_expansion(const ExactExpansion& other) {
        if (!valid || !other.valid) { valid = false; e.clear(); return; }
        for (double v : other.e) add_exact(-v);
    }

    inline ExactExpansion scaled_by(double s) const {
        ExactExpansion res;
        if (!valid || !std::isfinite(s)) { res.valid = false; return res; }
        if (s == 0.0) return res;
        for (double v : e) res.add_prod(v, s);
        return res;
    }

    // Exact sign in R: -1 (<0), 0 (==0), +1 (>0), or kInvalidSign (-2) if overflow/non-finite occurred.
    inline int sign() const noexcept {
        if (!valid) return kInvalidSign;
        if (e.empty()) return 0;
        std::vector<double> h = e;
        double q = h.back();
        if (!std::isfinite(q)) return kInvalidSign;
        int bottom = static_cast<int>(h.size()) - 1;
        for (int i = bottom - 1; i >= 0; --i) {
            double q_new, hh;
            two_sum(q, h[static_cast<size_t>(i)], q_new, hh);
            if (!std::isfinite(q_new) || !std::isfinite(hh)) return kInvalidSign;
            if (hh != 0.0) {
                h[static_cast<size_t>(bottom)] = q_new;
                --bottom;
                q = hh;
            } else {
                q = q_new;
            }
        }
        h[static_cast<size_t>(bottom)] = q;
        int top = 0;
        for (int i = bottom + 1; i < static_cast<int>(h.size()); ++i) {
            double q_new, hh;
            two_sum(h[static_cast<size_t>(i)], q, q_new, hh);
            if (!std::isfinite(q_new) || !std::isfinite(hh)) return kInvalidSign;
            if (hh != 0.0) h[static_cast<size_t>(top++)] = hh;
            q = q_new;
        }
        if (q != 0.0) h[static_cast<size_t>(top++)] = q;
        for (int i = top - 1; i >= 0; --i) {
            double v = h[static_cast<size_t>(i)];
            if (!std::isfinite(v)) return kInvalidSign;
            if (v > 0.0) return 1;
            if (v < 0.0) return -1;
        }
        return 0;
    }

    inline double approx_f64() const noexcept {
        if (!valid) return std::numeric_limits<double>::quiet_NaN();
        double s = 0.0;
        for (double v : e) s += v;
        return s;
    }
};

// Arbitrary-precision signed integer (base 2^32) for 100% overflow-free exact dyadic-rational fallback
// whenever multi-slot AVG/Top-r Mean denominators exceed 2^50 OR IEEE-754 exponent range overflows.
struct ExactBigInt {
    int sign = 0; // -1, 0, +1
    std::vector<uint32_t> limbs; // little-endian base 2^32

    static ExactBigInt from_u64(uint64_t v, int s = 1) {
        ExactBigInt r;
        if (v == 0) return r;
        r.sign = s;
        r.limbs.push_back(static_cast<uint32_t>(v & 0xFFFFFFFFULL));
        uint32_t hi = static_cast<uint32_t>(v >> 32);
        if (hi) r.limbs.push_back(hi);
        return r;
    }

    void trim() {
        while (!limbs.empty() && limbs.back() == 0) limbs.pop_back();
        if (limbs.empty()) sign = 0;
    }

    static int cmp_abs(const ExactBigInt& a, const ExactBigInt& b) {
        if (a.limbs.size() != b.limbs.size()) return (a.limbs.size() < b.limbs.size()) ? -1 : 1;
        for (int i = static_cast<int>(a.limbs.size()) - 1; i >= 0; --i) {
            if (a.limbs[i] != b.limbs[i]) return (a.limbs[i] < b.limbs[i]) ? -1 : 1;
        }
        return 0;
    }

    static ExactBigInt add_abs(const ExactBigInt& a, const ExactBigInt& b) {
        ExactBigInt r;
        size_t n = std::max(a.limbs.size(), b.limbs.size());
        r.limbs.resize(n, 0);
        uint64_t carry = 0;
        for (size_t i = 0; i < n; ++i) {
            uint64_t av = (i < a.limbs.size()) ? a.limbs[i] : 0;
            uint64_t bv = (i < b.limbs.size()) ? b.limbs[i] : 0;
            uint64_t s = av + bv + carry;
            r.limbs[i] = static_cast<uint32_t>(s & 0xFFFFFFFFULL);
            carry = s >> 32;
        }
        if (carry) r.limbs.push_back(static_cast<uint32_t>(carry));
        r.sign = r.limbs.empty() ? 0 : 1;
        return r;
    }

    static ExactBigInt sub_abs(const ExactBigInt& a, const ExactBigInt& b) { // requires |a| >= |b|
        ExactBigInt r;
        r.limbs.resize(a.limbs.size(), 0);
        int64_t borrow = 0;
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            int64_t av = static_cast<int64_t>(a.limbs[i]);
            int64_t bv = (i < b.limbs.size()) ? static_cast<int64_t>(b.limbs[i]) : 0;
            int64_t diff = av - bv - borrow;
            if (diff < 0) { diff += (1LL << 32); borrow = 1; }
            else borrow = 0;
            r.limbs[i] = static_cast<uint32_t>(diff);
        }
        r.sign = 1;
        r.trim();
        return r;
    }

    static ExactBigInt add(const ExactBigInt& a, const ExactBigInt& b) {
        if (a.sign == 0) return b;
        if (b.sign == 0) return a;
        if (a.sign == b.sign) {
            ExactBigInt r = add_abs(a, b);
            r.sign = a.sign;
            return r;
        }
        int c = cmp_abs(a, b);
        if (c == 0) return ExactBigInt{};
        if (c > 0) { ExactBigInt r = sub_abs(a, b); r.sign = a.sign; return r; }
        ExactBigInt r = sub_abs(b, a); r.sign = b.sign; return r;
    }

    static ExactBigInt mul_u64(const ExactBigInt& a, uint64_t m) {
        if (a.sign == 0 || m == 0) return ExactBigInt{};
        ExactBigInt r;
        uint32_t m_lo = static_cast<uint32_t>(m & 0xFFFFFFFFULL);
        uint32_t m_hi = static_cast<uint32_t>(m >> 32);
        r.limbs.assign(a.limbs.size() + 2, 0);
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            uint64_t p0 = static_cast<uint64_t>(a.limbs[i]) * m_lo;
            uint64_t p1 = static_cast<uint64_t>(a.limbs[i]) * m_hi;
            uint64_t s0 = static_cast<uint64_t>(r.limbs[i]) + (p0 & 0xFFFFFFFFULL);
            r.limbs[i] = static_cast<uint32_t>(s0 & 0xFFFFFFFFULL);
            uint64_t c1 = (s0 >> 32) + (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + r.limbs[i + 1];
            r.limbs[i + 1] = static_cast<uint32_t>(c1 & 0xFFFFFFFFULL);
            uint64_t c2 = (c1 >> 32) + (p1 >> 32) + r.limbs[i + 2];
            r.limbs[i + 2] = static_cast<uint32_t>(c2 & 0xFFFFFFFFULL);
            size_t k = i + 3;
            uint64_t carry = c2 >> 32;
            while (carry) {
                if (k >= r.limbs.size()) r.limbs.push_back(0);
                uint64_t sk = static_cast<uint64_t>(r.limbs[k]) + carry;
                r.limbs[k] = static_cast<uint32_t>(sk & 0xFFFFFFFFULL);
                carry = sk >> 32;
                ++k;
            }
        }
        r.sign = a.sign;
        r.trim();
        return r;
    }

    static ExactBigInt mul(const ExactBigInt& a, const ExactBigInt& b) {
        if (a.sign == 0 || b.sign == 0) return ExactBigInt{};
        ExactBigInt r;
        r.limbs.assign(a.limbs.size() + b.limbs.size(), 0);
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            uint64_t carry = 0;
            for (size_t j = 0; j < b.limbs.size(); ++j) {
                uint64_t cur = static_cast<uint64_t>(r.limbs[i + j])
                             + static_cast<uint64_t>(a.limbs[i]) * b.limbs[j] + carry;
                r.limbs[i + j] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                carry = cur >> 32;
            }
            if (carry) r.limbs[i + b.limbs.size()] += static_cast<uint32_t>(carry);
        }
        r.sign = a.sign * b.sign;
        r.trim();
        return r;
    }

    void shl_bits(uint32_t bits) {
        if (sign == 0 || bits == 0) return;
        uint32_t w = bits >> 5;
        uint32_t b = bits & 31u;
        if (b != 0) {
            uint32_t carry = 0;
            for (size_t i = 0; i < limbs.size(); ++i) {
                uint64_t v = (static_cast<uint64_t>(limbs[i]) << b) | carry;
                limbs[i] = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
                carry = static_cast<uint32_t>(v >> 32);
            }
            if (carry) limbs.push_back(carry);
        }
        if (w != 0) limbs.insert(limbs.begin(), w, 0u);
    }
};

// Exact dyadic value = mant * 2^exp2 (100% lossless for any finite IEEE-754 double or ExactExpansion)
struct ExactDyadic {
    ExactBigInt mant;
    int32_t     exp2 = 0;

    static ExactDyadic from_double(double x) {
        ExactDyadic r;
        if (x == 0.0 || !std::isfinite(x)) return r;
        uint64_t bits = 0;
        std::memcpy(&bits, &x, 8);
        int s = (bits >> 63) ? -1 : 1;
        int32_t bexp = static_cast<int32_t>((bits >> 52) & 0x7FFu);
        uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
        if (bexp == 0) {
            // Subnormal: frac * 2^(-1074)
            r.mant = ExactBigInt::from_u64(frac, s);
            r.exp2 = -1074;
        } else {
            // Normal: (2^52 + frac) * 2^(bexp - 1023 - 52)
            r.mant = ExactBigInt::from_u64((1ULL << 52) | frac, s);
            r.exp2 = bexp - 1075;
        }
        return r;
    }

    static ExactDyadic add(const ExactDyadic& a, const ExactDyadic& b) {
        if (a.mant.sign == 0) return b;
        if (b.mant.sign == 0) return a;
        if (a.exp2 == b.exp2) {
            return {ExactBigInt::add(a.mant, b.mant), a.exp2};
        }
        if (a.exp2 > b.exp2) {
            ExactBigInt am = a.mant;
            am.shl_bits(static_cast<uint32_t>(a.exp2 - b.exp2));
            return {ExactBigInt::add(am, b.mant), b.exp2};
        } else {
            ExactBigInt bm = b.mant;
            bm.shl_bits(static_cast<uint32_t>(b.exp2 - a.exp2));
            return {ExactBigInt::add(a.mant, bm), a.exp2};
        }
    }

    static ExactDyadic mul(const ExactDyadic& a, const ExactDyadic& b) {
        if (a.mant.sign == 0 || b.mant.sign == 0) return ExactDyadic{};
        return {ExactBigInt::mul(a.mant, b.mant), a.exp2 + b.exp2};
    }

    static ExactDyadic from_expansion(const ExactExpansion& ex) {
        ExactDyadic acc;
        for (double v : ex.e) acc = add(acc, from_double(v));
        return acc;
    }
};

// Exact comparison of two expansions in R: returns -1 (a < b), 0 (a == b), +1 (a > b)
// Falls back seamlessly to ExactDyadic if Shewchuk expansion encounters exponent overflow.
static inline int exact_cmp(const ExactExpansion& a, const ExactExpansion& b) {
    if (!a.valid || !b.valid) return ExactExpansion::kInvalidSign;
    ExactExpansion diff = a;
    diff.sub_expansion(b);
    int s = diff.sign();
    if (s != ExactExpansion::kInvalidSign) return s;
    ExactDyadic da = ExactDyadic::from_expansion(a);
    ExactDyadic db = ExactDyadic::from_expansion(b);
    db.mant.sign = -db.mant.sign;
    return ExactDyadic::add(da, db).mant.sign;
}

template <typename F16ToF32Fn>
static inline ExactExpansion exact_dot_f32_f16_expansion(
    const float* q, const uint16_t* x_f16, uint32_t d, F16ToF32Fn f16_to_f32) {
    ExactExpansion acc;
    for (uint32_t j = 0; j < d; ++j) {
        double qd = static_cast<double>(q[j]);
        double xd = static_cast<double>(f16_to_f32(x_f16[j]));
        if (!std::isfinite(qd) || !std::isfinite(xd)) { acc.valid = false; return acc; }
        acc.add_exact(qd * xd); // 24b + 11b = 35b <= 53b => exact product!
    }
    return acc;
}

template <typename F16ToF32Fn>
static inline double dot_f32_f16_f64_with_abs(
    const float* q, const uint16_t* x_f16, uint32_t d, F16ToF32Fn f16_to_f32, double& out_abs_sum) noexcept {
    double s = 0.0;
    double a = 0.0;
    for (uint32_t j = 0; j < d; ++j) {
        double prod = static_cast<double>(q[j]) * static_cast<double>(f16_to_f32(x_f16[j]));
        s += prod;
        a += std::fabs(prod);
    }
    out_abs_sum = a;
    return s;
}

static inline double higham_gamma64(uint32_t n) noexcept {
    constexpr double kU64 = 1.1102230246251565e-16; // 2^-53
    double nu = static_cast<double>(n) * kU64;
    return nu / (1.0 - nu);
}

struct ExactRationalSlot {
    ExactExpansion num;
    uint64_t       denom = 1;
    bool           is_neg_inf = false;
};

static inline int exact_cmp_rat(const ExactRationalSlot& a, const ExactRationalSlot& b) {
    if (a.is_neg_inf && b.is_neg_inf) return 0;
    if (a.is_neg_inf) return -1;
    if (b.is_neg_inf) return 1;
    if (!a.num.valid || !b.num.valid) return ExactExpansion::kInvalidSign;
    if (a.denom == b.denom) return exact_cmp(a.num, b.num);
    ExactExpansion lhs = a.num.scaled_by(static_cast<double>(b.denom));
    ExactExpansion rhs = b.num.scaled_by(static_cast<double>(a.denom));
    int c = exact_cmp(lhs, rhs);
    if (c != ExactExpansion::kInvalidSign) return c;
    ExactDyadic dl = ExactDyadic::from_expansion(a.num);
    dl.mant = ExactBigInt::mul_u64(dl.mant, b.denom);
    ExactDyadic dr = ExactDyadic::from_expansion(b.num);
    dr.mant = ExactBigInt::mul_u64(dr.mant, a.denom);
    dr.mant.sign = -dr.mant.sign;
    return ExactDyadic::add(dl, dr).mant.sign;
}

static inline ExactRationalSlot exact_reduce_slot(
    const std::vector<ExactExpansion>& chunk_dots, int set_op, uint32_t r_val, bool neg_inf_sentinel) {
    ExactRationalSlot out{};
    uint32_t m = static_cast<uint32_t>(chunk_dots.size());
    if (m == 0) {
        out.is_neg_inf = neg_inf_sentinel;
        out.denom = 1;
        return out;
    }
    if (set_op == 3 /* PM_OP_AVG */) {
        for (uint32_t i = 0; i < m; ++i) out.num.add_expansion(chunk_dots[i]);
        out.denom = m;
        return out;
    }
    if (set_op == 0 /* PM_OP_MAX */ || r_val <= 1) {
        uint32_t best_idx = 0;
        for (uint32_t i = 1; i < m; ++i) {
            if (exact_cmp(chunk_dots[i], chunk_dots[best_idx]) > 0) best_idx = i;
        }
        out.num = chunk_dots[best_idx];
        out.denom = 1;
        return out;
    }
    uint32_t take = std::min(r_val, m);
    std::vector<uint32_t> idx(m);
    std::iota(idx.begin(), idx.end(), 0u);
    std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
        int c = exact_cmp(chunk_dots[a], chunk_dots[b]);
        return (c != 0) ? (c > 0) : (a < b);
    });
    for (uint32_t i = 0; i < take; ++i) out.num.add_expansion(chunk_dots[idx[i]]);
    out.denom = (set_op == 2 /* PM_OP_TOP_R_MEAN */) ? take : 1;
    return out;
}

// 100% overflow-free arbitrary-precision dyadic rational evaluation of sign(S(Q, r) - tau) in R!
static inline int exact_eval_phi_minus_tau_bigint_sign(
    int agg_kind, double w0, double aux_val,
    const std::vector<double>& weights, const std::vector<double>& relu_taus,
    const std::vector<ExactRationalSlot>& slot_vals, double tau) {
    // Compute exact BigInt product of distinct denominators (never overflows regardless of L!)
    std::vector<uint64_t> distinct_d;
    for (const auto& sv : slot_vals) {
        uint64_t di = std::max<uint64_t>(1, sv.denom);
        if (di > 1 && std::find(distinct_d.begin(), distinct_d.end(), di) == distinct_d.end()) {
            distinct_d.push_back(di);
        }
    }
    ExactBigInt D_big = ExactBigInt::from_u64(1, 1);
    for (uint64_t di : distinct_d) D_big = ExactBigInt::mul_u64(D_big, di);

    // Base term: D * (w0 * aux_val - tau)
    ExactDyadic base = ExactDyadic::mul(ExactDyadic::from_double(w0), ExactDyadic::from_double(aux_val));
    ExactDyadic neg_tau = ExactDyadic::from_double(-tau);
    base = ExactDyadic::add(base, neg_tau);
    ExactDyadic total{ExactBigInt::mul(base.mant, D_big), base.exp2};

    for (size_t i = 0; i < slot_vals.size(); ++i) {
        uint64_t di = std::max<uint64_t>(1, slot_vals[i].denom);
        ExactDyadic num_d = ExactDyadic::from_expansion(slot_vals[i].num);
        if (agg_kind == 1 /* PM_AGG_RELU_WSUM */) {
            ExactDyadic shift = ExactDyadic::from_double(-relu_taus[i]);
            shift.mant = ExactBigInt::mul_u64(shift.mant, di);
            num_d = ExactDyadic::add(num_d, shift);
            if (num_d.mant.sign <= 0) continue;
        }
        // Multiply by weight[i] * (D_big / di) = weight[i] * prod_{d != di} d
        ExactDyadic wterm = ExactDyadic::mul(num_d, ExactDyadic::from_double(weights[i]));
        ExactBigInt mult = ExactBigInt::from_u64(1, 1);
        for (uint64_t dj : distinct_d) {
            if (dj != di) mult = ExactBigInt::mul_u64(mult, dj);
        }
        wterm.mant = ExactBigInt::mul(wterm.mant, mult);
        total = ExactDyadic::add(total, wterm);
    }
    return total.mant.sign;
}

// Exact real-number predicate: returns true iff exact S(Q, r) >= tau in R!
// Supports PM_AGG_WSUM (0), PM_AGG_RELU_WSUM (1), PM_AGG_MIN (2) with zero overflow / NaN FP risk.
static inline bool exact_eval_phi_ge_tau(
    int agg_kind, double w0, double aux_val,
    const std::vector<double>& weights, const std::vector<double>& relu_taus,
    const std::vector<ExactRationalSlot>& slot_vals, double tau) {
    if (std::isnan(tau) || !std::isfinite(w0) || !std::isfinite(aux_val)) return false;
    if (!std::isfinite(tau)) return (tau < 0.0); // -Inf => true, +Inf => false
    for (size_t i = 0; i < slot_vals.size(); ++i) {
        if (!std::isfinite(weights[i]) || (agg_kind == 1 && !std::isfinite(relu_taus[i]))) return false;
        if (!slot_vals[i].is_neg_inf && !slot_vals[i].num.valid) return false;
    }
    if (agg_kind == 2 /* PM_AGG_MIN */) {
        if (slot_vals.empty()) return 0.0 >= tau;
        for (size_t i = 0; i < slot_vals.size(); ++i) {
            if (slot_vals[i].is_neg_inf) return false;
            ExactExpansion lhs = slot_vals[i].num.scaled_by(weights[i]);
            ExactExpansion rhs;
            rhs.add_prod(static_cast<double>(slot_vals[i].denom), tau);
            int cmp = exact_cmp(lhs, rhs);
            if (cmp == ExactExpansion::kInvalidSign) {
                // Exact dyadic fallback for extreme tau * denom overflow
                ExactDyadic dl = ExactDyadic::mul(ExactDyadic::from_expansion(slot_vals[i].num), ExactDyadic::from_double(weights[i]));
                ExactDyadic dr = ExactDyadic::from_double(-tau);
                dr.mant = ExactBigInt::mul_u64(dr.mant, std::max<uint64_t>(1, slot_vals[i].denom));
                cmp = ExactDyadic::add(dl, dr).mant.sign;
            }
            if (cmp < 0) return false;
        }
        return true;
    }

    uint64_t D = 1;
    bool lcm_ok = true;
    for (size_t i = 0; i < slot_vals.size(); ++i) {
        if (slot_vals[i].is_neg_inf) return false;
        uint64_t di = std::max<uint64_t>(1, slot_vals[i].denom);
        uint64_t g = std::gcd(D, di);
        if (D / g > (1ULL << 50) / di) { lcm_ok = false; break; }
        D = (D / g) * di;
    }
    if (!lcm_ok) {
        return exact_eval_phi_minus_tau_bigint_sign(agg_kind, w0, aux_val, weights, relu_taus, slot_vals, tau) >= 0;
    }

    ExactExpansion diff;
    double Dd = static_cast<double>(D);
    ExactExpansion base;
    base.add_prod(w0, aux_val);
    base.add_exact(-tau);
    diff.add_expansion(base.scaled_by(Dd));

    for (size_t i = 0; i < slot_vals.size(); ++i) {
        uint64_t di = std::max<uint64_t>(1, slot_vals[i].denom);
        double mult = static_cast<double>(D / di);
        ExactExpansion term = slot_vals[i].num;
        if (agg_kind == 1 /* PM_AGG_RELU_WSUM */) {
            ExactExpansion shift;
            shift.add_prod(static_cast<double>(di), relu_taus[i]);
            term.sub_expansion(shift);
            int ts = term.sign();
            if (ts == ExactExpansion::kInvalidSign) {
                return exact_eval_phi_minus_tau_bigint_sign(agg_kind, w0, aux_val, weights, relu_taus, slot_vals, tau) >= 0;
            }
            if (ts <= 0) continue;
        }
        diff.add_expansion(term.scaled_by(weights[i]).scaled_by(mult));
    }
    int s = diff.sign();
    if (s == ExactExpansion::kInvalidSign) {
        return exact_eval_phi_minus_tau_bigint_sign(agg_kind, w0, aux_val, weights, relu_taus, slot_vals, tau) >= 0;
    }
    return s >= 0;
}

// Exact pairwise real-number comparison of two entities S(Q, a) vs S(Q, b) for Q-TopK near-ties!
// Returns +1 if S(Q, a) > S(Q, b), -1 if S(Q, a) < S(Q, b), 0 if identical in R.
static inline int exact_eval_phi_cmp_pair(
    int agg_kind, double w0, double aux_a, double aux_b,
    const std::vector<double>& weights, const std::vector<double>& relu_taus,
    const std::vector<ExactRationalSlot>& slots_a,
    const std::vector<ExactRationalSlot>& slots_b) {
    if (agg_kind == 2 /* PM_AGG_MIN */) {
        if (slots_a.empty()) return 0;
        // Find exact minimum slot of a and b
        auto exact_min_rat = [&](const std::vector<ExactRationalSlot>& sv) -> ExactRationalSlot {
            ExactRationalSlot best{};
            best.is_neg_inf = false;
            bool init = false;
            for (size_t i = 0; i < sv.size(); ++i) {
                if (sv[i].is_neg_inf) { best.is_neg_inf = true; return best; }
                ExactRationalSlot wv{sv[i].num.scaled_by(weights[i]), sv[i].denom, false};
                if (!init || exact_cmp_rat(wv, best) < 0) { best = wv; init = true; }
            }
            return best;
        };
        return exact_cmp_rat(exact_min_rat(slots_a), exact_min_rat(slots_b));
    }
    // Evaluate S(Q, a) - S(Q, b) via ExactDyadic (zero overflow!)
    std::vector<uint64_t> distinct_d;
    auto collect_d = [&](const std::vector<ExactRationalSlot>& sv) {
        for (const auto& s : sv) {
            uint64_t di = std::max<uint64_t>(1, s.denom);
            if (di > 1 && std::find(distinct_d.begin(), distinct_d.end(), di) == distinct_d.end()) distinct_d.push_back(di);
        }
    };
    collect_d(slots_a);
    collect_d(slots_b);
    ExactBigInt D_big = ExactBigInt::from_u64(1, 1);
    for (uint64_t di : distinct_d) D_big = ExactBigInt::mul_u64(D_big, di);

    auto eval_scaled = [&](double aux_v, const std::vector<ExactRationalSlot>& sv) -> ExactDyadic {
        ExactDyadic base = ExactDyadic::mul(ExactDyadic::from_double(w0), ExactDyadic::from_double(aux_v));
        ExactDyadic tot{ExactBigInt::mul(base.mant, D_big), base.exp2};
        for (size_t i = 0; i < sv.size(); ++i) {
            uint64_t di = std::max<uint64_t>(1, sv[i].denom);
            ExactDyadic num_d = ExactDyadic::from_expansion(sv[i].num);
            if (agg_kind == 1 /* PM_AGG_RELU_WSUM */) {
                ExactDyadic shift = ExactDyadic::from_double(-relu_taus[i]);
                shift.mant = ExactBigInt::mul_u64(shift.mant, di);
                num_d = ExactDyadic::add(num_d, shift);
                if (num_d.mant.sign <= 0) continue;
            }
            ExactDyadic wterm = ExactDyadic::mul(num_d, ExactDyadic::from_double(weights[i]));
            ExactBigInt mult = ExactBigInt::from_u64(1, 1);
            for (uint64_t dj : distinct_d) if (dj != di) mult = ExactBigInt::mul_u64(mult, dj);
            wterm.mant = ExactBigInt::mul(wterm.mant, mult);
            tot = ExactDyadic::add(tot, wterm);
        }
        return tot;
    };
    ExactDyadic da = eval_scaled(aux_a, slots_a);
    ExactDyadic db = eval_scaled(aux_b, slots_b);
    db.mant.sign = -db.mant.sign;
    return ExactDyadic::add(da, db).mant.sign;
}

} // namespace pm_certvec
