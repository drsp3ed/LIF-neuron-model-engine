#include "brain.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <chrono>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FLYBRAIN_NO_NEON) && !defined(FLYBRAIN_DOUBLE)
#include <arm_neon.h>
#define FB_NEON 1
#endif
#if defined(_MSC_VER)
#include <intrin.h>
static inline int fb_ctz(unsigned x) { unsigned long b; _BitScanForward(&b, x); return static_cast<int>(b); }
#else
static inline int fb_ctz(unsigned x) { return __builtin_ctz(x); }
#endif
// Ask the CPU to fetch memory that is needed a little later. Only a hint: it
// never changes a result.
#if defined(__GNUC__) || defined(__clang__)
#define FB_PREFETCH(p) __builtin_prefetch(p, 1)
#elif defined(_M_X64)
#define FB_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#else
#define FB_PREFETCH(p) ((void)0)
#endif

namespace flybrain {

static constexpr int64_t NEVER = std::numeric_limits<int64_t>::min() / 4;
// Spike delivery jumps around in memory; look this many targets ahead.
static constexpr int64_t AHEAD = 16;

// Update kernel: exact linear step for non-refractory slots, plain loops over
// restrict pointers so the compiler can vectorise them.
#if defined(_MSC_VER)
#define FB_RESTRICT __restrict
#else
#define FB_RESTRICT __restrict__
#endif
template <bool SNAP>
static void update_kernel(Real* FB_RESTRICT av, Real* FB_RESTRICT ag, const int32_t* FB_RESTRICT aru,
                          int32_t lo, int32_t hi, int32_t t, Real v0, Real A, Real B, Real G,
                          Real eps, Real veps_rest) {
    int32_t k = lo;
#if defined(__AVX2__) && !defined(FLYBRAIN_DOUBLE)
    // AVX2, 8 neurons at a time; same operations in the same order as the
    // scalar loop below (no FMA), so results are bit-identical.
    const __m256 vv0 = _mm256_set1_ps(v0), vA = _mm256_set1_ps(A), vB = _mm256_set1_ps(B), vG = _mm256_set1_ps(G);
    const __m256 veps = _mm256_set1_ps(eps), vrest = _mm256_set1_ps(veps_rest), zero = _mm256_setzero_ps();
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i vt = _mm256_set1_epi32(t);
    for (; k + 8 <= hi; k += 8) {
        const __m256 vi = _mm256_loadu_ps(av + k), gi = _mm256_loadu_ps(ag + k);
        __m256 vn = _mm256_add_ps(_mm256_add_ps(vv0, _mm256_mul_ps(_mm256_sub_ps(vi, vv0), vA)), _mm256_mul_ps(gi, vB));
        __m256 gn = _mm256_mul_ps(gi, vG);
        if (SNAP) {
            const __m256 gsmall = _mm256_cmp_ps(_mm256_and_ps(gn, absmask), veps, _CMP_LT_OQ);
            gn = _mm256_blendv_ps(gn, zero, gsmall);
            const __m256 vsmall = _mm256_and_ps(_mm256_cmp_ps(gn, zero, _CMP_EQ_OQ),
                                                _mm256_cmp_ps(_mm256_and_ps(_mm256_sub_ps(vn, vv0), absmask), vrest, _CMP_LT_OQ));
            vn = _mm256_blendv_ps(vn, vv0, vsmall);
        }
        // refractory: aru > t
        const __m256 refr = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(aru + k)), vt));
        _mm256_storeu_ps(av + k, _mm256_blendv_ps(vn, vi, refr));
        _mm256_storeu_ps(ag + k, _mm256_blendv_ps(gn, gi, refr));
    }
#elif defined(FB_NEON)
    // The same for ARM, 4 neurons at a time. GCC does not vectorise the scalar
    // loop below by itself ("control flow in loop"). vcaltq(a, b): |a| < |b|.
    const float32x4_t vv0 = vdupq_n_f32(v0), vA = vdupq_n_f32(A), vB = vdupq_n_f32(B), vG = vdupq_n_f32(G);
    const float32x4_t veps = vdupq_n_f32(eps), vrest = vdupq_n_f32(veps_rest);
    const int32x4_t vt = vdupq_n_s32(t);
    for (; k + 4 <= hi; k += 4) {
        const float32x4_t vi = vld1q_f32(av + k), gi = vld1q_f32(ag + k);
        float32x4_t vn = vaddq_f32(vaddq_f32(vv0, vmulq_f32(vsubq_f32(vi, vv0), vA)), vmulq_f32(gi, vB));
        float32x4_t gn = vmulq_f32(gi, vG);
        if (SNAP) {
            const uint32x4_t gsmall = vcaltq_f32(gn, veps);
            gn = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(gn), gsmall));
            const uint32x4_t vsmall = vandq_u32(vceqzq_f32(gn), vcaltq_f32(vsubq_f32(vn, vv0), vrest));
            vn = vbslq_f32(vsmall, vv0, vn);
        }
        // refractory: aru > t
        const uint32x4_t refr = vcgtq_s32(vld1q_s32(aru + k), vt);
        vst1q_f32(av + k, vbslq_f32(refr, vi, vn));
        vst1q_f32(ag + k, vbslq_f32(refr, gi, gn));
    }
#endif
    for (; k < hi; ++k) {
        const Real vi = av[k], gi = ag[k];
        Real vn = v0 + (vi - v0) * A + gi * B;
        Real gn = gi * G;
        if (SNAP) {
            gn = std::abs(gn) < eps ? Real(0) : gn;
            vn = (gn == Real(0) && std::abs(vn - v0) < veps_rest) ? v0 : vn;
        }
        const bool nr = t >= aru[k];
        av[k] = nr ? vn : vi;
        ag[k] = nr ? gn : gi;
    }
}

int64_t to_steps(double ms, double dt) {
    // Brian2: timestep(t, dt) = int64((t + 1e-3*dt) / dt)
    return static_cast<int64_t>((ms + 1e-3 * dt) / dt);
}

template <typename T>
static void read_into(std::ifstream& f, std::vector<T>& v, size_t count) {
    v.resize(count);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!f) throw std::runtime_error("network file is truncated");
}

Brain::Brain(const std::string& path, const Params& p, uint64_t seed, int threads)
    : p_(p), rng_(seed) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open network file: " + path);
    char magic[4];
    uint32_t version = 0;
    int64_t n = 0, m = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&version), 4);
    f.read(reinterpret_cast<char*>(&n), 8);
    f.read(reinterpret_cast<char*>(&m), 8);
    if (!f || std::memcmp(magic, "FLYB", 4) != 0) throw std::runtime_error("not a FlyDog network file: " + path);
    if (version != 1) throw std::runtime_error("unsupported network file version");
    if (n <= 0 || m < 0 || n > std::numeric_limits<int32_t>::max()) throw std::runtime_error("bad network size");
    read_into(f, ids_, static_cast<size_t>(n));
    read_into(f, indptr_, static_cast<size_t>(n + 1));
    read_into(f, indices_, static_cast<size_t>(m));
    std::vector<float> wf;
    read_into(f, wf, static_cast<size_t>(m));
    n_ = n;
    w_.resize(m);
    for (int64_t i = 0; i < m; ++i) w_[i] = static_cast<Real>(static_cast<double>(wf[i]) * p_.w_syn);
    init(threads);
}

Brain::Brain(std::vector<int64_t> ids, std::vector<int64_t> indptr, std::vector<int32_t> indices,
             std::vector<float> weights, const Params& p, uint64_t seed, int threads)
    : p_(p), ids_(std::move(ids)), indptr_(std::move(indptr)), indices_(std::move(indices)), rng_(seed) {
    n_ = static_cast<int64_t>(ids_.size());
    if (static_cast<int64_t>(indptr_.size()) != n_ + 1 || indices_.size() != weights.size() ||
        indptr_.back() != static_cast<int64_t>(indices_.size()))
        throw std::runtime_error("inconsistent CSR arrays");
    w_.resize(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) w_[i] = static_cast<Real>(static_cast<double>(weights[i]) * p_.w_syn);
    init(threads);
}

void Brain::init(int threads) {
    for (int64_t i = 0; i < n_; ++i)
        if (indptr_[i] > indptr_[i + 1]) throw std::runtime_error("indptr not monotone");
    for (int32_t j : indices_)
        if (j < 0 || j >= n_) throw std::runtime_error("connection index out of range");

    threads_ = threads < 1 ? 1 : threads;
    const double dt = p_.dt;
    A_ = static_cast<Real>(std::exp(-dt / p_.t_mbr));
    G_ = static_cast<Real>(std::exp(-dt / p_.tau));
    B_ = static_cast<Real>(p_.tau / (p_.tau - p_.t_mbr) * (std::exp(-dt / p_.tau) - std::exp(-dt / p_.t_mbr)));
    v0_ = static_cast<Real>(p_.v_0);
    vth_ = static_cast<Real>(p_.v_th);
    vrst_ = static_cast<Real>(p_.v_rst);
    poi_w_ = static_cast<Real>(p_.w_syn * p_.f_poi);

    // Rounding stops the decay of v short of rest: a step moves v by
    // (1 - A) * distance, and once that is under half the spacing between
    // neighbouring Real numbers at v_0, v stops changing. That happens at
    // spacing / 2 / (1 - A): 3.8e-4 mV in float32. Snap from twice that far,
    // or neurons would never get back to rest (ISSUE_LOG.md, issue 1).
    const double spacing = static_cast<double>(std::nextafter(std::abs(v0_), std::numeric_limits<Real>::infinity())) -
                           static_cast<double>(std::abs(v0_));
    v_snap_ = static_cast<Real>(std::max(p_.snap_eps, spacing / (1.0 - std::exp(-dt / p_.t_mbr))));

    // Brian2 rounds the delay to the nearest step.
    delay_steps_ = static_cast<int>(std::llround(p_.t_dly / dt));
    n_slots_ = delay_steps_ + 1;
    buf_.assign(n_slots_, std::vector<Real>(n_, Real(0)));
    touched_.assign(n_slots_, {});
    mark_.assign(n_slots_, std::vector<uint8_t>(n_, 0));

    ref_until_.assign(n_, NEVER);
    rfc_steps_.assign(n_, static_cast<int32_t>(to_steps(p_.t_rfc, dt)));
    silenced_.assign(n_, 0);
    poi_slot_.assign(n_, -1);
    counts_.assign(n_, 0);
    slot_.assign(n_, -1);
    aidx_.assign(n_, 0);
    av_.assign(n_, v0_);
    ag_.assign(n_, Real(0));
    aru_.assign(n_, 0);
    base_ = 0;
    na_ = 0;
    removed_.clear();
    removed_.reserve(n_);
    spikes_now_.reserve(n_);
    step_ = 0;
}

void Brain::set_input_rates(const std::vector<int32_t>& idx, const std::vector<double>& hz) {
    if (idx.size() != hz.size()) throw std::invalid_argument("indices and rates differ in length");
    for (size_t k = 0; k < idx.size(); ++k) {
        int32_t i = idx[k];
        if (i < 0 || i >= n_) throw std::out_of_range("neuron index out of range");
        if (hz[k] < 0) throw std::invalid_argument("negative rate");
        double prob = hz[k] * p_.dt * 1e-3;
        if (poi_slot_[i] < 0) {
            poi_slot_[i] = static_cast<int32_t>(poi_idx_.size());
            poi_idx_.push_back(i);
            poi_p_.push_back(prob);
            rfc_steps_[i] = 0;  // model.py poi(): no refractory period for Poisson targets
        } else {
            poi_p_[poi_slot_[i]] = prob;
        }
    }
}

void Brain::clear_inputs() {
    const int32_t rfc = static_cast<int32_t>(to_steps(p_.t_rfc, p_.dt));
    for (int32_t i : poi_idx_) { poi_slot_[i] = -1; rfc_steps_[i] = rfc; }
    poi_idx_.clear();
    poi_p_.clear();
}

void Brain::silence(const std::vector<int32_t>& idx, bool on) {
    for (int32_t i : idx) {
        if (i < 0 || i >= n_) throw std::out_of_range("neuron index out of range");
        silenced_[i] = on ? 1 : 0;
    }
}

void Brain::set_refractory(const std::vector<int32_t>& idx, double ms) {
    int32_t s = static_cast<int32_t>(to_steps(ms, p_.dt));
    for (int32_t i : idx) {
        if (i < 0 || i >= n_) throw std::out_of_range("neuron index out of range");
        rfc_steps_[i] = s;
    }
}

void Brain::set_v(const std::vector<int32_t>& idx, const std::vector<double>& v) {
    if (idx.size() != v.size()) throw std::invalid_argument("indices and values differ in length");
    for (size_t k = 0; k < idx.size(); ++k) {
        int32_t i = idx[k];
        if (i < 0 || i >= n_) throw std::out_of_range("neuron index out of range");
        int32_t sl = slot_[i] < 0 ? join(i) : slot_[i];
        av_[sl] = static_cast<Real>(v[k]);
    }
}

std::vector<double> Brain::get_v() const {
    std::vector<double> out(n_, static_cast<double>(v0_));
    for (int32_t k = 0; k < na_; ++k) out[aidx_[k]] = av_[k];
    return out;
}
std::vector<double> Brain::get_g() const {
    std::vector<double> out(n_, 0.0);
    for (int32_t k = 0; k < na_; ++k) out[aidx_[k]] = ag_[k];
    return out;
}

void Brain::reset_state() {
    std::fill(ref_until_.begin(), ref_until_.end(), NEVER);
    for (int s = 0; s < n_slots_; ++s) {
        for (int32_t j : touched_[s]) { buf_[s][j] = 0; mark_[s][j] = 0; }
        touched_[s].clear();
    }
    for (int32_t k = 0; k < na_; ++k) slot_[aidx_[k]] = -1;
    na_ = 0;
    base_ = 0;
    std::fill(counts_.begin(), counts_.end(), 0);
    clear_spikes();
    step_ = 0;
}

void Brain::run_steps(int64_t steps) {
#ifdef _OPENMP
    omp_set_num_threads(threads_);
#endif
#if defined(__x86_64__) || defined(_M_X64)
    // flush denormals to zero in this thread while running (only when snapping;
    // exact mode keeps IEEE behaviour to match Brian2/numpy)
    const unsigned int old_csr = _mm_getcsr();
    if (p_.snap_eps > 0) _mm_setcsr(old_csr | 0x8040);
    struct Restore { unsigned int c; ~Restore() { _mm_setcsr(c); } } restore{old_csr};
#endif
    const Real A = A_, B = B_, G = G_, v0 = v0_, vth = vth_, vrst = vrst_;
    const Real eps = static_cast<Real>(p_.snap_eps);
    const bool snap = p_.snap_eps > 0;
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    using clk = std::chrono::steady_clock;
    auto lap = [](clk::time_point& a, double& acc) { auto b = clk::now(); acc += std::chrono::duration<double>(b - a).count(); a = b; };
    for (int64_t s = 0; s < steps; ++s) {
        const int64_t t = step_;
        auto tp = clk::now();

        if (t - base_ >= (int64_t(1) << 30)) {  // keep relative times in int32
            base_ += int64_t(1) << 29;
            for (int32_t k = 0; k < na_; ++k) aru_[k] = rel(ref_until_[aidx_[k]]);
        }
        const int32_t na = na_;
        Real* av = av_.data();
        Real* ag = ag_.data();
        const int32_t* aru = aru_.data();
        const int32_t t32 = static_cast<int32_t>(t - base_);
        const int32_t* aidx = aidx_.data();
        prof_[5] += static_cast<double>(na);

        // (1) exact linear update of the non-refractory active neurons
        // (refractory ones stay frozen); contiguous slots, vectorised kernel
        {
            int32_t* aru32 = aru_.data();
            auto run = [&](int32_t lo, int32_t hi) {
                if (snap) update_kernel<true>(av, ag, aru32, lo, hi, t32, v0, A, B, G, eps, v_snap_);
                else update_kernel<false>(av, ag, aru32, lo, hi, t32, v0, A, B, G, eps, v_snap_);
            };
            if (threads_ > 1 && na >= 8192) {
                const int nt = threads_;
#pragma omp parallel for schedule(static)
                for (int c = 0; c < nt; ++c) {
                    const int32_t lo = static_cast<int32_t>(static_cast<int64_t>(na) * c / nt);
                    const int32_t hi = static_cast<int32_t>(static_cast<int64_t>(na) * (c + 1) / nt);
                    run(lo, hi);
                }
            } else {
                run(0, na);
            }
        }
        lap(tp, prof_[0]);

        // (2) threshold test on non-refractory neurons; neurons back at rest
        // leave the active set (swap with the last slot, highest slot first)
        spikes_now_.clear();
        removed_.clear();
        int32_t k0 = 0;
        auto check = [&](int32_t k) {
            if (av[k] > vth && t32 >= aru[k]) spikes_now_.push_back(aidx[k]);
            if (av[k] == v0 && ag[k] == 0) removed_.push_back(k);
        };
#if defined(__AVX2__) && !defined(FLYBRAIN_DOUBLE)
        {
            // 8 at a time: bit masks of spikers and resting slots, then only
            // the (rare) set bits are handled
            const __m256 vvth = _mm256_set1_ps(vth), vv0 = _mm256_set1_ps(v0), zero = _mm256_setzero_ps();
            const __m256i vt = _mm256_set1_epi32(t32);
            for (; k0 + 8 <= na; k0 += 8) {
                const __m256 vv = _mm256_loadu_ps(av + k0), gg = _mm256_loadu_ps(ag + k0);
                const __m256 refr = _mm256_castsi256_ps(
                    _mm256_cmpgt_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(aru + k0)), vt));
                int ms = _mm256_movemask_ps(_mm256_andnot_ps(refr, _mm256_cmp_ps(vv, vvth, _CMP_GT_OQ)));
                int mr = _mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(vv, vv0, _CMP_EQ_OQ), _mm256_cmp_ps(gg, zero, _CMP_EQ_OQ)));
                while (ms) { spikes_now_.push_back(aidx[k0 + fb_ctz(static_cast<unsigned>(ms))]); ms &= ms - 1; }
                while (mr) { removed_.push_back(k0 + fb_ctz(static_cast<unsigned>(mr))); mr &= mr - 1; }
            }
        }
#elif defined(FB_NEON)
        {
            // 8 at a time: is there any spiker or resting slot? Only then
            // look at the 8 one by one (rare)
            const float32x4_t vvth = vdupq_n_f32(vth), vv0 = vdupq_n_f32(v0);
            const int32x4_t vt = vdupq_n_s32(t32);
            auto events = [&](int32_t k) {
                const float32x4_t vv = vld1q_f32(av + k), gg = vld1q_f32(ag + k);
                const uint32x4_t refr = vcgtq_s32(vld1q_s32(aru + k), vt);
                return vorrq_u32(vbicq_u32(vcgtq_f32(vv, vvth), refr), vandq_u32(vceqq_f32(vv, vv0), vceqzq_f32(gg)));
            };
            for (; k0 + 8 <= na; k0 += 8) {
                const uint32x4_t ev = vorrq_u32(events(k0), events(k0 + 4));
                if (vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(ev)), 0) == 0) continue;
                for (int32_t k = k0; k < k0 + 8; ++k) check(k);
            }
        }
#endif
        for (int32_t k = k0; k < na; ++k) check(k);
        for (size_t r = removed_.size(); r-- > 0;) {
            const int32_t k = removed_[r];
            slot_[aidx_[k]] = -1;
            const int32_t last = --na_;
            if (k != last) {
                aidx_[k] = aidx_[last]; av_[k] = av_[last]; ag_[k] = ag_[last]; aru_[k] = aru_[last];
                slot_[aidx_[k]] = k;
            }
        }
        std::sort(spikes_now_.begin(), spikes_now_.end());

        lap(tp, prof_[1]);
        // (3) deliver the delayed input that is due now (refractory targets drop it)
        const int slot = static_cast<int>(t % n_slots_);
        {
            std::vector<Real>& b = buf_[slot];
            std::vector<uint8_t>& mk = mark_[slot];
            const std::vector<int32_t>& due = touched_[slot];
            const size_t ndue = due.size();
            for (size_t q = 0; q < ndue; ++q) {
                if (q + AHEAD < ndue) {
                    const int32_t next = due[q + AHEAD];
                    FB_PREFETCH(&b[next]);
                    FB_PREFETCH(&mk[next]);
                    FB_PREFETCH(&ref_until_[next]);
                    FB_PREFETCH(&slot_[next]);
                }
                const int32_t j = due[q];
                const Real x = b[j];
                b[j] = 0;
                mk[j] = 0;
                if (t >= ref_until_[j] && x != 0) {
                    const int32_t sl = slot_[j] < 0 ? join(j) : slot_[j];
                    ag_[sl] += x;
                }
            }
            touched_[slot].clear();
        }
        // ...and queue this step's spikes delay_steps_ ahead
        if (!spikes_now_.empty()) {
            const int out = static_cast<int>((t + delay_steps_) % n_slots_);
            std::vector<Real>& b = buf_[out];
            std::vector<uint8_t>& mk = mark_[out];
            std::vector<int32_t>& tl = touched_[out];
            for (int32_t i : spikes_now_) {
                if (silenced_[i]) continue;
                const int64_t end = indptr_[i + 1];
                for (int64_t e = indptr_[i]; e < end; ++e) {
                    if (e + AHEAD < end) {
                        FB_PREFETCH(&b[indices_[e + AHEAD]]);
                        FB_PREFETCH(&mk[indices_[e + AHEAD]]);
                    }
                    const int32_t j = indices_[e];
                    b[j] += w_[e];
                    if (!mk[j]) { mk[j] = 1; tl.push_back(j); }
                }
            }
        }

        lap(tp, prof_[2]);
        // (4) Poisson input: one Bernoulli(rate*dt) event per stimulated neuron
        for (size_t k = 0; k < poi_idx_.size(); ++k) {
            const double pr = poi_p_[k];
            if (pr <= 0) continue;
            if (unif(rng_) < pr) {
                const int32_t i = poi_idx_[k];
                if (t >= ref_until_[i]) {
                    const int32_t sl = slot_[i] < 0 ? join(i) : slot_[i];
                    av_[sl] += poi_w_;
                }
            }
        }

        // (5) reset
        for (int32_t i : spikes_now_) {
            const int32_t sl = slot_[i];  // spiking neurons are active
            av_[sl] = vrst;
            ag_[sl] = 0;
            ref_until_[i] = t + rfc_steps_[i];
            aru_[sl] = rel(ref_until_[i]);
            ++counts_[i];
            if (record_) { spk_idx_.push_back(i); spk_step_.push_back(t); }
        }

        lap(tp, prof_[3]);
        prof_[4] += static_cast<double>(spikes_now_.size());
        ++step_;
    }
}

}  // namespace flybrain
