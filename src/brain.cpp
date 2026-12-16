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
#if defined(__SSE__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace flybrain {

static constexpr int64_t NEVER = std::numeric_limits<int64_t>::min() / 4;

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

    // Brian2 rounds the delay to the nearest step.
    delay_steps_ = static_cast<int>(std::llround(p_.t_dly / dt));
    n_slots_ = delay_steps_ + 1;
    buf_.assign(n_slots_, std::vector<Real>(n_, Real(0)));
    touched_.assign(n_slots_, {});
    mark_.assign(n_slots_, std::vector<uint8_t>(n_, 0));

    v_.assign(n_, v0_);
    g_.assign(n_, Real(0));
    ref_until_.assign(n_, NEVER);
    rfc_steps_.assign(n_, static_cast<int32_t>(to_steps(p_.t_rfc, dt)));
    silenced_.assign(n_, 0);
    poi_slot_.assign(n_, -1);
    counts_.assign(n_, 0);
    active_flag_.assign(n_, 0);
    active_.clear();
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
        v_[i] = static_cast<Real>(v[k]);
        activate(i);
    }
}

std::vector<double> Brain::get_v() const { return std::vector<double>(v_.begin(), v_.end()); }
std::vector<double> Brain::get_g() const { return std::vector<double>(g_.begin(), g_.end()); }

void Brain::reset_state() {
    std::fill(v_.begin(), v_.end(), v0_);
    std::fill(g_.begin(), g_.end(), Real(0));
    std::fill(ref_until_.begin(), ref_until_.end(), NEVER);
    for (int s = 0; s < n_slots_; ++s) {
        for (int32_t j : touched_[s]) { buf_[s][j] = 0; mark_[s][j] = 0; }
        touched_[s].clear();
    }
    for (int32_t i : active_) active_flag_[i] = 0;
    active_.clear();
    std::fill(counts_.begin(), counts_.end(), 0);
    clear_spikes();
    step_ = 0;
}

void Brain::run_steps(int64_t steps) {
#ifdef _OPENMP
    omp_set_num_threads(threads_);
#endif
#if defined(__SSE__) || defined(_M_X64)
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

        // keep the active list sorted now and then, for memory locality
        if ((t & 63) == 0) std::sort(active_.begin(), active_.end());

        const int na = static_cast<int>(active_.size());
        int32_t* act = active_.data();
        Real* v = v_.data();
        Real* g = g_.data();
        const int64_t* ru = ref_until_.data();
        uint8_t* aflag = active_flag_.data();
        spikes_now_.clear();
        int keep = 0;
        prof_[5] += static_cast<double>(na);

        // (1)+(2) exact linear update of non-refractory neurons (refractory
        // ones stay frozen), threshold test, snapping to rest, and dropping
        // resting neurons from the list. Per-neuron, so fused into one pass.
        auto finish = [&](int32_t i, bool refractory) {
            if (!refractory) {
                if (v[i] > vth) spikes_now_.push_back(i);
                if (snap) {
                    // g below eps adds < eps*B to v: negligible, and avoids
                    // slow denormal arithmetic as g decays towards 0
                    if (std::abs(g[i]) < eps) g[i] = 0;
                    if (g[i] == 0 && std::abs(v[i] - v0) < eps) v[i] = v0;
                }
            }
            if (v[i] == v0 && g[i] == 0) aflag[i] = 0;
            else act[keep++] = i;
        };
        if (threads_ <= 1 || na < 4096) {
            for (int k = 0; k < na; ++k) {
                const int32_t i = act[k];
                const bool refractory = t < ru[i];
                if (!refractory) {
                    const Real vi = v[i], gi = g[i];
                    v[i] = v0 + (vi - v0) * A + gi * B;
                    g[i] = gi * G;
                }
                finish(i, refractory);
            }
            lap(tp, prof_[0]);
        } else {
#pragma omp parallel for schedule(static)
            for (int k = 0; k < na; ++k) {
                const int32_t i = act[k];
                if (t >= ru[i]) {
                    const Real vi = v[i], gi = g[i];
                    v[i] = v0 + (vi - v0) * A + gi * B;
                    g[i] = gi * G;
                }
            }
            lap(tp, prof_[0]);
            for (int k = 0; k < na; ++k) {
                const int32_t i = act[k];
                finish(i, t < ru[i]);
            }
        }
        active_.resize(keep);
        std::sort(spikes_now_.begin(), spikes_now_.end());

        lap(tp, prof_[1]);
        // (3) deliver the delayed input that is due now (refractory targets drop it)
        const int slot = static_cast<int>(t % n_slots_);
        {
            std::vector<Real>& b = buf_[slot];
            std::vector<uint8_t>& mk = mark_[slot];
            for (int32_t j : touched_[slot]) {
                const Real x = b[j];
                b[j] = 0;
                mk[j] = 0;
                if (t >= ref_until_[j] && x != 0) {
                    g_[j] += x;
                    activate(j);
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
                for (int64_t e = indptr_[i]; e < indptr_[i + 1]; ++e) {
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
                    v_[i] += poi_w_;
                    activate(i);
                }
            }
        }

        // (5) reset
        for (int32_t i : spikes_now_) {
            v_[i] = vrst;
            g_[i] = 0;
            ref_until_[i] = t + rfc_steps_[i];
            ++counts_[i];
            if (record_) { spk_idx_.push_back(i); spk_step_.push_back(t); }
        }

        lap(tp, prof_[3]);
        prof_[4] += static_cast<double>(spikes_now_.size());
        ++step_;
    }
}

}  // namespace flybrain
