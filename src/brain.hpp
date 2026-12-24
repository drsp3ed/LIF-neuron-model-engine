// FlyDog brain engine: Shiu et al. leaky integrate-and-fire model of the
// Drosophila connectome, reproducing Brian2's behaviour step by step.
#pragma once

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace flybrain {

#ifdef FLYBRAIN_DOUBLE
using Real = double;
#else
using Real = float;
#endif

struct Params {
    double v_0 = -52.0;    // mV, resting potential
    double v_rst = -52.0;  // mV, reset potential
    double v_th = -45.0;   // mV, threshold (spike when v > v_th)
    double t_mbr = 20.0;   // ms, membrane time constant
    double tau = 5.0;      // ms, synaptic time constant
    double t_rfc = 2.2;    // ms, refractory period
    double t_dly = 1.8;    // ms, synaptic delay
    double w_syn = 0.275;  // mV per synapse
    double f_poi = 250.0;  // Poisson weight factor
    double dt = 0.1;       // ms
    // |g| < snap_eps mV is set to 0, and a neuron with g = 0 within v_snap_
    // of rest is set exactly to rest and leaves the active set. v_snap_ is
    // snap_eps or, if larger, the distance float rounding needs (7.6e-4 mV in
    // float32, see init()). 0 = exact (never snap).
    double snap_eps = 1e-5;
};

class Brain {
public:
    // Load a network file written by tools/convert_connectome.py.
    Brain(const std::string& path, const Params& p, uint64_t seed, int threads);
    // Build from raw arrays (tests, hand-made networks).
    Brain(std::vector<int64_t> ids, std::vector<int64_t> indptr,
          std::vector<int32_t> indices, std::vector<float> weights,
          const Params& p, uint64_t seed, int threads);

    int64_t n() const { return n_; }
    int64_t m() const { return static_cast<int64_t>(indices_.size()); }
    int64_t step() const { return step_; }
    const Params& params() const { return p_; }
    const std::vector<int64_t>& ids() const { return ids_; }

    // Poisson input: rate in Hz per neuron (0 removes the input).
    // Like model.py's poi(), every neuron given an input gets t_rfc = 0,
    // and keeps it while it stays registered (also at rate 0).
    void set_input_rates(const std::vector<int32_t>& idx, const std::vector<double>& hz);
    void clear_inputs();
    // Silence: outgoing spikes of these neurons have no effect (weights 0).
    void silence(const std::vector<int32_t>& idx, bool on = true);
    // Per-neuron refractory period in ms.
    void set_refractory(const std::vector<int32_t>& idx, double ms);

    // Advance the simulation by `steps` time steps.
    void run_steps(int64_t steps);

    // State access (mV).
    void set_v(const std::vector<int32_t>& idx, const std::vector<double>& v);
    std::vector<double> get_v() const;
    std::vector<double> get_g() const;

    // Spike recording.
    void set_record(bool on) { record_ = on; }
    const std::vector<int32_t>& spike_index() const { return spk_idx_; }
    const std::vector<int64_t>& spike_step() const { return spk_step_; }
    void clear_spikes() { spk_idx_.clear(); spk_step_.clear(); }
    std::vector<int64_t>& counts() { return counts_; }

    // Back to t = 0, rest, no pending input. Network, inputs and silencing stay.
    void reset_state();
    void reseed(uint64_t seed) { rng_.seed(seed); }
    // seconds in [update, threshold, delivery, poisson+reset], spikes, neuron-updates
    std::vector<double> profile() const { return std::vector<double>(prof_, prof_ + 6); }
    void clear_profile() { for (double& x : prof_) x = 0; }
    int64_t active_count() const { return na_; }

private:
    void init(int threads);

    Params p_;
    int64_t n_ = 0;
    std::vector<int64_t> ids_;
    std::vector<int64_t> indptr_;
    std::vector<int32_t> indices_;
    std::vector<Real> w_;          // weights * w_syn (mV)

    // state. Neurons not in the active set are exactly at rest (v = v_0,
    // g = 0); the active ones keep their state packed in contiguous slots.
    std::vector<int64_t> ref_until_;      // refractory while step < ref_until_ (Brian2: t - lastspike < rfc)
    std::vector<int32_t> rfc_steps_;      // refractory length in steps
    std::vector<uint8_t> silenced_;
    int64_t step_ = 0;

    // delay ring buffer, sparse: per slot a dense value array plus touched list
    int delay_steps_ = 18;
    int n_slots_ = 19;
    std::vector<std::vector<Real>> buf_;
    std::vector<std::vector<int32_t>> touched_;
    std::vector<std::vector<uint8_t>> mark_;

    // Poisson inputs
    std::vector<int32_t> poi_idx_;
    std::vector<double> poi_p_;           // probability per step
    std::vector<int32_t> poi_slot_;       // neuron -> position in poi_idx_ or -1
    Real poi_w_ = 0;
    std::mt19937_64 rng_;

    // constants of the exact update
    Real A_ = 0, B_ = 0, G_ = 0, v0_ = 0, vth_ = 0, vrst_ = 0;
    Real v_snap_ = 0;                     // distance from rest at which v is set to rest (mV)
    int threads_ = 1;

    std::vector<int32_t> spikes_now_;
    bool record_ = true;
    std::vector<int32_t> spk_idx_;
    std::vector<int64_t> spk_step_;
    std::vector<int64_t> counts_;

    // active set, packed: slot k holds neuron aidx_[k] with state av_, ag_,
    // aru_ (copy of ref_until_). slot_[i] = slot of neuron i or -1.
    std::vector<int32_t> slot_;
    std::vector<int32_t> aidx_;
    std::vector<Real> av_, ag_;
    std::vector<int32_t> aru_;            // ref_until_ - base_, clamped to int32
    int64_t base_ = 0;                    // aru_ time origin (rebased every 2^30 steps)
    int32_t rel(int64_t x) const {
        const int64_t r = x - base_;
        return r < -(int64_t(1) << 30) ? -(1 << 30) : static_cast<int32_t>(r);
    }
    int32_t na_ = 0;
    std::vector<int32_t> removed_;
    int32_t join(int32_t i) {
        const int32_t s = na_++;
        aidx_[s] = i; av_[s] = v0_; ag_[s] = 0; aru_[s] = rel(ref_until_[i]); slot_[i] = s;
        return s;
    }
    double prof_[6] = {0, 0, 0, 0, 0, 0};
};

// Brian2's timestep(): number of steps in a duration, robust to rounding.
int64_t to_steps(double ms, double dt);

}  // namespace flybrain
