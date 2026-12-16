// Python module. Neurons can be given as Brian indices (0..N-1) or as FlyWire
// IDs: any value >= N is looked up as a FlyWire ID.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <memory>
#include <unordered_map>

#include "brain.hpp"

#ifndef FLYBRAIN_MODULE
#define FLYBRAIN_MODULE flybrain
#endif

namespace py = pybind11;
using namespace flybrain;

namespace {

struct PyBrain {
    std::unique_ptr<Brain> b;
    std::unordered_map<int64_t, int32_t> id2i;

    void build_map() {
        const auto& ids = b->ids();
        id2i.reserve(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) id2i.emplace(ids[i], static_cast<int32_t>(i));
    }

    std::vector<int32_t> resolve(const std::vector<int64_t>& xs) const {
        std::vector<int32_t> out;
        out.reserve(xs.size());
        const int64_t n = b->n();
        for (int64_t x : xs) {
            if (x >= 0 && x < n) { out.push_back(static_cast<int32_t>(x)); continue; }
            auto it = id2i.find(x);
            if (it == id2i.end()) throw py::key_error("unknown neuron: " + std::to_string(x));
            out.push_back(it->second);
        }
        return out;
    }

    int64_t ms_to_steps(double ms) const {
        double s = ms / b->params().dt;
        int64_t k = std::llround(s);
        if (std::abs(s - static_cast<double>(k)) > 1e-6) throw py::value_error("duration is not a whole number of steps");
        return k;
    }
};

Params make_params(double dt_ms, const py::dict& kw) {
    Params p;
    p.dt = dt_ms;
    for (auto item : kw) {
        std::string k = py::str(item.first);
        double val = item.second.cast<double>();
        if (k == "v_0") p.v_0 = val;
        else if (k == "v_rst") p.v_rst = val;
        else if (k == "v_th") p.v_th = val;
        else if (k == "t_mbr") p.t_mbr = val;
        else if (k == "tau") p.tau = val;
        else if (k == "t_rfc") p.t_rfc = val;
        else if (k == "t_dly") p.t_dly = val;
        else if (k == "w_syn") p.w_syn = val;
        else if (k == "f_poi") p.f_poi = val;
        else if (k == "snap_eps") p.snap_eps = val;
        else throw py::type_error("unknown parameter: " + k);
    }
    return p;
}

template <typename T>
py::array_t<T> to_array(const std::vector<T>& v) {
    py::array_t<T> a(static_cast<py::ssize_t>(v.size()));
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

}  // namespace

PYBIND11_MODULE(FLYBRAIN_MODULE, m) {
    m.doc() = "FlyDog brain engine: Shiu et al. LIF connectome model, Brian2-equivalent";
#ifdef FLYBRAIN_DOUBLE
    m.attr("precision") = "float64";
#else
    m.attr("precision") = "float32";
#endif

    py::class_<PyBrain>(m, "Brain", py::module_local())
        .def(py::init([](const std::string& path, double dt_ms, uint64_t seed, int threads, py::kwargs kw) {
                 auto pb = std::make_unique<PyBrain>();
                 Params p = make_params(dt_ms, kw);
                 {
                     py::gil_scoped_release rel;
                     pb->b = std::make_unique<Brain>(path, p, seed, threads);
                 }
                 pb->build_map();
                 return pb;
             }),
             py::arg("path"), py::arg("dt_ms") = 0.1, py::arg("seed") = 0, py::arg("threads") = 1)
        .def_static("from_arrays",
                    [](std::vector<int64_t> ids, std::vector<int64_t> indptr, std::vector<int32_t> indices,
                       std::vector<float> weights, double dt_ms, uint64_t seed, int threads, py::kwargs kw) {
                        auto pb = std::make_unique<PyBrain>();
                        pb->b = std::make_unique<Brain>(std::move(ids), std::move(indptr), std::move(indices),
                                                        std::move(weights), make_params(dt_ms, kw), seed, threads);
                        pb->build_map();
                        return pb;
                    },
                    py::arg("ids"), py::arg("indptr"), py::arg("indices"), py::arg("weights"),
                    py::arg("dt_ms") = 0.1, py::arg("seed") = 0, py::arg("threads") = 1)
        .def_property_readonly("n", [](const PyBrain& s) { return s.b->n(); })
        .def_property_readonly("m", [](const PyBrain& s) { return s.b->m(); })
        .def_property_readonly("step", [](const PyBrain& s) { return s.b->step(); })
        .def_property_readonly("t_ms", [](const PyBrain& s) { return s.b->step() * s.b->params().dt; })
        .def_property_readonly("dt_ms", [](const PyBrain& s) { return s.b->params().dt; })
        .def_property_readonly("flywire_ids", [](const PyBrain& s) { return to_array(s.b->ids()); })
        .def("index", [](const PyBrain& s, std::vector<int64_t> xs) { return to_array(s.resolve(xs)); },
             "Brian indices of the given neurons (indices or FlyWire IDs)")
        .def("set_input_rates",
             [](PyBrain& s, std::vector<int64_t> xs, py::object hz) {
                 auto idx = s.resolve(xs);
                 std::vector<double> rates;
                 if (py::isinstance<py::float_>(hz) || py::isinstance<py::int_>(hz))
                     rates.assign(idx.size(), hz.cast<double>());
                 else
                     rates = hz.cast<std::vector<double>>();
                 s.b->set_input_rates(idx, rates);
             },
             py::arg("neurons"), py::arg("hz"))
        .def("clear_inputs", [](PyBrain& s) { s.b->clear_inputs(); })
        .def("silence", [](PyBrain& s, std::vector<int64_t> xs, bool on) { s.b->silence(s.resolve(xs), on); },
             py::arg("neurons"), py::arg("on") = true)
        .def("set_refractory", [](PyBrain& s, std::vector<int64_t> xs, double ms) { s.b->set_refractory(s.resolve(xs), ms); })
        .def("set_v", [](PyBrain& s, std::vector<int64_t> xs, std::vector<double> v) { s.b->set_v(s.resolve(xs), v); })
        .def("get_v", [](const PyBrain& s) { return to_array(s.b->get_v()); })
        .def("get_g", [](const PyBrain& s) { return to_array(s.b->get_g()); })
        .def("run",
             [](PyBrain& s, double ms) {
                 int64_t k = s.ms_to_steps(ms);
                 py::gil_scoped_release rel;
                 s.b->run_steps(k);
             },
             py::arg("ms"))
        .def("run_steps",
             [](PyBrain& s, int64_t k) {
                 py::gil_scoped_release rel;
                 s.b->run_steps(k);
             })
        .def("set_record", [](PyBrain& s, bool on) { s.b->set_record(on); })
        .def("spikes",
             [](PyBrain& s, bool clear) {
                 auto r = py::make_tuple(to_array(s.b->spike_index()), to_array(s.b->spike_step()));
                 if (clear) s.b->clear_spikes();
                 return r;
             },
             py::arg("clear") = false, "(neuron index array, step array) of recorded spikes")
        .def("spike_counts",
             [](PyBrain& s, py::object neurons, bool clear) {
                 auto& c = s.b->counts();
                 py::array_t<int64_t> out;
                 if (neurons.is_none()) {
                     out = to_array(c);
                     if (clear) std::fill(c.begin(), c.end(), 0);
                 } else {
                     auto idx = s.resolve(neurons.cast<std::vector<int64_t>>());
                     out = py::array_t<int64_t>(static_cast<py::ssize_t>(idx.size()));
                     auto* d = out.mutable_data();
                     for (size_t k = 0; k < idx.size(); ++k) d[k] = c[idx[k]];
                     if (clear) for (int32_t i : idx) c[i] = 0;
                 }
                 return out;
             },
             py::arg("neurons") = py::none(), py::arg("clear") = true,
             "spike counts since the last clearing call")
        .def("profile", [](PyBrain& s, bool clear) {
                 auto v = s.b->profile();
                 if (clear) s.b->clear_profile();
                 py::dict d;
                 d["update_s"] = v[0]; d["threshold_s"] = v[1]; d["delivery_s"] = v[2];
                 d["poisson_reset_s"] = v[3]; d["spikes"] = v[4]; d["neuron_updates"] = v[5];
                 return d;
             }, py::arg("clear") = true)
        .def_property_readonly("active_count", [](const PyBrain& s) { return s.b->active_count(); })
        .def("reset_state", [](PyBrain& s) { s.b->reset_state(); })
        .def("reseed", [](PyBrain& s, uint64_t seed) { s.b->reseed(seed); });
}
