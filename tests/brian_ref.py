"""Reference runs in Brian2 with exactly Shiu's model.py equations and rules,
on networks given as arrays (so the same network can run in the engine)."""
import numpy as np
from brian2 import (NeuronGroup, Synapses, PoissonInput, SpikeMonitor, Network,
                    defaultclock, prefs, seed as brian_seed, ms, mV, Hz)

prefs.codegen.target = "numpy"

P = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms,
         t_rfc=2.2 * ms, t_dly=1.8 * ms, w_syn=0.275 * mV, f_poi=250)
EQS = """
dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
dg/dt = -g / tau               : volt (unless refractory)
rfc                            : second
"""


def run_brian(n, pre, post, w, t_ms, v_init=None, poisson=None, silence=(), seed=0):
    """pre/post/w: connection arrays (w = signed synapse count).
    v_init: dict index -> mV. poisson: dict index -> Hz.
    Returns (indices, steps) of all spikes, sorted by step then index."""
    defaultclock.dt = 0.1 * ms
    brian_seed(seed)
    neu = NeuronGroup(n, EQS, method="linear", threshold="v > v_th",
                      reset="v = v_rst; w = 0; g = 0 * mV", refractory="rfc",
                      namespace=P, name="neu")
    neu.v = P["v_0"]
    neu.g = 0
    neu.rfc = P["t_rfc"]
    if v_init:
        idx0 = np.fromiter(v_init.keys(), dtype=np.int64)
        neu.v[idx0] = np.fromiter(v_init.values(), dtype=float) * mV
    syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=P["t_dly"], name="syn")
    syn.connect(i=np.asarray(pre), j=np.asarray(post))
    syn.w = np.asarray(w, dtype=float) * P["w_syn"]  # noqa
    for k in silence:
        syn.w[f" {k} == i"] = 0 * mV
    objs = [neu, syn]
    for k, hz in (poisson or {}).items():
        objs.append(PoissonInput(target=neu[k], target_var="v", N=1, rate=hz * Hz,
                                 weight=P["w_syn"] * P["f_poi"]))
        neu[k].rfc = 0 * ms
    mon = SpikeMonitor(neu)
    net = Network(*objs, mon)
    net.run(t_ms * ms)
    idx = np.asarray(mon.i[:], dtype=np.int64)
    steps = np.rint(np.asarray(mon.t / ms) / 0.1).astype(np.int64)
    order = np.lexsort((idx, steps))
    return idx[order], steps[order]


def to_csr(n, pre, post, w):
    pre = np.asarray(pre, dtype=np.int64)
    order = np.argsort(pre, kind="stable")
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(pre, minlength=n), out=indptr[1:])
    return indptr, np.asarray(post, dtype=np.int32)[order], np.asarray(w, dtype=np.float32)[order]
