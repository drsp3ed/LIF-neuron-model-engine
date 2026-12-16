"""Spike-exact comparison of the engine with Brian2 (no Poisson input).

Run: python tests/test_exact.py   (from flydog_engine, brian2 env)
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("FLYBRAIN_DIR", str(ROOT / "python")))
sys.path.insert(0, str(ROOT / "tests"))

import flybrain  # noqa: E402
import flybrain64  # noqa: E402
from brian_ref import run_brian, to_csr  # noqa: E402


def run_engine(mod, n, pre, post, w, t_ms, v_init=None, silence=(), **kw):
    indptr, indices, weights = to_csr(n, pre, post, w)
    b = mod.Brain.from_arrays(list(range(10**6, 10**6 + n)), indptr, indices, weights, **kw)
    if v_init:
        b.set_v(list(v_init.keys()), list(v_init.values()))
    if silence:
        b.silence(list(silence))
    b.run(t_ms)
    idx, steps = b.spikes()
    order = np.lexsort((idx, steps))
    return idx[order].astype(np.int64), steps[order]


def compare(name, ref, got):
    (ri, rs), (gi, gs) = ref, got
    same = len(ri) == len(gi) and np.array_equal(ri, gi) and np.array_equal(rs, gs)
    print(f"  {name}: Brian2 {len(ri)} spikes, engine {len(gi)} spikes -> {'MATCH' if same else 'DIFFER'}")
    if not same:
        a = set(zip(ri.tolist(), rs.tolist()))
        b = set(zip(gi.tolist(), gs.tolist()))
        first = sorted(a ^ b, key=lambda x: (x[1], x[0]))[:5]
        print("    first differences (index, step):", first,
              "| only Brian2:", len(a - b), "only engine:", len(b - a))
    return same


def chain_cases():
    # 0 -> 1 -> 2 chain; 0 also hits 3, which spikes at step 0 too, so its input
    # arrives while refractory (dropped); 4 gets an inhibitory + excitatory mix;
    # 5 is silenced-test source.
    n = 7
    pre = [0, 1, 0, 0, 4, 1, 5, 2]
    post = [1, 2, 3, 4, 2, 4, 6, 0]
    w = [300, 300, 300, 200, -100, 250, 400, 300]
    v_init = {0: -40.0, 3: -44.0, 5: -40.0}
    return [
        ("3-chain + refractory drop", dict(n=n, pre=pre, post=post, w=w, v_init=v_init, t_ms=30)),
        ("same, neuron 5 silenced", dict(n=n, pre=pre, post=post, w=w, v_init=v_init, t_ms=30, silence=(5,))),
    ]


def random_case(seed, n=1000, k=40, t_ms=300, wmax=60, pexc=0.7):
    rng = np.random.default_rng(seed)
    m = n * k
    pre = rng.integers(0, n, m)
    post = rng.integers(0, n, m)
    sign = np.where(rng.random(m) < pexc, 1, -1)
    w = sign * rng.integers(1, wmax, m)
    v0 = rng.uniform(-58, -46, n)
    starters = rng.choice(n, 60, replace=False)
    v0[starters] = rng.uniform(-44.9, -30, 60)
    return (f"random n={n} seed={seed} wmax={wmax} pexc={pexc}",
            dict(n=n, pre=pre, post=post, w=w, v_init={int(i): float(v) for i, v in enumerate(v0)}, t_ms=t_ms))


def main():
    cases = chain_cases() + [random_case(s, wmax=wm, pexc=pe) for s in (1, 2) for wm, pe in ((30, 0.6), (60, 0.7), (100, 0.5))]
    ok = True
    for name, c in cases:
        print(name)
        ref = run_brian(c["n"], c["pre"], c["post"], c["w"], c["t_ms"], v_init=c["v_init"],
                        silence=c.get("silence", ()))
        args = (c["n"], c["pre"], c["post"], c["w"], c["t_ms"])
        ok &= compare("float64, exact", ref,
                      run_engine(flybrain64, *args, v_init=c["v_init"], silence=c.get("silence", ()), snap_eps=0))
        ok &= compare("float64, snap", ref,
                      run_engine(flybrain64, *args, v_init=c["v_init"], silence=c.get("silence", ())))
        compare("float32 (info)", ref,
                run_engine(flybrain, *args, v_init=c["v_init"], silence=c.get("silence", ())))
    print("ALL FLOAT64 CHECKS PASS" if ok else "SOME FLOAT64 CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
