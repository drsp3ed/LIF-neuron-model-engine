"""Neurons must go back to rest after their input stops (no Brian2 needed).

A neuron that never gets back to rest never leaves the active set, so the
engine keeps computing it forever (ISSUE_LOG.md, issue 1).

Run: python tests/test_rest.py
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

N, K = 2000, 10


def network(seed=1):
    rng = np.random.default_rng(seed)
    indptr = np.arange(N + 1, dtype=np.int64) * K
    post = rng.integers(0, N, N * K).astype(np.int32)
    w = np.where(rng.random(N * K) < 0.6, 8, -8).astype(np.float32)
    return list(range(N)), indptr, post, w


def main():
    net = network()
    stim = list(range(20))
    ok = True
    for name, mod in (("float32", flybrain), ("float64", flybrain64)):
        b = mod.Brain.from_arrays(*net, seed=1)
        b.set_input_rates(stim, 150.0)
        b.run(2000.0)
        on, spikes_on = b.active_count, int(b.spike_counts().sum())
        b.set_input_rates(stim, 0.0)
        b.run(1000.0)
        b.spike_counts()  # clear
        b.run(100.0)
        late = int(b.spike_counts().sum())
        off, dist = b.active_count, float(np.max(np.abs(b.get_v() + 52.0)))
        good = on > 0 and spikes_on > 0 and late == 0 and off == 0
        ok &= good
        print(f"{name}: input on: {on} active, {spikes_on} spikes | 1 s after input off: "
              f"{off} active, {late} spikes, furthest v from rest {dist:.2g} mV -> {'PASS' if good else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
