"""Statistical comparison with Poisson input (random, so rates are compared, not spikes).

Run: python tests/test_poisson.py   (from flydog_engine, brian2 env)
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("FLYBRAIN_DIR", str(ROOT / "python")))
sys.path.insert(0, str(ROOT / "tests"))

import flybrain  # noqa: E402
from brian_ref import run_brian, to_csr  # noqa: E402

N, K, T_MS, TRIALS = 1000, 40, 1000, 10


def network(seed=7):
    rng = np.random.default_rng(seed)
    m = N * K
    pre = rng.integers(0, N, m)
    post = rng.integers(0, N, m)
    w = np.where(rng.random(m) < 0.75, 1, -1) * rng.integers(1, 40, m)
    stim = {int(i): 150.0 for i in rng.choice(N, 20, replace=False)}
    return pre, post, w, stim


def rates(idx, n_trials):
    return np.bincount(idx, minlength=N) / (n_trials * T_MS / 1000.0)


def main():
    pre, post, w, stim = network()
    bi = []
    for t in range(TRIALS):
        i, _ = run_brian(N, pre, post, w, T_MS, poisson=stim, seed=100 + t)
        bi.append(i)
    r_brian = rates(np.concatenate(bi), TRIALS)

    indptr, indices, weights = to_csr(N, pre, post, w)
    b = flybrain.Brain.from_arrays(list(range(N)), indptr, indices, weights, seed=1)
    b.set_input_rates(list(stim.keys()), 150.0)
    ei = []
    for t in range(TRIALS):
        b.reset_state()
        b.run(T_MS)
        ei.append(b.spikes()[0].astype(np.int64))
    r_eng = rates(np.concatenate(ei), TRIALS)

    stim_idx = np.array(list(stim.keys()))
    active = (r_brian > 0) | (r_eng > 0)
    r = np.corrcoef(r_brian[active], r_eng[active])[0, 1]
    top_b = set(np.argsort(-r_brian)[:20].tolist())
    top_e = set(np.argsort(-r_eng)[:20].tolist())
    print(f"active neurons: Brian2 {np.sum(r_brian > 0)}, engine {np.sum(r_eng > 0)}")
    print(f"stimulated neurons mean rate: Brian2 {r_brian[stim_idx].mean():.1f} Hz, engine {r_eng[stim_idx].mean():.1f} Hz")
    print(f"total rate: Brian2 {r_brian.sum():.0f} Hz, engine {r_eng.sum():.0f} Hz")
    print(f"Pearson r over active neurons: {r:.4f}")
    print(f"top-20 overlap: {len(top_b & top_e)}/20")
    ok = r >= 0.95
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
