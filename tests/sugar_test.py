"""Full-brain sugar experiment (Shiu example.ipynb): 21 sugar GRNs at 150 Hz.

Run: python tests/sugar_test.py [trials] [threads]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("FLYBRAIN_DIR", str(ROOT / "python")))
import flybrain  # noqa: E402

NEU_SUGAR = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
    720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
    720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
    720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]
MN9 = 720575940660219265


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    t0 = time.perf_counter()
    b = flybrain.Brain(str(ROOT / "data" / "v630.bin"), seed=1, threads=threads)
    print(f"loaded N={b.n} M={b.m} in {time.perf_counter() - t0:.2f} s, threads={threads}")
    b.set_input_rates(NEU_SUGAR, 150.0)

    counts = np.zeros(b.n, dtype=np.int64)
    walls = []
    for t in range(trials):
        b.reset_state()
        b.spike_counts()  # clear
        t1 = time.perf_counter()
        b.run(1000.0)
        walls.append(time.perf_counter() - t1)
        counts += b.spike_counts()
        b.spikes(clear=True)
    rate = counts / trials  # Hz, 1 s trials

    ids = b.flywire_ids
    order = np.argsort(-rate)
    print(f"wall time per simulated second: mean {np.mean(walls):.3f} s "
          f"(min {np.min(walls):.3f}, max {np.max(walls):.3f}) over {trials} trial(s)")
    print(f"active neurons: {np.sum(rate > 0)}, total spikes/s: {rate.sum():.0f}")
    print("top 20 responders (FlyWire ID, Hz):")
    for k in order[:20]:
        tag = " (sugar)" if ids[k] in NEU_SUGAR else (" (MN9)" if ids[k] == MN9 else "")
        print(f"  {ids[k]}  {rate[k]:7.2f}{tag}")
    print(f"MN9 {MN9}: {rate[b.index([MN9])[0]]:.2f} Hz")
    np.save(ROOT / "data" / f"sugar_rates_engine_{trials}tr.npy", rate)


if __name__ == "__main__":
    main()
