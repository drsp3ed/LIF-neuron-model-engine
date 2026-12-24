# flybrain: FlyDog brain engine

A small C++17 engine, usable from Python, that runs Shiu et al.'s leaky
integrate-and-fire model of the whole *Drosophila* brain (FlyWire v630,
127,400 neurons, 14.7 M connections) with the same rules as their Brian2 code
(`Drosophila_brain_model/model.py`), but fast enough to drive a robot in real
time.

- Same parameters as `model.py`: v_0 = v_rst = -52 mV, v_th = -45 mV,
  t_mbr = 20 ms, tau = 5 ms, t_rfc = 2.2 ms (0 for Poisson-driven neurons),
  t_dly = 1.8 ms, w_syn = 0.275 mV, f_poi = 250, dt = 0.1 ms.
- Same step order as Brian2: exact linear update (frozen while refractory),
  threshold `v > v_th` (not while refractory), delayed input into g (dropped
  while refractory), Poisson events into v, reset (v = v_rst, g = 0).
- Only neurons that are not exactly at rest are updated (the "active set").
  Their state is packed in contiguous arrays, and the update and threshold
  loops use AVX2 on x86-64 and NEON on 64-bit ARM.

## Layout

| Path | What |
|---|---|
| `tools/convert_connectome.py` | Shiu's CSV + parquet to `data/v630.bin` (CSR by presynaptic neuron) |
| `tools/engine_bench.py` | where the time goes, and old build against new |
| `src/brain.hpp`, `src/brain.cpp` | the engine |
| `src/bindings.cpp` | pybind11 module |
| `tests/` | Brian2 comparisons, sugar experiment |
| `ISSUE_LOG.md` | errors and issues we found, with cause and fix |
| `build.bat` | Windows build (MSVC + VS-bundled CMake/Ninja) |

## Build

Windows (PC), from any shell:

```
build.bat            :: AVX2 build -> python\flybrain*.pyd
build.bat noavx2     :: portable build -> python_noavx2\
```

Linux / Raspberry Pi 5 (needs `cmake`, `g++`, and `pip install pybind11` in
the Python that will import the module):

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(which python3)
cmake --build build -j4
cp build/flybrain*.so python/
```

On aarch64 this compiles with `-O3 -ffp-contract=off -mcpu=cortex-a76` and NEON
loops (set `-DFLYBRAIN_CPU=...` for another ARM core). AVX2 is used only on
x86-64. Turn them off with `-DFLYBRAIN_NEON=OFF` or `-DFLYBRAIN_AVX2=OFF`; the
results stay the same, only slower.

To compare a new build with the one you have, copy `python/` to `python_old/`
before building, then:

```
python3 tools/engine_bench.py python_old python
```

Two modules are built: `flybrain` (float32 state, fast) and `flybrain64`
(float64 state, for spike-exact tests against Brian2).

Convert the connectome once:

```
python tools/convert_connectome.py ^
  ..\Drosophila_brain_model\2023_03_23_completeness_630_final.csv ^
  ..\Drosophila_brain_model\2023_03_23_connectivity_630_final.parquet ^
  data\v630.bin
```

## Python API

Neurons can be given as Brian indices (0..N-1) or as FlyWire IDs.

```python
import sys; sys.path.insert(0, "python")
import flybrain

sugar = [720575940624963786, 720575940630233916]  # ... the 21 sugar GRNs, see tests/sugar_test.py
MN9 = 720575940660219265

brain = flybrain.Brain("data/v630.bin", seed=1)    # dt_ms=0.1, threads=1, parameters as keyword args
brain.set_input_rates(sugar, 150.0)                # Hz; one value or one per neuron
brain.run(1000.0)                                  # ms; keeps state, call again to continue
print(brain.spike_counts([MN9]))                   # spikes since the last call (clears them)
idx, steps = brain.spikes()                        # all recorded spikes (index, step)
```

Other calls: `silence(neurons, on=True)`, `clear_inputs()`,
`set_refractory(neurons, ms)`, `set_v(neurons, mV)`, `get_v()`, `get_g()`,
`reset_state()` (back to t = 0, same network and inputs), `reseed(seed)`,
`set_record(False)` (counts only, for long robot runs), `index(neurons)`,
`flywire_ids`, `profile()` (time per phase), `active_count`.
`Brain.from_arrays(ids, indptr, indices, weights)` builds small test networks.

`run()` releases the GIL, so a robot loop can do other Python work in parallel.

## Tests

Run from `flydog_engine` with the `brian2` conda env
(`C:\Users\salah\miniconda3\envs\brian2\python.exe`):

```
python tests\test_exact.py      :: spike-exact vs Brian2, no Poisson input
python tests\test_poisson.py    :: firing rates vs Brian2 with Poisson input
python tests\test_rest.py       :: neurons go back to rest after input stops (no Brian2 needed)
python tests\sugar_test.py 5 1  :: full brain, sugar at 150 Hz: 5 trials, 1 thread
```

Set `FLYBRAIN_DIR` to `python_noavx2` to test the portable build.

## Measured on the Raspberry Pi 5

Ball scenes of `tools/engine_bench.py`, engine only, 1 thread: 0.45 s per
simulated second on average (1.08 s without the NEON loops and prefetching). The
worst 100 ms frame takes 101 ms (249 ms without).

## Measured (PC: i5-8400, 6 cores, 7.9 GB, Windows 11, Brian2 2.5.1)

| Check | Result |
|---|---|
| Spike-exact, float64, 8 networks (3-neuron chain with refractory drop and silencing; random 1,000-neuron nets, up to 37,726 spikes) | every spike on the same step as Brian2 |
| Poisson input, 1,000 neurons, 20 driven at 150 Hz, 10 trials each | per-neuron rates Pearson r = 0.9996, top-20 overlap 20/20 |
| Full brain, sugar 150 Hz, 1 s | MN9 83.8 Hz, 421 neurons fire; top 20 = 20 of the 21 sugar GRNs |
| Load time | 0.3 s (Brian2: about 117 s of setup per trial) |
| Speed, AVX2 build, 1 thread | 0.13 to 0.19 s per simulated second (Brian2: 3.5 s) |
| Speed, portable build (MSVC, no AVX2), 1 thread | 0.39 to 0.54 s per simulated second |

Phase times per simulated second (AVX2 build): update 0.05 s for about 12,950
active neurons (0.39 ns per neuron per step), threshold and rest check 0.03 s,
spike delivery 0.06 s, Poisson and reset 0.005 s. More threads add little at
this size.

The float32 build snaps |g| < 1e-5 mV to 0, and v within 7.6e-4 mV of rest (with
g = 0) to rest. This avoids slow denormal arithmetic and lets neurons leave the
active set. The exact tests use `snap_eps=0`.

## Git

- `main`: current engine.
- tag `reference-dense`: the first, simpler version (per-neuron active list,
  no packing or AVX2), kept as a reference.
