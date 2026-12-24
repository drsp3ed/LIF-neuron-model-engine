# flybrain: design notes

This file explains how the engine works and why it is built this way: the
important variables, the problems I ran into and how I solved them, and every
optimisation from the first working version to the current one. For build and
usage instructions see [README.md](README.md).

---

## 0. The big picture

The fly brain demo has three layers:

| Layer | What it is | Where it comes from |
|---|---|---|
| Data | Which neurons exist and who connects to whom (FlyWire v630) | Shiu's CSV + parquet files |
| Rules | How each neuron behaves (the LIF equations and parameters) | Shiu's `model.py` |
| Simulator | The program that applies the rules to the data, step by step | Brian2 before; **this engine** now |

The engine replaces **only the simulator**. The data and the rules are Shiu's,
unchanged. Brian2 remains the referee: every behaviour of the engine was checked
against Brian2 running Shiu's own equations.

---

## 1. What the engine has to do

Shiu et al.'s model (`Drosophila_brain_model/model.py`) is a leaky
integrate-and-fire (LIF) network. Each of the 127,400 neurons has two numbers:

- `v`, the membrane voltage (mV)
- `g`, the synaptic input current, expressed in mV

They follow these equations, both marked `(unless refractory)`:

```
dv/dt = (v_0 - v + g) / t_mbr
dg/dt = -g / tau
```

- A neuron spikes when `v > v_th`.
- A spike resets the neuron (`v = v_rst`, `g = 0`) and makes it refractory for
  2.2 ms.
- 1.8 ms after a spike, each outgoing connection adds `w` to the target's `g`.
  `w` is the signed synapse count times `w_syn = 0.275 mV`.
- Stimulated neurons get Poisson input. Each event adds
  `w_syn * f_poi = 68.75 mV` straight to `v`, and these neurons have no
  refractory period.

Brian2 runs this, but it spends about 2 minutes building the network for every
trial, and then about 3.5 s of compute per simulated second on this PC. The
robot needs the brain to run continuously, in 50 ms chunks, faster than real
time on a Raspberry Pi 5. So the goal was **the same results as Brian2, much
faster, and a network that stays loaded between calls**.

The guiding rule: **copy Brian2's behaviour exactly first, make it fast second,
and after every speed change check that nothing changed**.

---

## 2. Files outside `src/`

| File | Purpose |
|---|---|
| `tools/convert_connectome.py` | Reads Shiu's two data files once and writes our own binary network file (`data/v630.bin`). The completeness CSV gives the list of neurons; its row order is the "Brian index" Shiu uses everywhere. The connectivity parquet gives one row per connection. Only three columns are read (`Presynaptic_Index`, `Postsynaptic_Index`, `Excitatory x Connectivity`), which keeps memory low on an 8 GB PC. The connections are sorted by presynaptic neuron (a *stable* sort, so the file order inside each neuron is kept) and stored in CSR form (see section 3). It also has `write_network()`, a helper to write any small hand-made network. It takes 3.7 s for v630. |
| `tools/engine_bench.py` | Runs the ball scenes on the full brain and splits each frame's time into update, threshold scan, delivery, and Poisson + reset. Given two build folders, it compares their speed and checks that spikes and final state are identical. |
| `tests/brian_ref.py` | The referee. Builds a network from plain arrays in **real Brian2**, using Shiu's equations, reset string, refractory rule, synapses and `PoissonInput` copied from `model.py`, and returns every spike as (neuron, step). `to_csr()` turns the same arrays into the engine's format, so both simulators run the identical network. It uses Brian2's `numpy` code generation, so the small tests don't need Cython compilation. |
| `tests/test_exact.py` | Spike-exact test. No random input; some neurons simply start above threshold. Runs 8 networks in Brian2 and in the engine and requires every spike to land on the same step. (1) A 7-neuron chain built to hit the tricky rules: input arriving during the refractory period, a mix of excitatory and inhibitory input, and a silenced neuron. (2) A copy of it with neuron 5 silenced. (3) Six random 1,000-neuron networks of 3 strengths (from "dies out" to 37,000+ spikes in 300 ms). Each is checked three ways: float64 exact (`snap_eps=0`), float64 with snapping, and float32 (information only, see 5.5). |
| `tests/test_poisson.py` | With Poisson input the spikes are random, so here firing *rates* are compared. A random 1,000-neuron network, 20 neurons driven at 150 Hz, 10 trials of 1 s in each simulator. It passes when the Pearson correlation of per-neuron rates is at least 0.95 (we get 0.9996) and also reports the top-20 overlap. |
| `tests/test_rest.py` | Checks that neurons get back to rest and leave the active set after their input stops ([ISSUE_LOG.md](ISSUE_LOG.md), issue 1). Doesn't need Brian2, so it also runs on the Pi. |
| `tests/sugar_test.py` | The full-brain experiment from Shiu's `example.ipynb`: the 21 sugar gustatory neurons at 150 Hz for 1 s. Prints the load time, the wall time per simulated second, the top 20 responders, the MN9 rate, and saves the rates to `data/`. Usage: `sugar_test.py [trials] [threads]`. |
| `build.bat` | Windows build. Loads the Visual Studio 2022 compiler environment (`vcvars64.bat`), puts VS's own CMake and Ninja on the PATH, builds, and copies the `.pyd` modules into `python\`. `build.bat noavx2` builds the portable version into `python_noavx2\`. |
| `CMakeLists.txt` | Builds two Python modules from the same source: `flybrain` (float32) and `flybrain64` (float64, macro `FLYBRAIN_DOUBLE`). Finds pybind11 through the conda Python. Turns on AVX2 only on x86-64 (option `FLYBRAIN_AVX2`). Uses `-mcpu=cortex-a76` on ARM. Turns off fused multiply-add on both compilers, so the PC and the Pi do the same arithmetic. |
| `README.md` | How to build, use and test the engine, plus the measured numbers. |
| `DESIGN.md` | This file. |
| `ISSUE_LOG.md` | Every error or issue found since: what we saw, the cause, the fix, and how it was checked. |
| `env_before.txt`, `env_after.txt` | The `conda list` of the `brian2` env before and after installing pybind11. They prove that pybind11 3.1.0 was the only change. |
| `.gitignore` | Keeps build output, the compiled modules and the 114 MB network file out of git. They can all be rebuilt. |
| `python/` | Where the compiled `flybrain*.pyd` modules land, so tests can import them. |
| `data/` | `v630.bin` and saved rate arrays (not in git). |

### The folders

| Folder | What it is | In git? |
|---|---|---|
| `src/` | The C++ source code (section 2b). | yes |
| `tools/` | Scripts you run once to prepare data (the converter). | yes |
| `tests/` | The checks against Brian2 and the sugar experiment. | yes |
| `data/` | Generated data. `v630.bin` is the whole brain in our format (114 MB, made by the converter). `sugar_rates_engine_<N>tr.npy` holds the firing rate of all 127,400 neurons from the last `sugar_test.py` run with N trials (a numpy array, open with `numpy.load`). | no (can be rebuilt) |
| `python/` | The compiled engine: `flybrain.cp310-win_amd64.pyd` (fast, float32) and `flybrain64...pyd` (exact, float64). A `.pyd` is a Python module written in C++, the Windows equivalent of a `.so` on Linux. `cp310-win_amd64` means "for CPython 3.10 on 64-bit Windows", so they load in the `brian2` env. Python finds them when this folder is on `sys.path`. | no (made by `build.bat`) |
| `python_noavx2/` | The same two modules built **without AVX2** (`build.bat noavx2`), see the next section. Used to test the version the Pi will run. | no |
| `build/`, `build_noavx2/` | CMake and Ninja's work folders: object files, build rules and the cache. Only needed to rebuild faster; safe to delete (the next build recreates them). | no |
| `.git/` | Git's history (hidden). Holds every commit, the tag `reference-dense` and the branch `packed-active`. | (is git) |

**Which one to import from:** normally `python/` (`sys.path.insert(0, "python")`,
then `import flybrain`). Use `python_noavx2/` only to test the Pi's code path
on the PC. The tests pick the folder from the `FLYBRAIN_DIR` environment
variable and default to `python/`.

### What "AVX2" and "noavx2" mean

A CPU normally does one calculation per instruction. **SIMD** instructions do
the same calculation on several numbers at once. **AVX2** is the SIMD
instruction set of x86 CPUs made since about 2013, including this PC's
i5-8400. One AVX2 instruction works on 8 float32 numbers, so the engine updates
8 neurons in the time of one. That is the step that took the engine from 0.93 s
to 0.15 s per simulated second (section 6).

The catch: **AVX2 exists only on x86 (Intel/AMD) CPUs.** The Raspberry Pi 5 has
an ARM CPU, which has its own SIMD (called NEON) and cannot run AVX2 code. So
the engine has two versions of its two hottest loops:

- **AVX2 version**: hand-written with AVX2 instructions. Used on x86 PCs.
- **Portable version ("noavx2")**: plain C++ that any CPU can run. On the Pi,
  the GCC compiler turns it into NEON instructions by itself. The PC's MSVC
  compiler doesn't, so on the PC it runs one neuron at a time (0.46 s per
  simulated second).

Both versions do exactly the same arithmetic in the same order, so they give
identical results (MN9 83.80 Hz in both). `build.bat noavx2` exists to test the
portable code on the PC before it goes to the Pi.

---

## 2b. The files in `src/`, piece by piece

### `src/brain.hpp`: the interface

Declares everything; the code lives in `brain.cpp`.

- **`Real`**: `float`, or `double` when compiled with `FLYBRAIN_DOUBLE`. This
  one line is what turns the same source into the fast module (`flybrain`) or
  the exact one (`flybrain64`).
- **`struct Params`**: all model constants with Shiu's defaults (mV, ms), plus
  `dt` and `snap_eps`.
- **`class Brain`**, public part (what other code may call):

| Function | What it does |
|---|---|
| two constructors | load a network file, or build one from arrays (tests) |
| `n()`, `m()`, `step()`, `ids()`, `params()` | sizes, current step, FlyWire IDs, parameters |
| `set_input_rates`, `clear_inputs` | Poisson input per neuron |
| `silence`, `set_refractory` | experiment controls |
| `run_steps` | the simulation itself |
| `set_v`, `get_v`, `get_g` | read or set the state (tests) |
| `set_record`, `spike_index`, `spike_step`, `clear_spikes`, `counts` | spike output |
| `reset_state`, `reseed` | start a new trial |
| `profile`, `clear_profile`, `active_count` | measuring speed |

- **Private part**: all the data from section 3, plus `join()`, a two-line
  helper that puts a resting neuron into the next active slot, and `rel()`,
  which converts an absolute refractory end into the int32 relative form.
- **`to_steps()`**: ms to steps with Brian2's rounding.

### `src/brain.cpp`: the engine

In file order:

1. **Includes and helpers.** `NEVER` (a "long ago" time, meaning never spiked)
   and `fb_ctz()` (index of the lowest set bit, used by the AVX2 scan).
2. **`update_kernel<SNAP>()`**: the hot loop of step 1 (section 4). An AVX2
   part handles 8 neurons at a time on x86 and a NEON part 4 at a time on 64-bit
   ARM (the Pi); a plain loop handles the rest. It is a template, so the "snap or not" choice is made
   once at compile time instead of in every iteration. `FB_RESTRICT` tells the
   compiler the arrays don't overlap.
3. **`to_steps()`, `read_into()`**: rounding helper, and reading one array
   from the network file.
4. **Constructor from file**: checks the header (`FLYB`, version 1, sizes),
   reads `ids`, `indptr`, `indices` and `weights`, multiplies the weights by
   `w_syn`, then calls `init()`.
5. **Constructor from arrays**: the same for in-memory networks. It checks
   that the arrays fit together.
6. **`init()`**: validates the network (no target out of range), computes the
   constants `A`, `B`, `G` and the 68.75 mV Poisson weight, sets the delay to
   18 steps (19 buffer slots), and allocates every state array once, at full
   size, so nothing is allocated while running.
7. **`set_input_rates()`, `clear_inputs()`**: add or update Poisson inputs.
   Like Shiu's `poi()`, a stimulated neuron gets refractory 0.
   `clear_inputs()` gives it back 2.2 ms.
8. **`silence()`, `set_refractory()`, `set_v()`**: small setters with range
   checks. `set_v` adds the neuron to the active set.
9. **`get_v()`, `get_g()`**: start from "everyone at rest" and fill in the
   active slots.
10. **`reset_state()`**: empties the active set, the delay buffer, the counts
    and the spike lists. Only the touched entries are cleared, so it is fast.
11. **`run_steps()`**: the time loop. Before the loop it switches on
    flush-to-zero (restored automatically at the end) and loads the constants
    into local variables. Each step then runs the five phases of section 4:
    update kernel (optionally split across OpenMP threads), threshold and rest
    scan (AVX2, NEON or plain) with swap-removal, delayed delivery and queueing,
    Poisson coin flips, and reset with spike recording. `lap()` adds each
    phase's time to `prof_`.

### `src/bindings.cpp`: the Python module

- **`PyBrain`**: wraps one `Brain` plus a dictionary from FlyWire ID to index
  (`id2i`, built once when loading).
  - `resolve()` turns a Python list of neurons into indices: a number below N
    is an index, anything else is looked up as a FlyWire ID (unknown IDs raise
    `KeyError`).
  - `ms_to_steps()` converts `run(ms)` into steps and rejects fractions of a
    step.
- **`make_params()`**: turns Python keyword arguments (`w_syn=0.3`, ...) into
  `Params`, and rejects unknown names so typos don't pass silently.
- **`to_array()`**: copies a C++ vector into a new numpy array.
- **`PYBIND11_MODULE`**: defines the Python class `Brain` and each method, with
  its argument names and defaults. Notes:
  - The class is `module_local` (section 5.2).
  - `run()`, `run_steps()` and loading release the GIL (`gil_scoped_release`).
  - `spike_counts()` clears the counts it returns by default, so the robot
    reads "spikes since the last tick".
  - The module name comes from `FLYBRAIN_MODULE`, set by CMake, so one source
    file builds both `flybrain` and `flybrain64`.

### Who calls what

```
Python: flybrain.Brain("data/v630.bin", seed=1)
  bindings.cpp  make_params()           keyword args -> Params
                Brain(path, ...)        (GIL released while loading)
  brain.cpp       read header + arrays, weights *= w_syn
                  init()                constants, delay slots, allocate state
  bindings.cpp  build_map()             FlyWire ID -> index dictionary

Python: brain.set_input_rates(ids, 150.0)
  bindings.cpp  resolve(ids)            IDs -> indices
  brain.cpp     set_input_rates()       poi_idx_/poi_p_, refractory 0

Python: brain.run(50.0)
  bindings.cpp  ms_to_steps(50) = 500   (GIL released)
  brain.cpp     run_steps(500): per step
                  update_kernel()       1. update
                  scan + swap-removal   2. threshold, leave active set
                  buffer slot t%19      3. deliver (join() newcomers), queue spikes at t+18
                  coin flips            4. Poisson (join() newcomers)
                  reset                 5. v, g, refractory end, counts, spike record

Python: brain.spike_counts([MN9])
  bindings.cpp  resolve(), read counts_, clear them
```

### Small choices and their reasons

- **Spikes are sorted by index each step.** That is Brian2's order. It also
  makes the order in which inputs are added into the buffer the same every run,
  so float rounding is reproducible.
- **`indptr` is int64** while targets are int32. Targets are neuron numbers
  (< 2^31), but the connection count of a future, larger connectome could
  exceed 2^31.
- **The delay buffer is a full N-sized array per slot**, not a hash map. Adding
  input is then a single `+=` with no lookup. The `mark_` bytes keep each
  neuron in the `touched_` list at most once. Memory cost: about 10 MB for 19
  slots.
- **Everything is allocated in `init()`**, at full size. The time loop never
  allocates, so its speed doesn't depend on the memory allocator.
- **Parameters are checked by name** in Python (`make_params`). A typo such as
  `wsyn=` raises an error instead of being ignored silently.
- **`run(ms)` refuses fractions of a step**, so you never silently simulate a
  different duration than you asked for.

---

## 3. Data layout and the important variables

### The network file and the CSR format

A spike of neuron `i` must reach all of its targets. CSR ("compressed sparse
row") stores this as three arrays:

- `indptr_` (int64, length N+1): neuron `i`'s connections are entries
  `indptr_[i]` up to (not including) `indptr_[i+1]`.
- `indices_` (int32, length M): the target neuron of each connection.
- `w_` (float32, or float64 in the exact build): the weight of each connection
  in mV, already multiplied by `w_syn` when loading.

So delivering a spike is one tight loop over a contiguous piece of memory. The
file also stores `ids_`, the FlyWire ID of each neuron, so the Python side can
take FlyWire IDs instead of indices. The format holds any network: the tiny test
networks use it, and v783 or a pruned brain can be converted the same way.

### Parameters and precomputed constants (`Params`, `A_`, `B_`, `G_`)

`Params` holds every number from `model.py` (in mV and ms) plus `dt` and
`snap_eps`. Brian2 integrates the equations with `method='linear'`, which is the
*exact* solution over one step. Over one step of `dt` it is:

```
g_new = g * G                         G = exp(-dt/tau)
v_new = v0 + (v - v0) * A + g * B     A = exp(-dt/t_mbr)
                                      B = tau/(tau - t_mbr) * (exp(-dt/tau) - exp(-dt/t_mbr))
```

`A_`, `B_` and `G_` are computed once in `init()`. The hot loop then does only
multiplies and adds, with no `exp()` per neuron.

### Time and refractoriness

- `step_`: the current time step (int64). Time in ms is `step_ * dt`.
- `rfc_steps_[i]`: the refractory length of neuron `i` in steps. It is 22 for
  normal neurons (2.2 ms / 0.1 ms) and 0 for Poisson-driven neurons, exactly as
  `model.py`'s `poi()` sets `rfc = 0`.
- `ref_until_[i]`: neuron `i` is refractory while `step < ref_until_[i]`. It is
  set to `t + rfc_steps_[i]` when the neuron spikes. This equals Brian2's rule
  `not_refractory = (t - lastspike) >= refractory`, but needs one comparison
  instead of a subtraction and a comparison.
- `to_steps()` converts ms to steps with Brian2's own rounding formula
  (`int((t + 0.001*dt) / dt)`), so 2.2 ms becomes 22 steps, not 21, even though
  2.2/0.1 is 21.999... in floating point.

### The active set (packed)

The key idea: **a neuron at rest (`v == v_0` exactly and `g == 0`) stays at rest
forever unless input arrives.** Plug it into the update formula and it gives back
`v_0` and 0 exactly. So it can be skipped without changing anything. In the
sugar experiment only about 13,000 of the 127,400 neurons are ever off rest at
one time.

The neurons that are off rest live in "slots", packed side by side:

| Variable | Meaning |
|---|---|
| `na_` | number of active neurons (slots `0 .. na_-1` are in use) |
| `aidx_[k]` | which neuron is in slot `k` |
| `av_[k]`, `ag_[k]` | that neuron's `v` and `g` |
| `aru_[k]` | copy of its `ref_until_`, as int32 relative to `base_` |
| `slot_[i]` | the slot of neuron `i`, or -1 if it is at rest |
| `removed_` | slots found at rest this step, emptied in the removal pass |

A neuron *not* in the active set has, by definition, `v = v_0` and `g = 0`. So
there is no global `v`/`g` array at all. `get_v()` and `get_g()` build one on
request.

- `join(i)` puts neuron `i` into the next free slot (at rest values). It is
  called when input arrives.
- Leaving: the last slot is moved into the hole (a "swap-remove"), and only that
  one neuron's `slot_` entry changes.
- Removals are processed from the highest slot down. That way the slot moved
  into a hole is never one that is itself waiting to be removed.

`aru_` is int32 rather than int64 so it fits the 8-wide AVX2 integer compare
next to 8 floats. To make int32 safe for a robot running for days, times are
stored relative to `base_`. Every 2^30 steps (about 30 hours) `base_` moves
forward and the active slots are recomputed (`rel()` clamps very old values).

### The delay ring buffer (`buf_`, `touched_`, `mark_`)

A spike at step `t` reaches its targets at step `t + 18`. The buffer has
`n_slots_ = 19` slots, one per future step, used round-robin (`t % 19`). Each
slot has:

- `buf_[slot][j]`: total input waiting for neuron `j` (a dense array of N
  values, so adding is a plain `+=` with no searching).
- `touched_[slot]`: the list of neurons that received something.
- `mark_[slot][j]`: 1 if `j` is already in that list, to avoid duplicates.

Delivery walks only the `touched_` list and zeroes what it read. So the cost is
proportional to the number of spikes times their connections, never to N.

### Poisson input (`poi_idx_`, `poi_p_`, `poi_slot_`, `rng_`)

- `poi_idx_`: the list of stimulated neurons.
- `poi_p_`: each one's probability per step (`rate * dt`, so 0.015 at 150 Hz).
- `poi_slot_`: maps a neuron to its position in that list. This lets
  `set_input_rates()` change a rate in place every robot tick without searching.
- `rng_`: a `std::mt19937_64` seeded from the constructor, so the same seed
  always gives the same run.

Brian2's `PoissonInput` with `N=1` draws one Bernoulli event per step, and so do
we.

### Spike output (`spikes_now_`, `spk_idx_`, `spk_step_`, `counts_`)

- `spikes_now_`: the spikes of the current step, sorted by neuron index (the
  order Brian2 uses).
- `spk_idx_` / `spk_step_`: every spike so far, for validation. `set_record(False)`
  turns this off for long robot runs.
- `counts_[i]`: spikes of neuron `i` since the last `spike_counts()` call. This
  is what the robot's decoder reads.

### `snap_eps`

1e-5 mV by default, and 0 (off) in the exact tests. It is the limit for `g`, and
the smallest limit for `v`. The limit actually used for `v` is `v_snap_`, which
`init()` raises to about 7.6e-4 mV in the float32 module. See sections 5.4 and
5.5.

### `prof_`

Seconds spent in each phase (update, threshold, delivery, Poisson and reset),
plus counters. Exposed as `brain.profile()`. All the speed numbers below come
from it.

---

## 4. One time step (in `run_steps`)

The order was measured from Brian2 and confirmed by the spike-exact tests:

1. **Update.** Every active, non-refractory neuron gets the exact formula.
   Refractory neurons are frozen ("unless refractory").
2. **Threshold.** A neuron spikes if `v > v_th` and it is not refractory.
   Neurons found exactly at rest leave the active set.
3. **Deliver.** The buffer slot that is due now is added to `g`. Targets that
   are refractory **drop** the input; it is thrown away, not saved for later.
   Brian2 does this because "unless refractory" also blocks writes from
   synapses. Then this step's spikes are added into the slot 18 steps ahead.
   Silenced neurons are skipped here, which is the same as Shiu setting their
   outgoing weights to 0.
4. **Poisson.** Each stimulated neuron gets an event with probability `rate*dt`,
   which adds 68.75 mV to `v` (again skipped if refractory).
5. **Reset.** Each neuron that spiked gets `v = v_rst`, `g = 0` and a new
   refractory end.

A detail that falls out of this order: input or a Poisson event on the same step
a neuron spikes is wiped by the reset in step 5, just like in Brian2.

These Brian2 behaviours were first measured with small probe networks
(`brian2_probe.py`, written for the project plan, not part of this folder). The
engine's tests confirm them on this PC's Brian2 2.5.1:

| Behaviour | What it means for the engine |
|---|---|
| Delay | A spike at step `n` lands in the target's `g` at step `n + 18`, after that step's update, so the target's `v` first moves at step `n + 19`. |
| Refractory drops input | Synaptic input arriving during the refractory period is thrown away. |
| Reset clears `g` | A spike sets `v = -52 mV` and `g = 0`. The `w = 0` in Shiu's reset string is a harmless temporary that nothing uses. |
| Poisson | One coin flip per step with probability `rate * dt`. An event adds 68.75 mV to `v` (far above the 7 mV gap), so the neuron spikes on the next step. Poisson-driven neurons have no refractory period. |
| Threshold | Refractory neurons are never tested (Brian2 adds "and not refractory"). |

The random number generator is seeded from the `seed` argument, so the same seed
always gives exactly the same spikes. `reseed()` changes it, and `reset_state()`
does not reset it, so trials in a loop differ. Brian2 uses its own generator, so
the two are only compared statistically when Poisson input is on.

The Python layer (`bindings.cpp`) adds:

- ID lookup: any number ≥ N is treated as a FlyWire ID.
- `run(ms)`: converts to steps, and refuses a duration that is not a whole
  number of steps.
- GIL release in `run()`, so other Python threads (camera, ROS) keep running.
- numpy arrays for the outputs.

---

## 5. Problems I ran into and how I solved them

### 5.1 Setup problems (before any engine code)

- **`conda run` crashed** when the inline Python check contained a newline (a
  known conda limitation). I called the env's `python.exe` directly instead.
- **Installing pybind11 with conda wanted to update openssl and the CA
  certificates** as a side effect. Harmless, but it isn't what was asked. I
  installed with `pip` instead: pybind11 has no dependencies, and a dry run
  showed only pybind11 would be added. I saved a before/after package list to
  prove nothing else changed.
- **The compiler was installed but not on the PATH** (`cl`, `cmake` and `ninja`
  ship inside Visual Studio). `build.bat` loads `vcvars64.bat` and adds VS's
  CMake/Ninja itself. The harmless "vswhere.exe is not recognized" line comes
  from that VS script.
- **`build.bat` would not run by name** from PowerShell because of a Windows
  setting that blocks running programs from the current folder
  (`NoDefaultCurrentDirectoryInExePath`). It is called by its full path.

### 5.2 "type Brain is already registered"

`flybrain` and `flybrain64` both define a Python class called `Brain`. pybind11
keeps one global registry, so importing both in the same process failed. Fix:
`py::module_local()` makes each module's `Brain` private to that module.

### 5.3 The first tests were too weak

The first test run "passed", but only the neurons that started above threshold
ever fired: the weights were too small to make anything spread. A test where
nothing happens proves nothing. I raised the weights (chain: 300 synapses, since
a single input needs about 160 to push a neuron from rest to threshold; random
networks: up to 30/60/100 synapses per connection). Now the tests cover chains
firing, recurrent activity with tens of thousands of spikes, inhibition,
refractory drops and silencing.

Brian2 also printed "internal variable ... also exists in the run namespace"
warnings, because my helper's loop variables were called `v`, `i` and `w`. They
are harmless but noisy, so I renamed the variables.

### 5.4 The engine got slower the longer it ran (denormal numbers)

In the first full-brain runs, one simulated second took 1.2 s in one trial and
4.4 s in another, and each 100 ms chunk got slower, even though the number of
active neurons stayed the same.

The cause: after an input, `g` decays by a factor of 0.98 per step. After a few
thousand steps it becomes so small (below about 1e-38) that the CPU switches to
**denormal** numbers, which x86 CPUs process up to 100x slower.

The fix has two parts:

1. **Snapping.** If `|g| < snap_eps`, set `g = 0`. If `g == 0` and `v` is
   within `v_snap_` of rest, set `v = v_0` exactly. That neuron is then exactly
   at rest and leaves the active set. The limits are tiny next to the 7 mV
   between rest and threshold: 1e-5 mV for `g`, and 7.6e-4 mV (about 1/9,000)
   for `v` in float32.
2. **Flush-to-zero.** The CPU's FTZ/DAZ mode is switched on during `run()`
   (`_mm_setcsr`) and restored afterwards, as a safety net.

Both are off when `snap_eps = 0`, so the exact tests keep full IEEE behaviour.

Choosing the limit for `v` took three attempts. The first, 1e-6, was below the
3.8e-6 spacing of float32 numbers near 52, and the slowdown continued. With 1e-5
run times became steady, so the limit looked right, but neurons still did not
get back to rest. Each step moves `v` by only `1 - A` = 0.5% of its distance to
rest, and when that is less than half the spacing, rounding gives the old `v`
back. So `v` stops at

```
spacing / 2 / (1 - A) = 3.8e-6 / 2 / 0.005 = 3.8e-4 mV
```

from rest, and every neuron that was active once stayed in the active set
forever. `init()` now computes this distance and uses twice that as `v_snap_`
(or `snap_eps`, if that is larger). [ISSUE_LOG.md](ISSUE_LOG.md), issue 1, tells
how it was found.

### 5.5 float32 does not match Brian2 spike for spike

Brian2 computes in float64. In chaotic networks a rounding difference of
1e-7 mV eventually decides whether a borderline neuron fires one step earlier or
later, and from then on the two runs diverge. That is why:

- the **spike-exact** tests use the float64 module `flybrain64` (all 8 networks
  match exactly);
- the float32 result is printed for information only. It matches exactly on the
  calmer networks and drifts on the two most chaotic ones;
- the **full brain** is judged statistically (rates, top responders, MN9), as
  planned.

---

## 6. Optimisations, in the order I made them

All numbers are for the full brain, sugar at 150 Hz, one thread, on this PC
(i5-8400). Brian2 needs 3.5 s per simulated second here, plus about 117 s of
setup per trial. After every step the exact tests, the Poisson test and the
sugar test were rerun, and MN9 stayed at exactly 83.80 Hz with the same seed,
which shows the results did not change.

### Version 1: simple active list (about 1.3 to 2.6 s per simulated second)

The first version already skipped resting neurons (section 3), with a plain list
of active neuron indices into big N-sized `v` and `g` arrays. It used two passes
(update, then threshold and removal) and stored the time of the last spike. It
was slow and erratic because of the denormal problem (5.4). After the snap fix:
**about 1.5 s**.

### Profiling

I added `prof_` timers. They showed that the update and threshold loops took
93% of the time, at about 10 to 13 ns per active neuron per step. That is far
too slow for a few multiplies.

### Tried and reverted: fusing the two passes and `ref_until`

I merged update and threshold into one pass and replaced "last spike time" with
`ref_until_` (one comparison instead of two). It was cleaner but not faster: the
cost wasn't the arithmetic.

### Tried and reverted: dense blocks of 256 neurons (6x slower)

The idea: update whole blocks of 256 neighbouring neurons with simple loops the
compiler can vectorise, skipping blocks that are completely at rest.
Measurement: the 13,000 active neurons are spread over the brain's index range,
so almost **every** block had at least one active neuron. The engine ended up
updating all 127,400 neurons every step (about 8 s per simulated second), and
MSVC did not vectorise the loop either. I reverted it. Lesson: measure where the
active neurons actually are before choosing a layout.

### Checking the coordinator's list

- Release build with `/O2 /DNDEBUG` (already right).
- No `exp()` in the loop (already right).
- No memory allocation per step (already right: the vectors keep their capacity).
- FTZ on (already right).

So the cause had to be memory access and the compiler.

### Packed active set (1.5 s to 0.93 s)

In the old layout, each active neuron meant reading `v[i]`, `g[i]` and the
refractory time from three huge arrays at scattered positions, so each array
access missed the CPU cache. Now the active neurons' `v`, `g` and refractory end
are **copied into contiguous slots** (`av_`, `ag_`, `aru_`), and the loop runs
straight through memory. Neurons only move when they join or leave, which is
rare compared to being updated every step. Swap-removal keeps that cheap. Update
cost fell from about 11 to 5 ns per neuron.

### Making MSVC vectorise (0.93 s to 0.27 s)

5 ns was still scalar code, so I asked the compiler why (`/Qvec-report:2`):

- **Reason 1200 ("loop-carried dependence")**: it could not prove that `av`,
  `ag` and `aru` don't overlap. Fix: a separate `update_kernel()` with
  `__restrict` pointers.
- **Reason 1100 ("control flow")**: MSVC does not vectorise the `?:` choices (is
  the neuron refractory? snap or not?). GCC does, but MSVC is the PC compiler.
  Fix: an **AVX2 version** of the kernel that handles 8 neurons per instruction,
  using "blend" instructions for the choices.

  It performs **exactly the same operations in the same order** as the scalar
  line `v0 + (v - v0)*A + g*B`, without fused multiply-add (`/fp:contract-`), so
  the results are bit-identical (MN9 still 83.80 Hz). The refractory end became
  int32 (`aru_`, relative to `base_`) so it fits the 8-wide integer compare.

  Update cost: **0.39 ns per neuron**.

### Vectorised threshold and rest scan (0.27 s to 0.15 s)

The scan (who spiked, who is back at rest) then took most of the time, at about
1.3 ns per neuron with two unpredictable `if`s each. The AVX2 version compares 8
neurons at once and turns the result into a bit mask (`movemask`). Since spikes
and removals are rare, the mask is usually 0 and the loop moves on; set bits are
found with "count trailing zeros" (`fb_ctz`).

Result: **about 0.15 s per simulated second**. That is about 10x faster than
version 1 and about 24x faster than Brian2's run phase, and loading is 0.3 s
instead of 117 s.

### Threads

OpenMP threads are supported (`threads=` argument), but at about 13,000 active
neurons one step is only about 15 microseconds of work. Starting threads every
step costs about as much as it saves, so 3 or 6 threads give the same speed. The
parallel path only starts above 8,192 active neurons. It may matter with much
larger stimuli or on the Pi.

### Portable build for the Pi

The AVX2 code only exists on x86-64. Without it (`build.bat noavx2`) the plain
C++ loops are used, with identical arithmetic. On the PC the portable build runs
at 0.46 s per simulated second, because MSVC leaves those loops scalar. ARM has
no `_mm_setcsr`, but snapping already keeps `g` out of the denormal range.

### NEON loops for the Pi

At first I expected GCC to turn the plain loops into NEON code by itself on the
Pi. It doesn't: its report (`-fopt-info-vec-missed`) says "not vectorized:
control flow in loop", so the Pi was computing one neuron at a time.

With the ball scenes (`tools/engine_bench.py`), 10,000 to 35,000 neurons are
active, and the plain build spends about 90% of its time on them: 61% in the
update and 27% in the threshold and rest scan, against 11% in spike delivery
(measured on a cloud x86 machine). So the update and the scan now have NEON
versions with the same operations in the same order as the AVX2 ones:

- **Update:** 4 neurons at a time instead of 8, because NEON registers hold 4
  floats.
- **Scan:** NEON has no cheap way to turn a comparison into a bit mask, so it
  only asks "is there a spiker or a neuron at rest among these 8?". The answer
  is nearly always no. If it is yes, the 8 are checked one by one.

Merging the two into one pass was considered again. A model of the Pi's
processor (`llvm-mca`) put the gain at about 3%, so they stay separate.

`-DFLYBRAIN_NEON=OFF` gives the plain loops back, for comparison.

### Prefetching in spike delivery

Each spike reaches about 115 targets scattered over the whole brain, so the CPU
often waits for memory. The targets are known in advance, so the engine now asks
for the memory of the target 16 places ahead (`FB_PREFETCH`). It is only a hint
to the CPU and never changes a result. On the cloud x86 machine it cut the
delivery time by about a quarter to a third, on the Pi by 15%.

### Measured on the Pi 5 (ball scenes, setting A, engine only)

| Time over all 13 frames (1.3 s of brain time) | Plain loops | NEON + prefetching |
|---|---|---|
| Update | 835 ms | 284 ms |
| Threshold and rest scan | 381 ms | 132 ms |
| Spike delivery | 188 ms | 159 ms |
| Total | 1,410 ms | 580 ms |
| Worst frame (100 ms of brain time) | 249 ms | 101 ms |

Spikes and final state are identical.

### Where the time goes now (per simulated second)

| Phase | Time |
|---|---|
| Update (about 12,950 active neurons) | 0.05 s |
| Threshold and rest scan | 0.03 s |
| Spike delivery (about 13,600 spikes, each to about 115 targets) | 0.06 s |
| Poisson and reset | 0.005 s |

These are PC numbers from the sugar experiment, before prefetching. Delivery is
the largest part there. The next option is the event-driven design (only update a neuron when input arrives, and predict
threshold crossings analytically). It is not needed for the current goal.

---

## 7. Design choices in short

- **C++17 core and a thin pybind11 layer.** The robot code stays in Python; only
  the hot loop is C++.
- **The network stays alive.** Unlike Brian2, which rebuilds the network for
  every trial, `Brain` is built once. `run()` continues from where it stopped,
  so the robot can call it every 50 ms forever.
- **Our own binary file.** Loading is a single file read (0.3 s), with no
  pandas/parquet at run time. That matters on the Pi.
- **One neuron model, hard-coded.** No equation parser, which keeps the code
  small and fast. Any network fits the file format.
- **float32 for speed, float64 for proof.** The same source compiles to both,
  and Brian2 is the referee for every change.
- **Brian2 behaviour copied deliberately**, including surprising details:
  refractory neurons drop input, Poisson neurons have no refractory period, and
  input on the spike step is wiped by the reset. These are what make the rates
  match.
- **Silencing = skipping the neuron's outgoing spikes**, which is identical to
  Shiu setting the weights to 0 but needs no change to the network.
- **Deterministic.** The same seed gives the same spikes, whatever the thread
  count.
- **Git history as a safety net.** The simpler version is kept as the tag
  `reference-dense`, and each optimisation is a separate commit.
- **Memory-light converter.** The PC has 7.9 GB of RAM, so the converter reads
  only the 3 columns it needs and stores compact types (int32 targets, float32
  weights). The engine holds the whole v630 brain in about 200 MB.

---

## 8. Known limits and next steps

- **The Pi has not been timed with the robot software running since the NEON
  loops were added.** The engine alone needs up to 101 ms for 100 ms of brain
  time in the ball scenes (section 6).
- **The full-brain Brian2 comparison is pending.** Full brain against Brian2
  over 30 trials (Pearson r ≥ 0.99, same top 20, MN9) is waiting for Amil's
  decision. It takes 30 to 60 minutes of PC time. So far the full brain has
  matched the expected MN9 rate (83.8 Hz against about 84 Hz), and the logic is
  proven spike-exact on smaller networks.
- **Snapping** (section 5.4) is the one deliberate difference from Brian2 in the
  float32 build. It changes `g` by less than 1e-5 mV and `v` by less than
  7.6e-4 mV.
- **Learning is not implemented.** Following the decision "innate first,
  learning as a bonus", the engine has no dopamine or plasticity yet. It would
  be added later as extra functions (for example `apply_dopamine`,
  `save_weights`) without changing the core described here.
- **Spike delivery** is now the largest cost. It can be optimised further if
  the Pi needs it.
