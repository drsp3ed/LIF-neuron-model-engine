# FlyDog issue log

One entry for each error or issue we find, so that we can look it up when
writing the report. Newest entry at the bottom. When a test shows something
unexpected, add an entry the same day, even if the cause is still unknown.

| # | Found | Issue | Status |
|---|---|---|---|
| 1 | 24 Dec 2026 | [Engine stays slow after the blue ball disappears](#1-engine-stays-slow-after-the-blue-ball-disappears) | Fixed in code, still to be checked on the Pi |

Problems solved while the engine was first being built are in
[DESIGN.md, section 5](DESIGN.md#5-problems-i-ran-into-and-how-i-solved-them).

---

## 1. Engine stays slow after the blue ball disappears

**Found:** 24 Dec 2026, in a log recorded on the Pi on 17 Dec 2026
**Part:** C++ brain engine (`src/brain.cpp`), float32 build
**Status:** fixed in code and tested on small networks. Still to be checked on
the Pi with the full brain.

### What we saw

Each camera frame gives the brain 200 ms to compute. In the live test N04
(`flydog_N04_20261217_224028.csv`, camera to brain on the Pi, brain not
driving the motors) the compute time per frame was:

| Phase | Frames | Compute time per frame (mean) | MN9 output (mean) |
|---|---|---|---|
| Before blue (without the first, start-up frame) | 54 | 0.8 ms | 0 Hz |
| Blue visible | 46 | 164 ms | 86 Hz |
| After blue disappeared | 48 | **137 ms** | 0.2 Hz |

With no input and a silent output, the last phase should have dropped back to
about 1 ms.

### How it was detected

1. The handover report noted that compute time "often remained near 137 ms"
   after blue was removed, without a confirmed cause.
2. The engine only computes neurons that are not at rest (the "active set"), so
   a high time with no input suggested that neurons were not leaving that set.
3. We reproduced it without the robot, on a random network of 2,000 neurons:
   drive 20 of them, stop the input, wait, and count the active neurons. 188
   were still active, all silent, and the furthest was 0.00038 mV from rest.

### Why it happened

After its input stops, a neuron's voltage `v` moves back towards rest (-52 mV).
Each 0.1 ms step covers 0.5% of the distance that is left, so the steps get
smaller and smaller.

The fast build stores `v` as a 32-bit number (float32). Near -52, neighbouring
float32 numbers are about 0.0000038 mV apart. When a step is smaller than half
of that gap, the result is rounded back to the old value and `v` stops moving:

    0.5% of the distance  <  0.0000038 / 2
                distance  <  about 0.00038 mV

So every neuron got stuck about 0.00038 mV from rest. The engine only counted a
neuron as "at rest" within 0.00001 mV (`snap_eps`), a distance the stuck neurons
could never reach. Every neuron that had been active once was computed forever.

The mistake was in how that limit was chosen. It was compared with the gap
between float32 numbers (0.0000038 mV), but the distance where `v` gets stuck
is about 100 times larger than the gap, because each step is only 0.5% of the
distance. The float64 build was not affected, since its rounding is much finer.

### How we fixed it

The engine now works out this distance when it starts, from the number format
and the time step, and doubles it as a safety margin: about 0.00076 mV. A neuron
with no input left (`g = 0`) that is closer to rest than this is set exactly to
rest and leaves the active set. That is about 1/9,000 of the 7 mV between rest
and the spike threshold.

Two other options were considered:

- **Raise `snap_eps` to 0.001.** This also works, but `snap_eps` is used for the
  synaptic input `g` too, which did not need to change. A fixed number would
  also be wrong again if the time step changed.
- **Check whether `v` stopped changing.** This works too, but it adds work for
  every neuron on every step, and the version the Pi uses measured slower.

### How we checked it

| Check | Before | After |
|---|---|---|
| 2,000 neurons: active 1 s after the input stops | 188 | 0 |
| Same network: spikes while the input is on | 6,005 | 6,005 |
| 20,000 neurons: active 1 s after the input stops | 2,850 | 0 |
| Same network: compute per 200 ms after the input stops (cloud machine, build without AVX2) | 12 to 23 ms | about 0.4 ms |
| Same network: spikes in 3 s with the input on | 44,613 | 44,613 |

The comparisons with Brian2 also still pass (`tests/test_exact.py` and
`tests/test_poisson.py`). The new test `tests/test_rest.py` fails on the old
engine and passes on the new one, so this bug cannot come back unnoticed.

### Still open

- Repeat the N04 test on the Pi with the full brain. We expect the 137 ms to
  drop to about 1 ms, but the link between this bug and all of the 137 ms is a
  conclusion from the small networks, not yet a measurement.
- This does not solve the 164 ms while blue is visible. Those neurons really are
  busy.

### Lesson for the report

A limit for "close enough to zero" has to be compared with where the calculation
actually stops, not only with the precision of the number format.

---

## Template for a new entry

Copy this to the end of the log (above this template) and add a row to the table
at the top.

    ## N. Short title: what went wrong

    **Found:** date, and in which test
    **Part:** which program or hardware
    **Status:** open / fixed / fixed, still to be checked

    ### What we saw
    ### How it was detected
    ### Why it happened
    ### How we fixed it
    ### How we checked it
    ### Still open
