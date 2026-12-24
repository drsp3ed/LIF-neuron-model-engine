# FlyDog issue log

One entry for each error or issue we find, so that we can look it up when
writing the report. Newest entry at the bottom. When a test shows something
unexpected, add an entry the same day, even if the cause is still unknown.

| # | Found | Issue | Status |
|---|---|---|---|
| 1 | 24 Dec 2026 | [Engine stays slow after the blue ball disappears](#1-engine-stays-slow-after-the-blue-ball-disappears) | Fixed in code, still to be checked on the Pi |
| 2 | 24 Dec 2026 | [Green ball gives no clear turn direction](#2-green-ball-gives-no-clear-turn-direction) | Fixed in simulation, not yet tested on the robot |
| 3 | 24 Dec 2026 | [The two sides of the brain are not mirror images](#3-the-two-sides-of-the-brain-are-not-mirror-images) | Worked around in simulation, not yet tested on the robot |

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

## 2. Green ball gives no clear turn direction

**Found:** 24 Dec 2026, in simulations of the whole brain on a laptop, while
testing the candidate input neurons. Nothing here has run on the robot yet.
**Part:** the encoder, the layer between the camera and the brain
(`neural_encoder.py`), not the brain engine
**Status:** fixed in simulation. Still to be tested on the Pi and on the robot.

### What we saw

The plan is that the camera tells the brain where each ball is, the brain
decides, and we read the decision from two output neurons, left and right
DNa02. We turn towards whichever side fires more, by at least 12 Hz.

Blue (input neurons LC10a) worked. Green (input neurons LC16) did not:

| Where the green ball is | Difference between the two sides |
|---|---|
| Far left or far right (x near 1) | 15 to 30 Hz, correct side |
| Anywhere nearer the centre (x up to 0.5) | 0 to 10 Hz, below the threshold, sometimes the wrong side |

In 30 random test scenes, about one green scene in five gave "stop" instead of
a turn. Below 100 Hz of input, green produced nothing at all.

### How it was detected

1. We built a decision rule from the measurements (turn towards the side whose
   DNa02 is at least 12 Hz higher) and ran 30 random scenes in a row, keeping
   the brain's activity running between frames, as it would on the robot.
2. Every failure was a green scene. Blue and obstacles never failed.
3. We printed the two DNa02 rates for a sweep of ball positions, which showed
   the difference collapsing as the ball moved towards the centre.

### Why it happened

The encoder splits each ball across three channels by its position: left,
centre and right. A ball at x = -0.3 gives left 0.3 and centre 0.7. We were
adding the centre channel into both sides, so a ball slightly off-centre drove
the left and right LC16 neurons almost equally. The brain then had almost no
difference to work with, and the output difference came out near zero. The
direction was lost in our own encoding, before the brain ever saw it.

Two things we tried that did not work:

- **A stronger green input (250 Hz, 400 Hz).** This made it worse. Both sides
  of the brain fired, and at 400 Hz a green ball on the left even produced a
  turn towards it. More input does not mean a clearer signal.
- **Feeding only the left and right channels and dropping the centre.** The
  difference stayed under the threshold for any ball nearer than x = 0.8.

### How we fixed it

The encoder picks a side instead of sharing the ball between both. If green is
outside a dead zone of 0.15 around the centre, only that side's LC16 neurons
are driven, at the full 150 Hz. Inside the dead zone both sides are driven,
which the robot reads as "green straight ahead" and answers with a random turn,
so that it cannot get stuck turning the same way for ever.

### How we checked it

Positions from x = 0.16 (just outside the dead zone) out to x = 1, on both
sides, with 30 and 60 LC16 cells per side, at 100 ms and 200 ms of brain time
per camera frame. Every position gave a turn away from green, with a difference
of 15 to 50 Hz, well clear of the 12 Hz threshold. The cost was 9 to 63 ms per
frame on the laptop.

### Still open

- 20 cells per side is not enough: green on the left falls below the threshold.
  30 is enough.
- A green ball dead ahead makes the brain turn left every time, not an even
  tie, so the random side has to be chosen by our own code.
- With an obstacle in view as well, the obstacle takes over the turn signal and
  green's side is lost. That only works because the obstacle alarm neuron
  (DNp04) overrides the comparison. Obstacles are parked for now.
- None of this has run on the Pi or the robot.

### Lesson for the report

When a signal is weak, check how it was encoded before blaming the brain or
turning the input up. Here the information was destroyed by our own averaging,
and a stronger input only spread the damage to both sides.

---

## 3. The two sides of the brain are not mirror images

**Found:** 24 Dec 2026, in simulations of the whole brain on a laptop, while
choosing the input neurons. Nothing here has run on the robot yet.
**Part:** the brain itself (the FlyWire v630 connectome), and therefore the
layer between the camera and the brain
**Status:** worked around in simulation by not asking the brain this question.
Still to be tested on the Pi and on the robot.

### What we saw

The plan for a blue ball straight ahead was to drive the LC10a neurons on both
sides equally and walk forward when the two output neurons, left and right
DNa02, came out about equal. They never did. With 30 cells per side at 150 Hz,
in 100 ms frames:

| Which cells | Left DNa02 | Right DNa02 | Difference |
|---|---|---|---|
| The 30 best-connected per side | 142 Hz | 88 Hz | 30 to 80 Hz, left ahead |
| 30 random per side, four different draws | 50 to 95 Hz | 0 to 5 Hz | 20 to 110 Hz, left ahead |

Our rule turns towards the side that is at least 12 Hz ahead, so the robot
would have turned left at a ball that was straight in front of it, every time.

The same bias showed up earlier: a blue ball on the right needed a much
stronger input than one on the left to produce any turn at all, which is why we
had to pick the right-hand cells by how well they connect rather than at random.

### How it was detected

We drove both sides at the same rate and printed the two output rates for each
frame, over four frames and several different draws of cells. The left side was
ahead in every single frame.

### Why it happened

The connectome is a reconstruction of one real fly brain, not a symmetrical
drawing. The left and right copies of a cell type do not have the same number
of cells (LC10a has 110 on the left and 117 on the right), nor the same
connection strengths, and the paths from the left LC10a to the left DNa02 are
stronger. The model has no mechanism that would even out the two sides, so
equal input gives unequal output. Real flies balance themselves through
development and experience; a static wiring diagram does not.

### How we worked around it

We stopped asking the brain this question. The brain is now only asked which
side to turn towards, which is what it is good at. When the blue ball is inside
a dead zone of 0.15 around the centre, or when there is no ball in view at all,
the layer between the camera and the brain drives no neurons, and the robot
simply walks forward.

### How we checked it

Positions from just outside the dead zone out to the edge of the frame, on both
sides, with 30 and 60 cells per side, at 100 ms and 200 ms of brain time per
frame. Every position gave the correct turn, at 105 to 155 Hz.

### Still open

- The bias itself is still there, and would come back in any future design that
  compares the two sides with both of them driven at once.
- One alternative we did not try: calibrating the two sides by driving the left
  at a lower rate until they balance. That would have to be redone for every
  change to the cell list, so we chose the simpler route.
- None of this has run on the Pi or the robot.

### Lesson for the report

A connectome is one individual's wiring, not a symmetrical diagram, so the same
input on the left and the right does not give the same output. A design should
ask the brain to compare two situations it can tell apart, rather than rely on
the two halves matching.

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
