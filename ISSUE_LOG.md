# FlyDog issue log

One entry for each error or issue we find, so that we can look it up when
writing the report. Newest entry at the bottom. When a test shows something
unexpected, add an entry the same day, even if the cause is still unknown.

| # | Found | Issue | Status |
|---|---|---|---|
| 1 | 24 Dec 2026 | [Engine stays slow after the blue ball disappears](#1-engine-stays-slow-after-the-blue-ball-disappears) | Fixed, test passes on the Pi, live blue-ball test still to be repeated |
| 2 | 24 Dec 2026 | [Green ball gives no clear turn direction](#2-green-ball-gives-no-clear-turn-direction) | Fixed in simulation, not yet tested on the robot |
| 3 | 24 Dec 2026 | [The two sides of the brain are not mirror images](#3-the-two-sides-of-the-brain-are-not-mirror-images) | Worked around in simulation, not yet tested on the robot |
| 4 | 24 Dec 2026 | [Smell inputs set the whole brain alight](#4-smell-inputs-set-the-whole-brain-alight) | Avoided by using vision inputs instead |
| 5 | 24 Dec 2026 | [The brain is too slow per camera frame on the Pi](#5-the-brain-is-too-slow-per-camera-frame-on-the-pi) | Fixed for setting A, still to be checked with the camera and ROS running |
| 6 | 24 Dec 2026 | [P9 does not fire for a ball to one side](#6-p9-does-not-fire-for-a-ball-to-one-side) | Worked around by deciding "walk forward" outside the brain |

Problems solved while the engine was first being built are in
[DESIGN.md, section 5](DESIGN.md#5-problems-i-ran-into-and-how-i-solved-them).

---

## 1. Engine stays slow after the blue ball disappears

**Found:** 24 Dec 2026, in a log recorded on the Pi on 17 Dec 2026
**Part:** C++ brain engine (`src/brain.cpp`), float32 build
**Status:** fixed. The test passes on the Pi too. The live blue-ball test still has
to be repeated.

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
  drop to about 1 ms, but only one or two frames after blue disappears, because
  active neurons need 150 to 200 ms to get back to rest (issue 5). The link
  between this bug and all of the 137 ms is a conclusion from the small networks,
  not yet a measurement.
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

## 4. Smell inputs set the whole brain alight

**Found:** 24 Dec 2026, in simulations of the whole brain on a laptop, on the
first test of the candidate input neurons.
**Part:** the model itself (the FlyWire v630 connectome with Shiu et al.'s
parameters), not our code
**Status:** avoided. We use vision inputs instead. The behaviour of the smell
pathway is unchanged and is a property of the model.

### What we saw

The first plan was to use smell neurons, because they already carry a meaning
for the fly: DM1 responds to food smells (attractive, our blue ball), and DA2
to geosmin, a sign of mould (aversive, our green ball). V, the carbon dioxide
pathway, was the other candidate for green.

Driven at 150 Hz, all three did the same thing. About 8,000 neurons fired, the
brain produced 280,000 to 460,000 spikes a second, and the activity kept going
after the input was switched off. The output neurons we care about looked
almost identical for blue and for green, and the left DNa02 always won
whichever side was stimulated, so no direction could be read out.

Below the level that starts the burst, the same output neurons were silent.
There was no middle setting that gave a usable signal.

### How it was detected

1. We stimulated DM1, DA2 and V in turn, left side, right side and both, and
   compared the output neurons. The patterns were nearly the same, which was
   the opposite of what we needed: blue and green have to be distinguishable.
2. We lowered the input rate step by step and recorded when the burst started
   and what the outputs did below it.
3. We suspected our own engine first, so we ran the same stimulation in Brian2,
   the original published code, on the same connectome. It gave the same burst,
   so the engine was not at fault.

### Why it happened

The model marks 150 local neurons of the antennal lobe, the brain's smell area,
as net excitatory. The antennal lobe is densely connected, so those neurons
excite each other and the activity feeds itself: once it starts, it no longer
needs the input. Silencing those 150 neurons, or making them inhibitory, stops
the burst. In the real fly most of these local neurons are inhibitory, and the
real antennal lobe has gain control; the model does not reproduce that.

With the burst removed, DM1 and V still produced nearly the same output, and
DA2 reached none of our four candidate output neurons at all. So the smell
pathway was unusable for us even without the burst.

### How we avoided it

We switched to vision inputs, which is also closer to what the robot has: a
camera, not a nose. LC10a for the blue ball and LC16 for the green one. Neither
causes a burst, both give a clear left/right difference, and they are easy to
tell apart in the outputs.

### Still open

- We did not change the model. Anyone stimulating the smell pathway in this
  connectome will see the same burst.
- Whether a corrected antennal lobe (inhibitory local neurons) would make the
  smell pathway usable is an open question. We did not pursue it, since vision
  fits the robot better.

### Lesson for the report

A published whole-brain model can reproduce one experiment faithfully and still
behave unreasonably somewhere else. Before trusting a pathway, check that a
stronger input gives a stronger response and that the activity stops when the
input stops. We also learned to reproduce a surprise in the original code
before blaming our own.

---

## 5. The brain is too slow per camera frame on the Pi

**Found:** 24 Dec 2026, timing the chosen inputs on the Raspberry Pi with
`tools/pi_timing.py` and `tools/pi_tune.py`, engine only, no ROS and no motors.
**Part:** the C++ brain engine on the Pi, and how much of the brain we drive
**Status:** fixed for setting A, engine alone. Still to be checked with the camera
and ROS running.

### What we saw

A camera frame gives the brain 200 ms. With 30 cells per side at 150 Hz and
100 ms of brain time per frame, the Pi took:

| Scene | Time for one frame |
|---|---|
| Nothing seen (first frame after a reset) | 0 ms |
| Blue to one side | 257 to 265 ms |
| Blue in the centre (the LC9 input, since dropped) | 402 ms |
| Green to one side | 70 ms |
| Obstacle in the centre | 303 ms |

The second script, which plays a sequence of scenes without resetting the brain
in between, was worse, and the times climbed as the run went on: from 50 ms at
the start to 333 ms by the end, with "nothing seen" costing 119 to 354 ms in
the middle of a run.

The Pi is about 3.3 times slower than the laptop we develop on, which is in line
with the earlier sugar measurements.

### How it was detected

We wrote a standalone timing script, with the neuron IDs inside it, so that the
cost per frame could be measured on the Pi without ROS or the motors, and ran
it for the settings we were choosing between.

### Why it happened, as far as we know

Two causes, one certain and one likely.

1. **We were driving far more of the brain than necessary.** In simulation, the
   blue signal survives with 10 cells per side at 100 Hz instead of 30 at 150,
   and still leaves a margin of 70 to 130 Hz where 12 is enough. The cost
   follows the number of neurons that are active, so this is the main handle we
   have.
2. **Issue 1, the stuck neurons, is probably still in play.** The Pi had not
   been rebuilt with that fix when these numbers were measured. The climbing
   times, and the expensive "nothing seen" rows in the middle of a run, are what
   that bug looks like. Note that the 0 ms idle row in the first script does not
   contradict this: it was the first scene after a reset, so nothing had been
   left active yet. We read that row as proof the fix was present, and we were
   wrong.

### What we are doing about it

- Rebuilding the Pi engine with the issue 1 fix and measuring again.
- Using the smallest input that still steers: 10 ranked cells per side for blue.
- Green needs more, 60 to 74 cells, and is the expensive half now.
- Dropping the LC9 forward input, which was the single most expensive scene, and
  deciding "walk forward" in the layer before the brain instead.

### After the rebuild (same day)

The Pi was rebuilt with the issue 1 fix, `tests/test_rest.py` passes there, and
the same sequence was measured again:

| Setting | Worst frame before the fix | After |
|---|---|---|
| A: blue 10 cells, green 60, 100 ms frames | 333 ms | 243 ms |
| B: blue 10 cells, green 74, 100 ms frames | 354 ms | 274 ms |
| C: blue 10 cells, green 40, 100 ms frames | 307 ms | 165 ms |
| D: blue 10 cells, green 60, 50 ms frames | 163 ms | 101 ms |

So the fix helped by roughly a quarter, but A and B are still over the 200 ms
budget, and the "nothing seen" frames still cost 45 to 274 ms instead of the
0 to 1 ms we predicted.

We then measured what happens after a ball leaves, frame by frame, on the
laptop:

| Frames after the ball leaves | Neurons still active | Time for that frame |
|---|---|---|
| 1st | about 10,000 | 13 to 17 ms, nearly a full frame |
| 2nd | about 130 | 3 to 4 ms |
| 3rd onwards | 0 | 0 ms |

So the prediction was wrong in a way the fix cannot help: a neuron that was
driven does not return to rest within one frame. It takes about 150 to 200 ms
for the brain to go quiet, whatever the frame length, because that is how long
the voltages take to decay. The first "nothing seen" frame after a ball is
therefore expensive by nature, and only the frames after it are free.

### A third cause, found the same day: one neuron at a time

The engine was never using the Pi's vector instructions (NEON). The next
sections tell how we found that, what we changed, and what it gave (PR 3).

### How we made the engine faster

**Step 1: profile before changing anything.** `tools/engine_bench.py` plays
setting A's 13 scenes on the full brain (127,400 neurons, 14.7 million
connections) and splits the time of every frame into the phases of a time step.
In the plain build, on the Pi:

| Phase | What it does | Share of the time |
|---|---|---|
| Update | moves `v` and `g` of every active neuron 0.1 ms forward | 59% |
| Check | looks for neurons that spike or are back at rest | 27% |
| Delivery | adds each spike to all neurons it connects to | 13% |
| Input and reset | random input spikes, reset after a spike | less than 1% |

A frame of 100 ms is 1,000 time steps, and up to 35,000 neurons were active on
average, so the first two phases handle up to 35 million neurons per frame.
They were the ones to speed up.

**Step 2: find out why these loops were slow.** The Pi 5's processor
(Cortex-A76) has 128-bit registers that hold 4 float32 numbers, and NEON
instructions that calculate with all 4 at once. This is called SIMD: single
instruction, multiple data. DESIGN.md said the compiler would use them by itself.
We asked the compiler for its report (`-fopt-info-vec-missed`), and it said:

    not vectorized: control flow in loop

The loops contain decisions: is this neuron refractory, is `g` almost zero, is
`v` almost at rest? A plain loop jumps to different code depending on the
answer. Four neurons in one register can't jump to different places, and the
compiler did not manage to rewrite the loop without jumps. So it handled one
neuron at a time. The PC never had this problem, because its version of these
loops (AVX2, 8 neurons at a time) was already written by hand.

**Step 3: write the two loops by hand with NEON** (`src/brain.cpp`).

- **Update, 4 neurons at a time.** The jumps are replaced by masks. For each
  decision, the code calculates both outcomes for all 4 neurons, compares, and
  gets a mask with all bits 1 for "yes" and all bits 0 for "no". A select
  instruction then picks the right outcome for each neuron.
- **Check, 8 neurons at a time.** It only asks: does any of these 8 spike, or is
  any back at rest? The answer is nearly always no, and all 8 are done. If it is
  yes, the 8 are looked at one by one with the plain code.

**Step 4: prefetching in spike delivery.** One spike goes to about 115 neurons
on average, and they are scattered over the whole brain, so their data is
scattered over the memory. Main memory is much slower than the processor, which
often has to wait for it. But the list of targets is known in advance, so the
engine now asks for the data of the target 16 places ahead while it works on the
current one. By the time it gets there, the data has often arrived. A prefetch
is only a hint to the processor and cannot change a result.

**Tried on paper and dropped:** doing the update and the check in one pass. A
model of the processor (`llvm-mca`) predicted a gain of only about 3%, which was
not worth more complicated code.

### Results on the Pi

`tools/engine_bench.py`, setting A (blue 10 cells, green 60, 100 ms frames), old
build against new, engine only, one processor core:

| Time over all 13 frames | Before NEON | With NEON | Faster by |
|---|---|---|---|
| Updating active neurons | 835 ms | 284 ms | 2.9x |
| Checking for spikes and rest | 381 ms | 132 ms | 2.9x |
| Delivering spikes | 188 ms | 159 ms | 1.2x |
| Total | 1,410 ms | 580 ms | 2.4x |
| **Worst frame** | **249 ms** | **101 ms** | 2.5x |

Setting A is now well inside the 200 ms budget. Its worst frame over the whole
day:

| Engine | Worst frame, setting A |
|---|---|
| Original | 333 ms |
| With the issue 1 fix (stuck neurons) | 243 ms |
| With NEON and prefetching too | 101 ms |

(The 249 ms in the table above and the 243 ms here are the same engine, measured
with two different scripts.)

### Why 3x and not 4x

- **NEON needs more instructions per round.** The plain update loop takes about
  21 instructions for 1 neuron. The NEON loop takes 25 for 4 neurons, partly
  because it always calculates both outcomes of every decision. That is 3.4
  times fewer instructions per neuron, not 4.
- **The plain code was not strictly one thing at a time either.** The processor
  can start up to 4 simple instructions at once, but only 2 NEON calculations.

In time, the update went from 3.8 to 1.3 nanoseconds per neuron per step, about
9 to 3 clock cycles at 2.4 GHz. The processor model gives 2.6 cycles for the NEON
loop, assuming it never waits for memory. So the new loop is close to what this
design can reach, and waiting for memory costs it little.

The total improved by less than 3x (2.4x) because delivery only became 1.2x
faster. Speeding up one part makes the rest count for more: delivery was 13% of
the time and is now 27%. This is known as Amdahl's law.

### How we checked that the results are identical

The NEON loops do the same float32 operations in the same order as the other
versions. The build also forbids combining a multiplication and an addition into
one instruction (`-ffp-contract=off`), because that rounds differently. So the
results should be equal to the last bit, and we tested exactly that:

| Check | Result |
|---|---|
| Full brain, 13 scenes, on an emulated ARM processor against the old engine on x86 | every spike and every final `v` and `g` identical |
| The same with 4 threads | identical |
| Exact mode (`snap_eps=0`), 4 scenes, NEON against plain loops | identical |
| Comparisons with Brian2 (`test_exact.py`, `test_poisson.py`) on x86 | pass |
| Old build against new on the real Pi, 13 scenes | identical |

The emulator let us find mistakes without a Pi, but it says nothing about speed.
Only the Pi could show that.

### Still open

- Measure again with the camera and ROS running, because they share the
  processor with the brain.
- Settings B, C and D have not been measured with the NEON version.
- If we need more speed, spike delivery matters more than before. The engine also
  uses only one of the Pi's 4 cores.

### Lesson for the report

- Measure on the machine that will run it. The laptop figures were three times
  too optimistic, and the one scene we were least attached to, walking forward,
  was the most expensive of all.
- Don't assume the compiler did something. Ask it for its report.
- Profile first. Without the profile we might have worked on spike delivery,
  which was only 13% of the time.

---

## 6. P9 does not fire for a ball to one side

**Found:** 24 Dec 2026, in the Pi timing run and in simulations on the laptop.
**Part:** the choice of output neurons, and the layer between the brain and the
motors
**Status:** worked around. "Walk forward" is now decided outside the brain.

### What we saw

The plan had three readings from the brain: turn left, turn right, and walk
forward. Forward was to come from P9, a neuron known to drive forward walking
in real flies, fed by the visual input LC9.

With a ball to one side, driving LC10a, P9 stayed at 0 Hz on the Pi and 0 to
8 Hz in simulation, which is below any usable threshold. P9 only fired properly
when LC9 was driven directly, and that was the single most expensive scene we
measured: 402 ms for one frame on the Pi, twice the budget.

LC9 was also strange in a way we have not explained. Picking its 30 or 60
best-connected cells gave no P9 response at all, while 60 cells picked at
random gave 60 to 65 Hz, and all of them together gave 95 Hz. For every other
input, picking the best-connected cells helped.

### How it was detected

The timing script prints P9 next to the other outputs for every scene, so the
zeros were visible in the same run that measured the cost.

### Why it happened

In the fly, P9 is driven by LC9, and LC9 responds to a small object in a
particular part of the visual field. Our blue-ball input, LC10a, is a different
cell type, and the connections from LC10a to P9 are not strong enough in this
connectome to make it fire. We were asking the brain for a signal that this
pathway does not carry.

### How we worked around it

We dropped LC9 and stopped reading P9. The brain is now asked one question
only: which side to turn towards. The layer between the brain and the motors
decides the rest, which it can do from what the camera already told it:

- blue off to one side: walk forward while turning towards it,
- blue in the middle, or no ball at all: walk straight ahead,
- green: turn on the spot.

That also removed the most expensive scene from the system.

### Still open

- Why the best-connected LC9 cells give nothing while random ones work is not
  understood. It may be that the strongest paths from those cells pass through
  an inhibitory neuron, which our simple ranking does not account for.
- If the brain is ever asked for "forward" again, LC9 plus all its cells is what
  worked, and it costs about 0.5 s a frame on the Pi.

### Lesson for the report

A neuron being "the forward-walking neuron" does not mean it fires for whatever
we feed the brain. It fires for the input it is wired to. Where the wiring does
not carry the signal we want, the honest choice is to decide that part outside
the brain and say so, rather than stimulate the output directly and call it a
decision.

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
