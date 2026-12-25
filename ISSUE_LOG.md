# FlyDog issue log

One entry for each error or issue we find, so that we can look it up when
writing the report. Newest entry at the bottom. When a test shows something
unexpected, add an entry the same day, even if the cause is still unknown.

| # | Found | Issue | Status |
|---|---|---|---|
| 1 | 24 Dec 2026 | [Engine stays slow after the blue ball disappears](#1-engine-stays-slow-after-the-blue-ball-disappears) | Fixed in code, still to be checked on the Pi |
| 2 | 24 Dec 2026 | [Green ball gives no clear turn direction](#2-green-ball-gives-no-clear-turn-direction) | Fixed in simulation, not yet tested on the robot |
| 3 | 24 Dec 2026 | [The two sides of the brain are not mirror images](#3-the-two-sides-of-the-brain-are-not-mirror-images) | Worked around in simulation, not yet tested on the robot |
| 4 | 24 Dec 2026 | [Smell inputs set the whole brain alight](#4-smell-inputs-set-the-whole-brain-alight) | Avoided by using vision inputs instead |
| 5 | 24 Dec 2026 | [The brain is too slow per camera frame on the Pi](#5-the-brain-is-too-slow-per-camera-frame-on-the-pi) | Open |
| 6 | 24 Dec 2026 | [P9 does not fire for a ball to one side](#6-p9-does-not-fire-for-a-ball-to-one-side) | Worked around by deciding "walk forward" outside the brain |
| 7 | 25 Dec 2026 | [The robot stands still forever when half a green ball is at the edge](#7-the-robot-stands-still-forever-when-half-a-green-ball-is-at-the-edge) | Fixed, works on the Pi with fake motors |
| 8 | 25 Dec 2026 | [One glimpse of the blue ball ends the waiting too early](#8-one-glimpse-of-the-blue-ball-ends-the-waiting-too-early) | Fixed, covered by a test |
| 9 | 25 Dec 2026 | [The robot ignores a green ball on its right](#9-the-robot-ignores-a-green-ball-on-its-right) | Explained: the ball was outside the camera's view |
| 10 | 25 Dec 2026 | [Saving a photo makes the guard stop the robot](#10-saving-a-photo-makes-the-guard-stop-the-robot) | Fixed, checked on the robot |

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
**Status:** open.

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

### A third cause, found the same day

The engine was never using the Pi's vector instructions (NEON) at all. DESIGN.md
said the two main loops would be vectorised on ARM, and the compiler did not do
it. Those two loops are about 90% of the compute time in the scenes we measured.
Hand-written NEON versions are in PR 3, together with `tools/engine_bench.py`.
They give bit-identical results on an emulated ARM processor, but the speed-up
on the Pi has not been measured yet, so these numbers may all improve.

### Still open

- A and B are over budget on the engine as measured. PR 3 may change that; it
  needs to be run on the Pi before we know.
- Setting D, 50 ms of brain time per frame, is inside the budget at 101 ms and
  steers correctly once the decoder stops averaging across a change of scene
  (see entry 7 if that is written up separately). That is the fallback if NEON
  does not arrive in time.

### Lesson for the report

Measure on the machine that will run it. The laptop figures were three times too
optimistic, and the one scene we were least attached to, walking forward, was
the most expensive of all.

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

## 7. The robot stands still forever when half a green ball is at the edge

**Found:** 25 December 2026, in the simulation of the whole chain (real fly
brain, fake motors, pretend robot in a pretend room)
**Part:** the layer before the brain, `before_brain.py` in the
[flydog-robot](https://github.com/drsp3ed/flydog-robot) repo. Not the engine.
**Status:** fixed, works on the Pi with fake motors

### What we saw

Green ball on the left, blue ball on the right. The robot did the right thing
at first, then stopped and never moved again:

| Time | Movement |
|---|---|
| 0.2 s | turns right on the spot, away from green |
| 2.3 s | green is out of view, walks towards blue, which is now on its left |
| 3.3 s | stops |
| 3.3 to 45 s (end of the run) | still stopped |

### How it was detected

Not by the automatic check: it said PASS, because it only looked at whether the
robot walked while seeing green and whether it turned the right way. In a
5-second run the stop at 3.3 s was the last line printed. We repeated the same
situation for 45 seconds, and "stop" was still the last line.

### Why it happened

1. A ball must look round before we trust it, so that other green things are
   not taken for the ball.
2. Something green that is not round made the robot stop and wait for a better
   look, because it must never walk towards green.
3. While turning left towards blue, the robot saw the green ball again, cut in
   half by the edge of the picture. Half a ball is not round.
4. The robot stood still, so the picture never changed, so the ball never
   became round. Each rule was sensible alone; together they were a trap.

### How we fixed it

Green that is not round still stops the robot at once. If it is still there on
the third picture in a row (after about 0.4 s), it now counts as a green ball
and the robot turns away from it. The number is `UNROUND = 3` in
`before_brain.py`.

### How we checked it

- The same 45-second run: the robot stops, turns away from green, tries again,
  and after three rounds gets past green. It stops close to blue at 14.1 s.
- The simulation now runs this situation for 17 s and fails if the robot does
  not reach blue. All 10 situations pass.
- A new check in `tests/test_logic.py` covers green that never looks round.
- On the Pi with the real camera, real balls and fake motors, green did not look
  round at first on two occasions. Both times the robot stopped, and about half
  a second later it went on and turned away.

### Still open

- Not tested with real motors.
- Any green object, not only a ball, now makes the robot turn away. Keep other
  green things out of the test area.

### Lesson for the report

"Stop and wait" is only safe if something can end the waiting. A robot that
waits for a better picture must do something to get one. And a test that passes
only proves what it checks: ours checked that the robot did nothing wrong, not
that it reached the ball.

---

## 8. One glimpse of the blue ball ends the waiting too early

**Found:** 25 December 2026, in the first run on the Pi with the real camera,
real balls and fake motors
**Part:** the layer before the brain, `before_brain.py` in the
[flydog-robot](https://github.com/drsp3ed/flydog-robot) repo. Not the engine.
**Status:** fixed, the exact case is now a test; not yet seen again on the Pi

### What we saw

When blue is very close, the robot stops. If blue then vanishes, the robot
should stand still for 2 s, because the ball is probably still in front of it.
In the log of the run:

| Time | Camera | Robot |
|---|---|---|
| 178.7 s | blue very close | stops |
| 178.9 s | no blue | stands still, as it should |
| 179.9 s | blue further away, on the right | starts walking |
| 180.2 s | no blue | keeps walking |

It started walking about 1.2 s after blue was very close, instead of waiting 2 s.
With real motors it could have walked into the ball.

### How it was detected

By reading the printed decisions of the run line by line. Every turn was
correct, so the run looked perfect at first sight. The simulation did not show
the problem, because its camera never loses a ball that is in view.

### Why it happened

Seeing blue at a normal distance cancelled the waiting, even if it was seen in
only one picture. Everywhere else in the code a ball must be seen in two
pictures before it is trusted; this rule was missing here.

### How we fixed it

During the 2 s, blue must be seen in two pictures in a row before the robot
walks again. If blue never vanished and simply moved away, the robot follows it
at once, as before.

### How we checked it

- A new test in `tests/test_logic.py` repeats what the Pi saw. It fails on the
  old code and passes on the new code.
- A second 90 s run on the Pi with fake motors gave the timing of the whole
  chain, from picture to command, with the camera and ROS running: 438
  pictures, typical 49.4 ms, worst 163.3 ms. That is within the 200 ms between
  two pictures, and well within the 750 ms after which the motor guard stops
  the robot.

### Still open

- Why the camera loses a very close ball. It may be the light, a hand in front
  of the ball, or the ball being cut off by the picture.
- Not tested with real motors.

### Lesson for the report

A simulation only contains the problems we thought of. Ours had a perfect
camera, so it could not find a fault that needs an imperfect one. A short run
with the real camera, before the real motors, found it safely.

---

## 9. The robot ignores a green ball on its right

**Found:** 25 December 2026, in the first runs on the real robot with balls
**Part:** the camera's field of view. Not the code and not the brain.
**Status:** explained, no code change needed

### What we saw

We did four short live runs, one ball in each. Blue on the left, blue on the
right and green on the left all gave the correct turn. With green on the right
the robot did not turn at all and walked straight on.

### How it was detected

We watched the robot, then read the brain log. For the whole green-right run it
had only one line: scene "nothing", walk straight. So the brain was never asked,
and the problem had to be before it. Something green that is not round would have
been logged as "green_unsure", so the camera code had found no green at all.

The camera preview in the browser then showed that the ball had been outside the
picture.

### Why it happened

The camera only sees what is in front of the robot. A ball placed too far to the
side is not in the picture, and then walking straight is the correct behaviour.

### How we fixed it

Only by placing the ball inside the picture, and checking that in the preview
before a run.

### How we checked it

With the ball in view, all four directions work on the real robot: blue left,
blue right, green left and green right.

We also looked at how far away a ball is recognised on the lab floor: about 1 m,
and up to 1.2 m against a contrasting background. The lamps are about 3 m above
the floor, so the lower half of a ball is poorly lit, which limits the distance.

### Still open

- A ball outside the picture is ignored, and the robot does not look around for
  one. That is a limit of the design, to be mentioned in the report.

### Lesson for the report

When the robot does nothing, first find out which part did nothing. The log has
one line for what the camera saw, what the brain answered and what the robot
did, so one look was enough to rule out the brain.

---

## 10. Saving a photo makes the guard stop the robot

**Found:** 25 December 2026, first live run with obstacle avoidance, 6 cm/s
**Part:** `robot_loop.py` in flydog-robot
**Status:** fixed (flydog-robot PR 8), checked on the robot

### What we saw

The robot followed the blue ball and avoided a box for 33 seconds. Then Amil put
a leg in front of it. It turned away, and stopped:

    GUARD STOPPED THE ROBOT: COMMAND_TIMEOUT. Start again to continue.

The guard does this when the newest command is based on a picture older than
0.75 s. It is the safety rule working as intended, but nothing was wrong with the
robot's surroundings.

### How it was detected

From the two log files of the run. Every picture has a number, so it can be
followed through both programs:

| Picture | Obstacle | Taken at | Command sent at | Age of the picture |
|---|---|---|---|---|
| 163 | none | 33.06 s | 33.11 s | 52 ms |
| **164** | **new, on the right** | 33.28 s | **33.88 s** | **596 ms** |
| 165 | none | 33.81 s | 33.90 s | 88 ms |
| 166 | none | 34.04 s | 34.07 s | 38 ms |

- Picture 164 was taken on time, but was already 565 ms old when it reached the
  brain. Normal is about 30 ms. The brain itself needed only 31 ms.
- The last command the guard had was based on picture 163, taken at 33.06 s. Its
  0.75 s ended at **33.81 s**. The next command came at 33.88 s, 0.07 s too late.
- Pictures 165 and 166 were fast again, but by then the guard had already stopped
  the robot. It never starts again by itself. `robot_loop.py` asks the guard only
  every 0.5 s whether all is well, so it noticed a moment later.

At first sight the program seemed to go silent *after* picture 166. The times show
that the real gap was before picture 164.

### Why it happened

`robot_loop.py` did everything in one loop: take a picture, look for balls and
obstacles, send it to the brain, pass on the command, write the log. For every
*new* obstacle it also saved a photo to the SD card, before sending the picture to
the brain. While the photo is being saved, everything else waits.

Usually that takes no noticeable time: the photos of the three earlier obstacles
(pictures 30, 98 and 160) caused no delay. But an SD card is sometimes busy for
half a second. That happened at picture 164, the fourth new obstacle.

We did not measure the SD card itself. The evidence is that the delay lies between
taking picture 164 and sending it, and that saving the photo is the only step there
that uses the disk.

### How we fixed it

Photos, log lines and terminal output are now handled by a second thread. The main
loop only hands them over and goes on. The guard and its 0.75 s limit did not change.

When the guard stops the robot, the program now also prints how long it was stuck
itself and how long the camera sent nothing.

### How we checked it

- A test with a pretend disk that needs 1 s per photo: the old code is stopped by the
  guard with the same message, the new code keeps walking.
- A test with a camera that goes silent: the guard still stops the robot.
- All 17 simulated runs with the real brain pass.
- On the real robot, the same evening: Amil ran it again with the fix, and the guard
  stop did not come back.

### Still open

- An SD card is only slow now and then, so one good run is not proof for ever. If it
  comes back, the line "In the last 2 s" shows whether the program or the camera paused.

### Lesson for the report

A step that is fast on average can still be slow once in a while. In a loop with a
deadline, the worst case counts, not the average. So a loop that controls motors
should never wait for a disk, a screen or a network.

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
