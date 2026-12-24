"""Where does the engine's time go, and is a new build faster than an old one?

Runs the ball scenes of tools/pi_tune.py, setting A (blue 10 cells, green 60
cells, 100 Hz, 100 ms of brain time per frame, state kept between frames), and
splits the time of every frame into the four phases of a step. It takes a few
seconds.

    python3 tools/engine_bench.py                     # the build in python/
    python3 tools/engine_bench.py python_old python   # old against new

With two folders it also checks that both builds give exactly the same spikes
and the same final state.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAME_MS = 100.0
HZ = 100.0
REPEATS = 3  # the fastest repeat of each frame is reported

CELLS = {
    "LC10a_left": [
        720575940619335077, 720575940629568300, 720575940614977959, 720575940619116885,
        720575940611121557, 720575940603949024, 720575940631293324, 720575940622052301,
        720575940628395080, 720575940631333713,
    ],
    "LC10a_right": [
        720575940631264140, 720575940613429782, 720575940622366448, 720575940613953442,
        720575940658842753, 720575940625442306, 720575940637344590, 720575940625246845,
        720575940622838460, 720575940621204417,
    ],
    "LC16_left": [
        720575940637662790, 720575940610633714, 720575940621623393, 720575940628545406,
        720575940624412222, 720575940625701769, 720575940614402966, 720575940603452384,
        720575940614341938, 720575940604749758, 720575940632496865, 720575940626742769,
        720575940614082966, 720575940622319913, 720575940625307748, 720575940624021325,
        720575940623179703, 720575940613068083, 720575940638927960, 720575940635559322,
        720575940638425277, 720575940637952846, 720575940617914693, 720575940611787493,
        720575940611607779, 720575940623368629, 720575940622018698, 720575940618566657,
        720575940628499582, 720575940610397845, 720575940614680076, 720575940619272980,
        720575940612946686, 720575940621207005, 720575940623143060, 720575940627030790,
        720575940631576367, 720575940632108257, 720575940630914863, 720575940634188907,
        720575940621101662, 720575940633246399, 720575940628513015, 720575940611004851,
        720575940640228736, 720575940622419480, 720575940629996741, 720575940620490093,
        720575940622253704, 720575940634780517, 720575940619646191, 720575940627179270,
        720575940628995884, 720575940631233581, 720575940619663343, 720575940620512261,
        720575940630308163, 720575940613261795, 720575940620238576, 720575940604053350,
    ],
    "LC16_right": [
        720575940626517129, 720575940624593982, 720575940607361481, 720575940613168554,
        720575940614376498, 720575940631086151, 720575940628309416, 720575940636087006,
        720575940626611026, 720575940614702815, 720575940616831718, 720575940627066884,
        720575940629640960, 720575940628456196, 720575940620443508, 720575940622014758,
        720575940615989972, 720575940614646495, 720575940631414223, 720575940617990454,
        720575940637448681, 720575940638881699, 720575940628309160, 720575940613540527,
        720575940618798040, 720575940628789374, 720575940619317524, 720575940627874832,
        720575940625648009, 720575940619646913, 720575940618214360, 720575940629493356,
        720575940648637049, 720575940623969779, 720575940610893738, 720575940608086108,
        720575940615124370, 720575940629686978, 720575940634821733, 720575940605242242,
        720575940638540672, 720575940611935411, 720575940624140732, 720575940620642287,
        720575940624123536, 720575940640218941, 720575940631124598, 720575940614712115,
        720575940613710061, 720575940621425878, 720575940626463570, 720575940631165814,
        720575940637645894, 720575940640231485, 720575940621548897, 720575940624983531,
        720575940641251792, 720575940627625085, 720575940644440100, 720575940621747482,
    ],
}

SCENES = [None, "LC10a_left", "LC10a_left", "LC10a_right", "LC10a_right", None,
          "LC16_left", "LC16_left", "LC16_left", "LC16_right", "LC16_right", "LC16_right", None]
NAMES = {None: "nothing", "LC10a_left": "blue left", "LC10a_right": "blue right",
         "LC16_left": "green left", "LC16_right": "green right"}
PHASES = ["update_s", "threshold_s", "delivery_s", "poisson_reset_s"]


def measure(folder):
    """Run in a process of its own, so two builds can't get mixed up."""
    sys.path.insert(0, folder)
    import flybrain
    brain = flybrain.Brain(str(ROOT / "data" / "v630.bin"), seed=1)
    frames, digests = None, set()
    for _ in range(REPEATS):
        brain.reset_state()
        brain.reseed(1)
        brain.spike_counts()
        run = []
        for scene in SCENES:
            brain.clear_inputs()
            if scene:
                brain.set_input_rates(CELLS[scene], HZ)
            brain.profile()  # clear
            t0 = time.perf_counter()
            brain.run(FRAME_MS)
            ms = (time.perf_counter() - t0) * 1000.0
            p = brain.profile()
            run.append([ms] + [p[k] * 1000.0 for k in PHASES] +
                       [p["neuron_updates"] / (FRAME_MS / brain.dt_ms), p["spikes"]])
        idx, steps = brain.spikes(clear=True)
        h = hashlib.sha256()
        for a in (idx, steps, brain.get_v(), brain.get_g()):
            h.update(a.tobytes())
        digests.add(h.hexdigest())
        frames = run if frames is None else [min(a, b) for a, b in zip(frames, run)]
    if len(digests) != 1:
        sys.exit("the repeats differ from each other: the engine is not deterministic")
    print(json.dumps({"module": flybrain.__file__, "frames": frames, "digest": digests.pop()}))


def main():
    folders = [str(Path(f).resolve()) for f in (sys.argv[1:] or [str(ROOT / "python")])]
    results = []
    for f in folders:
        out = subprocess.run([sys.executable, __file__, "--measure", f], stdout=subprocess.PIPE, text=True)
        if out.returncode:
            sys.exit(f"could not measure the build in {f}")
        r = json.loads(out.stdout.splitlines()[-1])
        if Path(r["module"]).parent != Path(f):
            sys.exit(f"no flybrain module in {f} (Python found {r['module']})")
        results.append(r)
        print(f"\n=== {f} ===")
        print(f"{'scene':12s} {'total ms':>8s} {'update':>8s} {'thresh.':>8s} {'delivery':>8s} "
              f"{'poi+reset':>9s} {'active':>8s} {'spikes':>8s}")
        for scene, fr in zip(SCENES, r["frames"]):
            print(f"{NAMES[scene]:12s} {fr[0]:8.1f} {fr[1]:8.1f} {fr[2]:8.1f} {fr[3]:8.1f} "
                  f"{fr[4]:9.1f} {fr[5]:8.0f} {fr[6]:8.0f}")
        total = [sum(fr[k] for fr in r["frames"]) for k in range(5)]
        print(f"{'all frames':12s} " + " ".join(f"{x:8.1f}" for x in total[:4]) + f" {total[4]:9.1f}")
        print(f"worst frame {max(fr[0] for fr in r['frames']):.0f} ms")
    if len(results) == 2:
        a, b = results
        ta, tb = (sum(fr[0] for fr in r["frames"]) for r in results)
        wa, wb = (max(fr[0] for fr in r["frames"]) for r in results)
        same = a["digest"] == b["digest"]
        print(f"\nsecond build: {ta / tb:.2f}x as fast over all frames, worst frame {wa:.0f} -> {wb:.0f} ms")
        print("spikes and final state: " + ("IDENTICAL" if same else "DIFFERENT"))
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--measure":
        measure(sys.argv[2])
    else:
        sys.exit(main())
