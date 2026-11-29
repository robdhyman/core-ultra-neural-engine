# Hand-off: D, Neural Scene through the scene session (issue #16)

Written 2026-11-29 by the session that did issue #16, on branch `claude/competent-shaw-da5f06`, cut from `main` at `5f58d0f`. Pull request: https://github.com/robdhyman/core-ultra-neural-engine/pull/55, against `main`, not merged. Brought up to date the same day after the review of the pull request: see "The fix round". The full account is the "Issue 16" section of [records/milestones/S4.md](../../records/milestones/S4.md).

## What you asked to see first

**The network's own output, drawn.** [first-scenes.png](first-scenes.png): six states of the tiny dataset, the true scene on the left, the scene the network wrote on the right, both drawn by the app's renderer.

All 82 states of the tiny dataset went through the scene session with issue #15's network:

| | |
| --- | --- |
| Invalid scenes | 0 of 82 |
| Scenes valid exactly as the network wrote them | 0 of 82 |
| Values projected into their bounds | 6433, in all 82 scenes |
| Largest projection of a colour or an opacity | 0.007 of 1 |
| Largest projection of a box | 0.377 viewport units |
| Projections by more than one unit | 0 |

**These are states the network was fitted on.** The sheet shows the path working, from application state to a valid drawn scene. It does not show how the network does on a state it has not seen. Nothing in this issue does.

Without projection none of the 82 scenes would be valid: every one holds numbers outside their limits, most by a hair, such as an opacity of 1.0002; 705 of the 6433 by more than 0.01. Each is moved onto its limit, logged and counted, apart from invalid scenes. Nothing else in a scene is changed, and a test compares every number to prove it.

## What is new

1. **`SceneSession(checkpoint=...)` draws D, Neural Scene.** It returns the validated scene, its image and a hit test, as A, Reference does. The text on screen is the application's: the network writes boxes and styles and is never given a word.
2. **An invalid predicted scene is a recorded failure.** It is refused with its reasons, counted and logged; nothing is drawn, repaired or retried. A network after one training step gives no valid scene.
3. **The path loads neither the reference layout engine nor the design module.** A test runs a whole session in its own process and reads its imports, loaded libraries and started processes. No browser engine is among them.
4. **`core-ultra measure inference`** times a frame, by the conventions of `measure step`.

## Latency, on this Mac

One run, on AC power, with other applications open (`records/measurements/inference/20261129T214211Z-inference-v1-6b5d299af418.json`):

| | Median | 90th percentile |
| --- | --- | --- |
| A frame for a state drawn before | 10.36 ms | 13.71 ms |
| A state's first frame | 37.69 ms | 61.21 ms |
| The network's forward pass alone, CPU | 3.18 ms | 3.58 ms |
| The same on the Apple GPU path | 4.13 ms | 5.35 ms |

The network runs on the CPU inside the scene session, because that is the faster of the two for one frame. Drawing is about 60% of a repeated frame and the network about 30%. Peak memory of the process: 0.41 GiB.

**A state's first frame costs four times a repeated one.** The renderer keeps a shaped text by its exact type weight. The network writes 598.7 here and 599.1 there, both are drawn at 600, and each is shaped again. This is measured and explained, and not fixed here: the fix is in `typography.py`, which the reference layout and both renderers share.

## Decisions I made

- **D, Neural Scene is always projected.** The spec allows projection when it is logged and counted apart, and a fitted network has no valid scene without it.
- **Drawing order follows a fixed rule**, because the network has no output for it: structural elements in the order of their slots, then bound elements in reading order. It is right for every scene of the tiny dataset. The full dataset's other layout families are the first place it can be wrong.
- **The design module is held out as well as the reference layout engine.** `design.py` says D, Neural Scene must run without it. The session reads only a preset's token values from the design configuration.
- **The tests make their own small checkpoint**, with the real `data generate` and `train`, in about 20 seconds. No weights are committed.
- **A state the network cannot be asked about** (a design factor value it was not built with, more than 32 bound elements) is refused before a scene is written and counted apart, in the report's `not_asked`.
- **Four latency records were made and not kept**, each of code that then changed, the last for the fault described under "The fix round"; the milestone record says what each was.

## The fix round, after the review of the pull request

You chose "Fix first, then merge" and, for projection, "No limit, but report distance". Done on this branch:

1. **Your decision on projection is in.** Projection in D, Neural Scene has no limit on distance, and distances are reported. Every session report, and every `measure inference` record, now gives beside the scenes valid as written, for each kind of value in its own unit, the largest move and how many values were moved by more than 0.01. `summary()` prints them. No limit was added and the projection rule itself was not touched. The limit is to be decided once `evaluate` (#17) has numbers from held-out data; the milestone record and `docs/scene-model.md` say so.

   | Kind of value, #15's network on the 82 states | Unit | Moved | Largest move | By more than 0.01 |
   | --- | --- | --- | --- | --- |
   | Box | viewport units | 487 | 0.377 | 422 |
   | Border width, corner radius or elevation | viewport units | 1265 | 0.096 | 283 |
   | Colour channel or opacity | 0 to 1 | 4681 | 0.0074 | 0 |

2. **A fault in my latency measurement is fixed.** A check that the phases write the same scenes as the frames ran while the clock was running, so one pass of three timed a whole second frame as "projection and validation". That phase's median was right (0.50 ms) and its mean was not (4.16 ms). The check now runs in a pass of its own with no clock, and a test holds the phases to the frames; it failed on the fault before the fix.
3. **A state the network cannot be asked about no longer stops the measurement.** It is timed and counted as its own outcome, and a test measures a checkpoint that can be asked for nothing.
4. **Measured again, and the record replaced.** The record that held the fault was removed and the new one is the only one committed: no record of this branch has been on `main`, and a record with a known fault in one figure should not stand beside the corrected one. The milestone record tells the removed record's figures. The table under "Latency" above is the new record's.
5. **One stale pair of figures in the milestone record** (the forward pass, from an earlier run) now agrees with the kept record, as does every other place.

Seen in the review and left for an issue after the merge, as asked: the test checkpoint is fixed by seed and not by hash; projections are logged at the information level only; the measurement repeats the step and generation plumbing; the checkpoint is loaded three times a run; an `assert` in the mode dispatch; a presence score that is not a number drops a slot without a word; the roadmap marks #16 done before the merge.

## What limits this

- Nothing is known about a state the network has not seen.
- Every scene needs projection, and projection has no limit on distance. The report now says how far; `evaluate` (#17) should carry those distances beside validity, and the limit is decided after it.
- Drawing order is not learned.
- Latency is one run on a machine in use. Four runs of the same measurement differ by 14% at the median.
- Projections are logged at the information level, which a program sees only if it sets that logger's level. The counts do not depend on it.

## Tests

`uv run pytest` passes with 1219 tests in 1041 s, on the fix round. `main` at `5f58d0f` holds 1159; the 60 new ones are this issue's (31 through the scene session, 29 through the command line). No existing test was changed. `main` has not moved, so there was nothing to take in.

## Follow-ups, not done here

- **Keep a shaped text by the weight that is drawn** (`typography.shape`), so a state's first frame in D, Neural Scene stops shaping every text again. Proposed as a task card in this session.
- **#17, `evaluate`**, is unblocked by this issue and is the next step of the model chain.

## Where things are

| | |
| --- | --- |
| The scene writer | `src/core_ultra/neural_scene.py` |
| The session | `src/core_ultra/scene_session.py` |
| The measurement | `src/core_ultra/inference_measurement.py`, `src/core_ultra/inference_case.py`, `configs/measure/inference-v1.json` |
| Tests | `tests/test_scene_session_neural.py`, `tests/test_cli_measure_inference.py` |
| How the output is read | `docs/scene-model.md`, "From the output to a scene" |
| The sheet's script | `.scratch/neural-scene/by-hand/sheet.py` |
| #15's weights | `artifacts/checkpoints/20261129T043403Z-tiny-fit-v1-6b5d299af418/checkpoint.pt` in this worktree, not in git; SHA-256 `6790f213…`, the committed manifest's |
