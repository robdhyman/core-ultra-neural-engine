# Hand-off: D, Neural Scene through the scene session (issue #16)

Written 2026-11-29 by the session that did issue #16, on branch `claude/competent-shaw-da5f06`, cut from `main` at `5f58d0f`. Pull request: https://github.com/robdhyman/core-ultra-neural-engine/pull/55, against `main`, not merged. The full account is the "Issue 16" section of [records/milestones/S4.md](../../records/milestones/S4.md).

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

One run, on AC power, with other applications open (`records/measurements/inference/20261129T204037Z-inference-v1-6b5d299af418.json`):

| | Median | 90th percentile |
| --- | --- | --- |
| A frame for a state drawn before | 9.60 ms | 13.08 ms |
| A state's first frame | 36.25 ms | 59.24 ms |
| The network's forward pass alone, CPU | 2.98 ms | 3.39 ms |
| The same on the Apple GPU path | 3.92 ms | 4.79 ms |

The network runs on the CPU inside the scene session, because that is the faster of the two for one frame. Drawing is about 60% of a repeated frame and the network about 30%. Peak memory of the process: 0.44 GiB.

**A state's first frame costs four times a repeated one.** The renderer keeps a shaped text by its exact type weight. The network writes 598.7 here and 599.1 there, both are drawn at 600, and each is shaped again. This is measured and explained, and not fixed here: the fix is in `typography.py`, which the reference layout and both renderers share.

## Decisions I made

- **D, Neural Scene is always projected, with no limit on how far a value is moved.** The spec allows projection when it is logged and counted apart, and a fitted network has no valid scene without it. The rule for which values are projected is the scene session's from issue #28, unchanged. The other choice was a limit on distance, beyond which a scene is invalid: that would be a new rule of scene validity, and I did not add one. To keep both numbers in sight, the session's report now counts the scenes that were valid as written, and every projection says what was given and what was used.
- **Drawing order follows a fixed rule**, because the network has no output for it: structural elements in the order of their slots, then bound elements in reading order. It is right for every scene of the tiny dataset. The full dataset's other layout families are the first place it can be wrong.
- **The design module is held out as well as the reference layout engine.** `design.py` says D, Neural Scene must run without it. The session reads only a preset's token values from the design configuration.
- **The tests make their own small checkpoint**, with the real `data generate` and `train`, in about 20 seconds. No weights are committed.
- **A state the network cannot be asked about** (a design factor value it was not built with, more than 32 bound elements) is refused before a scene is written and counted apart, in the report's `not_asked`.
- **Three latency records were made and not kept**, each of code that then changed; the milestone record says what each was.

## What limits this

- Nothing is known about a state the network has not seen.
- Every scene needs projection. `evaluate` (#17) should report how many values were moved and by how much, beside validity.
- Drawing order is not learned.
- Latency is one run on a machine in use. Three runs of the same measurement differ by 14% at the median.
- Projections are logged at the information level, which a program sees only if it sets that logger's level. The counts do not depend on it.

## Tests

`uv run pytest` passes with 1214 tests in 921 s. `main` at `5f58d0f` holds 1159; the 55 new ones are this issue's (29 through the scene session, 26 through the command line). No existing test was changed. `main` had not moved when the pull request was opened, so there was nothing to take in.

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
