# Hand-off: the render loss on the tiny dataset (issue #18)

Written 2026-11-29. Pull request: https://github.com/robdhyman/core-ultra-neural-engine/pull/50, against `main`, not merged. Branch `18-render-loss-tiny-set`. The full account is `records/milestones/S5.md`.

## What you can now do

Train the network with pictures as well as scene data, from the same command:

```bash
uv run core-ultra train --config configs/train/tiny-render-fit-v2.json --data artifacts/datasets/tiny-v1-generator-4
```

That run takes 2 hours 42 minutes on this Mac and about 9 GiB of memory. The structure-only run is the same command with `configs/train/tiny-fit-v1.json`, as before, and takes 28 minutes.

## What was found

1. **The picture-based method runs, and passes what was written down before it ran.** Twice: once before the training renderer drew shadows, once after.
2. **It did not make the network better on the 82 examples.** Both networks trained with pictures are a little worse than the one from #15, on every measure, including how close their own pictures are to the true ones.

   | | Scene data alone (#15) | With pictures, no shadows | With pictures, shadows |
   | --- | --- | --- | --- |
   | Error on scene data | 0.0011 | 0.0018 | 0.0021 |
   | Error of its pictures | 0.014 | 0.025 | 0.028 |
   | Box numbers within one unit | 96.5% | 89.2% | 88.4% |
   | Time | 28 min | 2 h 14 min | 2 h 42 min |

   This is one seed, on examples the first method already fits almost exactly, and on training data only. It is not the comparison; that is #21 and #24. It does mean the setting used here should not be carried into #21 without a look.
3. **What a picture-based step costs:** 1.2 seconds against 0.18, and 9.1 GiB against 1.7 GiB, with two of the 82 screens drawn a step. One picture takes 0.47 seconds. 9.1 GiB is more than the half of this Mac's memory that S0 planned for.
4. **A fault outside this issue: a shadow jumps into view at an elevation just above zero.** Both renderers draw a full shadow for an elevation of 0.005. A trained network writes about half of the true zeros a few thousandths above zero, and under a see-through element the shadow shows as a grey box, about two a screen. You chose on 2026-11-29 to have the shadow fade in, in both renderers. That is now issue #51. Until it lands the picture-based loss has its own fade, and D, Neural Scene (#16) will show the grey boxes.

## Why the pictures did not help here, as far as it was looked into

The weight given to the picture-based error was set by a rule written beforehand: where the two errors pull equally hard early in training. By the end of training the picture-based error pulls about twice as hard as the other, on a pull worked out from 2 screens of 82. That may be why the fit is worse. It was not tested: no run tried another weight or more screens a step.

## What was decided here, and why

- **Two rounds.** PR #47 (shadows) merged while the first run was training. `main` is merged into this branch, the loss draws shadows, and the whole thing was run again so that the loss that merges is one that was trained through. The first round is kept as it was run.
- **The picture is drawn at one pixel per unit.** Half scale would cost about a quarter as much, but the renderer check never ran at it, and `train` refuses a scale that was not checked.
- **The shadow's fade inside the loss** was added before anything trained through a shadow, after the first measurement came out at twice what was expected. The record of that measurement is kept.
- **The rule for the weight was not changed for the second round**, though the first round spoke against it, so that the two rounds differ in the shadow alone.

## Not done

- No run with another weight, another ramp or more screens drawn a step.
- Nothing about layouts the network has not seen: the tiny dataset has no held-out part.
- The first round's two configurations cannot be run again on `main`; they name the stage 2 renderer check. They are kept as what was run.

## Next

1. Issue #51, the shadow that fades in, after this pull request. PR #49 is merged.
2. #19, the smoke configuration, which can now run both arms.
3. Before #21: one more run on the tiny dataset with a smaller weight or more screens a step, to see whether pictures can at least match scene data alone there.
