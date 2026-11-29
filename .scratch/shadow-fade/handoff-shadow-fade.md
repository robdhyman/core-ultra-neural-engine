# Hand-off: a shadow fades in (issue #51)

Written 2026-11-29 by the session that did issue #51, on branch `claude/kind-jones-1da9aa`, cut from `main` at `28c9d5d`. Pull request: https://github.com/robdhyman/core-ultra-neural-engine/pull/54, against `main`, not merged. The full account is the "Issue 51" section of [records/milestones/S3.md](../../records/milestones/S3.md).

## What you asked about first

**No manifest changed, and there is nothing for you to regenerate after the merge.**

Every dataset the current generator can write was removed and generated again in this worktree, twice (once before anything else was built on it, once on the code as committed), and `git status` showed every manifest to be the committed file, byte for byte:

| | Manifest SHA-256, before and after |
| --- | --- |
| `pilot-v1` | `5001f76f…` |
| `pilot-v2` | `215ae441…` |
| `families-v2` | `87781cc3…` |
| `full-v1`, 12,600 records | `2b838cf1…` |
| The pilot gallery | `9766709e…` |
| The design sheet, `records/design/v1` | unchanged |

Your checkout's datasets, gallery and design sheet stay valid as they are. The generator is still version 5.

## What was wrong, and what it is now

Both renderers drew a full-strength shadow for any elevation above zero. A trained network writes about half of the true zeros a few thousandths above zero, so it drew a black copy of the element under itself: a grey box behind anything see-through.

A shadow's strength now rises from nothing and is full from 1 unit of elevation: 0.24 × the elevation below 1 unit, 0.24 from there up. The same rule is in the app's renderer, the training renderer and the exported SVG.

On the first screen of the tiny dataset, with all 14 of its zero elevations written as 0.005:

| | Before | Now |
| --- | --- | --- |
| Pixels that change, of 518,400 | 8,586 | 0 |
| Largest change, in levels of 255 | 63 | 0 |

From 1 unit up nothing moved: 56 of 56 test pictures at elevations of 1 to 3 have the same bytes on `main` and here.

## What else changed

1. **The picture-based loss no longer fades shadows itself.** It draws the training renderer's shadow as it is. The three trained networks measure through the changed renderer exactly what they measured before: 0.013648 for #15's, 0.024643 and 0.027592 for the two trained with pictures.
2. **`renderer check` was run again and passes**, with a new scene of four shadows that are fading in (elevations 0.17 to 0.89). Record: `records/renderer/20261129T190052Z-stage-3-6b5d299af418.json`.
3. **A check's record now carries a fingerprint of the training renderer's code**, and `train` refuses a record whose fingerprint is not that of the code it is about to run. So the stage 3 checks made before this change no longer vouch, and `configs/train/tiny-render-fit-v2.json` is refused, with the reason printed. This is the criterion you carried over from the review of PR #50.
4. **Version 3 of the two picture-based configurations** names the new record. Neither was run: this issue trained nothing.

Tests: `uv run pytest` passes with 1159 tests, where `main` had 1093 when the branch was cut and 1094 after PR #53, which is merged in. The 65 new ones are this issue's.

## Decisions I made that you may want to overrule

Each is recorded with its reason under "Decisions" in the S3 section.

1. **How a check is tied to the code: a hash of the one file, `src/core_ultra/training_renderer.py`.** The comment on #51 left the choice to this session, among a new stage number, a hash and a version of the check. A hash is the only one of the three that nobody has to remember to change. Its cost is the next point.
2. **Its cost: any edit to that file, a comment included, needs `renderer check` run again** (two and a half minutes, on this Mac's GPU) and the new record committed, or the picture-based training tests fail and say why. A new version of the two picture-based configurations then names the record. **#48 is the first to meet this**, because it corrects two sentences in that file. If you would rather a comment did not count, the alternative is a version number bumped by hand when what is drawn changes; say so and it is a small change.
3. **At exactly 1 unit, and at exactly zero, the picture gives the shadow's strength no signal.** At zero that is the issue's own wording (an elevation of zero still casts nothing and is lifted only by the structure loss). At 1 it is the reading "full from 1 unit up".
4. **Two extra checks in `renderer check` that the issue did not ask for**: an elevation rising through the fade, and one falling from 0.8 to a true zero, which is what the fade is for.
5. **The README's command for picture-based training now names version 3.** It named version 1, which has been refused since the training renderer learned shadows.

## What this does not do

- It does not fix the two sentences that still say the app's shadows are wrong. That is #48.
- It does not close the small findings of #52 in `render_loss.py` and `training.py`.
- It does not train anything. That a run of version 3 matches the run of version 2 is shown by the measurement, not by a 2 h 42 min run.

## Next

Merge the pull request when you have read it. Then #20 no longer waits on this, #48 can follow at once, and D, Neural Scene (#16) will draw a predicted elevation of 0.005 as nothing.
