# Hand-off: the runtime renderer's thin borders (issue #40)

Written 2026-11-28 by the session that fixed issue #40, on branch `claude/issue-40-thin-border-43e767`. The full account is the "Issue 40" section of [records/milestones/S3.md](../../records/milestones/S3.md). This note is what was wrong, what changed, and the one thing left for you to do.

## What was wrong

Where a border is thin enough that its outer and inner edges cross the same pixel, the runtime renderer filled that pixel too full. That needs a border under about a pixel and a half wide on the screen. At one pixel per unit it is the one-unit border of `calm-blue`, `warm-paper` and `night-teal`, on a few pixels of each rounded corner, up to 21 levels of 255. Drawn smaller than that, such as a thumbnail at half size, it was along every border: up to 38 levels in the presets' own colours, and up to 207 for a black border on white.

The cause: since #37 a border is two outlines, and Qt was adding their covers in a pixel they both cross where it should take one from the other. Giving Qt the inner outline wound the other way makes it take one from the other. That is the whole fix, one line.

![Two rows of enlarged pixels, each the top right corner of a white box with a black border on a corner of radius 12. Top row: a border one pixel wide as it should be, as it was drawn before, and as it is drawn now. Bottom row: the same for a border half a pixel wide.](thin-border.png)

Top row, a border one pixel wide: as it should be, before, now. Before is 20 levels off at worst in this corner and now is 2. Bottom row, a border half a pixel wide: before is 111 levels off, the dark pixels that should be grey, and now is 2. The picture is an illustration drawn by `.scratch/runtime-border-ring/by-hand/picture.py`; the evidence is `cover.py` beside it and the new test.

## What changed

| | Before | Now |
| --- | --- | --- |
| A border under a pixel and a half wide, against exact cover | Up to 207 levels off | Within 3.7 in the 144 cases measured by hand, within 4.5 in the test's 36 |
| A border a pixel and a half wide or more | Within 2.9 | Within 3.4. Some pixels of its edges moved by one level, none by more |
| A box with no border | | The same pixels as before |
| The pilot's images at one pixel per unit | | 141 to 415 pixels of a 960 by 540 screen changed, by up to 8 levels (`dense-ink`: 26 pixels, 1 level) |
| Time of a draw | 2.4 to 10.9 ms by preset | 2.5 to 10.9 ms |
| Time to generate the pilot, taking turns on a busy machine | 11.46 s | 11.47 s |

Every reference image changed, as expected. Every model input and every target is the same as before: only the pictures differ.

Written again and committed: the manifests of both pilots and of the families dataset, the pilot gallery's manifest, and the design sheet in `records/design/v1/`. The pilot manifest was `4862c5d3…` after #37; it is `e8eb0a37…` now. The same 476 records, drawn with the fixed borders. The generator is version 4.

## The one thing that is yours

Your own checkout still holds the pilot and families datasets and the gallery from before the fix. `artifacts/` is not in git, so merging does not replace them, and `data generate` never overwrites. After this is merged, on `main` in your checkout:

```bash
git pull
```

```bash
rm -r artifacts/datasets/pilot-v1 artifacts/datasets/pilot-v2 artifacts/datasets/families-v2 artifacts/galleries/pilot-v2
```

```bash
uv run core-ultra data generate --config configs/data/pilot-v1.json
```

```bash
uv run core-ultra data generate --config configs/data/pilot-v2.json
```

```bash
uv run core-ultra data generate --config configs/data/families-v2.json
```

```bash
uv run core-ultra data gallery artifacts/datasets/pilot-v2
```

Each takes under a minute and installs nothing. The second removes about 114 MB of generated files that the next four write again; nothing in it exists only there. The last line of the pilot's run should read `Manifest SHA-256   e8eb0a372e602c7fde8afbf0dcfb56c649c665b4b653d672472c9bd987c3c839`.

The full dataset is not yours to regenerate: the #11 session holds its final generation until this merges and writes it then, on generator version 4.

## Decisions I made that you may want to overrule

Each is recorded with its reason under "Decisions" in the S3 record.

1. **The new test allows 5 levels, where the tests beside it allow 4.** A pixel that holds two edges is rounded twice by Qt. Two of its 36 cases come to 4.1 and 4.5.
2. **A border of a pixel and a half or more is not pixel for pixel what it was.** The brief asked me to confirm it was, or say what changed: some edge pixels move by one level of 255. Keeping them identical would have meant drawing wide and thin borders by two different rules.
3. **Version 4 is described on the version's own line in `generator.py`**, so that file changes by one line. The #11 session has uncommitted lines directly above it and will have a one-line conflict to settle when it rebases, there and in `docs/roadmap.md`.
4. **The old manifests of `tiny-v1` and `families-v1` were not rewritten**, as before.
5. **The README is unchanged.** Nothing it states moved.
6. **`measure generation` was run again on the pilot**, because a test holds the latest committed measurement to the committed manifest. It reads 24.3 ms an example where #37 read 22.1; the machine was busy with two other sessions, and the fix itself costs nothing you can measure.

## What I did not do

- I did not read Qt's source. The cause is shown by measurement: the renderer before the fix is within 4.1 levels of "the two covers added, folded back at 1" in all 144 cases.
- I did not regenerate anything in your checkout, and did not touch the full dataset, `configs/data/full-v1.json`, `configs/splits/`, the training renderer or `configs/renderer/`.
- I did not copy the #13 session's two scripts. I read and ran them where they are, then wrote my own under `.scratch/runtime-border-ring/by-hand/` with other names (`cover.py`, `scenes.py`, `time.py`, `picture.py`, `common.py`), so that #13's uncommitted `ring.py` and `workspace.py` in the same folder do not collide with this branch.
