# Hand-off: the runtime renderer's thin borders and text (issues #40 and #41)

Written 2026-11-28 by the session that fixed issues #40 and #41, on branch `claude/issue-40-thin-border-43e767`, in one pull request, #43. The full account is the "Issue 40" and "Issue 41" sections of [records/milestones/S3.md](../../records/milestones/S3.md). This note is what was wrong, what changed, what it costs, and the one thing left for you to do.

The brief I was started with was #40 alone. Your decision to fix #41 in the same pull request reached me as a message from the #13 session; I read it on issue #41, where it is recorded as #40's was, before doing anything.

## What was wrong

Both are the same kind of fault: Qt fills a pixel too full when two outlines of one shape cross it.

**Thin borders (#40).** Where a border is thin enough that its outer and inner edges cross the same pixel, under about a pixel and a half wide on the screen. At one pixel per unit that is the one-unit border of `calm-blue`, `warm-paper` and `night-teal`, on a few pixels of each rounded corner, up to 21 levels of 255. Drawn smaller, such as a thumbnail at half size, it was along every border: up to 38 levels in the presets' own colours, and up to 207 for a black border on white.

![Two rows of enlarged pixels, each the top right corner of a white box with a black border on a corner of radius 12. Top row: a border one pixel wide as it should be, as it was drawn before, and as it is drawn now. Bottom row: the same for a border half a pixel wide.](thin-border.png)

Top row, a border one pixel wide: as it should be, before, now. Before is 20 levels off at worst in this corner and now is 2. Bottom row, half a pixel wide: before is 111 levels off, the dark pixels that should be grey, and now is 2.

**Text (#41).** Inter's glyphs are made of contours that overlap: a stem and a bowl, a letter and its accent, the stroke through an ł. Qt filled a pixel two of them cross too full, and it drew each curve as a few straight pieces, the fault #37 found for corners. Text was up to 96 levels off, on about 1.3% of a screen's pixels, in every image.

![Three rows of enlarged pixels, each the letters Żółć in black on white at a type size of 15. Top: as they should be. Middle: as they were drawn before, with darker pixels where the stroke of the ł crosses its stem. Bottom: as they are drawn now.](text.png)

Top: as it should be. Middle: before, 61 levels off at worst here; look where the stroke crosses the ł. Bottom: now, 3 levels off at worst.

The pictures are illustrations drawn by `.scratch/runtime-border-ring/by-hand/picture.py`; the evidence is the other scripts beside it and the two new tests.

## What changed

- **Borders:** one line of `runtime_renderer.py`. The border's inner outline is given to Qt wound the other way, so Qt takes its cover from the outer outline's and does not add it.
- **Text:** `typography.shape` now keeps each line's outline with its curves cut into fine straight chords and its overlaps removed. Nothing about where text sits or how wide it is changed.

| | Before | Now |
| --- | --- | --- |
| A border under a pixel and a half wide, against exact cover | Up to 207 levels off | Within 3.7 in the 144 cases measured by hand, within 4.5 in the test's 36 |
| A border a pixel and a half wide or more | Within 2.9 | Within 3.4. Some pixels of its edges moved by one level, none by more |
| A box with no border and no text | | The same pixels as before |
| Text, against exact cover, at half a pixel to 3.5 pixels per unit | Up to 96 levels off | Within 5.5 |
| Every line of text in the three datasets, 365 of them | 364 over 6 levels somewhere | None over 6; the largest is 5.6 |
| A line's advance, ascent and descent | | Equal to the last bit, all 365 |
| Pixels of a 960 by 540 screen that changed, one pixel per unit | | 5,529 to 7,255 by preset, up to 95 levels; all but 26 to 415 of them are text |

Every reference image changed, as expected. Every model input and every target is the same as before: only the pictures differ.

Written again and committed, once, with both fixes: the manifests of both pilots and of the families dataset, the pilot gallery's manifest, and the design sheet in `records/design/v1/`. The pilot manifest was `4862c5d3…` after #37; it is `781d24f7…` now. The same 476 records. The generator is version 4.

## What it costs

The border fix costs nothing. The text fix does, because Qt now fills outlines with several times as many points:

| | Before | Now |
| --- | --- | --- |
| A draw of the test workspace, by preset | 1.5 to 6.5 ms | 2.6 to 7.6 ms, about 1.1 ms more |
| Generating the pilot, taking turns with `main` on the same machine | 10.5 s | 12.4 s, about a fifth more |
| Peak memory of generating the pilot | 165 MiB | 219 MiB |

## The one thing that is yours

Your own checkout still holds the pilot and families datasets and the gallery from before the fixes. `artifacts/` is not in git, so merging does not replace them, and `data generate` never overwrites. After pull request #43 is merged, on `main` in your checkout:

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

Each takes under a minute and installs nothing. The second removes about 114 MB of generated files that the next four write again; nothing in it exists only there. The last line of the pilot's run should read `Manifest SHA-256   781d24f71efd4435a6025fdfb0d7ab120ddf3bfe57b39ec95f6b31e3155838ff`.

The full dataset is not yours to regenerate: that is issue #11's, written after this merges, on generator version 4.

## Decisions I made that you may want to overrule

Each is recorded with its reason under "Decisions" in the two sections of the S3 record.

1. **How fine the chords of a glyph are: 1/256 of a reference unit.** This is the one with a price. It is where accuracy stops improving and it matches the renderer's own fineness for corners. A coarser 1/64 would cost half as much extra time and be as exact up to two pixels per unit, and one level worse at 3.5 (5.9, not 4.8). It is one constant, `typography.CURVE_FLATNESS`; changing it means writing the manifests again.
2. **The two older text tests changed their judge.** They compared the image with Qt's own filling of the font's outlines, which is the thing that was wrong. They now compare it with the same outlines counted by the test's own code. Their thresholds are the same, and a wrong accent still fails them.
3. **The new tests allow 5 levels, where the tests beside them allow 4.** A thin border or a thin stroke puts two edges in one pixel, and Qt rounds each.
4. **A border of a pixel and a half or more is not pixel for pixel what it was.** Some edge pixels moved by one level of 255. Keeping them identical would have meant drawing wide and thin borders by two different rules.
5. **The overlaps are removed by Qt's own `simplified`**, checked on every line the datasets hold. A line it got wrong would be drawn wrong silently; the new test and `lines.py` are the guard.
6. **One generator version, 4, for both fixes**, described on the version's own line in `generator.py` so that file changes by one line. Pull request #42 of issue #11 will have a small conflict there, in `docs/roadmap.md` and perhaps in `README.md` when it rebases.
7. **The old manifests of `tiny-v1` and `families-v1` were not rewritten**, as before.
8. **The README changed in one place**: the paragraph and table of `scene compare`. Measured again, the table moved in its third decimal.

## What I did not do

- I did not read Qt's source. The border's cause is shown by measurement: the renderer before the fix is within 4.1 levels of "the two covers added, folded back at 1" in all 144 cases. The text's is shown by what removes it.
- I did not measure the memory of generating the full dataset, which holds many more distinct lines of text than the pilot.
- I did not regenerate anything in your checkout, and did not touch the full dataset, `configs/data/full-v1.json`, `configs/splits/`, the training renderer or `configs/renderer/`.
- I did not copy the #13 session's scripts (`ring.py`, `workspace.py`, `text.py`). I ran `ring.py` and `text.py` as they are and got the tables of the two issues to the digit, then wrote my own under `.scratch/runtime-border-ring/by-hand/` with other names, so the two branches do not collide in that folder.
