# Hand-off: training renderer stage 2 (issue #13)

Written 2026-11-28 by the session that implemented issue #13, on branch `issue-13-training-renderer-borders-text`. The full account is the issue 13 section of [records/milestones/S3.md](../../records/milestones/S3.md). This note is what was built, what it found, and what is yours.

## What was built

The training renderer, the PyTorch renderer a network can learn through, now draws borders and text as well as rounded rectangles. The command that proves its learning signal:

```bash
uv run core-ultra renderer check
```

It takes about seventy seconds, installs nothing and records nothing about you. It writes one record with the support matrix. The latest committed one is `records/renderer/20261129T024032Z-stage-2-6b5d299af418.json`, made after the two faults below were fixed; the one from before is `20261129T015623Z-stage-2-6b5d299af418.json` beside it.

| It draws | Its learning signal reaches | Checked |
| --- | --- | --- |
| Rounded rectangles with fill and opacity | Position, size, corner radius, fill, opacity | As in stage 1; the numbers are the same |
| Borders | Width and colour, and through the border the element's position, size, corner radius and opacity | All eight, drawn alone on elements with no fill |
| Text | Position, colour, opacity and type size | All of them, drawn alone on elements with no fill and no border |
| Not yet: shadows (#14) | | |

Each was added alone and checked before the next: the border has a record of its own from before text existed. For each, on the CPU against a slow independent calculation, on the Mac's GPU against the CPU, with nothing unsupported and nothing falling back to the CPU.

![The same small scene at two pixels per unit, enlarged twice. Left: the runtime renderer. Middle: the training renderer. Right: where they differ, darker for more.](stage-2.png)

Left: the runtime renderer, which draws the app. Middle: the training renderer. Right: where the two differ, darker for more: at most 12 levels of 255 in this scene, now that the two faults below are fixed. The picture was drawn for this note by `by-hand/picture.py` and is not evidence; the evidence is the record's `agreement` section.

## How text works, in one paragraph

The words are the application's and are never predicted. Each text is turned once into a small picture of itself in Inter and kept. To draw, the renderer lays that picture into the element's box, at the size the scene says, and works out how much of it falls in each pixel. Because that changes smoothly as the picture slides or grows, the network can learn where a text goes, how large it is, its colour and its opacity. It cannot learn which letters to draw, how they are spaced, or how bold they are: boldness picks one of nine pictures, and nothing wraps.

## What it found: two more faults in the app's own renderer

Checking each new primitive against a third, exact count found two things wrong with the runtime renderer. You decided both today, in forms; this is the record of what you chose.

1. **A thin border is drawn too heavy** ([#40](https://github.com/robdhyman/core-ultra-neural-engine/issues/40)). Where a border is about a pixel wide or thinner, on a rounded corner, a few pixels are up to 21 levels of 255 too dark; drawn at half size, up to 38. You chose: fix it before the full dataset is frozen.
2. **Text is too heavy where a letter's outlines overlap** ([#41](https://github.com/robdhyman/core-ultra-neural-engine/issues/41)). Inter is built from overlapping shapes, and the joins come out up to 77 levels too dark, on about half a percent of a text-heavy picture's pixels. You chose: fix it together with #40, in one PR.

Neither touched training, because the picture-based loss compares the training renderer with itself. Both were fixed the same day by another session, in [PR #43](https://github.com/robdhyman/core-ultra-neural-engine/pull/43), which merged to `main` as `1cdd9d5`.

After that fix I merged `main` into this branch and ran the check again. The runtime renderer is now within 4.5 levels of the exact count in every scene, where it was up to 141 on thin borders and 77 on text. What separates the two renderers now is the training renderer's own error: up to 16 levels for borders (small corners, as before) and up to 34 for text.

## Three things issue #18 should expect

Each is how the renderer truly behaves, is tested, and is in the record under `limits`.

1. **Text is placed by the structure loss, not the picture.** Along its line, a text is pulled toward its target only from within about a stroke's width, 2 to 3 units at the sizes the presets use. Further off the pull is noise.
2. **Type weight gets no signal from the picture.** Only the structure loss teaches it.
3. **A border width must be kept between zero and half the element's shorter side.** Outside that it gets no signal to come back. A width of exactly zero can still grow.

## Decisions I made that you may want to overrule

Each is recorded with its reason under "Decisions" in the S3 record.

1. **Text is a little soft.** I chose a way of reading the text's picture that gives a smooth learning signal, at the price of softening its edges by about a texel of that picture. At one pixel per unit that is at most 14 levels on edge pixels; at two, up to 33 for the largest type. A sharper reading would have a signal that jumps and could not be checked.
2. **128 texels to the em** for the text's picture. More is sharper and costs memory; 128 costs 5% more time than 64 and halves the softness.
3. **The picture is of a whole text, not of single letters.** The spec says "cached glyph masks". Spacing is fixed with the string, so nothing is lost, and it is one step to draw and not one for each letter.
4. **The check now fails if anything the renderer draws is left unchecked.** Before, it passed whatever its configuration left out.
5. **Two new check configurations.** `check-v2.json` is the border's, `check-v3.json` adds text. The stage 1 one is kept as it ran.

## What is yours

The pull request for #13, to review and merge. Nothing else: the two decisions above are made.
