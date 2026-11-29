# Hand-off: training renderer stage 3 (issue #14), and S3 closed

Written 2026-11-28 by the session that implemented issue #14, on branch `14-training-renderer-shadows`. The full account is the issue 14 section of [records/milestones/S3.md](../../records/milestones/S3.md), and "S3 at its end" after it. This note is what was built, what it found, and the one thing that is yours.

## What was built

The training renderer, the PyTorch renderer a network can learn through, now draws shadows. That was the last thing it did not draw, so it now draws everything a scene can hold, and milestone S3 is finished. The command that proves its learning signal:

```bash
uv run core-ultra renderer check
```

It takes about three and a half minutes, installs nothing and records nothing about you. It writes one record with the final support matrix. The committed one is `records/renderer/20261129T063335Z-stage-3-6b5d299af418.json`.

| It draws | Its learning signal reaches | Checked |
| --- | --- | --- |
| Rounded rectangles with fill and opacity | Position, size, corner radius, fill, opacity | As in stage 1; the numbers are the same |
| Borders | Width and colour | As in stage 2; the numbers are the same |
| Text | Position, colour, opacity and type size | As in stage 2; the numbers are the same |
| Shadows | Offset, colour and blur, and through those the elevation the network writes | All of them, drawn alone on elements with no fill, no border and no text |

All 32 cells of the matrix are verified: on the CPU against a slow independent calculation, and on the Mac's GPU against the CPU, with nothing unsupported and nothing falling back to the CPU.

![The same small scene at two pixels per unit, enlarged twice. Left: the runtime renderer. Middle: the training renderer. Right: where they differ, darker for more.](stage-3.png)

Left: the runtime renderer, which draws the app. Middle: the training renderer. Right: where the two differ, darker for more: at most 15 levels of 255 in this scene, on the edges of text. The picture was drawn for this note by `by-hand/picture-stage-3.py` and is not evidence; the evidence is the record's `agreement` section.

## How a shadow works, in one paragraph

A scene holds one number for a shadow, the elevation. The app's rule makes it a shadow: black, about a quarter opaque, moved down by half the elevation, fading out over a band two elevations wide. The training renderer draws that same shadow, smoothly, so the network can learn how high an element is lifted from how its shadow looks. It cannot learn that an element with no shadow should have one: at an elevation of zero nothing is drawn and nothing in the picture says otherwise. That is left to the scene data, as placing an element is.

## What it found: the app's own shadows are not the ones it states

This was the one thing that was yours, and it is [issue #46](https://github.com/robdhyman/core-ultra-neural-engine/issues/46).

The runtime renderer draws a shadow as 32 very faint layers, one over the other, into a picture that holds 256 levels a channel. Each layer changes a pixel by a fraction of a level, and the picture rounds that 32 times. On nothing the roundings cancel. Over a page they do not: the shadow comes out lighter or darker than stated, over its whole area. On a dark page most of it is lost.

![The notification of the tests' workspace in the dark preset, at two pixels per unit. Left: as the runtime renderer draws it. Middle: the same with the shadow painted through a deeper layer. Right: where they differ, darker for more.](shadow-46.png)

Left: `night-teal` as the app draws it today. Middle: the same with the shadow painted the way the measurements say it should come out. Right: the difference, at most 7 levels of 255. The picture is not evidence; the tables are in the issue.

| Where | How far off |
| --- | --- |
| A shadow on nothing, at full opacity | Right, to 2.5 levels |
| Over a light page | Up to 5.5 levels |
| Over a dark page, where the shadow should darken by 12 at most | Up to 10 levels: mostly missing |
| Under an element faded to 80% | Up to 8.2 levels |
| Under an element faded to 10% | Not drawn |
| The tests' workspace in `night-teal`, at one pixel per unit | 14,698 of 518,400 pixels differ, by up to 7 |
| The same in `calm-blue` | 7,199 pixels, by up to 5 |

What I know: the cause, by drawing the same 32 layers into a deeper picture, where they come out right. What I do not know: how many pixels of the full dataset's 12,600 pictures it touches (15,930 of its elements cast a shadow, each over a page), or what the cheapest fix costs in drawing time. I read and changed nothing in Qt, and nothing in the runtime renderer.

What it costs today: nothing in training. Neither way of training reads a picture drawn by the app. It is in every reference picture with a shadow, and in every fidelity number the report will give, for both training methods alike. It makes a wrong elevation look cheaper than it is, most in the dark preset.

What a fix costs: every picture with a shadow changes, so every dataset's list of picture fingerprints is written again, the full dataset's included, which is frozen. The split rules do not change. Nothing has been trained on the full dataset yet; once #20 has run, its trained networks are tied to the list as it is now. That is why the question is when.

## Four things issue #18 should expect

Each is how the renderer truly behaves, is tested, and is in the record under `limits`.

1. **Elevation is lifted by the scene data, not the picture.** At zero it gets no signal. Above zero the picture refines it.
2. **A predicted shadow is drawn by `shadow_of(elevation)`.** Nothing #18 could have written against `main` changes meaning: the new numbers are optional and come last.
3. **A blur must be kept at zero or above**, like a border width.
4. **The scale the pictures are drawn at matters.** Everything was measured at one and two pixels per unit. At a quarter of a pixel per unit a shadow's square corner is up to 10 levels off and small text is softer still. The table is in the S3 record.

## Decisions I made that you may want to overrule

Each is recorded with its reason under "Decisions" in the S3 record.

1. **The training renderer draws the shadow the app states, not the 32 layers the app paints.** Layers have no learning signal between them.
2. **The spec lists a shadow's offset, colour and blur; a scene has only an elevation.** I built both: the three numbers, each checked alone, and the rule from the elevation to them. The matrix has a cell for each and one for the elevation.
3. **A shadow's edge is worked out along one direction in each pixel.** Exact on straight sides, a little too dark on corners when the blur is under about two pixels, and one calculation a pixel where the simplest alternative takes four.
4. **The check marks, by a rule, every scene where the app's shadow is the faulty one**, and sums those apart, so the training renderer's own number is not mixed with #46.
5. **The first record of this stage was not kept.** The check had left the elevation out of two scenes and passed anyway; a test caught it. I fixed the check and ran it again. The record that is committed is the second.

## What is yours

The pull request for #14, to review and merge. The one decision is made: asked in a form on 2026-11-29, you chose to have #46 fixed now, in its own pull request, before #20 trains on the full dataset. It is a comment on the issue.
