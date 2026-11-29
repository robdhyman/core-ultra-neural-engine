# Hand-off: the runtime renderer's shadow (issue #46)

Written 2026-11-29 by the session that fixed issue #46, on branch `46-runtime-renderer-shadow`. The full account is the "Issue 46" section of [records/milestones/S3.md](../../records/milestones/S3.md). This note is what was wrong, what changed, what it costs, the one thing left for you to do, and the decisions you may want to overrule.

## What was wrong

A shadow was drawn as 32 faint layers painted one on top of the other straight into the picture. The picture holds whole levels of 255 only, so each layer was rounded as it went on, 32 times over. On an empty background the roundings happened to cancel. Over a page they did not: on a dark page most of the shadow was missing, and under an element that is nearly transparent the shadow was not drawn at all.

![Three rows of enlarged pixels. Each row shows one shadow five ways: as it should be, as it was drawn before, as it is drawn now, and then two dark panels that show how far "before" and "now" are from "as it should be". Top row, a dark page: before, the shadow is barely there and its panel of differences is bright white; now it matches. Middle row, a light page: before is slightly too light. Bottom row, a light page with the element at an opacity of 0.1: before, there is no shadow at all.](shadow.png)

Left to right: as it should be, before, now, then how far "before" is from the first, and how far "now" is. In the last two, white means 10 levels of 255 or more. Top: a dark page, 10.0 levels off before and 0.9 now. Middle: a light page, 5.2 and 1.5. Bottom: the same page with the element at an opacity of 0.1, where the shadow was missing: 6.1 and 1.0.

The picture is an illustration drawn by `.scratch/runtime-shadow/by-hand/picture.py`; the evidence is the other scripts beside it and the new test.

## What changed

One function, `_draw_shadow` in `src/core_ultra/runtime_renderer.py`. A shadow is now painted on a sheet of its own that holds finer steps (16 bits a channel where the picture holds 8), and the sheet is laid on the picture once. On the sheet the shadow is 32 rings, each painted once, where it was 32 whole shapes painted over each other.

| | Before | Now |
| --- | --- | --- |
| A shadow over a dark page, against the shadow the renderer states | Up to 10.0 levels off, of the 12 it should darken the page by | Within 1.0 |
| Over a light page | Up to 5.5 | Within 1.9 |
| Under an opacity of 0.8 | 8.2 | 1.4 |
| Under an opacity of 0.1 | Not drawn | Within 1.0 |
| On nothing, where it was already right | Within 2.5 | Within 1.7 |
| `renderer check`, shadows on one another or under an opacity | 6.4 | 2.1 |
| A draw of the test workspace, three shadows, one pixel per unit | 7.42 ms | 6.85 ms |
| Generating the pilot | 28.1 ms an example | 27.8 ms |
| Anything without a shadow | | The same pixels as before |

The fix is a little faster than what it replaces, not slower. The issue feared a cost, because the crude version in #14's script made a draw 29% slower; painting rings in place of whole shapes more than pays for the sheet.

Every picture with a shadow changed, as expected: about two thirds of all reference images (8,168 of the full dataset's 12,600). `dense-ink` has no shadows and its pictures are the same bytes. Every model input, every target, every split and every count is the same as before: I compared all 194,972 values of the full dataset's manifest with the one on `main` before replacing it.

Written again and committed: the manifests of both pilots, the families dataset and the full dataset, the pilot gallery's manifest, and the design sheet in `records/design/v1/`. The generator is version 5. The full dataset's manifest was `c3b80ecf…` and is `2b838cf1…`.

## The one thing that is yours

Your own checkout still holds the datasets and the gallery from before the fix. `artifacts/` is not in git, so merging does not replace them, and `data generate` never overwrites. After the pull request is merged, on `main` in your checkout:

```bash
git pull
```

```bash
rm -r artifacts/datasets/pilot-v1 artifacts/datasets/pilot-v2 artifacts/datasets/families-v2 artifacts/datasets/full-v1 artifacts/galleries/pilot-v2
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
uv run core-ultra data generate --config configs/data/full-v1.json
```

```bash
uv run core-ultra data gallery artifacts/datasets/pilot-v2
```

The second removes about 1.1 GB of generated files that the next five write again; nothing in it exists only there. The first three generations take under a minute each and the full dataset about five and a half. Nothing is installed. The last line of the full dataset's run should read `Manifest SHA-256   2b838cf106fc7dfc8cc6217489c70f3306562382dcb5362cf7bc7a7f1d9ae2e7`.

Whichever session runs #20 does the same in its own worktree before it trains.

## Decisions I made that you may want to overrule

Each is recorded with its reason under "Decisions" in the S3 section.

1. **Rings on a 16-bit sheet the size of the shadow, not the 32 whole shapes on that sheet.** The brief named the second as the thing to measure against. It fixes the fault to 3.7 levels and makes a draw 14% to 24% slower. Rings are 1.9 levels and up to 8% faster. Twelve ways were measured; the table is in the S3 section.
2. **A shadow that was already right moved a little too.** Each ring now has the average darkness of its band, where the old shapes came to the darkness of the band's outer edge, one step too light. So on an empty background two pixels in three of a shadow changed, by 1 or 2 levels, toward the stated shadow. Keeping those pixels would have kept the larger part of the error that was left. This is the one choice that goes beyond the fault as reported.
3. **The new test allows 3 levels**, where the older shadow test beside it allows 4. The largest it sees is 2.3.
4. **The manifest of `tiny-v1-generator-4` was not written again.** The first network's training record names it by its hash, and the #18 session was training on that folder while I worked. Its inputs and targets are unchanged; its pictures are the earlier renderer's.
5. **The check's new record carries two sentences that are no longer true**: that the runtime renderer draws 32 nested outlines, and that its shadow is wrong over a backdrop. They come from the training renderer's list of what the picture-based loss cannot see, in two files the brief told me not to edit. The numbers beside them are right. The README says so. I opened [issue #48](https://github.com/robdhyman/core-ultra-neural-engine/issues/48) to correct the texts and marked the report (#24) as blocked by it, since the report quotes that list. Both are yours to undo if you would rather track it another way.

## What I did not do

- I did not read Qt's source. The cause is shown by what removes it, as in the issue.
- I did not measure the full dataset's generation time with the fix. It was generated once, in 401 s, while the renderer check was running beside it. The pilot's measurement says the fix costs nothing.
- Every time was taken while another session was training on this Mac. The ways were timed taking turns in a shuffled order, so the comparison stands; the milliseconds are higher than a quiet machine's.
- I did not regenerate anything in your checkout, and did not touch `configs/data/`, `configs/splits/`, `configs/renderer/`, the training renderer, `renderer_check.py`, the scene model, the structure loss, `train` or the scene session.
- An exported SVG does not get this fix and did not need it: its shadow is a blur. I ran `scene compare` again, because the runtime renderer it is measured against changed: with every text emptied the SVG is now 0.011 levels from the runtime renderer, where it was 0.018. The README's table is the new one.
