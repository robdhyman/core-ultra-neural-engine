# Hand-off: the runtime renderer's rounded corners (issue #37)

Written 2026-11-28 by the session that fixed issue #37, on branch `issue-37-runtime-corners`. The full account is the "Issue 37" section of [records/milestones/S3.md](../../records/milestones/S3.md). This note is what was wrong, what changed, and the one thing left for you to do.

## What was wrong

Qt was drawing each rounded corner as a few straight pieces, 2 to 16 of them whatever the corner's size. That put a few pixels of every corner up to 31 levels of 255 from the share of the pixel the corner really covers.

On the way I found a second fault, and you chose to fix it in the same pass: a border's outer corner was cut off diagonally wherever the corner radius was under half the border width. That is every square corner with a border, so every `dense-ink` panel.

![Three rows of enlarged pixels. Top: one corner of radius 6 as it should be, as it was drawn before, and as it is drawn now. Middle: where before and now each differ from what it should be, darker for more. Bottom: a square corner with a border of 1.5 at four pixels per unit, before and now.](corners.png)

Top row, left to right: the corner as it should be, before, now. Middle row: where before and now differ from the first, darker for more; before is 20 levels off at worst in this corner and now is 2. Bottom row: a `dense-ink` style border at a square corner, before and now. The picture is an illustration drawn by `.scratch/runtime-corners/by-hand/picture.py`; the evidence is the renderer check's record.

## What changed

| | Before | Now |
| --- | --- | --- |
| A rounded corner, against exact cover | Up to 31 levels off | Within 2.9, the same as a straight edge |
| A border at a square corner | Corner cut off, fill showing | Square |
| A box with no corner radius and no border | | The same pixels as before |
| Shadows | | Unchanged: they were already within 3 levels |
| Time to draw, time to generate an example | 6.5 ms, 22.3 ms | 6.5 ms, 22.1 ms |

Every reference image changed, as expected. Every model input and every target is the same as before: only the pictures differ.

Written again and committed: the manifests of both pilots and of the families dataset, the pilot gallery's manifest, and the design sheet in `records/design/v1/`. The pilot manifest you said go on in #10 was `590f2550…`; it is `4862c5d3…` now. The same 476 records, drawn with the fixed corners.

## The one thing that is yours

Your own checkout still holds the pilot and families datasets and the gallery from before the fix. `artifacts/` is not in git, so merging does not replace them, and `data generate` never overwrites. After this is merged, on `main`:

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

Each takes under a minute and installs nothing. The first removes about 115 MB of generated files that the next four write again; nothing in it exists only there. The gallery then shows the corrected pictures, if you want to look at a corner enlarged.

## Decisions I made that you may want to overrule

Each is recorded with its reason under "Decisions" in the S3 record.

1. **The border is filled as a ring, not stroked with a square join.** I offered you a square join. The ring gives the same pixels at a square corner, and unlike the join it cannot put the border outside the shape where a radius is small but not zero.
2. **Shadows are left as they were.** Fixing their corners changed nothing you could measure and more than doubled the time of a draw.
3. **The generator is now version 3**, so a manifest says which renderer drew its pictures.
4. **The old manifests of `tiny-v1` and `families-v1` were not rewritten**, as before. The issue's comment said the tiny dataset would be regenerated; its manifest is the one kept from generator version 1, and a test holds it there.
5. **The renderer check now counts exact cover from 4096 points a pixel**, up from 256. At 256 the check's own count was coarser than the renderer it measures.

## What I did not do

- I did not read Qt's source. The cause is shown by elimination: the same curve cut into fine chords before Qt sees it is drawn right.
- I did not regenerate anything in your checkout.
- `docs/roadmap.md` still says #10 waits on you. You said go on 2026-11-27 and the issue is closed; I added #37 to the roadmap and left that line alone.
