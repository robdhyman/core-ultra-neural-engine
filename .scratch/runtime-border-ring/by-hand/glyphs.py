"""Text against exact glyph cover, before the fix of issue #41 and after.
Run by hand: `uv run python .scratch/runtime-border-ring/by-hand/glyphs.py`.

The tests' document workspace with its second document open, through the scene
session. Each of its twelve texts in turn is given a white fill and black text,
so that a level of cover is a level of 255, and is judged over its box against
`glyph_cover` of the tests: Qt's own text-to-path outlines, each curve cut into
chords there, counted by the non-zero winding rule from 1024 points a pixel.
That judge takes nothing from `typography` or the runtime renderer.

Printed per scale, over the twelve texts, in levels of 255: the largest
difference, the mean, and the share of pixels over 16 levels, before and
after; then the same after the fix with a finer judge (32 chords a curve, 4096
points), to show what of the difference is the judge's own.
"""

import numpy as np
from common import AFTER, BEFORE, kernel, session, workspace

WHITE, BLACK = [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]
kernel.open_document(2)  # clears the notification that lies over the editor body

print("scale | before: largest, mean, over 16 | after: largest, mean, over 16 | worst text after")
for scale in (0.5, 1, 2, 3.5):
    frame = session.frame(kernel.state(), workspace.CONDITIONING, workspace.A_REFERENCE, scale=scale)
    apart = {"before": [], "after": []}
    worst = (0.0, "")
    for bound in (bound for bound in frame.bound_elements if bound.text):
        drawn = workspace.restyled(
            kernel, session, frame, f"b.{bound.identity}", scale=scale, fill=WHITE, text_colour=BLACK, border_width=0.0, elevation=0.0, opacity=1.0
        )
        exact = 255 * (1 - workspace.glyph_cover(drawn, bound.identity, bound.text))
        for name, renderer in (("before", BEFORE), ("after", AFTER)):
            image = renderer.draw(drawn.scene, scale)
            apart[name].append(np.abs(workspace.area(image, drawn, bound.identity) - exact).max(axis=2).ravel())
        worst = max(worst, (float(apart["after"][-1].max()), bound.identity))
    before, after = np.concatenate(apart["before"]), np.concatenate(apart["after"])
    print(
        f"{scale:>5} | {before.max():6.1f}, {before.mean():.3f}, {(before > 16).mean():.3%} | "
        f"{after.max():5.1f}, {after.mean():.3f}, {(after > 16).mean():.3%} | {worst[1]} of {len(apart['after'])} texts, {after.size} pixels"
    )

print()
print("the judge made finer, after the fix: scale, text | 16 chords and 1024 points | 32 chords and 4096 points")
contours = workspace.contours_of
for scale, identity in ((2, "editor.body"), (3.5, "documents.heading"), (0.5, "document:2")):
    frame = session.frame(kernel.state(), workspace.CONDITIONING, workspace.A_REFERENCE, scale=scale)
    drawn = workspace.restyled(kernel, session, frame, f"b.{identity}", scale=scale, fill=WHITE, text_colour=BLACK, border_width=0.0, elevation=0.0, opacity=1.0)
    image, text = workspace.area(AFTER.draw(drawn.scene, scale), drawn, identity), drawn.scene.element_for(identity).bound.text
    coarse = np.abs(image - 255 * (1 - workspace.glyph_cover(drawn, identity, text))).max()
    workspace.contours_of = lambda path: contours(path, chords=32)
    fine = np.abs(image - 255 * (1 - workspace.glyph_cover(drawn, identity, text, points=4096))).max()
    workspace.contours_of = contours
    print(f"{scale:>5} {identity:<18} | {coarse:4.1f} | {fine:4.1f}")
