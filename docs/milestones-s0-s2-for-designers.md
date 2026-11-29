# The first three milestones, explained for designers

Written 2026-11-26 and finished on 2026-11-28, when S2 closed. This merges the three milestone records ([S0](../records/milestones/S0.md), [S1](../records/milestones/S1.md), [S2](../records/milestones/S2.md)) into one document and rewrites them in plain language for a UX designer. The facts and numbers are the records'. The explanations and comparisons to design practice are added here. The records stay the source of truth, and they hold the file hashes and test names this version leaves out.

## The short version

- **S0 (done).** We checked that one MacBook can train the planned neural network. It can, with room to spare, so nothing was rented in the cloud.
- **S1 (done).** We built a small documents app and a way to draw its whole interface from a structured description, with no neural network involved yet. This hand-built version is the answer key the network will later be graded against.
- **S2 (done).** We wrote an original design system as tokens, kept it in sync with the code automatically, and drew the same screen in four different looks. We then built the first working path for training data: simulated sessions use the app, and every screen they reach is saved as a training example. Then came eight different arrangements of the screen, checks that throw out broken examples and say why, and a labelled set of examples that are broken on purpose. Then a pilot of 476 examples, with every arrangement in every look, and a gallery page to review it in. Rob reviewed the gallery and said go. Last came the full dataset of 12,600 examples, and the rules, fixed in advance, for which of them the network may learn from and which are kept back to test it.

No neural network has been trained yet. Everything here is groundwork.

## What the project is trying to do

Most apps have their interface laid out by rules a person wrote. This project asks whether a trained neural network can do that layout and styling work instead.

The network does not paint pixels. It writes a **scene**: a structured list of every element on screen, with each one's position, size, colours, corner radius, shadow and state. Think of it as the layer tree of a Figma frame with all its properties filled in, saved as data. Ordinary, predictable code then draws that scene.

Two reasons for doing it this way, from the project's decision record:

1. **Text and click targets stay exact.** The words on screen and the actions behind buttons come from the app, never from the network. The network cannot misspell "Save" or make it do something else. It only decides how things look and where they go.
2. **Vector drawing is cheaper and steadier than generated pixels.** It holds still from frame to frame and stays sharp at any size.

The project names four ways of producing the interface. Two matter here:

- **A, Reference.** Hand-written layout rules write the scene. This is the teacher and the baseline. Everything drawn in S1 and S2 is A, Reference.
- **D, Neural Scene.** The trained network writes the scene. This is the goal, and it does not exist yet.

(B, Neural Raw and C, Neural Exact Text are older pixel-painting ideas, kept only as possible later comparisons.)

## Words you will need

| Project term | What it means | Closest design idea |
| --- | --- | --- |
| Scene | The full description of one screen: elements, geometry, style values, relationships, states | A Figma frame's layer tree with every property, as data |
| Bound element | An element that carries text or an action. The app supplies its text and action | A button, field, list row or label |
| Structural element | An element with no text and no action | A panel, divider or container |
| Binding | The command an element triggers | The "on click" behind a button |
| State | One of default, hover, pressed, focused, disabled | Component states |
| Visual preset | A named, complete set of style values | What most teams call a theme. The project avoids that word |
| Token | One named design value, such as a colour or a spacing step | Design tokens, Figma variables |
| Scene model | The neural network that will write scenes | No equivalent. It is the "designer" being trained |
| Runtime renderer | The code that draws a scene on screen | The rendering engine |
| Training renderer | A second renderer, built so the network can learn from pictures. Not built yet | No equivalent |
| Application kernel | The part of the app that holds the real data and runs commands | The back end, or app logic |
| Hit test | Asking "which element is under this point?" | Click and tap targets |
| Viewport unit | The scene's own unit of length. Drawn at 2 pixels per unit here | Points versus pixels, as in @2x export |

## S0: Can this Mac do the job?

*Covers issues #2 and #3.*

Before designing anything, the project had to know whether training a network on one laptop was realistic. If each practice round took too long or used too much memory, the plan would need cloud computers and a budget.

### Two tools were built

**`doctor`** is a health check. It lists the machine, the operating system and the exact version of every piece of software, then saves that as a record with a fingerprint called the environment id. Every later number points back to one of these records, so anyone can see exactly what setup produced it. The machine is an Apple M5 MacBook with 10 cores and 16 GiB of memory, running macOS 27.0.1.

**`measure step`** times one **training step**. A training step is one round of practice: the network makes a guess, the guess is scored, and the network is nudged to do better. Training is that round repeated many thousands of times, so the cost of one step decides how long everything takes.

### What was measured

The real network does not exist yet, so a stand-in of the same shape was timed. It was fed random numbers. That tells us what a step costs. It tells us nothing about whether a network can learn the task.

The test covered:

- **Five sizes.** Size is counted in parameters, the adjustable dials inside a network. The plan calls for 9 to 13 million. One size below that range, three inside and one above were tested.
- **Three batch sizes** (16, 64 and 256). Batch size is how many examples the network studies in one step.
- **Two processors.** The Mac's graphics chip (the Apple GPU) and its ordinary processor (the CPU).

That makes 30 cases. All 30 finished, on wall power with Low Power Mode off. Each case ran 10 warm-up steps and then 30 timed ones.

Typical (median) step time and peak memory at batch size 64:

| Size | Parameters | GPU step | GPU memory | CPU step | CPU memory | GPU is faster by |
| --- | --- | --- | --- | --- | --- | --- |
| d256-l8 | 6.37M | 87.4 ms | 1.57 GiB | 279.4 ms | 1.10 GiB | 3.2 times |
| d320-l8 | 9.93M | 115.1 ms | 1.50 GiB | 337.5 ms | 1.35 GiB | 2.9 times |
| **d384-l6** | **10.73M** | **113.3 ms** | **1.49 GiB** | 321.2 ms | 1.26 GiB | 2.8 times |
| d384-l7 | 12.51M | 132.0 ms | 1.49 GiB | 379.5 ms | 1.42 GiB | 2.9 times |
| d448-l7 | 17.00M | 167.4 ms | 1.62 GiB | 447.7 ms | 1.66 GiB | 2.7 times |

The size names read as width and depth: d384-l6 is 384 wide and 6 layers deep. The most memory any case used was 5.04 GiB (the largest size, batch 256, on the CPU). On the GPU the most was 4.61 GiB.

### What it showed

- **The GPU is about three times faster than the CPU** for this work.
- **The GPU handled everything.** Sometimes a graphics chip cannot do a certain kind of maths and quietly hands it to the slower CPU. The test ran with that safety net switched off, so any such case would have stopped the run. None did. This covers the stand-in only. The training renderer's maths gets the same check later, in S3.
- **A starting size was chosen: d384-l6**, with 10.73 million parameters. It is the tested size closest to the middle of the planned range.
- **Neither memory nor time is a limit on this Mac.** The chosen size peaks at 1.49 GiB against a budget of 8 GiB. One full pass over 20,000 examples (an epoch) takes 35 seconds against a budget of 300. No cloud run was proposed or started.

### How long training might take

These are projections, made by multiplying the measured step time (113.3 ms) by a number of steps. The pass counts are round numbers for scale. Nobody knows yet how many passes the network needs.

| Run | Examples | 10 passes | 100 passes | 1,000 passes |
| --- | --- | --- | --- | --- |
| Pilot | 200 | 5 s | 45 s | 7.6 min |
| Pilot | 500 | 9 s | 1.5 min | 15.1 min |
| Full | 5,000 | 89 s | 14.9 min | 2.5 h |
| Full | 20,000 | 5.9 min | 59.1 min | 9.8 h |

These cover only the simpler of the two planned training methods (structure only). They leave out things not yet measured: drawing pictures during training, loading real data, checking progress, and saving. The second method, which also learns from pictures, cannot be estimated until S3.

Why this matters to a designer: it sets the pace of iteration. A pilot experiment should come back in seconds or minutes, and a full run in about an hour to an overnight, all on one laptop.

### What went wrong, and what limits the numbers

- **The first attempt was thrown away.** Two work sessions started the measurement at once, on battery, in Low Power Mode, and their runs overlapped. Neither result was kept. The tool now refuses to start if another measurement is running, and it records the power state of every case.
- **The Mac was not idle.** Other apps were open and memory was tight, so three cases show a wide spread between their typical and slowest steps. The chosen size was steady, at 112.7 to 115.2 ms.
- **The CPU was not tuned.** It ran on the software's default of 4 threads on a 10-core machine, so the comparison is a first look and no more.
- **The stand-in is not the real network.** Its inputs are random and its scoring is simplified.
- **Memory figures include the tools themselves**, about 0.4 GiB before the first step.

### How it was checked

The tests run both tools for real on a version small enough to finish in seconds, then inspect the records they save. The rule that picks the starting size is tested on made-up results for cases that cannot be produced on demand, such as running out of memory. One check was done by hand: a kind of maths the GPU is known not to support was run on purpose, and all three ways of detecting it caught it.

## S1: The whole app, drawn without a neural network

*Covers issues #4 and #5.*

S1 built the app and the full path from "what the app knows" to "a picture on screen and a working click". It runs with no window open, which lets it be tested automatically and, later, produce thousands of training examples.

![The document workspace in A, Reference](../records/milestones/S1-workspace.png)

*Three documents, the second one opened, edited and saved. The first row is hovered and the filter field is focused. Drawn at 1920 by 1080 pixels.*

### The six parts

1. **Application kernel.** The app's memory and logic, for a simple documents app. It can create, open, rename, edit, save, list, sort, filter and undo. Everything lives in one small database file, including unsaved drafts, which document is open, the sort order, the filter, the notification and the undo history. Close it and reopen it, and it is in exactly the same state.
2. **Documents app adapter.** A content inventory of the screen. It lists every element in the document list, editor, toolbar and notification, each with its identity, role, exact text, action, state and relationships to other elements. It holds no positions and no styling. This is the part the neural network will never be allowed to change.
3. **Scene rules and validation.** The rulebook for a legal scene. A scene may hold at most 32 bound elements and 16 structural ones. A scene that breaks a rule is refused, with the reason. Nothing is quietly fixed.
4. **Reference layout.** The hand-written layout rules: one arrangement of the workspace, at any window size it fits.
5. **Runtime renderer.** The drawing code, built on Qt's painter, an established drawing library. It draws every style value: fill, text colour, border colour and width, corner radius, elevation (shadow), opacity, type size and type weight. Everything is drawn as vectors, so it is sharp at any scale.
6. **Scene session.** The front door that runs the other five in order and keeps count of what it saw: how many scenes, how many were invalid and why.

### Rules a designer will recognise

**States change looks and nothing else.** The five states are default, hover, pressed, focused and disabled. A state may change style values. It may never change an element's text, its action or its position. The app decides what is disabled (Save when nothing is unsaved, Undo when there is nothing to undo). Hover, pressed and focused apply only to elements that do something.

**The click target is the drawn shape.** Drawing and hit testing use the same outline, so a rounded button's clickable area is rounded too. The area never extends past what you see.

**Behaviour decisions made along the way** (all by Claude, in issue #5):

- **Undo is an exact reverse.** Undoing a save removes that revision and brings the draft back. Create, rename, edit and save can be undone. Open, sort and filter are view changes and cannot. There is no limit on how far back undo goes.
- **Rename takes effect at once.** Only the document body has a draft.
- **Drafts are kept per document**, so switching documents never loses unsaved text.
- **The notification has no dismiss.** Create, rename, save and undo show it. Open, edit, sort and filter clear it.
- **One sort button cycles through six orders.** Its label names the current order.
- **Sort and filter ignore capitals and most accents.** Typing "resume" finds "résumé". A few letters that Unicode cannot split from their accent, such as "Ż" and "ø", sort after "z".
- **"Last changed" is a counter, with no clock involved.** The same actions always produce the same state, so training data can be rebuilt exactly.
- **The editor body is one element**, however many lines it holds.
- **The open document's row knows it is shown in the editor.** That relationship is what the layout uses to tint the row.
- **The shadow has a written formula.** For an elevation of *e*, the element's own outline is shifted down by half of *e*, in black at 24% opacity, fading out over a band two elevations wide. It was written this way so the training renderer can later reproduce it exactly.
- **Out-of-range values can be snapped to the nearest allowed value, but only on request.** This is called projection. It is off by default, every snapped value is logged, and it is never applied to A, Reference.

### How it was checked

250 automated tests pass in 35 seconds. Highlights:

- **A simulated user.** 150 scripted actions were run the way a real host would: pick a point, find the element there, run its action. After every action the screen was drawn and every element was clicked at its centre. All 150 scenes were valid.
- **Undo.** 200 commands were run and then all undone, with the state compared at each step back.
- **Exact text.** Drawn text was compared with an independent drawing of the same string in French, German, Spanish and Polish, on one line and on four. They agreed to within 0.05% of the text's ink. A single wrong accent anywhere is caught.
- **Sharpness.** Shapes, shadows, text and click targets were tested at 1, 2 and 3.5 pixels per unit.
- **Click targets.** Around the corners of four elements, every pixel showing the element's fill hits it, and every pixel showing what is behind it does not.
- **Shadows** match the written formula at two elevations and three scales.
- **Bad scenes.** 34 kinds of invalid scene are each refused with the right reason. 24 refused commands change nothing.
- **Testing the tests.** The code was deliberately broken in 13 ways (a weaker shadow, square click targets, ignored opacity and so on). Each breakage made at least one test fail, and the code was restored afterwards.

### Known limits

- **Nothing scrolls.** With a document open and a notification showing, 21 list rows fill the 32-element limit. A 22nd is reported as an error. Nothing is clipped or dropped silently.
- **Text overflow is not checked** when a scene is drawn: text wider than its box runs past the edge, and the scene still counts as valid. Since issue #8 the data generator checks it, and such a screen never becomes a training example.
- **There is one layout.** The pictured state fits at 564 units wide and is reported as too small at 560, where the toolbar no longer fits. Nothing reflows or wraps.
- **The font was a system font** (Helvetica Neue) at this point. S2 replaces it.
- **An element is not required to sit inside its parent.** The layout keeps it there and a test confirms it, but the rulebook does not demand it.
- **The shadow is drawn in 32 fine steps.** It is a close approximation of a smooth fade.
- **The click-target test picks its elements.** A hovered row beside the open row was left out, because the soft edge of one fill blended to the same colour as the other and the test could not tell them apart. The renderer was not at fault.
- **Drawing speed and memory were not measured.**

## S2 so far: an original design system in four looks

*Covers issue #6, which was merged on 2026-11-26. Issue #7 has its own section below. S2 is not finished: issues #8 to #11 remain.*

S1 had its colours and sizes typed straight into the layout code. S2 replaces those with a real design source.

### What exists now

- **`DESIGN.md`**, the written design system, at the top of the repository. It follows Google Labs' DESIGN.md format (an early "alpha" version): tokens first, then prose sections for colour, typography, layout, elevation, shapes and components.
- **A generator configuration** (`configs/design/v1.json`) that says the same thing in the form the code reads. The layout now reads nothing else. The hard-coded values are gone.
- **`design check`**, a command that fails whenever the two files disagree. It solves the usual drift between a design file and the shipped code by making disagreement an error.
- **Four visual presets.**
- **`design draw`**, a command that draws one screen in every preset.
- **Inter** as the single typeface, stored in the repository.

The design covers semantic colours, typography, spacing, dimensions, borders, radii, elevation, density, the styling of each component and the five states.

### The four presets

| Preset | Character |
| --- | --- |
| `calm-blue` (default) | Cool light greys, white panels, one blue accent, medium corners, soft shadows, regular density |
| `warm-paper` | Warm off-whites, brown-black ink, a rust accent, small corners, almost flat, larger type, comfortable density |
| `night-teal` | Dark blue-greys, raised panels, a light teal accent with dark text on it, large corners, deep shadows, regular density |
| `dense-ink` | White with black rules, a violet accent, square corners, no shadows, small heavy type, compact density |

![One application state in A, Reference in every visual preset](../records/design/v1/all-presets.png)

*The same screen in all four. This demonstration screen shows all five states at once: the first row hovered, the sort button pressed, the filter field focused, Save disabled, and everything else default.*

**A preset changes how things look and never what they say or do.** In every preset the elements, their text and their actions are identical, and every element can still be clicked at its centre.

### Accessibility

In every preset, all text that is not disabled has a contrast ratio of at least 4.5 to 1 against what is behind it. That is the WCAG AA level for normal-size text. It is checked with each of 8 elements hovered, pressed and focused in turn. To meet it, the hover blue in `calm-blue` was darkened from `#3D75EB` to `#2F68E0`.

Only text is held to a ratio. A field's border against its fill is not, and in `calm-blue` it is about 1.9 to 1, below the 3 to 1 that WCAG asks of interface component boundaries.

### Where it came from

Every value was written for this project, starting from the S1 values. Nothing was taken from Refero, from any other design collection, or from an existing product or brand. The only files downloaded were the Inter font and its licence. Inter is free to use and redistribute under the SIL Open Font License, and its source and attribution are recorded in [ASSETS.md](../ASSETS.md). Rob chose Inter. Every other decision below was made by Claude.

### Design-system decisions

- **One typeface for every preset.** The scene format has no value for font family yet. Presets differ in type size and weight.
- **Font weight is set as an exact number.** Asked for a weight by name, the drawing library picked the wrong cut of Inter at five of the nine weights. Inter's optical size is also pinned at one value (16). Left alone, macOS picks it from the drawn size, and the letter shapes would shift with it.
- **Overlapping letter outlines are filled correctly.** Parts of Inter's letters overlap, and the default drawing rule left holes where they did.
- **The top-level tokens are the default preset.** A tool that only understands the standard format sees one complete design. The other three presets sit beside it as full sets.
- **The format was extended where it fell short.** It has no place for dimensions, borders, elevation, density, opacity, states or presets, and it allows extra keys, so those were added. Motion and voice are listed as left out on purpose: a scene is one still frame, and every word on screen belongs to the app.
- **Each state is its own named component**, such as a button's hover version, which is how the format models states.
- **Components carry their own height and padding.** The layout reads them from the component.
- **Density means heights** (toolbar, control, row, title, notification). Widths are kept under dimensions.
- **Colours are six-digit hex** in both files.

### How it was checked

360 automated tests pass in 39 seconds, 110 of them new.

- **What is written is what is drawn.** For each preset, 60 values in the drawn scene (colours, type sizes and weights, heights, spacing, widths, borders, radii, elevations, disabled opacity) are compared with the values read straight out of `DESIGN.md`.
- **States in every preset.** 8 elements, 4 changed states, 4 presets: the style changes and nothing else does.
- **The sync check catches everything tried.** One value was changed in a copy of either file, 29 different ways, and each was reported by name.
- **The font.** The nine weights give nine different text widths, in rising order, and the font file matches its recorded fingerprint.
- **Testing the tests.** 11 deliberate breakages, each caught.

### Known limits

- **Google's own checker for the format was not run.** Running it means downloading and executing outside code, which was not done. The format is still alpha and may change.
- **Whether each preset looks intentional is judged by eye.** The tests check completeness and text contrast. Taste is for the pilot gallery (issue #9) and Rob's review of it (issue #10).
- **Roomier presets need bigger windows.** At 540 units high, the demonstration screen needs a width of at least 468 units in `dense-ink`, 570 in `calm-blue`, 590 in `night-teal` and 652 in `warm-paper`. At 960 wide, it needs a height of at least 168, 242, 242 and 282 in the same order. The data generator will have to pick window sizes with the preset in mind.
- **This Mac has its own copy of Inter installed.** The copy in the repository is the one drawn with. The font the drawing library selects is compared with it and refused if it differs, though two builds with identical header data would not be told apart.
- **The pictures show each non-default state once.** The tests, not the pictures, cover every element in every state.
- **The images depend on this Mac's text rendering.** A different version of macOS or of the drawing library may shift them slightly.
- **Drawing speed and memory were not measured.**

## S2, continued: the first training examples

*Covers issue #7.*

A network learns from examples. Each example here is a pair: what the network is told, and the scene it should have written. Issue #7 builds the machine that makes those pairs, and makes 82 of them as a first, tiny set.

### How an example is made

1. **A scripted session uses the app.** A script is a short list of actions, such as create, open, edit, save. The session carries each one out the way a person would: the pointer moves onto a button, presses it, and the app does what that button is bound to do. No shortcut puts the app into a state by hand, so every screen in the data is one a person could reach.
2. **Each step is three screens.** The element hovered, the element pressed (or focused, for a text field), and the app after the action. Each screen becomes one example. This is how hover, pressed and focused states get into the data.
3. **The layout rules write the correct scene** for that screen, in one visual preset and one window size. They always write the same scene for the same screen. Nothing about the answer is random.
4. **The scene is drawn** and the picture is saved beside it.

The titles and text the sessions type are made from a short list of invented words and lines with Latin accents. A session keeps one preset and one window size from start to finish, like one sitting at one app.

### What the network is told, and what it is not

For each element the network is told its role (button, list row, text field), what kind of action it has, its current state, how long its text is and how wide that text measures, and what it relates to (this row belongs to that list). It is also told the window size, the preset's token values, and five layout settings called the design condition: navigation position, panel arrangement, density, spacing and notification location.

It is not told the text itself. It is not shown the picture. It is never given the preset's name, the layout's name or anything about how the example was made. If any of that leaked in, the network could look the answer up instead of learning layout. A check refuses to save an example whose inputs contain the answer, and it was tried against ten different leaks, each caught.

### Layout families

A **layout family** is one arrangement of the screen, described by those five layout settings (seven since issue #8). Issue #7 had one: toolbar across the top, list on the left, notification at the lower right. Issue #8 added seven more, described below. Later, whole families are held back from training to see how the network does on an arrangement it has never met.

### Traceable and repeatable

Every example records the session it came from, each action taken up to that screen, the random seed, the versions of the design and layout files, and the font. Run the generator again with the same settings and every file comes out identical, byte for byte. A second command, `data check`, proves that for a saved dataset by making it again and comparing.

The examples stay on this Mac. Git keeps one small file, the manifest, which lists a fingerprint for every example and picture.

### How it was checked

415 automated tests pass in 59 seconds, 55 of them new.

- **Every screen is reachable.** The test replays each example's actions in a fresh copy of the app and arrives at the same screen, 82 times.
- **Every answer is the layout rules' answer.** The test asks for each scene again, without the generator, and compares.
- **Every picture is the scene.** All 82 are drawn again and compared pixel for pixel.
- **State changes are clean.** Across the hover, pressed and focused versions of one screen, text, actions and positions stay the same. Only the pointed-at element's styling changes.
- **Testing the tests.** 18 deliberate breakages. 17 were caught. The 18th turned out to change nothing.

### Known limits

- **One layout family, and a tiny set.** 82 examples show that the path works. They are not a dataset to train on for real.
- **Text width is given at one font weight.** A button drawn in a heavier weight is slightly wider than that figure scaled, so the network cannot get such widths exactly right.
- **Text that overflows was not caught** in this tiny set's checks. Issue #8 added the check, and all 82 examples pass it.
- **A screen that does not fit its window is rejected**, with the reason recorded. Issue #8 added the choice of a window size that fits.
- **The files are tied to this Mac's text rendering**, as the pictures in S2 were.

## S2, continued: eight layouts, and checks that reject broken examples

*Covers issue #8.*

Until now every example was the same screen in four colour schemes. A network trained on that would learn one layout by heart. Issue #8 makes the generator produce screens that differ in structure, adds the checks that keep broken screens out of the training data, and sets aside a labelled pile of broken screens to test those checks with.

### Eight layout families

The five layout settings each have three values now, and there are two more settings, grouping and alignment:

| Setting | Values |
| --- | --- |
| Navigation position | A bar across the top, a rail down the left side with the controls stacked, a bar across the bottom |
| Panel arrangement | The list on the left, the list on the right, the list as a grid of rows above the editor |
| Density | Compact, the preset's own, roomy: every control height times 0.85, 1 or 1.15 |
| Spacing | Tight, the preset's own, loose: every margin, gap and padding times 0.75, 1 or 1.25 |
| Notification location | Lower right, lower left, lower centre |
| Grouping | One container for each part of the screen; the toolbar split into two groups with a divider between them; the list and the editor on one shared panel with a divider between them |
| Alignment | Justified (toolbar items pushed to both ends, or stretched across a rail); start (packed from the left, buttons as wide as their labels); centre (centred, along with the list heading and the revision line) |

That is 2,187 possible combinations, and the layout rules can draw every one. A dataset does not sample all 2,187. It samples eight named combinations, the **layout families**, such as "left rail, list across the top, roomy and loose, notification lower right". Think of them as eight page layouts. No two share both a navigation position and a panel arrangement, and every value appears in at least two families. That matters later: a whole family can be held back from training, and the network will still have met each of its settings somewhere else.

### Variation is dealt in whole sets

A session gets one design and keeps it: one layout family, one visual preset, one window size and one content length (brief, medium or long titles and text). Each of those is a complete, hand-declared set. The generator never picks a corner radius here and a font size there, in the same way a designer applies a theme and does not roll dice per token. Density and spacing follow the same rule: "compact" shrinks every control height by the same factor.

The window size is chosen with the design in mind. A session is given the least used size in which every one of its screens passes the checks below. The sizes it could not use are recorded with the reason. In this small dataset that happened once in sixteen sessions, so the choice has hardly been tested yet.

### Rules versus taste

The checks that reject a screen are all about things being broken: clipped, hidden, unreachable or contradicting the app. None of them prefers a top bar to a side rail, or roomy to compact. To show that, a test draws all 2,187 combinations in all four presets and every one passes. Which eight combinations to sample is a matter of taste, and it lives in a configuration file that the checks never read.

### The six checks

| Check | What it rejects |
| --- | --- |
| Scene validation | Impossible geometry, anything outside the window, a missing, repeated or altered element (from S1) |
| Text fit | Text that runs past an edge of its box, text under something else, a character the font cannot draw. How much padding text has is taste, and is not checked |
| Element completeness | An element sticking out of its panel, an empty panel, overlapping elements. How elements are grouped is taste, and is not checked |
| State consistency | A disabled button drawn as if enabled; a hover that moves something |
| Hit targets | A control that something else covers, so that a click there would land on the wrong thing |
| Coverage | Nothing. It reports what the finished dataset fails to show: a family, preset, window size, state or control nobody sampled |

A rejected screen is not saved as an example. Its entry in the manifest names the check, the element and the reason.

### The stress-test set

Twenty screens are wrong on purpose. Seven are **difficult**: real screens the app can reach, in conditions that break them, such as a window too small, titles nine words long, 24 documents, Japanese titles in a font that has no such letters, or a rail too short for its buttons. Thirteen are **broken**: a good screen with one deliberate fault, such as a missing Save button, a changed label, a button half as wide as its text, a control hidden under a panel.

They are saved in their own folder with a label that says they are never a training target, and without the two fields a training example has. The generator refuses to finish unless the checks reject each one for exactly the reason written beside it.

### How it was checked

525 automated tests pass in 175 seconds, 72 of them new with this issue.

- **The layout is read back off the picture's geometry.** For each of the 358 examples, a test works out from the boxes and the grouping alone where the navigation is, how the panels are arranged, the density, the spacing, where the notification sits, how the elements are grouped and how they are aligned, and compares that with what the example claims.
- **Every example is valid, four ways.** Scene validation, the checks above, a click test at the centre of every element, and text widths measured independently by the font system.
- **Other seeds too.** Three more runs with different random seeds, 179 examples each, pass the same four.
- **Same seed, same bytes.** A second run writes identical files.
- **Every stress test is judged again** from its own file, and rejected for its stated reason.
- **Testing the tests.** 50 deliberate breakages. 46 were caught at once. The other four had no test, and each now has one.
- **Reviewed.** Two independent reviews of the change found that two of the checks were enforcing taste (padding around text, and how elements are grouped). Both were removed, and tests now hold that line.

### Known limits

- **Sixteen sessions is small.** Each family appears in two of the four presets. The pilot in issue #9 scales this up.
- **Any family can meet any preset.** A design is coherent inside its family and inside its preset. Nothing judges whether a particular pairing looks intentional, except the gallery.
- **Start and justified differ in the toolbar only.** In the list and the editor, only centre looks different.
- **Some pairings of settings appear in one family only**, the centred toolbar bar for instance. Holding that family back from training holds the pairing back too.
- **Alignment moves boxes, not the text inside a box.** A button's label is always centred and every other text starts at the left. Changing that would mean changing the scene format, which is Rob's decision.
- **The notification only sits along the bottom.** Along the top it covered the title field or the first rows, which the checks reject, so that position was dropped.
- **A coverage gap is reported, not enforced.** The command prints it and still finishes.
- **Compact changes heights, not type size.** Whether compact on the already dense preset still looks intentional is a question for the gallery.
- **Nothing scrolls, wraps or truncates**, still. The list of what the generator does not vary is in the layout configuration and in every manifest.

## S2, continued: the pilot and its review gallery

*Covers issue #9.*

Before thousands of examples are made, a few hundred are made and looked at. That is the pilot, and the page it is looked at in is the review gallery. It is the step where a person, not a test, decides whether the examples look like designed screens.

### The pilot

- **476 examples**, from 32 simulated sessions. The spec asks for 200 to 500.
- **Every arrangement in every look.** There are eight layout families and four presets, so 32 pairings, and each pairing is one session. The earlier dataset had 16 of the 32.
- **Short sessions.** Each session is three to eight actions, such as create, open, edit, save. That keeps 32 sessions under 500 examples. One scenario fills the list with seven documents.
- **Nothing was thrown out.** Two sessions were first offered a window too small for their text and were given a larger one. Both refusals are in the gallery, with pictures.
- **The 20 broken-on-purpose examples** from issue #8 come along, still kept apart.

### The gallery

One command builds it, and it opens as a page from disk with no network:

```bash
uv run core-ultra data gallery artifacts/datasets/pilot-v2
open artifacts/galleries/pilot-v2/index.html
```

- **Every example is a picture with four labels**: its layout family, its preset, its design condition (the seven layout settings) and its state (what the pointer is on, and which element states the screen shows).
- **Grouped the way a designer would compare them**: by layout family, then preset, then session, so a session reads left to right like a storyboard. Three filters narrow the page, and a picture opens larger when chosen.
- **A coverage summary at the top** counts the examples by layout family, preset, density, content length, element state and window size, and by each pairing. Anything the configuration promised and no example shows is named. In the pilot nothing is missing.
- **Rejected screens are at the end, apart**, each with the reason it was rejected, and the broken-on-purpose set is marked as never a training target.

The gallery only shows. It does not judge anything, and no result is ever measured from it.

### What an example costs

Measured on this Mac, three runs: the pilot takes 10.5 seconds to generate, which is 22 ms an example, and uses 33 MiB of disk, about 69 KiB an example. Multiplied out, and not measured, 20,000 examples would take about seven and a half minutes and 1.3 GiB. So neither time nor disk decides how large the full dataset should be. What decides it is how much real variety the generator can produce, which is worked out in issue #11.

### How it was checked

- **56 new tests.** They read the page with a plain HTML parser and work out from the dataset itself what every label and every count should be.
- **44 deliberate breakages** of the new code, one at a time. 43 made a test fail at once; the other now has a test that does.
- **An independent review** read the code and checked every number in the write-up against the files. It found one wrong count and a few ways a hand-altered dataset could crash the gallery; all are fixed.
- **The page was opened and used** in a browser: filters, the larger view, the rejected part.

### Known limits

- **Lists are mostly short.** 28 of the 32 sessions never have more than three documents. The seven-document list appears in four of the eight layout families.
- **Each scenario meets four of the eight families**, so not every kind of session is seen in every arrangement.
- **A title can repeat in one list.** Short titles are a single word drawn from 24.
- **Text was cramped in one pairing, and that is fixed.** A second check of all 476 pictures, pixel by pixel, found no text that overflows. It did find text 3 to 4 units from the edge of its field or row in `dense-ink` at compact density. Rob chose a floor: compact may not bring text closer than 6 units to its edge. That is layout version 4, and the pilot is now version 2. Only the 36 `dense-ink` compact examples changed. One field there keeps the preset's own height, which leaves 5.1 units.
- **Only the hand-built drawing is shown.** There is no network yet, so nothing in the gallery was predicted.

## S2, concluded: the full dataset, and what is kept back for testing

*Covers issues #10 and #11.*

Rob looked at the pilot gallery and said go on 2026-11-27. Two things followed: the full set of examples was generated, and the rules for dividing it were fixed before any network sees it.

### Why the data is divided at all

A network is judged on examples it did not learn from. If it is tested on what it studied, a good score only shows a good memory. So part of the data is kept back. The rules for what is kept back are written down and fixed first, so that nobody can later pick the test that flatters the result. A fingerprint of the rules file is stored with the dataset; changing a rule means a new, numbered version.

### The five parts

| Part | What is in it | Share of the 12,600 |
| --- | --- | --- |
| `train` | What the network learns from | 44% |
| `validation` | Used while training, to choose between versions of the network | 5% |
| `test` | Arrangements and looks the network trained on, at a window size it has not seen them at | 7% |
| `held-out-pairs` | Six pairings of an arrangement and a look. The network sees the arrangement and the look, never together | 19% |
| `held-out-families` | Two of the eight arrangements, never seen at all: top bar with the list on the right, and left rail with the list beside it | 25% |

The last two are the hard tests, and the last is the one the final report is about: can the network lay out an arrangement it never met?

The two arrangements kept back were not picked by taste. They are the pair that differ from each other in every one of the seven layout settings, and that leave every setting's values evenly spread among the six the network does learn from.

### Look-alikes stay together

Every simulated session starts from the same empty screen. Two sessions in the same arrangement, look and window size therefore begin with identical examples, and stay nearly identical for a while. If one session went to `train` and the other to `test`, the network would be tested on screens it had in effect already seen.

So the examples are not divided session by session. They are divided by design: one arrangement in one look at one window size is always kept whole, in one part. In the full dataset 30% of the examples have such a look-alike in another session, and none of them is separated from it. A check that can be run at any time proves this from the files themselves.

The 20 broken-on-purpose examples are in none of the five parts.

### What the full dataset adds to the pilot

- **12,600 examples**, from 540 simulated sessions. The spec asks for 5,000 to 20,000.
- **Every kind of session in every arrangement and every look.** There are 17 kinds of session now, each run 32 times, which is the fewest runs in which each kind meets each of the 32 pairings. In the pilot each kind met four of the eight arrangements.
- **Longer lists.** Up to twelve documents, in every arrangement. The pilot stopped at seven, in half of them.
- **More editing in a list that is not short**: renaming, editing, saving, sorting and filtering with five to eight documents present.
- **Ten window sizes** in place of five. The five new ones lie between the pilot's, in the same three proportions.
- **Nothing was thrown out.** Four sessions could not be run: in the arrangement with the list as a grid across the top, a title of three or four words is wider than a cell at every window size.

The size was not picked as a round number. It follows from running each kind of session once in each pairing. Half as many runs would leave each kind of session out of half the pairings; twice as many would pass the spec's upper limit. Time and disk do not limit it: the whole dataset generates in about five and a half minutes and takes 961 MiB.

### How it was checked

- **39 new tests.** They work out for themselves, from the rules file and the example files, which part every example belongs in and which examples are look-alikes, and compare that with what the tool wrote.
- **Leaks were planted on purpose.** In a copy of a small dataset, examples were moved between parts by hand in four different ways, and the check had to name each one.
- **49 deliberate breakages** of the new code, one at a time. 47 made a test fail at once; the other two now have a test that does.
- **An independent review** read the code and tried to break it. It found that the check trusted the dataset's index for some facts where it should read the example files themselves, and seven parts of the check that no test covered. All are fixed.
- **The full dataset was checked as written**: every file against its fingerprint, every example against every rule, and a second generation that gave the same bytes.

### Known limits

- **Less than half of the examples are learned from.** A quarter is the two unseen arrangements and a fifth is the six unseen pairings.
- **`validation` and `test` are small**, 5% and 7%, and uneven: which window size each pairing gives up was drawn by a fixed rule, not balanced.
- **Lists are still mostly short.** 57% of the examples show two rows or fewer, because every session builds its list one document at a time.
- **Five of the ten window sizes were not in the gallery Rob judged.** They are drawn by the same code under the same checks.
- **The pictures were drawn twice.** Two small drawing faults were found while this was built: a border about one pixel wide was drawn slightly too heavy at rounded corners, and the edges of text were not exact (issues #40 and #41). Rob decided both are fixed first, so the full dataset was generated again on the corrected drawing. Every example kept its scene data, its window size and its part; only the pictures changed.
- **Whether 5,576 learning examples are enough is not known** until the first full training run.

## Where a designer's eye is needed

These come straight from the limits above. They are the open questions closest to design work:

1. **Do the four presets each read as intentional?** Nothing automated answers that.
2. **Field borders are faint** in `calm-blue`, at about 1.9 to 1.
3. **Long text has no design rule yet.** Nothing truncates, wraps or clips. A screen whose text does not fit is thrown out of the data instead.
4. **Long lists have no rule yet.** Nothing scrolls, and the screen tops out at 21 rows.
5. **Narrow windows have no rule yet.** There are eight arrangements now, and none of them reflows: a design that does not fit a window is given a larger one.
6. **The notification cannot be dismissed.** It stays until the next action replaces or clears it.
7. **Do the eight layout families each read as intentional**, in each preset, at each density? The checks only say nothing is broken. The pilot gallery is where to look: all 32 pairings are in it.

## What comes next

- **Issue #15**: the first network, taught to reproduce the tiny set. It heads the chain that leads to the first full training run (issue #20).
- **Issue #13** runs alongside: the second stage of the training renderer, covering borders and text.
- **Issue #22** can start: about 24 screens written by hand, to test the network outside the generator's own style.
