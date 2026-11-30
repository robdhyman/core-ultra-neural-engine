# Core Ultra neural engine

A native application runtime in which a trained neural network writes the visible interface as a scene that deterministic code draws, while a conventional kernel holds the truth. This glossary fixes the words used to describe it.

## Language

### Scene

**Scene**:
The structured description of one interface frame: its elements, their geometry and style values, the relationships between them and their states. It is the single source for both what is drawn and where a pointer hits.
_Avoid_: Layout, design scene, scene graph, frame

**Bound element**:
A scene element that carries text or an action. The application supplies its identity, role, text, binding and current state; the scene model never invents or alters them.
_Avoid_: Control, widget, interactive element

**Structural element**:
A scene element that carries neither text nor an action, such as a panel, divider or container. The scene model predicts whether it exists.
_Avoid_: Decoration, background, chrome

**Scene model**:
The trained network whose output is a scene, neither pixels nor code.
_Avoid_: Layout model, design model, generator

**Structural slot**:
One of the fixed number of places in the scene model's output where a structural element may be written. Each has a presence probability; a slot's number means nothing.
_Avoid_: Query, anchor, structural position

**Structure loss**:
The difference between a predicted scene and the true scene, field by field, over the fields the scene model predicts: numbers in normalised units, and type, presence and parent as classifications. Bound elements are compared by identity and structural slots by a minimum-cost assignment for each example. No image is drawn for it.
_Avoid_: Scene loss, layout loss, supervised loss

**Training renderer**:
The differentiable renderer that turns a predicted scene into an image so a training loss can compare it with a target image.
_Avoid_: Rasteriser, differentiable renderer alone

**Support matrix**:
The table that says, for each primitive of the scene schema, whether the training renderer draws it, which of its attributes receive gradients, and whether each of those claims was verified. `renderer check` writes it.
_Avoid_: Feature list, coverage table

**Render loss**:
The per-pixel difference between the training renderer's image of a predicted scene and its image of the true scene, each pixel weighted by element region. Both sides are drawn by the training renderer, never one by the runtime renderer.
_Avoid_: Image loss, pixel loss, visual loss

**Element region**:
The viewport, or the box of one element of the true scene, as a part of an image that weighs the same in the render loss as every other such part, whatever its size.
_Avoid_: Mask, patch, crop, area

**Presence relaxation**:
Drawing a structural slot at an opacity multiplied by its presence probability, so that the render loss can move presence. A scene holds a structural element or does not; only the training picture has half-present ones.
_Avoid_: Soft presence, soft mask, alpha trick

**Runtime renderer**:
The deterministic renderer that draws a scene as vectors in the running app. Visual results are always measured with it.
_Avoid_: Rasteriser, compiler, display renderer

**Scene export**:
A scene written as an SVG file of separate objects, one for each element, for a person to open in a design tool. Visual results are never measured with it.
_Avoid_: SVG renderer, vector render, design file

### Rendering

**Rendering mode**:
One of the named ways the visible interface is produced. Always written as letter plus name: **A, Reference**; **B, Neural Raw**; **C, Neural Exact Text**; **D, Neural Scene**. The letters A to D belong to rendering modes only.
_Avoid_: Mode A/B/C/D alone, renderer, pipeline

**A, Reference**:
The rendering mode in which the generator's own known scene is drawn by the runtime renderer. It is the teacher and the baseline, never a neural result.
_Avoid_: Fallback, default renderer

**D, Neural Scene**:
The rendering mode in which the scene model writes the scene and the runtime renderer draws it. It is the primary neural mode.
_Avoid_: Vector mode, scene mode

**B, Neural Raw**:
The rendering mode in which a trained network produces every application pixel, including its attempts at text. Deferred baseline.
_Avoid_: Pure neural, full neural

**C, Neural Exact Text**:
The rendering mode in which a trained network produces surfaces and controls as pixels and a deterministic layer supplies exact text. Deferred baseline.
_Avoid_: Hybrid, composited mode

### Sessions

**Scripted session**:
A synthetic run of the app produced by the interaction generator, with no person involved.
_Avoid_: Synthetic episode, bot run

**Scenario**:
The script a scripted session follows: a named list of actions in a dataset configuration.
_Avoid_: Test case, flow, journey

**Use log**:
The record of a person's real pointer, key and text input inside the app's own window.
_Avoid_: Telemetry, analytics, session recording

### Data

**Dataset record**:
One generated example: the model inputs, the true scene, its reference image, what the application supplied and the diagnostic metadata, each kept apart from the others.
_Avoid_: Sample, row, data point

**Model inputs**:
Everything the scene model is given for one frame and nothing else: the bound elements without their text, the viewport size, the design condition as factor values and the visual preset as token values.
_Avoid_: Features, prompt, conditioning alone

**Validator**:
A check a generated scene must pass before it is written as a dataset record: scene validation, text fit, element completeness, state consistency and hit targets, and, for a whole dataset, coverage. A validator enforces a validity constraint and never a design preference. Each rejection is recorded with its reason. A dataset record lists, with the validators it passed, the rule that its model inputs hold neither the target nor diagnostic metadata.
_Avoid_: Linter, filter, quality check

**Stress-test set**:
The deliberately difficult or broken examples of a dataset, written apart from its dataset records and labelled as such. Each must be rejected by the validators for the reasons it records. It is never a training target.
_Avoid_: Negative examples, bad samples, adversarial set

**Content length**:
A named range of title words and body lines that a scripted session writes with, declared in a dataset configuration.
_Avoid_: Text size, verbosity

**Pilot**:
The dataset of 200 to 500 dataset records, across every layout family and every visual preset, that is generated and looked at before anything is scaled.
_Avoid_: Sample set, trial run, preview

**Full dataset**:
The dataset of 5,000 to 20,000 dataset records that the scene model is trained and measured on, generated once the pilot has been judged. Every one of its dataset records has a split.
_Avoid_: Training set, corpus, production data

**Split rules**:
The versioned file that decides which split every dataset record belongs to. It is frozen before any training on the full dataset: a dataset's manifest names it by hash, and a changed rule is a new version of the file.
_Avoid_: Split config, partition scheme

**Split**:
One of the five named parts of a dataset that the split rules put its dataset records in: `train`, `validation`, `test`, `held-out-pairs` and `held-out-families`. `train` and `validation` are the training splits; the other three are opened to measure a result and for nothing else. All dataset records of one design share a split. The stress-test set is in no split.
_Avoid_: Fold, partition, subset

**Design**:
One layout family in one visual preset at one viewport size. A scripted session runs in one design, and a design is the unit of a split. The content length a session writes in is not part of its design.
_Avoid_: Cell, combination, configuration

**Near-duplicate**:
One of two or more dataset records whose model inputs are equal once the length and the measured width of every bound element's text are left out: the same bound elements in the same states in the same design, with other text. Near-duplicates always share a split.
_Avoid_: Twin, copy, repeat

**Review gallery**:
The local page built from a written dataset for a person to judge: every reference image with its labels, a coverage summary, and what the validators rejected shown apart. It judges nothing and nothing is measured with it.
_Avoid_: Viewer, dashboard, report, contact sheet

**Tiny-set fit**:
A training run that teaches the scene model to reproduce the tiny dataset it is trained on, to prove that inputs and targets line up and that gradients flow. It measures nothing about scenes the model has not seen.
_Avoid_: Overfit test, sanity run, smoke test

**Loss log**:
The file a training run writes with one line for each step: the step, the loss, each loss apart with its terms, and the gradient norm, with each loss's own gradient norm when there are two. It is committed; it is the evidence that the run happened.
_Avoid_: Training curve, metrics file, history

**Checkpoint**:
The weights a training run leaves, with a manifest that gives their hash, the scene model's size and input vocabulary, and the dataset they were fitted to. The weights stay on the machine; the manifest is committed. Weights whose hash is not their manifest's are never loaded.
_Avoid_: Model file, snapshot, weights alone

**Resume state**:
What an unfinished training run saves, every so many steps, so that it can be continued after an interruption: the weights, the optimiser's state, where each seeded order of records stands and the loss log so far. It continues its own run under the same configuration, dataset and environment and nothing else; it is deleted when the run ends. It is not a checkpoint, and no run starts from one.
_Avoid_: Checkpoint (that is what a finished run leaves), snapshot, autosave

**Compute cap**:
A limit a training configuration sets on what a run may use: the wall-clock time of its steps, summed over every resumption, or the peak memory of its process. A run at or over a cap takes no further step, keeps what it had and says in its record which cap stopped it. A run that stopped at its cap is over.
_Avoid_: Budget (that is what is agreed for an arm), timeout, limit alone

**Projection**:
Moving a number of a candidate scene that lies outside its allowed bounds onto the nearest bound, before scene validation. Every projected value is logged and counted, apart from invalid scenes. A value with no nearest bound (a box without area, a number that is not finite) is never projected, and nothing about the tree or the bound elements is. D, Neural Scene is always projected; A, Reference never. There is no limit on how far a value is moved, so the distances are reported with the count.
_Avoid_: Repair, clamp, fix-up, correction

**Inference latency**:
The wall-clock time one frame takes in D, Neural Scene through the scene session: from application state and conditioning to the validated scene and its image, for one state at a time. A state's first frame and its frames again are given apart, because the runtime renderer shapes a text once and keeps it. `measure inference` measures it.
_Avoid_: Speed, frame rate alone, response time

**Evaluation**:
One measurement of a checkpoint on one split of a written dataset, in D, Neural Scene, saved as one record. What is expected comes from the kernel, the adapter and the record's true scene, never from the scene model's own confidence. `evaluate` makes it.
_Avoid_: Benchmark, score, test run

**Synthetic-domain result**:
A result measured on dataset records the generator wrote. Every evaluation is labelled one until the hand-authored evaluation set exists.
_Avoid_: Result alone, real-world result

**Visual fidelity**:
How close the runtime renderer's image of a written scene is to its image of the true scene, in levels of 255 over every pixel and channel. Only a valid scene has one, so it is always read beside scene validity.
_Avoid_: Accuracy, pixel loss, render loss (that is the training renderer's)

**Alignment error**:
For a set of bound elements that share an edge or a centre line in the true scene, how far apart the written scene puts that line, in viewport units. Measured in evaluation; the scene model has no output for it.
_Avoid_: Misalignment score, alignment loss

**Repetition error**:
For a set of bound elements the true scene repeats (one parent, one role, one size), how far the written scene's sizes are from equal, and, where the true scene spaces them evenly, how far its steps are from equal. Viewport units. Measured in evaluation; the scene model has no output for it.
_Avoid_: Rhythm loss, consistency score

**Ablation**:
The same evaluation with the trained weights replaced by random ones of the same architecture, drawn from a stated seed. What the trained weights add is the difference between the two.
_Avoid_: Baseline (that is the structure-only arm), control

**Arm**:
One of the two ways the same scene model is trained: the **structure-only arm**, on the structure loss alone, and the **structure-plus-render arm**, on the structure loss and the render loss. The arms of one comparison differ in their loss and in nothing else. A checkpoint's arm is read from the losses its manifest lists.
_Avoid_: Variant (that is an interface alternative), condition, model A and model B

**Report**:
The rows of both arms side by side, built from evaluation records on disk: for each, the arm, what its training run cost, what was measured, the ablation and the breakdowns. Each evaluation record is used only when it leads back by hash to its doctor record, its checkpoint's manifest, its training record and that run's loss log. A report measures nothing. `report` writes it.
_Avoid_: Results, summary, dashboard, review gallery (that shows a dataset)

**Pipeline configuration**:
The file that names what one run from data to report uses: a dataset configuration, a training configuration for each arm, an evaluation configuration and a split. `pipeline` starts the commands in order from it. Smoke, pilot and full are pipeline configurations, never programs.
_Avoid_: Preset (that is a visual preset), profile, mode, recipe

**Smoke configuration**:
The pipeline configuration small enough to run from data to report in minutes: the tiny dataset and a scene model of a size that trains in seconds. It shows that the pipeline runs and that every file is written. Its numbers are about records the checkpoints were fitted to, and nothing is concluded from them.
_Avoid_: Smoke test (the tests run it; it is a configuration), tiny-set fit (that must fit), quick run

### Experiments

**Variant**:
One of the interface alternatives compared against each other in a study. Written **Variant 1**, **Variant 2**, **Variant 3**, never by letter.
_Avoid_: A/B/C, alternative, candidate, option

**Design condition**:
The declared set of design factors (such as navigation position, density, spacing) that distinguishes one variant from another.
_Avoid_: Layout condition, theme, style

**Visual preset**:
A named, coherent set of original style values (colour, type, spacing, radius, elevation, density) that the generator draws scenes in. Named descriptively, never after an existing brand.
_Avoid_: Theme, skin, brand

**Layout family**:
A group of generated scenes that share one structural arrangement and differ only in content, state or visual preset. Declared as a named combination of design factor values. Held out whole in evaluation.
_Avoid_: Template, layout type
