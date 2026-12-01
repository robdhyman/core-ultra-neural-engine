# The scene model: what it is given, what it predicts, what it is trained against

Written 2026-11-28 with issue #15. The code is `src/core_ultra/scene_model.py` (the network and the encoding), `src/core_ultra/structure_loss.py` (the loss) and `src/core_ultra/training.py` (`train`). A test fails when a field listed here is not the one the code has.

The three lists below are kept apart on purpose. A value in the first is supplied; nobody may count it as learned. A value in the second is what the network writes. The third is only ever read by the loss.

## 1. Inputs

Everything here comes from the model inputs of one frame (`core_ultra.model_inputs`) and from nothing else. `scene_model.encode_inputs` takes model inputs and refuses anything that is not.

| Input | Tensor | How it is read |
| --- | --- | --- |
| Which bound positions are in use | `bound_mask` | 32 positions; a frame uses as many as it has bound elements |
| Identity | `identity` | The kind of element the identity names: one of the adapter's fourteen (`documents.create`, `toolbar.save`, … and `document` for every row `document:<id>`). A row's number is not read |
| Reading order | the position itself | A bound element sits at its place in the adapter's reading order, and each place has a learned embedding |
| Role | `role` | One of the adapter's seven roles |
| Action binding kind | `binding` | The command the binding names, or none. The binding's arguments are not read |
| Current state | `state` | default, hover, pressed, focused or disabled |
| Text length and measured width | `text` | Characters divided by 64; width at the reference type size divided by 512 |
| Semantic relationships | `relationships` | Up to four for an element. Each is a relation and its target: a part of the workspace, or the position of another bound element of the frame |
| Viewport size | `viewport` | Width and height divided by 1024 |
| Design condition | `factors` | One value for each design factor the layout declares, as a declared value and never as a family's name |
| Visual preset | `preset.colours`, `preset.type`, `preset.spacing`, `preset.dimensions`, `preset.borders`, `preset.radii`, `preset.elevation`, `preset.density`, `preset.opacity` | Token values, group by group, never the preset's name. A colour as its four channels; a type token as size divided by 32 and weight divided by 1000; any other token as log(1 + value) / log(1025) |

The text itself is not an input: the network is told how long a text is and how wide, never what it says.

The vocabulary is fixed when the model is built and stored in the checkpoint's manifest: the adapter's identities, roles, commands, states, relations and workspace parts; the layout configuration's factors and their declared values; the design source's token names. A value outside it is refused. Nothing is mapped to "unknown".

**Never inputs:** the true scene, any drawn image, masks, validation results, a layout family's name, a visual preset's name, seeds and all diagnostic metadata. `train` reads two fields of a dataset record, `inputs` and `target`, and encodes each on its own.

## 2. Predicted

One forward pass writes all of it (`SceneModel.forward`). The sequence is the viewport, one token for each design factor, one for each token group of the visual preset, the 32 bound positions and 16 learned queries, one for each structural slot. A transformer encoder reads the whole sequence at once; no token attends to an unused bound position.

| Predicted | Output | For |
| --- | --- | --- |
| Box | `bound_box` | each bound element: x, y, width, height as shares of the viewport |
| Style values | `bound_style` | each bound element: fill, text colour and border colour (four channels each), border width, corner radius, elevation, opacity, type size, type weight |
| Parent | `bound_parent` | each bound element: a score for each of the 16 structural slots |
| Presence | `slot_presence` | each structural slot: a score whose sigmoid is the probability that the slot holds a structural element |
| Type | `slot_type` | each structural slot: surface, panel, container or divider |
| Parent | `slot_parent` | each structural slot: a score for each of the 16 slots and, last, for none (the root) |
| Box | `slot_box` | each structural slot |
| Style values | `slot_style` | each structural slot |

**Not predicted:** text and action bindings. The output has no field for them; they pass from the adapter to the scene unchanged. Identity, role and state are inputs and are not written back either.

Numbers are written in normalised units and are not clamped. A style number is divided by its scale so that every field lies in a comparable range:

| Field | Divided by |
| --- | --- |
| x, width | viewport width |
| y, height | viewport height |
| colour channels, opacity | 1 |
| border width | 8 |
| corner radius, elevation, type size | 32 |
| type weight | 1000 |

### From the output to a scene

D, Neural Scene (issue #16) reads one frame of the output as a candidate scene, in `core_ultra.neural_scene.scene_from_output`. The rule is fixed and decides nothing the model did not write:

| In the scene | Read from |
| --- | --- |
| A structural element `s.<slot>` for each slot whose presence score is above zero, a presence probability above one half | `slot_presence` |
| Its type, the highest-scoring one | `slot_type` |
| Its parent, the highest-scoring choice among the slots and none | `slot_parent` |
| A bound element `b.<identity>` for each bound element the application supplied, at its position in the model inputs | the adapter; nothing is predicted |
| Its parent, the highest-scoring slot | `bound_parent` |
| Its identity, role, text, binding, state and relationships | the adapter, copied through; the model has no output for them |
| A box: the shares of the viewport times the viewport | `bound_box`, `slot_box` |
| Style values: the numbers times the divisors of the table above | `bound_style`, `slot_style` |

No number is clamped or rounded there. A parent that names a slot which is not present stays as written, and so does a scene with no root or two: scene validation refuses such a scene and the scene session records the failure. Values outside their bounds are projected by the scene session, each one logged and counted apart from invalid scenes (`core_ultra.scene.project` lists which values have a nearest bound).

**Projection has no limit on distance, and distances are reported.** A value is moved onto its bound however far away the model wrote it, so a scene can be valid after projection and far from what was written. The session's report therefore carries, beside the count of scenes valid as written, how far each kind of value was moved: the largest move and the number moved by more than 0.01, a box and the other lengths in viewport units, a colour channel and an opacity in 0 to 1, a type weight in its own units. Decided by Rob on 2026-11-29. Whether a distance should make a scene invalid is to be decided after `evaluate` (issue #17) has numbers from held-out data; until then no limit exists and none is applied anywhere.

**Drawing order is not predicted.** A scene is drawn parent before child and siblings in the order it lists them. The candidate lists the structural elements first, in the order of the slots, then the bound elements in the adapter's reading order, so among the children of one element the structural ones are drawn before the bound ones. In the tiny dataset that is the true order wherever two elements overlap: the notification is a bound child of the root and is drawn over the editor panel. Where two structural siblings overlap, the order of their slots decides, and nothing has trained the model to choose a slot by it.

**What the model is told at run time** is built by the same `model_inputs.build` that built the dataset's records, from the adapter's bound elements, the viewport, the design condition's factor values and the visual preset's token values. D, Neural Scene reads the token values of the named preset from the design configuration itself (`neural_scene.preset_tokens`): the nine token groups and nothing else. It does not load the reference layout engine or `core_ultra.design`, which resolves how each element is styled.

## 3. Targets

The generator's true scene for the same inputs, read by `scene_model.encode_target` from a record's `target` field: `bound_mask`, `bound_box`, `bound_style`, `bound_parent`, `structural_mask`, `structural_type`, `structural_parent`, `structural_box`, `structural_style`. The forward pass is never given them. Only the structure loss reads them.

## Correspondence

Which output is compared with which target is fixed, and is the same in training and in measurement.

- **Bound elements match by identity.** Output position *i* belongs to the bound element at position *i* of the model inputs. Its target is the scene element that carries the same identity, wherever the scene lists it. A scene that does not hold each supplied bound element exactly once is refused before training.
- **Structural slots match targets by a minimum-cost assignment, computed for each example.** A scene lists its structural elements in some order, and that order means nothing; neither does a slot's number. For each example the loss gives every structural element of the target one slot, no slot twice, choosing the assignment for which the presence, type, box and style terms are smallest. It is exact (the Hungarian method). Listing the same structural elements in another order costs nothing: the loss is the same number.
- **A parent's target follows the assignment.** A parent is named by slot. Once the target's structural elements have their slots, the target parent of an element is the slot its true parent was given, or "none" for the root. The two parent terms are not part of the assignment's cost, because they depend on the assignment itself.
- **No gradient passes through the assignment.** It is a discrete choice, computed on the CPU from values detached from the graph.

## Structure loss

The weighted sum of eight terms. Each is a mean over the batch of what it is counted over, so padding adds nothing: an unused bound position is in no term, and a slot that holds nothing is only in `slot_presence`, as "absent".

| Term | Compares | Kind | Counted over |
| --- | --- | --- | --- |
| `bound_box` | box | mean absolute difference | supplied bound elements |
| `bound_style` | style values | mean absolute difference | supplied bound elements |
| `bound_parent` | parent slot | classification | supplied bound elements |
| `slot_presence` | present or absent | classification | every slot |
| `slot_type` | type | classification | structural elements of the target |
| `slot_parent` | parent slot, or none | classification | structural elements of the target |
| `slot_box` | box | mean absolute difference | structural elements of the target |
| `slot_style` | style values | mean absolute difference | structural elements of the target |

The structure loss never draws anything. A run that also has a render loss logs it apart, with a gradient norm of its own.

## Render loss

Since issue #18 the same model can be trained on both losses. A training configuration whose `loss` holds `structure` alone trains on the structure loss, as above. One that also holds `weights` and `render` trains on

`L_total = w_structure * L_structure + w_render * L_render`

The code is `core_ultra.render_loss`. `GLOSSARY.md` defines the terms.

**What it compares.** Two images of one frame, both drawn by the training renderer: its image of the predicted scene and its image of the true scene. The runtime renderer draws neither, so a difference between the two renderers cannot reach a gradient. The loss is a per-pixel L1 in premultiplied RGBA: for each pixel, the mean over the four channels of the absolute difference, times that pixel's weight, summed. It is 0 for a prediction that is the target and at most 1.

**How pixels are weighted.** By element region. A true scene's regions are its viewport and the box of each of its elements. Every region weighs the same, and a region's weight is spread evenly over its own pixels. The loss is therefore the mean, over the regions, of the mean absolute difference inside each: a button is one region and the window's background is one region, however many pixels either has. A pixel under several regions carries the weight of each. In the tiny dataset a record has 15 to 19 regions, and its heaviest pixel weighs 536 to 744 times its lightest, which is a pixel of bare background. The weights come from the true scene and carry no gradient.

**What is drawn for a prediction.** Only numbers are the model's; the picture's discrete structure is the true scene's.

| What | Where it comes from | Gradient from the picture |
| --- | --- | --- |
| Which elements are drawn, and in which order | The true scene's tree: a parent before its children, siblings as listed. Never a sort of predicted values | None |
| A bound element's box and style values | The model's output at that element's position: `bound_box`, `bound_style` | Yes |
| A structural element's box and style values | The slot the structure loss's minimum-cost assignment gave it: `slot_box`, `slot_style` | Yes; none through the assignment |
| Whether a structural element is there | `slot_presence`, as an opacity multiplier (below) | Yes |
| A text's string | What the application supplied | None |
| A text's font weight | The true scene's type weight, which picks one of nine drawings of the text | None |
| An element's shadow | The shadow its elevation casts, by the training renderer's `shadow_of`: the predicted elevation for the predicted scene, the true one for the true scene. Below 1 unit of elevation it fades in, as it does in both renderers | Yes, above zero; none at or below zero |
| Type and parent | Not read: `bound_parent`, `slot_type` and `slot_parent` are trained by the structure loss only | None |

**Presence is an opacity multiplier. This is a relaxation.** A scene holds a structural element or it does not. In the picture, a slot's presence probability (the sigmoid of its score) multiplies the opacity of what the slot draws, so a half-present element is drawn half transparent and the picture can say which way presence should move. A slot that no structural element was given is drawn too, after everything else, in the order of the slots, with its presence probability as its opacity multiplier: if it shows, the picture pushes its presence down. Such a slot is left out when its presence probability is below 1/510, where it cannot change any pixel by half a level of 255.

**Other relaxations and limits.**

- Colour channels and opacity are kept in 0 to 1 for drawing. A value the model writes outside that range is drawn at the bound and gets no gradient from the picture. Near new weights this can leave the render loss with no gradient at all for a frame. The structure loss brings such values back, which is one reason the render weight can ramp up from zero.
- The training renderer's limits hold (`training_renderer.LIMITS`). An element is pulled toward its target only from pixels where the two images differ; a text along its line only from about a stroke's width. The structure loss places things; the render loss can only refine what is nearly in place.
- A shadow is the training renderer's, as it is. Both renderers fade a shadow in below 1 unit of elevation: its alpha is 0.24 times the elevation, and 0.24 from 1 unit up (issue #51). So an elevation of 0.005 units, which a fitted scene model writes for about half the elements whose true elevation is zero, draws next to nothing and the picture pushes it down, where it used to put a black copy of the element's shape under it. Until issue #51 this fade was a relaxation of the render loss alone, under a constant of its own that is gone, and a true scene with an elevation between zero and 1 unit was refused. It is now what a shadow is: the render loss adds nothing to it, such a true scene is drawn, and what draws a predicted scene elsewhere, the runtime renderer in D, Neural Scene and in `evaluate`, fades the shadow in the same way. No visual preset has an elevation between zero and 2, so no true scene's picture changed.
- An elevation at or below zero casts no shadow and gets no gradient from the picture: nothing in the picture says a shadow should appear. The structure loss has to lift the element first.
- A shadow falls outside its element's box and has no region of its own. Its pixels weigh what the regions under them weigh, the parent's and the viewport's, so a wrong shadow costs little beside a wrong fill.
- The training renderer is at its last stage, 3, and draws everything the scene schema has a value for. The run of issue #18 that was written down first, `tiny-render-fit-v1`, trained through stage 2, before shadows were drawn; `records/milestones/S5.md` says which run is which.
- The type weight gets no gradient from the picture.

**Only a checked renderer.** `loss.render.renderer_check` names a `renderer check` record by path and hash. Before a step is taken, `train` refuses the run unless that record is a passed check of the training renderer that is loaded, with every cell of the rounded rectangle, the border, text and the shadow verified, run at the scale the configuration asks for. "The training renderer that is loaded" is its stage and its source file: since issue #51 a check's record holds the SHA-256 of `src/core_ultra/training_renderer.py` as it was checked, and a record with another hash, or with none, does not vouch. After any change to that file, a comment included, `renderer check` is run again and a new version of the training configuration names its record. `configs/train/tiny-render-fit-v2.json` names the stage 3 check made before issue #51 and is refused for that reason; version 3 names the check made after it, and is refused since issue #48 corrected two texts of that file; version 4 names the check run again then, in which every number is the same. The committed check ran at scales 1 and 2.

**The render weight ramps up from zero.** `loss.render.ramp_steps` raises it in a straight line from zero at step 1 to `loss.weights.render` at step `ramp_steps + 1`. With 0 it is the full weight from the first step.

**What a step costs.** The structure loss is taken on every record of a step. The render loss is taken on `loss.render.records_per_step` of them, each drawn alone: drawn, compared, and taken back to the model's output before the next is drawn, so that only one picture's graph is held at a time. The gradients of the two losses are taken apart, so that each has a norm of its own in the loss log: one backward pass through the model for the structure loss and one more for the render loss.

## Training evidence

`uv run core-ultra train --config configs/train/tiny-fit-v1.json --data <dataset folder>` starts from new weights and writes:

| File | In git | Holds |
| --- | --- | --- |
| `records/training/<run>.json` | yes | The run's record: configuration, machine, dataset, the time of a step and the peak memory, and what the checkpoint measured when read back from disk |
| `records/training/<run>.loss.jsonl` | yes | The loss log: one line for each step with `step`, `loss`, `gradient_norm`, `structure_loss`, `terms`, `learning_rate`. With a render loss also `render_loss`, `render_weight`, `structure_gradient_norm`, `render_gradient_norm` (each loss's own gradient, before its weight), `rendered` and `elements_drawn` |
| `artifacts/checkpoints/<run>/manifest.json` | yes | The checkpoint's SHA-256, the architecture, the input vocabulary and the dataset it was fitted to |
| `artifacts/checkpoints/<run>/checkpoint.pt` | no | The weights |

`training.load_checkpoint` builds the model from the manifest and refuses weights whose hash is not the manifest's.

A run always starts from new weights. There is no option to start from a checkpoint. A checkpoint fitted to the tiny dataset has seen `top-bar-list-left` in `calm-blue`, which the full dataset holds out as a pair, so a run on the full dataset (issue #20) must not start from it.
