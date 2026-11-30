# Roadmap

Written 2026-11-26 and brought up to date on 2026-11-28, when S2 closed, when the first network was trained (#15) and when S3 closed (#14), and on 2026-11-29, when the runtime renderer's shadow was fixed (#46), when the picture-based training method was proven on the tiny set (#18) when the shadow was made to fade in (#51) and when the network's output was first drawn (#16), from the spec ([issue #1](https://github.com/robdhyman/core-ultra-neural-engine/issues/1)), the state of issues #2 to #24, #32, #46, #48 and #51 and their blocked-by links on GitHub, and the milestone records in `records/milestones/`. Terms are explained in [the designers' guide to S0 to S2](milestones-s0-s2-for-designers.md).

This roadmap gives order, not dates. The spec makes no time estimate that is not backed by a measurement, and the only one so far is the training step in S0.

## Where things stand

The spec has six milestones and 23 work issues, and seven issues were added: #32 on 2026-11-26, #37 on 2026-11-27, #40, #41 and #46 on 2026-11-28, and #48 and #51 on 2026-11-29. It ends in one document: a report on whether teaching the network with pictures as well as with scene data makes it better on layouts it has never seen.

| Milestone | What it delivers | Issues | Status |
| --- | --- | --- | --- |
| S0, environment and measurement | Proof that this Mac can train the planned network | #2, #3 | **Done** |
| S1, kernel, scene and runtime renderer | The documents app, drawn from a scene with no network | #4, #5, #37, #40, #41, #46, #51 | **Done.** #51, a shadow that jumped into view at an elevation just above zero, was found on 2026-11-29 and fixed the same day: a shadow fades in |
| S2, generator and pilot | Design system, training data, a pilot gallery, the full dataset | #6 to #11, #32 | **Done** |
| S3, training renderer | A second renderer the network can learn through | #12 to #14, #48 | **Done**, but for #48: two texts that still describe #46 as open. It can start |
| S4, structure-only baseline | The first trained network, and the baseline result | #15 to #17, #19, #20 | **Started.** 2 of 5 done. #17 can start now |
| S5, comparison | The second training method, the hand-written test set, the report | #18, #21 to #24 | **Started.** 1 of 5 done. #22 can start now |

Counted by issue: 22 done, 8 not started. The network has been trained three times, once on scene data alone and twice with pictures as well, each time on the tiny dataset of 82 examples and on nothing else.

## The map

Arrows mean "must finish before". Issues #17 and #19 serve both S4 and S5; they are drawn in S4.

```mermaid
flowchart TD
    classDef done fill:#d7f0dd,stroke:#2e7d4f,color:#12301f
    classDef ready fill:#d6e6ff,stroke:#2457a6,color:#0f2547
    classDef waiting fill:#eeeeee,stroke:#888888,color:#222222
    classDef rob fill:#f6d9ef,stroke:#8e3a7c,color:#3a1232

    subgraph S0["S0 Environment and measurement"]
        i2["#2 Doctor and locked environment"]:::done
        i3["#3 Measured training step"]:::done
    end
    subgraph S1["S1 Kernel, scene, runtime renderer"]
        i4["#4 A, Reference tracer"]:::done
        i5["#5 Full document workspace"]:::done
        i37["#37 Rounded corners drawn exactly"]:::done
        i40["#40 Thin borders drawn exactly"]:::done
        i41["#41 Text drawn exactly"]:::done
        i46["#46 Shadows drawn as stated"]:::done
    end
    subgraph S2["S2 Generator and pilot"]
        i6["#6 Design source and presets"]:::done
        i7["#7 Data generate tracer"]:::done
        i8["#8 Layout families and validators"]:::done
        i9["#9 Pilot dataset and gallery"]:::done
        i32["#32 Scene export as editable SVG"]:::done
        i10["#10 Rob reviews the pilot gallery"]:::done
        i11["#11 Frozen splits and full dataset"]:::done
    end
    subgraph S3["S3 Training renderer"]
        i12["#12 Stage 1: rounded rectangles"]:::done
        i13["#13 Stage 2: borders and text"]:::done
        i14["#14 Stage 3: shadows"]:::done
        i48["#48 Texts corrected after #46"]:::ready
        i51["#51 Shadow fades in"]:::done
    end
    subgraph S4["S4 Structure-only baseline"]
        i15["#15 Scene model fits a tiny set"]:::done
        i16["#16 D, Neural Scene in the scene session"]:::done
        i17["#17 Evaluate"]:::ready
        i19["#19 Smoke configuration"]:::waiting
        i20["#20 Baseline: three seeds, full dataset"]:::waiting
    end
    subgraph S5["S5 Comparison"]
        i18["#18 Render loss on the tiny set"]:::done
        i21["#21 Structure plus render: one seed, two more by rule"]:::waiting
        i22["#22 Hand-authored evaluation set"]:::ready
        i23["#23 Rob reviews the hand-authored set"]:::rob
        i24["#24 Comparison report"]:::waiting
    end

    i4 --> i6
    i5 --> i7
    i6 --> i7 --> i8 --> i9 --> i10 --> i11
    i5 --> i32 --> i10
    i12 --> i37 --> i11
    i37 --> i40 --> i11
    i37 --> i41 --> i11
    i4 --> i12 --> i13 --> i14
    i14 --> i46 --> i20
    i46 --> i48 --> i24
    i46 --> i51
    i18 --> i51
    i5 --> i13
    i3 --> i15
    i7 --> i15 --> i16 --> i17 --> i19
    i12 --> i18
    i15 --> i18 --> i19
    i11 --> i20
    i19 --> i20 --> i21
    i14 --> i21
    i5 --> i22
    i9 --> i22 --> i23 --> i24
    i21 --> i24
```

Green is done. Blue can start now. Grey is waiting on something. Pink is a decision only Rob can make. #46 was a fault of the runtime renderer that #14 found; Rob chose to have it fixed before the first full training run, and it is. #51 was a second shadow fault, found by #18; it changed both renderers, is drawn in S3, and is fixed.

## Done

| Issue | What landed | Evidence |
| --- | --- | --- |
| #2 | `doctor`: a health check that records the machine and the exact software, with a fingerprint | PRs #25, #26 |
| #3 | `measure step`: one training step timed across 30 cases. The planned network fits this Mac with room to spare, and a starting size of 10.73 million parameters was chosen | PR #27, [S0 record](../records/milestones/S0.md) |
| #4 | The first working path from app state to a drawn screen and a click target, with no window | PR #28 |
| #5 | The whole documents app (list, editor, toolbar, notification, undo) drawn in A, Reference, with 250 tests | PR #29, [S1 record](../records/milestones/S1.md) |
| #6 | The original design system (`DESIGN.md`), its machine-readable twin, the check that keeps them in sync, four visual presets and the Inter font, with 360 tests | PR #30, merged 2026-11-26, [S2 record so far](../records/milestones/S2.md) |
| #7 | `data generate`: scripted sessions drive the app and every screen they reach is saved as a traceable training example. A tiny dataset of 82 examples, a check that nothing the network is given contains the answer, and `data check`, with 415 tests | [S2 record so far](../records/milestones/S2.md) |
| #32 | `scene export`: any scene written as an SVG of separate named objects, with text as text, made to be opened in a design tool. No design tool has been tried yet. `scene compare` measures the SVG against the runtime renderer: on the tiny dataset the mean difference is 0.43 levels of 255, nearly all of it text. Eight SVGs were handed to Rob with a note for #10 that lists what the scene schema cannot express | [S2 record so far](../records/milestones/S2.md), [hand-off note](../.scratch/scene-export/handoff-scene-as-svg.md) |
| #8 | Eight layout families, each a different arrangement of the screen, varying in seven layout settings, grouping and alignment among them; designs sampled as whole sets with a window size that fits; six validators that reject broken examples and record why; and a labelled stress-test set of 20 examples that are wrong on purpose. A dataset of 358 examples across all eight families, with 525 tests | [S2 record so far](../records/milestones/S2.md) |
| #9 | The pilot: 476 examples from 32 sessions, with each of the eight layout families in each of the four presets, none rejected and no coverage gap. `data gallery` builds a local review page from it: every picture labelled, a coverage summary, and the rejected screens and the stress-test set shown apart. `measure generation` measured 22 ms and 69 KiB an example | [S2 record so far](../records/milestones/S2.md), [hand-off note](../.scratch/pilot-gallery/handoff-pilot-gallery.md) |
| #10 | Rob looked at the pilot gallery and said go | Decided 2026-11-27 |
| #11 | The split rules, frozen before any training, and the full dataset: 12,600 examples from 540 sessions, with every kind of session in every layout family and preset, lists of up to twelve documents and ten window sizes. Each example is in one of five parts: `train` (44%), `validation`, `test`, six held-out pairings of a family and a preset, and two layout families held out whole. All examples of one family, preset and window size stay in one part, so no look-alike of a learned example is ever a test example; `data check` proves it from the files. Generated after #40 and #41, on the corrected drawing | [S2 record](../records/milestones/S2.md), [hand-off note](../.scratch/full-dataset/handoff-full-dataset.md) |
| #12 | The training renderer, stage 1: a second renderer, in PyTorch, that draws rounded rectangles so that a picture-based loss can teach the network. `renderer check` proves its learning signal: right against a slow independent calculation for all seven of its numbers, the same on the Mac's GPU as on its CPU, and zero only where it should be. It also found that the runtime renderer draws rounded corners slightly off, which is [#37](https://github.com/robdhyman/core-ultra-neural-engine/issues/37). Borders, text and shadows are not drawn yet | [S3 record so far](../records/milestones/S3.md) |
| #13 | The training renderer, stage 2: it now draws borders and text as well as rounded rectangles. A border is the ring the runtime renderer fills. Text is the application's own strings in Inter, drawn from a picture of each line made once and kept, so the learning signal reaches where a text is, how large, its colour and its opacity, and never which letters it shows. `renderer check` proves each one alone: 3,492 numbers against the slow independent calculation, the same on the Mac's GPU, with type size passing its own check. Shadows are not drawn yet. Checking it found two more faults in the runtime renderer, a thin border filled too full ([#40](https://github.com/robdhyman/core-ultra-neural-engine/issues/40)) and text too heavy where a letter's outlines overlap ([#41](https://github.com/robdhyman/core-ultra-neural-engine/issues/41)); Rob chose to fix both before the full dataset, and both were fixed the same day (see their rows below). Measured again after that fix, the two renderers differ by at most 16 levels of 255 on borders and 34 on text, which is the training renderer's own softness | [S3 record so far](../records/milestones/S3.md), [hand-off note](../.scratch/training-renderer/handoff-stage-2.md) |
| #14 | The training renderer, stage 3, the last: it now draws shadows, so it draws everything a scene can hold. A shadow is the one the runtime renderer states, and the learning signal reaches its offset, its colour, its blur and, through those, the elevation the network writes. `renderer check` proves it alone and writes the final support matrix: all 32 cells verified, 5,440 numbers against the slow independent calculation, the same on the Mac's GPU, with the blur passing its own check. It also writes the list of what the picture-based loss cannot see, for the report. Where the runtime renderer is right, the two renderers differ by at most 16 levels of 255 on fills and borders, 34 on text and 4 on shadows. Checking it found a fourth fault in the runtime renderer: a shadow over anything painted is lighter or darker than stated over its whole area, by up to 10 levels on a dark page ([#46](https://github.com/robdhyman/core-ultra-neural-engine/issues/46)). It is in every reference image with a shadow, the full dataset's included, and is not fixed | [S3 record](../records/milestones/S3.md), [hand-off note](../.scratch/training-renderer/handoff-stage-3.md) |
| #37 | The runtime renderer's rounded corners, which #12 found up to 31 levels of 255 off, are now within 3 of the share of each pixel the corner covers, and a border's corner is no longer cut off. Qt was drawing each corner as a few straight pieces. Every reference image changed, so the pilot and families datasets, the gallery and the design sheet were written again before the full dataset exists | [S3 record](../records/milestones/S3.md), [hand-off note](../.scratch/runtime-corners/handoff-runtime-corners.md) |
| #40 | A border thin enough that both its edges cross one pixel, about a pixel and a half or less, was filled too full by the runtime renderer: up to 21 levels of 255 on the corners of a one-pixel border, and far more below a pixel. #13 found it. It is now within 5 levels of the share of each pixel the border covers. Every reference image changed again, so the pilot and families datasets, the gallery and the design sheet were written again, with #41, before the full dataset is frozen | [S3 record](../records/milestones/S3.md), [hand-off note](../.scratch/runtime-border-ring/handoff-thin-border.md) |
| #41 | The runtime renderer's text was up to 96 levels of 255 from the share of each pixel its glyphs cover, on about 1.3% of a screen's pixels: the font's contours overlap and Qt filled a pixel two of them cross too full, and it drew each curve as a few straight pieces. #13 found it. A line's outline is now kept as chords with the overlaps removed, and text is within 5 levels. No width, height or position of any text changed. Fixed in the same pull request as #40, so the datasets, the gallery and the design sheet were written once for both. A draw takes about 1 ms longer and generation about a fifth longer | [S3 record](../records/milestones/S3.md), [hand-off note](../.scratch/runtime-border-ring/handoff-thin-border.md) |
| #46 | The runtime renderer's shadows are now the ones it states. Over a page they were lighter or darker than stated over their whole area, by up to 10 levels of 255 on a dark page, and under a nearly transparent element they were missing: a shadow was 32 faint layers, each rounded as it was painted. #14 found it. A shadow is now painted as 32 rings on a finer sheet of its own and laid on the picture once. It is within 3 levels over any page and at any opacity, and a draw is up to 8% quicker, not slower. Every picture with a shadow changed, about two thirds of all reference images, so both pilots, the families dataset, the full dataset, the gallery and the design sheet were written again before anything was trained on them. Every model input, target and split is the same, compared value by value | [S3 record](../records/milestones/S3.md), [hand-off note](../.scratch/runtime-shadow/handoff-shadow.md) |
| #15 | The first network: the scene model, a transformer of 10.84 million parameters at the size S0 chose, and `train`, which teaches it with scene data alone and no pictures. Fitted to the tiny dataset of 82 examples, its error fell from 10.4266 to 0.001119 in 8000 steps, 28 minutes on this Mac's GPU. Read back from disk, the trained network names every panel, every parent and every type correctly on those 82 examples, and 96.5% of its box numbers are within one unit of the truth; the furthest is 7.8 units off. This proves the data and the network line up and that learning reaches every output. It proves nothing about a screen the network has not seen, and no predicted screen has been drawn yet | [S4 record so far](../records/milestones/S4.md), [what the network is given, predicts and is trained against](scene-model.md), [hand-off note](../.scratch/scene-model-tiny-fit/handoff-tiny-fit.md) |
| #16 | The network's output is drawn for the first time. In D, Neural Scene the scene session asks the trained network for a scene, checks it and draws it with the app's own renderer, and answers where a pointer lands from the same scene. The text on screen is the application's own: the network writes boxes and styles and is never shown a word. With #15's network, all 82 screens of the tiny dataset come out valid and look like the true ones ([the first sheet](../.scratch/neural-scene/first-scenes.png)); none is valid exactly as the network wrote it: 6433 numbers that overshot their limits (an opacity of 1.0002) were moved back, each one logged, a colour or an opacity by at most 0.007 and a box by at most 0.377 of a unit. Those are the screens the network was trained on, so this shows the path working and nothing about a screen it has not seen. A network that has learned nothing produces no valid screen, and each failure is recorded, never repaired. The path loads neither the teacher that wrote the true scenes nor the design module. `measure inference` is new: a screen the session has drawn before takes 10.4 ms on this Mac, a new one 38 ms, and the network's part of that is 3.3 ms | [S4 record so far](../records/milestones/S4.md), [how the output is read](scene-model.md), [hand-off note](../.scratch/neural-scene/handoff-neural-scene.md) |
| #18 | The second training method: the network is also taught by pictures. `train` draws the scene the network wrote and the true scene with the training renderer and adds the difference between the two pictures to its error, each pixel weighed so that a small button counts as much as the window's background. Proven on the 82 examples, twice, because the training renderer learned to draw shadows (#14) while the first run was going: without shadows, 2 hours 14 minutes; with them, 2 hours 42 minutes, against 28 minutes for scene data alone. Both runs passed what was written down before they started. **Neither is better than #15's network**: its error on scene data is 0.0011, theirs 0.0018 and 0.0021, and its pictures are closer to the true ones too (0.014 against 0.025 and 0.028). A picture-based step takes 1.2 seconds against 0.18 and needs 9.1 GiB of this Mac's 16. This proves the method runs and what it costs. It does not show that pictures help, and on 82 examples the first method already fits, they had little to add. On the way it found that a shadow jumps into view at an elevation just above zero; Rob chose on 2026-11-29 to have the shadow fade in | [S5 record so far](../records/milestones/S5.md), [the render loss](scene-model.md#render-loss), [hand-off note](../.scratch/render-loss/handoff-render-loss.md) |
| #51 | A shadow now fades in. Both renderers drew a full shadow for any elevation above zero, so an elevation of 0.005, which a trained network writes for about half of the true zeros, drew a black copy of the element under it: on one screen 8,586 pixels were off by up to 63 levels of 255. A shadow's strength now rises from nothing and is full from 1 unit of elevation, in the app's renderer, in the training renderer and in the exported SVG, and that same screen does not change by one pixel. No reference image changed, because no visual preset has an elevation between 0 and 2: every dataset was generated again and every manifest is the same file. The picture-based loss no longer fades shadows itself. `renderer check` was run again with shadows that are fading in, and its record now carries a fingerprint of the training renderer's code, so `train` refuses a check made before the code last changed. The three trained networks measure the same through the changed renderer as before, to six decimals | [S3 record](../records/milestones/S3.md), [hand-off note](../.scratch/shadow-fade/handoff-shadow-fade.md) |

## Next

The data side is finished, and the first network exists and can learn. What is ready now:

1. **#17, `evaluate`.** Ready now that D, Neural Scene runs (#16), and the head of the longest chain. It measures a checkpoint on data it was not trained on.
2. **#22, the hand-authored evaluation set.** Ready now.
3. **#48, two texts to correct.** Ready now, and small. The training renderer's list of what the picture-based loss cannot see, and the wording of `renderer check`, still say the app's shadows are wrong. The report (#24) quotes that list, so #24 waits on it. Since #51 it comes with one more step: it edits the training renderer's file, so `renderer check` is run again (two and a half minutes) and its new record committed, and a new version of the two picture-based training configurations names it.

#20, the first full training run, has the dataset it needs, with its pictures drawn by the corrected renderer (#46). It waits on #19, and through it on #17.

## Later

- **S4, the first trained network.** A small network learns a tiny set (#15), runs inside the app's drawing path as D, Neural Scene (#16), gets its measuring tools (#17), and the whole pipeline is made to run in minutes as a smoke test (#19). Then the baseline is trained three times on the full dataset (#20).
- **S5, the comparison.** The picture-based training method is proven on the tiny set (#18) and trained once on the full dataset, and twice more only if a rule fixed beforehand says so (#21). About 24 hand-written scenes test the network outside the generator's own style (#22), and Rob reviews them (#23). The comparison report (#24) ends the spec.

## The points that wait on Rob

| Issue | Decision | What it holds up |
| --- | --- | --- |
| #10 | Do the pilot examples look coherent enough to scale? **Decided: go, on 2026-11-27.** | Nothing now |
| #23 | Is the hand-authored evaluation set acceptable? | #24 (the comparison report) |
| #40, #41 | Are the thin-border and text faults fixed, and when? **Decided on 2026-11-28: at once, before the full dataset is frozen. Done the same day.** | Nothing now |
| #46 | When is the runtime renderer's shadow fixed: before the first full training run (#20) ties a checkpoint to the dataset's manifest, after the report, or not at all? A fix writes every image hash of the full dataset again, and that dataset is frozen. **Decided on 2026-11-29: now, in its own pull request, before #20. Done the same day.** | Nothing, once the fix's pull request is merged |
| #51 | A trained network writes elevations a few thousandths above zero where the truth is zero, and both renderers then draw a full shadow. Fade the shadow in, write a small elevation as zero where a scene is made, or leave it and measure it? **Decided on 2026-11-29: fade the shadow in, in both renderers.** | Nothing now. **Done the same day** |
| #21 | How many times is the picture-based arm trained on the full dataset? On the 82 examples a picture-based step cost about seven times a structure-only step and the result was slightly worse (#18). **Decided on 2026-11-29, before any full run: once. Twice more only if that run beats the best of the three baseline runs (#20) by more than the gap between the best and the worst of them, on the error over the two layout families held out whole, as `evaluate` (#17) reports it.** Otherwise the report says pictures were not shown to help, at one run. The baseline keeps three seeds. The spec and #21 were amended the same day | Nothing. The report (#24) has to say that one run cannot show that arm's own spread |

## The longest chains

With #11 done, the data chain is finished up to the first full training run, and the model chain is the one that decides how soon the report comes. With #15 and #16 done it has five issues left:

- **Model:** #17 → #19 → #20 → #21 → #24

#20, the first full training run, needed both the full dataset (#11, done) and the smoke test (#19). The second full run (#21) also needed the finished training renderer (#14, done).

## After this spec

The spec stops at the comparison report. Left for the next spec: the interactive native app in a real window. Outside this spec altogether: networks that paint pixels (B, Neural Raw and C, Neural Exact Text), any recording of real use, platforms other than macOS 27 on Apple silicon, and any claim about design taste, usability, accessibility or production readiness.

### Questions held for later

Recorded 2026-11-26. These are questions, not milestones: none has a ticket, and none is to be designed toward until Rob opens it. Rob chose to finish the report first and test the editor idea cheaply through #32.

| Question | What would open it | Known cost |
| --- | --- | --- |
| Should the scene become a full design document (free paths, groups, image assets, constraints)? | #32 shows, at #10, that the exported scene is too thin to edit usefully | A new scene schema version. The dataset frozen at #11 and the training renderer from S3 would both have to be redone for it |
| Is a scene with real bindings the base of an editor that joins a design canvas with working interactions? | Rob asks for it after #10 or after the first network runs at #16 | A throwaway prototype on its own branch (move an element, its bound action still works). It needs no network, and it needs the real window the next spec owns |
| How does D, Neural Scene compare with a language model that writes HTML, CSS and JavaScript for the same application states? | D, Neural Scene runs (#16) and `evaluate` exists (#17) | A browser to measure in, kept outside the product path (ADR 0002), and API spend |
| Can a rendered page be turned into a scene (browser to design tool)? | Only as a new spec | The model here runs the other way, from application state to a scene. Design tools already ship the deterministic part of this conversion |

## Known limits that later issues must deal with

These come from the S1 and S2 records and are not yet assigned beyond what is noted:

- **Nothing scrolls**, and a screen holds at most 32 bound elements (21 list rows). The generator stays inside that: the full dataset's longest list has twelve documents, which is what the roomiest design holds. The limit itself has not moved.
- **Text fit is checked since #8**, by the generator's validators. A screen whose text does not fit is never a training example. Nothing wraps or truncates text, so long titles are simply left out of the data.
- **Roomier presets need larger windows.** Since #8 a session is given a window size in which all its screens pass the validators, and the sizes it was refused are recorded.
- **Eight layout families since #8, six to train on since #11.** Two are held out whole, and with them 29 pairings of layout settings that no trained family has. In the full dataset every scenario meets every family in every preset, but for four sessions that fit no window size.
- **Less than half of the full dataset is trained on**: 5,576 of 12,600 examples. `validation` and `test` are 5% and 7% and uneven, so a result broken down by layout family there rests on four to eight sessions.
- **A full training run must start from new weights.** The tiny dataset that #15 and #18 fitted holds `top-bar-list-left` in `calm-blue`, which the full dataset holds out as a pair. `train` has no option to start from a checkpoint, and a checkpoint's manifest says what it was fitted to. Whoever adds resuming (#19) must keep it to resuming the same run.
- **`train` does not yet train on a part of a dataset.** It refuses a dataset that has splits, so that it cannot train on a held-out part by leaving the question out. Reading the `train` split is #20's.
- **A loss near zero is not every box in place.** The structure loss is a mean. After the tiny-set fit it is 0.001119, and one box is still 7.8 units from where it belongs. `evaluate` (#17) has to report the largest errors and not only the mean.
- **The tiny-set fit never had to decide anything about structure.** All 82 examples have the same five structural elements and the same design condition. The network learned to repeat them; whether it can choose them is first asked by the full dataset.
- **The network's numbers are not clamped.** It can write an opacity of 1.001 or a box a fraction outside the window. Since #16 such a value is projected onto its limit in D, Neural Scene, logged and counted apart from invalid scenes; a value with no nearest limit, such as a box without area, makes the scene invalid. With #15's network every one of the 82 scenes needs some projection, and projection has no limit on how far it moves a value: Rob decided on 2026-11-29 that it stays so and that distances are reported, and that a limit is decided once `evaluate` (#17) has numbers from screens the network has not seen. The session's report counts the scenes that were valid as written (none of the 82) and gives, for each kind of value, the largest move and how many were moved by more than 0.01; `evaluate` has to report both beside validity.
- **Drawing order is not predicted.** Where two things overlap, which is on top follows a fixed rule (structural elements in the order of their slots, then bound elements in reading order), which is right for every scene of the tiny dataset. The network has no output for it, and nothing trains it to choose a slot by it. The full dataset's other layout families are the first place it can be wrong.
- **A new screen costs four times a repeated one.** The app's renderer keeps a shaped text by its exact type weight, and the network writes a slightly different weight each time (598.7, 599.1), so a screen it has not drawn before shapes every text again: 38 ms against 10.4 ms. Keeping a shaped text by the weight that is actually drawn, the nearest of nine, would remove most of it. Not done in #16.
- **Settings are chosen on designs like the trained ones.** No unseen family or pairing is in `validation`. The held-out parts are for measuring a result, and the report has to say how often they were opened.
- **A coverage gap does not fail the generator.** It is recorded and printed, and the gallery names every declared value no example shows. The pilot has none.
- **Lists are still mostly short.** The full dataset has lists of up to twelve documents in every family, but 57% of its examples show two rows or fewer, because a session builds its list one document at a time.
- **The stress-test set's expected reasons belong to one seed.** Another seed writes other titles, and a case can then be rejected for one reason more or fewer, which stops the run until the case is restated.
- **The network is told a text's width at one font weight.** Text drawn at another weight is not exactly that width scaled, so a small error in such widths is built in.
- **Whether each preset, and each pairing of preset and layout family, looks intentional** is judged at #10, in the pilot gallery.
- **A picture-based training step costs about seven times a structure-only step, and more memory than was budgeted.** Measured by #18 on the Mac's GPU with two of 82 screens drawn a step at one pixel per unit: 1,235 ms against 180 ms, and 9.1 GiB against 1.7 GiB; one picture takes 466 ms with shadows. 9.1 GiB is over the half of 16 GiB that S0 chose the network's size under. Time grows in a straight line with the screens drawn a step; memory does not. Drawing each of the full dataset's 5,576 training screens once would take about 43 minutes at that rate, and its screens are larger. #21 has to choose how many to draw a step, and at what scale, with these numbers.
- **Pictures did not help on the tiny set.** Both networks #18 trained with them are a little worse than #15's on every measure. The weight given to the picture-based error was set where the two errors pull alike early in training; by the end the picture-based one pulls about twice as hard, on a gradient taken from 2 screens of 82. No run tried another weight. #21 should not carry 0.1 over unexamined.
- **Half scale is refused.** Drawing at half a pixel per unit would cost about a quarter as much, but `train` only draws at a scale the renderer check ran at, and it ran at 1 and 2.
- **The true pictures are drawn once and kept in memory**: 803 MB for 82 screens. For the full dataset that is about 55 GB; #21 has to draw them as it goes or keep them on disk.
- **The picture-based loss places text only from close by.** Along its line a text is pulled toward its target only from within about a stroke's width, 2 to 3 units at the sizes the presets use. As with boxes, the structure loss has to place it.
- **The network's type weight gets no signal from the picture-based loss.** A weight picks one of nine pictures of the text. Only the structure loss teaches it.
- **An elevation of zero gets no signal from the picture-based loss either.** No shadow is drawn at zero and nothing in the picture says one should be, so only the structure loss can lift an element. Once above zero, the picture refines it, and since #51 it can push a stray elevation back down to nothing.
- **Any edit to the training renderer's file needs its check run again**, a comment included. Since #51 a check's record carries a fingerprint of that file, and `train` and the tests refuse a record of another. The check takes two and a half minutes on this Mac and needs its GPU. #48 is the first to meet this.
- **The scale that training draws its pictures at is not chosen**, and everything in S3 was measured at one and two pixels per unit. Drawn smaller, a shadow's corner and small text are both further from what the app draws: at a quarter of a pixel per unit an elevation of 2 is a blur of half a pixel, and a square corner of its shadow is up to 10 levels of 255 off. #18 drew at one pixel per unit, the smaller of the two scales that were checked. Whoever chooses another for #21 should read the table in the S3 record, and needs a renderer check run at it.
- **A checkout's datasets are stale after #46.** The data is not in git. Any folder under `artifacts/datasets/` or `artifacts/galleries/` generated before the fix holds pictures the earlier renderer drew, and `data check` will say so until the folder is removed and generated again. That includes the tiny dataset the first network was fitted to: its inputs and targets are the same, its pictures are not.
- **Two texts still say the app's shadows are wrong.** The training renderer's list of what the picture-based loss cannot see, and the wording of `renderer check`, were written while #46 was open and were not this fix's to edit. Correcting them is #48, which the report (#24) waits on.
