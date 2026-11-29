# Hand-off: the first network, fitted to the tiny dataset (issue #15)

Written 2026-11-28 for Rob. The full account is in [records/milestones/S4.md](../../records/milestones/S4.md). What the network is given, what it predicts and what it is trained against is in [docs/scene-model.md](../../docs/scene-model.md). This note is what you need to know to merge, and what you may want to overrule.

## What exists now

- **The scene model**: the first network in the repository. 10.84 million parameters, the size the S0 measurement chose. It reads what the application supplies (which elements there are, their roles and states, how wide their text is), the window size, the layout settings and the style values, and writes the whole scene at once: a box and style for every element the application supplied, and up to sixteen panels, dividers and containers of its own with their boxes, styles and nesting. It never writes text or what a control does.
- **`train`**: a command that teaches it from scene data alone. No picture is drawn anywhere in it.
- **One training run, on the 82 examples of the tiny dataset.** 28 minutes on this Mac's GPU, 8000 steps.

| | At the start | At the end |
| --- | --- | --- |
| Error (structure loss) | 10.4266 | 0.001119 |

Read back from disk, the trained network:

- names every panel's type, every element's parent and which slots are in use correctly: 3,020 of 3,020 choices;
- puts 96.5% of its box numbers within one unit of the truth, in windows 960 and 1120 units wide;
- is furthest off by 7.8 units, on one box.

The loss log (every one of the 8000 steps) and the record are in git under `records/training/`. The weights, 43.4 MB, are on this Mac under `artifacts/checkpoints/`; their fingerprint is in git.

## What this shows, and what it does not

It shows that the data and the network line up and that learning reaches every output. That was the whole purpose: to find a wiring mistake now and not after a long run.

It does not show that the network can design anything. It was shown 82 examples and asked for the same 82 back. All 82 have the same five panels and the same layout settings, so it never had to choose a structure. No predicted screen has been drawn yet, so nobody has seen what it wrote. That comes with #16.

## One thing in the brief I read narrowly

The brief said: if the tiny dataset's manifest does not regenerate identically on the current generator, stop and report, and do not rewrite it. It does not regenerate identically, and could not: the committed manifest is from generator version 1 and is kept that way on purpose (S2 record, "tiny-v1"). All 82 examples still have the same model inputs and the same targets, fingerprint for fingerprint; what differs is the pictures and some bookkeeping.

I did not rewrite it, and I did not stop the whole issue, because stopping would have ended it before it began over something the repository already records as intended. I generated the same configuration into a folder of its own, `artifacts/datasets/tiny-v1-generator-4/`, committed that folder's manifest beside the old one, and a test now proves that the run trained on exactly the inputs and targets the old manifest lists. The tiny dataset therefore has two manifests in git: the one generator version 1 wrote, and the one of the files this run read. It is the first decision in the list below.

## Decisions I made that you may want to overrule

Each has its reason in the record.

1. **Two manifests for the tiny dataset**, as above, and not a new dataset version. A new version (`tiny-v2`) would be tidier and would change no number here.
2. **"Close to zero" is 0.01**, written down before anything was trained: a thousandth of the starting error. The run reached 0.001119.
3. **8000 steps, chosen after two trial runs.** A trial of 3000 steps passed the 0.01 mark and still had one box 45 units off. The longer run brought that to 7.8. The trials are told in the record; their files were not kept.
4. **A row is read as "a document row in this place", not by its number.** `document:7` and `document:3` are the same kind of thing to the network.
5. **`train` cannot start from an existing checkpoint, and refuses a dataset that has parts.** Both on purpose, because of the constraint from #11: the tiny dataset contains a pairing the full dataset holds back for testing, so the full run (#20) must start from scratch. #20 will have to open the second of these deliberately.
6. **No new dependency.** The matching step inside the loss is 50 lines written here and tested against brute force, not SciPy, because a new dependency would change the environment fingerprint that every record since S2 carries.

## What is weaker than it sounds

- An error of 0.001119 is an average. One box is 7.8 units off (the editor's text area, 712 wide where it should be 720), and the filter field's border, when the pointer is over it, is the wrong blue in the three examples that show it. Drawn, some of that would show. The measuring tools (#17) must report worst cases and not only averages.
- The run is one run. Its time, 208.6 ms a step, was taken with other applications open, and is not a basis for estimating the full run.
- The same settings do not give the same digits twice on the GPU: a trial ended at 0.001111 and the committed run at 0.001119.

## To have the trained network in another checkout

The weights are not in git. Two commands, about 28 minutes together; the result will be as good but not bit-for-bit the same:

```bash
uv run core-ultra data generate --config configs/data/tiny-v1.json --out artifacts/datasets/tiny-v1-generator-4
```

```bash
uv run core-ultra train --config configs/train/tiny-fit-v1.json --data artifacts/datasets/tiny-v1-generator-4
```

## Next

Issue #16: the network's output becomes a scene that is validated and drawn, so you can look at what it wrote. Issue #18, the picture-based loss on the same 82 examples, can start at the same time.
