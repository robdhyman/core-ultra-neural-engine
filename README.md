# Core Ultra neural engine

A pre-alpha in which a trained scene model writes an interface as a scene that deterministic code draws. The spec is [issue 1](https://github.com/robdhyman/core-ultra-neural-engine/issues/1); vocabulary is in [GLOSSARY.md](GLOSSARY.md).

Tested platform: macOS 27 on an Apple M5 with 16 GB of memory. No cross-platform claim is made, and the dependency lock is resolved for macOS on Apple silicon only.

## Set up

The environment is Python 3.12, managed and locked with [`uv`](https://docs.astral.sh/uv/). Nobody chooses a version: `.python-version` pins the interpreter and `uv.lock` pins every package.

```bash
uv sync --locked
```

## Command line

There is one entry point, `core-ultra` (also `python -m core_ultra`). Its verbs are `doctor`, `measure step`, `measure generation`, `measure inference`, `design check`, `design draw`, `data generate`, `data check`, `data gallery`, `renderer check`, `train`, `evaluate`, `report` and `pipeline`.

`scene export` and `scene compare` are described under [Scene export](#scene-export).

### `doctor`

```bash
uv run core-ultra doctor
```

`doctor` reports the OS version, Python version, accelerators, memory, free disk and every declared dependency with its version and whether it imports. The Apple GPU path counts as usable only when a small forward and backward pass runs on it in 32-bit floats and agrees with the CPU. It exits 1 when the report lists a problem.

| Flag | Effect |
| --- | --- |
| `--json` | Print the report as JSON instead of text. |
| `--save` | Also write the report to `records/doctor/<time>-<environment id>.json`. |
| `--save PATH` | Also write the report to `PATH`. An existing file is never overwritten. |

A saved record is what later measurements point at. `--save` prints the record's path, its SHA-256 and the report's `environment_id`, a hash of the fields that identify the environment (project version, OS build, hardware, Python, memory size, accelerators and dependency versions). Time, free memory and free disk are left out of that hash, so two runs on an unchanged machine share one id.

The report holds no host name, user name, serial number or absolute path, because records are committed to a public repository.

### `measure step`

```bash
uv run core-ultra measure step
```

`measure step` times a complete training step (zeroing gradients, forward, loss, backward, optimiser update) and reads its peak memory, for a placeholder scene model at every size, batch size and device in a configuration. It takes several minutes. Run it on AC power with Low Power Mode off and other applications closed: each case records free memory, swap in use, the power source and Low Power Mode, and the record says so when a case ran throttled. It exits 1 when doctor lists a problem or another measurement is already running (nothing is measured), or when no starting size could be chosen.

The placeholder ([src/core_ultra/placeholder.py](src/core_ultra/placeholder.py)) is a transformer encoder with the planned output positions (32 bound, 16 structural) and output fields. Its inputs and targets are random numbers, so the measurement says what a step costs and nothing about what a model learns.

| Flag | Effect |
| --- | --- |
| `--config PATH` | Measurement configuration. Default: `configs/measure/training-step-v1.json`. |
| `--records DIR` | Folder the records are written under. Default: `records`. |
| `--json` | Print the measurement record as JSON instead of text. |

Every run saves two records, neither ever overwritten: a doctor record in `records/doctor/` and the measurement in `records/measurements/training-step/`. The measurement names the doctor record with its SHA-256, and every case carries the doctor report's `environment_id`.

What the record holds:

- **Step time.** Every timed step of every case, with median, mean, minimum, maximum and 90th percentile. On the Apple GPU path the clock stops only after the device has finished its queued work. A separate set of steps, never counted in the step time, splits forward, loss, backward and update.
- **Peak memory.** Each case runs in its own process. The figure is the peak of the process's physical footprint as macOS accounts it, which on Apple silicon includes memory held for the GPU.
- **Apple GPU path.** Timed cases run with PyTorch's CPU fallback switched off, so an operation the path does not implement stops the step and is named. One further untimed run per size allows the fallback and turns on PyTorch's MPS profiler, which logs each CPU fallback and counts copies between CPU and GPU memory.
- **Starting size.** Chosen by the rule in the configuration: among sizes that ran on the Apple GPU path with no CPU fallback, inside the memory budget and the time budget, the one inside the planned parameter range nearest its middle. If memory or time rules out the whole range, the record names that limit.
- **Projections.** Run durations computed as steps multiplied by the measured median step, labelled as projections. The epoch counts in them are assumptions for scale. The record lists what the step does not include (the render loss, the assignment inside the structure loss, data loading, evaluation).

The chosen size is recorded in `configs/scene-model/v1.json`, which names the measurement record it came from with its SHA-256.

### `measure generation`

```bash
uv run core-ultra measure generation --config configs/data/pilot-v2.json
```

`measure generation` measures what one example of a dataset costs to generate and to keep, so that the full dataset can be sized. It runs `data generate` on the configuration three times, each as a process of its own writing into a new folder that is deleted afterwards, and saves a measurement record with the doctor record it is tied to. It reads the wall-clock time of the whole command, the processor time and peak resident memory of the process, and the disk the files use, by part, as written and as the file system allocated it. Per example means divided by the number of dataset records. Every run must write the same manifest.

The projections it prints for 5,000, 10,000 and 20,000 examples are the per-example figures multiplied out. They are arithmetic, not measurements: nothing of those sizes was generated. It exits 1 when doctor lists a problem, another measurement is running or the runs do not write the same dataset (no figure per example is then given), and 2 when the configuration cannot be used, `--runs` is below 1, `data generate` fails or the record already exists. Records are never overwritten.

| Flag | Effect |
| --- | --- |
| `--config PATH` | The dataset configuration. Required. |
| `--runs N` | How many times the dataset is generated. Default: 3. |
| `--records DIR` | Folder the records are written under. Default: `records`. The measurement goes to `measurements/generation/` inside it. |
| `--json` | Print the measurement record as JSON instead of text. |

### `measure inference`

```bash
uv run core-ultra measure inference --checkpoint artifacts/checkpoints/20261129T043403Z-tiny-fit-v1-6b5d299af418
```

`measure inference` measures how long D, Neural Scene takes to give one frame with the scene model of a checkpoint. It reaches every application state of a dataset configuration by running its scripted sessions again, and asks a scene session for each one, one state at a time, in a process of its own. A frame is the whole call: the state described as bound elements, the model inputs built and encoded, one forward pass on the CPU, the output read as a scene, projection, validation and the runtime renderer's drawing. Every state is asked for once and then again in each pass, and the two are summarised apart, because the runtime renderer shapes a text once and keeps it: a state's first frame is the dearer one. The record also holds the time to load the checkpoint, the process's first frame, the phases of a frame timed in passes of their own, the forward pass alone on the CPU and on the Apple GPU path, the peak memory, and the count of invalid scenes, of projected values with how far each kind was moved, of scenes valid as written, and of states the scene model could not be asked for. Run it on AC power with other applications closed; the record carries the state of the machine and is tied to a doctor record, as a training-step measurement is.

It exits 1 when doctor lists a problem, another measurement is running or the measuring process fails, and 2 when the configuration or the checkpoint cannot be used (weights that are not the ones the manifest names are refused before anything runs) or the record already exists. Records are never overwritten.

| Flag | Effect |
| --- | --- |
| `--checkpoint DIR` | The checkpoint folder. Required. |
| `--config PATH` | Measurement configuration. Default: `configs/measure/inference-v1.json`, the tiny dataset's states, five passes. |
| `--records DIR` | Folder the records are written under. Default: `records`. The measurement goes to `measurements/inference/` inside it. |
| `--json` | Print the measurement record as JSON instead of text. |

Measured on 2026-11-29 with the tiny-set fit (`records/measurements/inference/20261129T214211Z-inference-v1-6b5d299af418.json`), on states that checkpoint was fitted on: a frame for a state drawn before takes 10.36 ms at the median (90th percentile 13.71 ms), of which the forward pass is 3.25 ms and the drawing 6.06 ms; a state's first frame takes 37.69 ms at the median, because its texts are shaped again for each type weight the model writes. The forward pass alone takes 3.18 ms on the CPU and 4.13 ms on the Apple GPU path, which is why the scene session runs the model on the CPU. Peak memory of the process: 0.41 GiB. One run, on a machine in use.

### `design check`

```bash
uv run core-ultra design check
```

`design check` compares [DESIGN.md](DESIGN.md) with the generator configuration, `configs/design/v1.json`: every token of every visual preset, every component, the states and the font family. It exits 1 and lists each disagreement by name when the two differ, when DESIGN.md breaks the format rules this project relies on, or when the configuration cannot be used. The tests run the same check, so a change to one file without the other fails `uv run pytest`.

| Flag | Effect |
| --- | --- |
| `--design-md PATH` | The written design. Default: `DESIGN.md`. |
| `--config PATH` | The generator configuration. Default: `configs/design/v1.json`. |

### `design draw`

```bash
uv run core-ultra design draw
```

`design draw` draws one application state in A, Reference in every visual preset and writes one PNG per preset, a sheet of all of them and a manifest with the SHA-256 of each image, each scene, the configuration and the font. It exits 2, writing nothing, when a file exists with other contents.

| Flag | Effect |
| --- | --- |
| `--out DIR` | Folder the images are written to. Default: `records/design/v1`. |
| `--scale N` | Pixels per viewport unit. Default: 2. |

### `data generate`

```bash
uv run core-ultra data generate --config configs/data/tiny-v1.json
```

`data generate` runs the scripted sessions of a dataset configuration against the application kernel. For every state a session reaches, the reference layout engine writes the true scene, the validators judge it, the runtime renderer draws it, and one dataset record and one reference image are written. The stress-test set is written apart, and a manifest of hashes is written last. The same configuration always gives the same bytes. A state whose true scene a validator rejects is not written; the manifest lists it under `rejected` with every reason. The manifest also lists what the records do not cover (`coverage.gaps`), which the command prints and does not fail on.

`configs/data/families-v2.json` is the configuration with every layout family, and takes about eight seconds. `configs/data/pilot-v2.json` is the pilot. `configs/data/full-v1.json` is the full dataset, and takes minutes.

A configuration may name split rules under `splits` (`configs/splits/v1.json`). Every dataset record then has one split, written in its entry of the manifest and never in the record, and the command prints the rules' hash and the size of each split. The five splits are `train`, `validation`, `test`, `held-out-pairs` and `held-out-families`. A record's split is decided by its design, which is its layout family, its visual preset and its viewport size, so a scripted session, the pointer states of one application state, records with identical model inputs and near-duplicates always share one. The stress-test set is in no split.

It exits 2, writing nothing, when the configuration cannot be used, its split rules hold out a layout family or a pair the dataset does not have or would divide related records, a stress test is not rejected for the reasons it states, or the folder already holds a different dataset. A dataset is never overwritten.

| Flag | Effect |
| --- | --- |
| `--config PATH` | The dataset configuration. Required. |
| `--out DIR` | Folder the dataset is written to. Default: `artifacts/datasets/<name>-v<version>`. |

### `data check`

```bash
uv run core-ultra data check artifacts/datasets/tiny-v1
```

`data check` checks a written dataset. Every file must have the hash the manifest gives. No record's model inputs may hold the target, an image or diagnostic metadata. Every target must be a valid scene that carries the application's bound elements unchanged and passes every validator. Every stress test must still be labelled as one and still be rejected for the reasons it records. Generating the dataset again from its own `config.json` must give the same bytes. It exits 1 and lists every problem by record.

For a dataset with split rules it also checks the splits. What a record's design is and what it is related to is read from the record file, and the manifest's entry must say the same: every record is in the split the rules put its design in; no scripted session, application state, group of identical model inputs or group of near-duplicates is divided between two splits; no held-out layout family or pair is in another split; and no stress test is in any. Each such problem starts with `splits:`, and one that would let a result be inflated is marked `leak:`.

### `data gallery`

```bash
uv run core-ultra data gallery artifacts/datasets/pilot-v2
open artifacts/galleries/pilot-v2/index.html
```

`data gallery` builds the review gallery of a written dataset: one local page for a person to judge, with every reference image beside it. The page opens from disk and loads nothing from a network. It has three parts.

- **The coverage summary** counts the records, and the scripted sessions they come from, by layout family, visual preset, density, content length, element state and viewport size, and by each pair of layout family and visual preset. A value the dataset configuration declares and no record shows has a count of zero and is named as not shown. The command prints the same summary.
- **The dataset records**, grouped by layout family, then visual preset, then scripted session. Each picture is labelled with its layout family, its visual preset, its design condition and its state: the element pointed at and how, then every element state the frame shows. Three filters narrow the page by layout family, visual preset and element state, and a picture opens larger when it is chosen.
- **What the validators rejected, shown apart** and never among the records, each with every reason: the states the manifest lists under `rejected`, the viewport sizes a session was refused with the first state rejected there, the sessions no viewport size fits, and the stress-test set, labelled as never a training target. A rejected state has no image in the dataset, so the gallery makes its scene again from the dataset's own configuration and draws it with the runtime renderer. A reason is the manifest's sentence with its measurements rounded to one decimal place. A state scene validation refuses cannot be drawn, and the page says so in place of a picture. Nor is a rejected state drawn when the dataset was written by another version of the generator or from a design or layout file that has since changed, because the scene made again would not be the one that was judged.

Every label and count is read from the dataset's records and manifest. The gallery judges nothing, and nothing is measured with it. The same dataset always gives the same bytes.

It exits 2, writing nothing, when the folder is not a dataset whose files are the ones its manifest lists (the first ten reasons are printed), or the gallery folder already holds a different gallery. A gallery is never overwritten.

| Flag | Effect |
| --- | --- |
| `DIR` | The dataset folder, the one that holds `manifest.json`. Required. |
| `--out DIR` | Folder the gallery is written to. Default: `artifacts/galleries/<name>-v<version>`. |

```
artifacts/galleries/pilot-v2/
  manifest.json        what the page shows, the coverage summary and the hash of every file; the only file in git
  index.html           the page
  images/<id>.png      the reference image of every dataset record, byte for byte
  rejected/<id>.png    every rejected state that can be drawn, drawn again
  stress/<name>.png    the pictures of the stress-test set, byte for byte
```

### `renderer check`

```bash
uv run core-ultra renderer check
```

`renderer check` verifies the training renderer on the known scenes of a check configuration and writes one record that holds the support matrix. It takes about three and a half minutes. A stage of the training renderer is used in training only after this passes, and the record says which training renderer it checked: the stage, and the SHA-256 of `src/core_ultra/training_renderer.py`. `train` accepts a record only of that file as it is, so after any change to it the check is run again. The hash is of that one file: `typography.py` and `scene.py`, which it draws with, are not part of it, and the environment the check ran in is recorded beside the run's and not compared. `train` also refuses a check whose configuration has no scene about the shadow with an elevation between zero and 1, where a shadow fades in. See [Training renderer](#training-renderer).

| Option | Effect |
| --- | --- |
| `--config PATH` | Check configuration. Default: `configs/renderer/check-v5.json`, which adds a scene whose elevations lie between 0 and 1, where a shadow fades in. Version 4 is the stage 3 check as it ran before [#51](https://github.com/robdhyman/core-ultra-neural-engine/issues/51). In both, the file's `about` and that of the scene `shadow-under-opacity` were corrected in place by [#48](https://github.com/robdhyman/core-ultra-neural-engine/issues/48), with no new version: no scene, number or tolerance changed, and a record holds the configuration it ran on, with its hash. Versions 1 to 3 are kept as the earlier checks ran them; each is of an earlier stage and is refused. |
| `--records DIR` | Folder the records are written under. Default: `records`. |
| `--json` | Print the record as JSON instead of text. |

It writes `records/renderer/<time>-stage-<n>-<environment id>.json` and the doctor record it is tied to, and never overwrites either. It exits 1 when a check fails, with the record still written, and 2 when the configuration cannot be used.

### `train`

```bash
uv run core-ultra train --config configs/train/tiny-fit-v1.json --data artifacts/datasets/tiny-v1-generator-4
```

`train` starts the scene model from new weights, at the size its scene-model configuration gives, and teaches it every record of a written dataset. There are two arms and one code, and the configuration alone says which runs. See [Scene model](#scene-model).

- **Structure only.** A configuration whose `loss` holds `structure` alone, such as `configs/train/tiny-fit-v1.json`. No image is drawn and the training renderer is not loaded.
- **Structure plus render.** A configuration whose `loss` also holds `weights` and `render`, such as `configs/train/tiny-render-fit-v4.json`. The loss is `w_structure * L_structure + w_render * L_render`. The render loss draws the predicted scene and the true scene with the training renderer and compares the two images pixel by pixel, each pixel weighted by element region. The configuration names a `renderer check` record by hash, and the run is refused before its first step unless that check passed for the training renderer as it is now, its stage and its source file, at the scale asked for. The render weight can ramp up from zero (`ramp_steps`). [docs/scene-model.md](docs/scene-model.md#render-loss) says what is drawn and what is relaxed.

```bash
uv run core-ultra train --config configs/train/tiny-render-fit-v4.json --data artifacts/datasets/tiny-v1-generator-4
```

| Option | Effect |
| --- | --- |
| `--config PATH` | Training configuration. Default: `configs/train/tiny-fit-v1.json`. |
| `--data DIR` | The dataset folder, the one that holds `manifest.json`. Default: where `data generate` writes the configuration's dataset. |
| `--records DIR` | Folder the records are written under. Default: `records`. |
| `--checkpoints DIR` | Folder the checkpoint is written under. Default: `artifacts/checkpoints`. |
| `--resume DIR` | Continue an interrupted run from the resume state in its checkpoint folder. See below. |
| `--json` | Print the record as JSON instead of text. |

It writes four files and never overwrites one: the run's record `records/training/<run>.json`, the loss log `records/training/<run>.loss.jsonl` with one line for each step (`step`, `loss`, `gradient_norm`, `structure_loss`, `terms`, `learning_rate`; with a render loss also `render_loss`, `render_weight` and each loss's own gradient norm), the weights `artifacts/checkpoints/<run>/checkpoint.pt`, which stay on this machine, and their manifest `artifacts/checkpoints/<run>/manifest.json`, which is for git. It also saves the doctor record the run is tied to.

After the last step the checkpoint is read back from disk, refused if its hash is not its manifest's, and measured on the records it was trained on; that measurement is `fit` in the record. The record also holds the median time of a step and the peak memory of the process and of the Apple GPU during the steps. The command exits 0 when the reloaded checkpoint's structure loss is at or below the configuration's `fit.structure_loss_at_most` and, where the configuration gives `fit.render_loss_at_most`, its render loss is at or below that; 1 when either is above, with everything still written; and 2 when the configuration, the dataset or the renderer check cannot be used.

Before a record is read, its file is checked against the dataset's manifest by hash. Of a dataset whose manifest has splits, `train` reads the split `train` and no other: the file of a record in any other split is never opened. The training record and the checkpoint's manifest then say `splits: ["train"]` and name the split rules by hash, which is what lets `evaluate` say that another split was held out. There is no option to start a run from a checkpoint.

**Resuming an interrupted run.** A configuration that gives `resume_every` saves a resume state every that many steps, in the run's checkpoint folder: the weights, the optimiser's state, where each seeded order of records stands, and the loss log so far. A run that was killed is continued with the same configuration and dataset:

```bash
uv run core-ultra train --config configs/train/smoke-structure-v1.json --data artifacts/datasets/tiny-v1-generator-5 --resume artifacts/checkpoints/<run>
```

The run keeps its name and goes on from the step after the last saved state; its record lists each resumption under `resumed` and still says it started from new weights, which it did. On the CPU a resumed run writes the loss log the uninterrupted run writes, line for line. A resume state continues its own run and no other: another configuration, dataset or environment is refused, as is a state file that is not the one its manifest names by hash. A finished run leaves no resume state, so nothing can be started from one. A configuration without `resume_every` saves none.

**Compute caps.** A configuration may give `caps`, with `elapsed_seconds` (the wall-clock time of the run's steps, summed over every time it was resumed), `process_footprint_bytes` (the peak physical footprint of the training process, which on Apple silicon includes memory held for the GPU), or both. A cap is looked at after every step. A run at or over one takes no further step: it saves the loss log of the steps it took and a checkpoint of the weights it had, its record says which cap stopped it and after which step (`stopped`, `steps_taken`, `completed`), and the command exits 1. A run can pass a cap by one step, and for memory by what that step needed. A run that stopped at its cap is over and cannot be resumed.

The tiny dataset's committed manifest, `artifacts/datasets/tiny-v1/manifest.json`, was written by generator version 1 and is kept as it was, so `data generate` will not write into that folder. Generate the tiny configuration into a folder of its own; its model inputs and targets are the same, hash for hash, and `train` records the one hash that says so:

```bash
uv run core-ultra data generate --config configs/data/tiny-v1.json --out artifacts/datasets/tiny-v1-generator-4
```

### `evaluate`

```bash
uv run core-ultra evaluate --checkpoint artifacts/checkpoints/<run> --data artifacts/datasets/full-v1 --split held-out-families
```

`evaluate` measures a checkpoint on one split of a written dataset, in D, Neural Scene, and saves one record: `records/evaluations/<time>-<configuration>-<split>-<environment>.json`, with the doctor record it is tied to. Every result is labelled a synthetic-domain result, because the records are the generator's.

Nothing is judged by the scene model's own word. Each scripted session of the split is run again on a real kernel; the adapter's bound elements are held to the ones every record stores; the record's true scene is drawn again by the runtime renderer and held to the hash of the reference image. A dataset that fails any of the three is refused. Then each state is asked of a scene session once, and what comes back is held against the true scene.

| Metric | What is reported |
| --- | --- |
| Scene validity | Valid scenes, those valid as written with nothing projected, invalid scenes by problem code, states the scene model could not be asked for, and how far values were projected, by kind. |
| Visual fidelity | The runtime renderer's image of the written scene against its image of the true scene, in levels of 255: the mean over valid scenes, the median, the worst scene by name, and the share of pixels more than 16 levels apart. |
| Structural accuracy | The structure loss, how often each discrete choice is right, and the mean and largest error of every box and style value, with the record of the largest box error. Taken from the output before projection, so it exists for invalid scenes too. |
| Text preservation and clipping | The application's texts a drawn scene carries unchanged; the texts the text-fit validator finds clipped, by code; and how far past its box a text runs, because that validator is exact and a text 0.01 of a unit over counts. |
| Controls and hit targets | For every bound element with an action binding, whether a pointer hits it where it is drawn (the hit-target validator, five points an element). |
| Alignment and repetition error | Lines and repeats the true scene has among its bound elements, measured in the written scene, in viewport units. The scene model has no output for either. |
| Inference latency | The time of each frame, taken while evaluating: a state's first frame. `measure inference` is the measurement in a process of its own. |

Every metric is given for all the records of the split, and then for each layout family, visual preset, density, content length and state. A record is under every element state it shows, so the rows of `state` overlap.

**The ablation.** The same records are asked of a second scene session whose scene model has the checkpoint's architecture and new weights drawn from the configuration's seed. Its scene validity, its fidelity and its structure loss are reported in rows of the same shape, beside the trained ones.

**Held out or not.** The record says whether the checkpoint was fitted to the records it is measured on: `false` when its manifest names this dataset (or one with the same inputs and targets), `true` when its manifest lists the splits it read and this is not one of them, and `not known` when it was fitted to another dataset. A training run on part of a dataset states its splits as `fitted_to.splits` in the checkpoint manifest; that is issue #20's to write.

| Option | Effect |
| --- | --- |
| `--checkpoint DIR` | The checkpoint folder. Required. |
| `--data DIR` | The dataset folder, the one that holds `manifest.json`. Required. |
| `--split NAME` | The split to measure on. Required for a dataset with splits; left out for one without, which is evaluated whole. |
| `--config PATH` | Evaluation configuration. Default: `configs/evaluate/v1.json`. |
| `--records DIR` | Folder the records are written under. Default: `records`. The evaluation goes to `evaluations/` inside it. |
| `--json` | Print the record as JSON instead of text. |

It exits 2 when the configuration, the checkpoint, the dataset or the split cannot be used, or the record already exists. Records are never overwritten. Opening `test`, `held-out-pairs` or `held-out-families` is recorded as that (`dataset.opened_to_measure_a_result`), and each opening leaves a record.

### `report`

```bash
uv run core-ultra report --evaluations records/evaluations/<structure-only>.json records/evaluations/<structure-plus-render>.json
```

`report` lays the two arms' rows side by side. It measures nothing and loads no model: each row is built from one evaluation record that `evaluate` wrote, with what that checkpoint's training run cost, read from its training record. A checkpoint whose manifest lists the render loss among the losses it was trained on is of the structure-plus-render arm; any other is of the structure-only arm.

An evaluation record is used only when it leads back, hash by hash, to files that are there: its doctor record, its checkpoint's manifest, the training record that manifest names, and that run's loss log. A file that is missing or is not the one named stops the report, and nothing is written. Weights are not needed. Both arms must be given, for every dataset and split among the records.

A row holds the arm; the checkpoint; the training run's seed, losses, steps, training time, median step and peak memory, and whether it stopped at a cap or was resumed; the evaluation's metrics for all the records of the split; the random-weights ablation; and the breakdown by layout family, visual preset, density, content length and state. Each row names its evaluation record and its training record by path and hash.

It writes `records/reports/<time>-report.json` and the same rows as a page, `records/reports/<time>-report.md`, and never overwrites either. Nothing is claimed from the rows: the report says how many runs each arm has, that the spread between seeds is not known from one run, and whether the records were held out.

| Option | Effect |
| --- | --- |
| `--evaluations PATH ...` | Evaluation records, of both arms. Required. |
| `--records DIR` | Folder the doctor and training records are read under. Default: `records`. |
| `--checkpoints DIR` | Folder the checkpoints' manifests are read under. Default: `artifacts/checkpoints`. |
| `--out DIR` | Folder the report is written to. Default: `reports/` inside the records folder. |
| `--json` | Print the report as JSON instead of text. |

It exits 2 when a file given cannot be used or the report already exists.

### `pipeline`

```bash
uv run core-ultra pipeline --config configs/pipeline/smoke-v2.json
```

`pipeline` starts the commands from data to report in order, each as a process of its own, with the configurations one pipeline configuration names: `data generate`, `train` for the structure-only arm, `train` for the structure-plus-render arm, `evaluate` for each checkpoint, and `report`. It holds no training, evaluation or reporting code of its own. `--plan` prints the six commands and starts nothing; they are the commands anyone can run by hand.

A pipeline configuration (`configs/pipeline/`) names a dataset configuration, a training configuration for each arm, an evaluation configuration and a split (`null` for a dataset without splits). The two training configurations must be on that dataset and may differ in their `name`, `note` and `loss` and in nothing else; anything more is refused.

**Smoke, pilot and full are configurations, not programs.** `configs/pipeline/smoke-v2.json` is the smoke configuration: the tiny dataset, both arms for 150 steps at a scene model of 64 dimensions and 2 layers (`configs/scene-model/smoke-v1.json`) on the Apple GPU path, each checkpoint evaluated on the 82 records it was fitted to, and a report. It takes a few minutes on the tested Mac and checks that the pipeline runs; its numbers are about nothing the scene model has not seen. Version 1 is the same pipeline with the arms' configurations as they were before [#48](https://github.com/robdhyman/core-ultra-neural-engine/issues/48) edited the training renderer's file; the committed smoke run is of version 1, and `train` now refuses its render arm. A pilot or a full run is another file of the same kind given to the same command. None is committed yet: `train` refuses a dataset with splits until issue #20.

It writes `records/pipelines/<time>-<name>-v<version>-<environment id>.json`: every command as it was run, its exit code and time, and every file it wrote with its SHA-256, with the doctor record it is tied to. The dataset goes to `artifacts/datasets/<name>-v<version>-generator-<generator version>`. A stage that does not exit with 0 is the last, and the command exits 1. The pipeline does not resume: an interrupted training run is continued with `train --resume`, and the later stages are then run by hand.

| Option | Effect |
| --- | --- |
| `--config PATH` | Pipeline configuration. Required. |
| `--records DIR` | Folder the records are written under. Default: `records`. |
| `--artifacts DIR` | Folder the dataset and the checkpoints are written under. Default: `artifacts`. |
| `--plan` | Print the commands as JSON and start nothing. |
| `--json` | Print the record as JSON instead of text. |

## Design source

The design is original and is held twice. [DESIGN.md](DESIGN.md) is the written one, in the Google Labs DESIGN.md format (version alpha): tokens as YAML, then prose. `configs/design/v1.json` is the generator configuration, the machine-readable one the reference layout reads. `design check` keeps them the same.

Both cover semantic colours, typography, spacing, dimensions, borders, radii, elevation, density, the styling of each element and the five states (default, hover, pressed, focused, disabled). The format has no place for some of that, so DESIGN.md uses extension keys, which the format allows; its Overview lists them. Google's own linter for the format is not run by this project.

There are four visual presets. Each is a complete set of values for the same tokens, so a preset changes how every element looks and never what an element says or does.

| Preset | Character |
| --- | --- |
| `calm-blue` (default) | Cool light greys, white panels, one blue accent, medium corners, soft shadows, regular density. |
| `warm-paper` | Warm off-whites, brown-black ink, a rust accent, small corners, almost flat, larger type, comfortable density. |
| `night-teal` | Dark blue-greys, raised panels, a light teal accent with dark text on it, large corners, deep shadows, regular density. |
| `dense-ink` | White with black rules, a violet accent, square corners, no shadows, small heavy type, compact density. |

The same application state in A, Reference in each ([one image per preset](records/design/v1)):

![One application state in A, Reference in every visual preset](records/design/v1/all-presets.png)

All text is drawn in Inter, kept in this repository under the SIL Open Font License. [ASSETS.md](ASSETS.md) records its source, version, hashes and attribution.

## Datasets

A dataset is generated, never collected. There are six configurations.

| Configuration | Holds |
| --- | --- |
| `configs/data/full-v1.json` | The full dataset, which the scene model is trained and measured on: seventeen scenarios run thirty-two times each, which plans one session of every scenario in every pair of layout family and visual preset (four of the 544 fit no viewport size and were not run), in ten viewport sizes and three content lengths, in layout version 4, with lists of up to twelve documents. It names the split rules `configs/splits/v1.json`, so every record has a split. The counts are in its committed manifest and in the [S2 record](records/milestones/S2.md). It takes about five and a half minutes to generate and about seven to check. |
| `configs/data/pilot-v2.json` | The pilot: thirty-two scripted sessions, so that each of the eight layout families meets each of the four visual presets in one session, in five viewport sizes and three content lengths, in layout version 4: 476 records, none rejected, no coverage gap, and the stress-test set of 20. It takes about eleven seconds. Its review gallery is what Rob judges before anything is scaled (issue #10). |
| `configs/data/pilot-v1.json` | The first pilot: the same sessions in layout version 3, where `dense-ink` at compact density set text 3 to 4 units from the edge of its box. Version 2 replaces it and differs from it in those 36 records only; its configuration and manifest stay. |
| `configs/data/tiny-v1.json` | Four scripted sessions, one in each visual preset, in one layout family: 82 records. It shows the whole path. Its committed manifest was written by generator version 1; the model inputs and targets it lists are still what the configuration generates. |
| `configs/data/families-v2.json` | Sixteen scripted sessions across the eight layout families of layout version 3, four visual presets, five viewport sizes and three content lengths: 358 records, none rejected, and a stress-test set of 20. |
| `configs/data/families-v1.json` | The same in layout version 2, which has no grouping and no alignment of its own. Version 2 replaces it; its manifest stays, and a test holds its model inputs and targets to it. |

```
artifacts/datasets/families-v2/
  manifest.json        hashes of everything below; the only file in git
  config.json          the dataset configuration, byte for byte
  records/<id>.json    one dataset record
  images/<id>.png      its reference image: A, Reference drawn by the runtime renderer
  stress/<name>.json   one stress-test record; never a dataset record
  stress/<name>.png    its rejected scene drawn, when the scene schema accepts it
```

**Scripted sessions.** A scenario is a script, a list of actions such as `create`, `open`, `edit`, `save`. A scripted session carries a script out on an empty kernel the way a person would: the pointer moves onto a bound element, the element is pressed or focused, and the command its action binding names is given to the kernel. Each of those three is a moment and each moment becomes a record, so every state in a dataset is one the application can reach. Titles, bodies and which row is opened come from a random source seeded with the configuration's seed and the session's id. A session runs in one design, chosen whole: one layout family, one visual preset, one viewport size and one content length (a named range of title words and body lines), dealt out in seeded orders so that the sessions cover each evenly. No factor value and no style token is drawn on its own.

**Design condition and layout family.** A design condition is one value for each design factor a layout declares. Every layout declares five: navigation position, panel arrangement, density, spacing and notification location. Layout version 3 declares two more, grouping and alignment. A layout family is a named combination of those values. `configs/layout/v1.json` declares one, `top-bar-list-left`; `configs/layout/v2.json`, `configs/layout/v3.json` and `configs/layout/v4.json` declare eight each. The reference layout engine turns application state, viewport size, visual preset and design condition into exactly one scene, with no random choice, and refuses a factor value it does not draw.

| Factor | Values the engine draws |
| --- | --- |
| Navigation position | `top` (a bar across the top), `left` (a rail down the left side, the toolbar's elements stacked), `bottom` (a bar across the bottom) |
| Panel arrangement | `list-left`, `list-right` (the list as a column beside the editor), `list-top` (the list as a grid of rows above the editor) |
| Density | `compact`, `preset`, `roomy`: the visual preset's heights times 0.85, 1 and 1.15. In layout version 4, `compact` stops short of the least text inset, below |
| Spacing | `tight`, `preset`, `loose`: the visual preset's distances times 0.75, 1 and 1.25 |
| Notification location | `bottom-right`, `bottom-left`, `bottom-centre` of the area the navigation leaves free |
| Grouping | `parts` (one container for each part of the workspace), `tasks` (the toolbar's elements in two containers, with a divider between them), `sheet` (the list and the editor on one panel, with a divider between them) |
| Alignment | `justified` (the toolbar's elements at both ends of a bar, or as wide as a rail), `start` (packed from the left, a rail's buttons as wide as their text), `centre` (centred, and with them the list's heading, the label of an empty list and the editor's revision) |

The engine draws any of the 2 187 combinations. The eight families are the combinations a dataset samples, each value is in at least two of them, and none is the correct one: a family is a preference, declared in the layout configuration, and no validator knows it. Grouping changes which container holds an element and never a bound element's box. Alignment moves boxes and never changes a container. Neither changes where text sits inside its own box, which is the runtime renderer's rule. A design condition from a layout that declares neither is drawn in `parts` and `justified`, and the scene model is then given five factor values, not seven. `configs/layout/v3.json` also lists, under `out_of_scope`, the variation the generator does not produce.

**The least text inset.** The runtime renderer starts a text as far from the left edge of its box as the line is from the top, so a low box sets its text near its edge. Layout version 4 declares `"least_text_inset": 6`: compact density lowers an element that holds text only as far as leaves 6 units above and below its line, and never makes it higher than the visual preset states. It acts in `dense-ink` and in no other visual preset, where compact already leaves more: a row is 27.7 units high where it was 23.8, and the filter field keeps the preset's own 26, which leaves 5.1. Layout versions 1 to 3 declare none and are drawn as before.

**Viewport sizes.** With `"viewport_choice": "fitting"` a session is given the least used viewport size in which every one of its states passes the validators, so a roomy visual preset or a wide arrangement gets a size that holds it. The sizes it was refused are in the manifest with the element and the reason. Without it the sizes are dealt out in turn and a state that does not fit is rejected.

**Validators** ([validators.py](src/core_ultra/validators.py)) decide whether a scene becomes a record. Each enforces a validity constraint, never a design preference, and each rejection is recorded with the validator, a code, the element and a sentence.

| Validator | Rejects |
| --- | --- |
| Scene validation | Impossible geometry, a box outside the viewport, a bound element missing, repeated or altered. |
| Text fit | Text the font cannot draw, text that runs past an edge of its box, text something else is drawn over. How much room is left around text is not judged. |
| Element completeness | An element outside its parent, an empty container, overlapping elements or panels. How elements are grouped into containers is not judged. |
| State consistency | An element not drawn in the style of its state; a state that moves a box or changes another element. |
| Hit targets | An element that is not what a pointer hits where it is drawn. |
| Coverage | Nothing: it lists each declared family, preset, viewport size, factor value, state, role and command that no accepted record shows. |

**The stress-test set** holds deliberately difficult examples (a viewport too small, titles too long, more documents than a scene may hold, a script the font lacks) and deliberately broken ones (a button left out, a changed binding, a box without area, a covered button, a disabled button drawn as enabled). Each is written under `stress/`, labelled `"set": "stress-test"` and `"training_target": false`, and holds a `candidate` scene and neither model inputs nor a target. The validators must reject each for exactly the codes its case expects, or nothing is written.

**A dataset record** keeps five things apart:

| Field | Holds |
| --- | --- |
| `inputs` | The model inputs, below, and nothing else. |
| `target` | The true scene. |
| `reference_image` | The image's file, hash and size. |
| `application` | What the application supplied: the bound elements with exact text, action bindings and states, and the application state. |
| `diagnostics` | Generator version, seed and configuration; layout family, visual preset, content length and scenario identifiers; the commands executed so far; asset provenance; validation results. |

**Model inputs** are all the scene model is given ([model_inputs.py](src/core_ultra/model_inputs.py)):

- for each bound element, its identity, role, the kind of its action binding, its current state, the length of its text, the measured width of its text at 16 units and weight 400, and its semantic relationships;
- the viewport size;
- the design condition as its factor values: five, or seven from a layout that declares grouping and alignment;
- the visual preset as its token values.

The text itself, the true scene, any image, validation results, the layout family's name, the visual preset's name, seeds and all other diagnostic metadata are never inputs. The generator refuses to write a record that breaks this, and `data check` fails a written one.

**Related records.** Records that share `diagnostics.related.application_state` are one application state under different pointer states: their text, identities, bindings and boxes are the same and only style values differ. Records that share `related.session` are one run of the application. The split rules keep both together, with records whose model inputs are identical or near-duplicates: all records of one layout family, visual preset and viewport size share a split.

Limits of this version:

- Nothing scrolls, text never wraps, and a scene holds at most 32 bound elements. `out_of_scope` in `configs/layout/v4.json` has the full list of what is not varied.
- A coverage gap is recorded and printed. It does not fail `data generate`.
- What a stress test is rejected for depends on the content its seed writes, so its expected codes belong to the configuration they are written in.
- The measured text width is at one weight, 400. An element drawn at another weight is not exactly that width scaled.
- The bytes depend on this machine's Qt: text measurement decides the boxes and the rasteriser decides the pixels. The manifest records the Qt version.

## Scene session

The scene session is the one interface from application state to a drawn interface. It runs without a window.

```python
from core_ultra.kernel import Kernel
from core_ultra.scene_session import Conditioning, RenderingMode, SceneSession

kernel = Kernel("application.sqlite")
kernel.create_document("Quarterly plan")
kernel.open_document(1)
kernel.edit("First line\nSecond line")
kernel.save()

session = SceneSession()
frame = session.frame(kernel.state(), Conditioning(960, 540), RenderingMode.A_REFERENCE, scale=2)
# Conditioning(960, 540, visual_preset="warm-paper") draws the same state in another preset;
# design_condition={...} gives the design factor values, by default the default layout family's;
# SceneSession(layout_family.load("configs/layout/v3.json")) draws the eight families of version 3
frame.scene              # the validated scene; frame.scene.to_json() is how it is stored
frame.image              # RGBA pixels drawn by the runtime renderer, 1920 by 1080 here
hit = frame.hit_test(70, 28)   # the bound element at a point in viewport units, or None
kernel.execute(hit.binding, "A second document")   # run the command its binding names
session.report.summary() # scenes seen, invalid scenes by reason, values projected

# D, Neural Scene: the scene model of a checkpoint writes the scene. The weights are not in git.
neural = SceneSession(checkpoint="artifacts/checkpoints/20261129T043403Z-tiny-fit-v1-6b5d299af418")
frame = neural.frame(kernel.state(), Conditioning(960, 540), RenderingMode.D_NEURAL_SCENE)
frame.projections        # every value that was moved into its bounds before validation
```

![The document workspace in A, Reference](records/milestones/S1-workspace.png)

| Step | Module | What it does |
| --- | --- | --- |
| Application kernel | [kernel.py](src/core_ultra/kernel.py) | Holds the documents app in one SQLite file. Commands: create, open, rename, edit, save, list, sort, filter and undo. |
| Documents app adapter | [documents_adapter.py](src/core_ultra/documents_adapter.py) | Describes the whole workspace (document list, editor, toolbar, notification) as bound elements: identity, role, exact text, binding, state, relationships. No coordinates, no style. |
| Design | [design.py](src/core_ultra/design.py) | In A, Reference: reads the generator configuration and resolves every component in the visual preset the conditioning names. |
| Scene writer | [reference_layout.py](src/core_ultra/reference_layout.py), [neural_scene.py](src/core_ultra/neural_scene.py) | In A, Reference, the reference layout writes the scene in that preset under the conditioning's design condition. In D, Neural Scene, the scene model of the session's checkpoint writes it: it is told the bound elements without their text, the viewport, the condition's factor values and the preset's token values, and its output is read as a scene by a fixed rule. That path loads neither the reference layout nor the design module. |
| Scene validation | [scene.py](src/core_ultra/scene.py) | Accepts the scene or refuses it with every reason. Nothing is repaired. The schema is at the top of the file. |
| Runtime renderer | [runtime_renderer.py](src/core_ultra/runtime_renderer.py) | Draws the validated scene as vectors with Qt's painter, off screen, and answers hit tests from the same outlines. |

### Application kernel

Everything the app knows is in the store: documents, every revision of each, unsaved drafts, the open document, the sort order, the filter, the notification and the undo log. A kernel opened on the same file again reports the same state. A command happens whole or is refused with `KernelError` and changes nothing.

| Command | Method | Notes |
| --- | --- | --- |
| create | `create_document(title, body="")` | Revision 1. A title is one line, not blank, with no control characters. |
| open | `open_document(id)` | The open document is the one `edit` and `save` act on. |
| rename | `rename_document(id, title)` | Committed at once, as the next revision. |
| edit | `edit(body)` | Changes the open document's draft. Lines end with a line feed; no other control character. |
| save | `save()` | Commits the draft as the next revision. Refused when nothing is unsaved. |
| list | `list_documents()` | The documents whose titles match the filter, in the sort order. |
| sort | `sort_documents(key, descending=False)` | `created`, `title` or `modified`. |
| filter | `filter_documents(text)` | Title contains the text. Sorting and filtering ignore case and the accents Unicode can separate from a letter. |
| undo | `undo()` | Reverses the latest create, rename, edit or save, without limit. It is the exact inverse: undoing a save or a rename removes the revision it committed. Open, sort and filter are not undone. |

`execute(binding, text=None)` runs the command a bound element's binding names. There is no wall clock anywhere in the kernel: "last changed" is a counter, so the same commands always give the same state. A store written by the first version of the kernel (schema version 1) is upgraded when opened.

### Bound elements

The adapter's module docstring lists every element. Each belongs to one part of the workspace (`part_of`), and further relationships say that a row is an item of the list its heading names, that sort and filter control that list, that Save controls the editor body, what a label names, and which row is shown in the editor.

The application decides `disabled`: Save while nothing is unsaved, Undo while there is nothing to undo. The caller supplies hover, pressed and focused through `ApplicationState.with_interaction`, only for elements that have a binding. A state changes style values and nothing else.

### D, Neural Scene

`SceneSession(checkpoint=...)` reads a checkpoint (`training.load_checkpoint`: the model is built from the manifest, and weights whose hash is not the manifest's are refused) and can then draw D, Neural Scene. A session without a checkpoint refuses the mode with `ModeUnavailable`.

- **What is copied through.** A bound element's identity, role, text, binding, state and relationships are the adapter's. The scene model has no output for them and is never given the text, so the drawn text is the application's text by construction, and scene validation refuses a scene in which any of it differs.
- **What the model writes.** Boxes, style values, parents, and which structural elements exist. [docs/scene-model.md](docs/scene-model.md) gives the rule that reads its output as a scene. Drawing order is not predicted: structural elements are listed in the order of their slots, then bound elements in reading order.
- **An invalid scene is a failure.** A predicted scene that validation refuses raises `SceneInvalid`, is counted and logged with its reasons, and nothing is drawn. Nothing is repaired, retried or replaced by A, Reference.
- **Projection is always on in this mode**, logged and counted apart: the model's numbers are not clamped, and a fitted one writes 1.0002 for an opacity of 1. Projection has no limit on how far it moves a value (Rob's decision of 2026-11-29; a limit is to be decided once `evaluate`, #17, has numbers from held-out data). So the report says how far: `session.report.valid_as_written` counts the scenes that needed none, and `session.report.projection_distances` gives, for each kind of value in its own unit (a box in viewport units, a colour channel or an opacity in 0 to 1), the largest move and how many values were moved by more than 0.01. `summary()` prints both.
- **What it does not load.** The reference layout engine and the design module: the model is told a preset's token values, which `neural_scene.preset_tokens` reads from the design configuration without its components. A test runs a whole session in a process of its own and reads the imports, the loaded libraries and the process table.
- **A value the model was not built with** (a design factor value, more than 32 bound elements) is refused with `NotEncodable` before a scene is written; nothing is mapped to something it knows. It is not a scene, so it is counted apart, in `session.report.not_asked`.

With the tiny-set fit of issue #15, all 82 states of the tiny dataset give a valid scene, none of them valid as written: 6433 values are projected, a colour channel or an opacity by at most 0.007 and a box by at most 0.377 viewport units ([the first sheet](.scratch/neural-scene/first-scenes.png)). Those are the states the checkpoint was fitted on: it shows the path working and says nothing about a state the model has not seen. A checkpoint of the same model after one training step gives no valid scene.

### Validation, counting and projection

`SceneSession.frame_from_scene` draws a scene written elsewhere (a stored scene or a hand-written one) after validating it against the same state. An invalid scene raises `SceneInvalid`, which lists each problem with a code: a bound element missing, duplicated, invented or altered; a number that is not finite or out of range; a box outside the viewport; a malformed tree; a structural element carrying text or a binding; more than 32 bound or 16 structural elements.

The session counts what it sees. `session.report` holds the number of candidate scenes, each invalid scene with its problems, each projected value, how far each kind of value was projected, and how many scenes were valid as written; `report.summary()` prints the counts by reason. Both also go to the `core_ultra.scene_session` logger.

Projection happens in D, Neural Scene, and for a scene written elsewhere only when asked for: `frame_from_scene(..., project=True)`. It moves each out-of-bounds value onto its nearest bound before validating, and lists every value it moved in `frame.projections` and in the report, counted apart from invalid scenes. It moves a box into the viewport, colour channels and opacity into 0 to 1, border width and corner radius into 0 to half the shorter side, elevation up to zero, and type weight into 100 to 900. A value with no nearest allowed value (not a finite number, a box without area, a type size at or below zero) and anything about the tree or the bound elements is never projected; that scene stays invalid. A, Reference is never projected.

### What the runtime renderer draws

Every style value: fill, text colour, border colour and width, corner radius, elevation, opacity, type size and type weight. The module docstring gives the exact rules, which the training renderer will have to match:

- **Text.** A text-area draws one line per line feed. Any other text is one line on the box's vertical centre; a button's is centred. Where text sits is a rule of the renderer, not a scene value.
- **Elevation.** A shadow: the element's own outline moved down by half the elevation, in black at alpha 0.24, fading to nothing over a band two elevations wide. Below one unit of elevation it fades in: its alpha is 0.24 times the elevation, so an elevation of 0.005, as a scene model writes for a true zero, changes no pixel ([#51](https://github.com/robdhyman/core-ultra-neural-engine/issues/51)). No visual preset has an elevation between 0 and 2, so no reference image changed. It is drawn as vectors, so it is the same shadow at every scale, and it is put on the image once, under the element's opacity: over any backdrop and at any opacity it is that shadow to within 3 levels of 255 at the visual presets' elevations, 2 and more (3.03 at an elevation of 1 drawn at one pixel per unit, where its blur is one pixel). Until [#46](https://github.com/robdhyman/core-ultra-neural-engine/issues/46) was fixed it was up to 10 levels off over a dark page and missing at an opacity of 0.1.
- **Scale.** `scale` is pixels per viewport unit. A scene is drawn at that size, never drawn small and enlarged, and `hit_test` takes viewport units whatever the scale.

Limits of this version:

- The scene session draws the one layout family of layout version 1, `top-bar-list-left`, unless it is given the layout of version 2.
- Text is in one font, Inter, in every preset; the scene schema has no value for a font family. It is not elided, wrapped or clipped, and a character the font lacks is refused, not substituted. The scene session draws text wider than its box running over it; text fit is a validator of the generator and not of the scene schema.
- Nothing scrolls. A list too long for the viewport, or a workspace with more than 32 bound elements (21 rows while a document is open and a notification shows), is reported as an invalid scene, never clipped or dropped.
- No command dismisses the notification; the next command replaces or clears it.

Why Qt's painter: [docs/adr/0002-qt-painter-is-the-runtime-renderer.md](docs/adr/0002-qt-painter-is-the-runtime-renderer.md).

## Scene export

```bash
uv run core-ultra scene export artifacts/datasets/tiny-v1/records/first-documents-0.015.json --out first-documents.svg
```

`scene export` writes a validated scene as an SVG of separate, editable objects, made to be opened in a design tool. It takes a dataset record, whose true scene it exports, or a scene file (stored scene JSON, as `frame.scene.to_json()` gives it). It reads that one file and the bundled font, by which text is placed, and never calls a network. The same scene always gives the same bytes.

The SVG is an export. The runtime renderer stays the only thing visual results are measured with.

| Flag | Effect |
| --- | --- |
| `--out FILE` | The SVG to write. Default: the input's name with `.svg`, in the current folder. |

It exits 1, writing nothing, when the scene is invalid, and lists every problem as the scene session does; text the font has no glyph for is refused too, as the runtime renderer refuses it. A dataset record's scene is validated against the bound elements and viewport the record holds. A scene file names no application state, so it is validated against the bound elements it carries: every problem of shape, tree, range, viewport and limit is found, and a bound element that is missing, invented or altered from what the application supplied cannot be. It exits 2 when the file holds no scene or the SVG already exists with other contents.

What the SVG holds ([scene_export.py](src/core_ultra/scene_export.py)):

| Scene | SVG |
| --- | --- |
| Element | One `<g>` with the element's id, `data-type` and, for a bound element, `data-role`. It holds the element's own `<rect>`, then its `<text>`, then the groups of the elements inside it. |
| Parent link | Nesting of the groups. Document order is the scene's drawing order. |
| Box and corner radius | The `<rect>` and its `rx`. |
| Fill | `fill` as #RRGGBB, `fill-opacity` when the alpha is below 1, `fill="none"` when it is 0. |
| Border | `stroke` and `stroke-width`. SVG strokes along the middle of an outline and the scene's border lies inside it, so a bordered rectangle is written half a border in from the box, with its radius smaller by the same amount. |
| Opacity | `opacity` on the element's own rectangle and text, never on its group. |
| Elevation | A filter on the rectangle: a blur of half the elevation, moved down by half the elevation, black at alpha 0.24, or at 0.24 times the elevation below one unit of elevation, as the runtime renderer fades a shadow in. One filter for each elevation in the scene. |
| Text, type size, type weight | One `<text>` in Inter with `font-size` and `font-weight`, never outlines, on the baseline the runtime renderer uses. The weight is written at the nearest hundred, which is the weight the runtime renderer draws. A button's is anchored at the middle of its box. Text on several lines is one `<tspan>` for each line that says anything. |

The application's binding, state and relationships are not written: SVG has no place for them.

### `scene compare`

```bash
uv run core-ultra scene compare artifacts/datasets/tiny-v1
```

`scene compare` measures how far the export is from the runtime renderer. For every record of a written dataset it exports the true scene, rasterises the SVG with Qt's SVG module (`QSvgRenderer`, part of PySide6-Essentials) at the record's pixels per viewport unit, and compares the result pixel by pixel with the runtime renderer's image of the same scene. Each scene is compared whole and with every text emptied.

| Flag | Effect |
| --- | --- |
| `--out FILE` | Also write the comparison as a JSON record. An existing file with other contents is never overwritten. |
| `--json` | Print the comparison as JSON instead of text. |

Measured on the tiny dataset, 82 records at one pixel per viewport unit, with Qt 6.12.0, on 2026-11-29 ([the record](records/measurements/scene-export/tiny-v1-issue-46.json), made after issue #46 corrected the runtime renderer's shadow; [the one after issues #40 and #41](records/measurements/scene-export/tiny-v1-issue-41.json), [the one after issue #37](records/measurements/scene-export/tiny-v1-20261128.json) and [the one before it](records/measurements/scene-export/tiny-v1.json) are kept). The mean absolute difference is in levels of 255, over every channel of every pixel; each cell is the mean over records, then the largest record.

| | Records | Mean absolute difference | Pixels differing by more than 16 levels |
| --- | --- | --- | --- |
| Whole scene | 82 | 0.429, 1.090 | 0.74%, 1.57% |
| The same, every text emptied | 82 | 0.011, 0.029 | 0.005%, 0.021% |
| Whole, text on one line only | 75 | 0.372, 0.606 | 0.67%, 0.98% |
| Whole, text on several lines | 7 | 1.047, 1.090 | 1.46%, 1.57% |

Nearly all of the difference is text. The runtime renderer fills glyph outlines shaped once at a pinned optical size, with their curves cut into chords and their overlaps removed so that each pixel is covered by the share of it inside the glyphs (issue #41); an SVG rasteriser draws the font its own way. Qt's SVG module also ignores the position of a `<tspan>`, so it draws text on several lines as one line at the top left corner. A browser places those lines correctly. With every text emptied the difference was 0.015 before issue #37 and 0.018 after it: the runtime renderer's corners moved to within 3 levels of the share of each pixel the arc covers, and Qt's SVG module still draws a corner its own way. It is 0.011 after issue #46: the runtime renderer's shadow over a page is now the one it states, and the SVG's blur is nearer to that than to what was drawn before, most in `night-teal`, 0.012 where it was 0.039.

Limits of this version:

- The numbers say how Qt's SVG module draws the export. No design tool was opened to check what it makes of the file.
- A shadow is a blur, the nearest thing SVG has to the runtime renderer's shadow, and it is cast by the rectangle's own paint. An element with elevation and a fill alpha of 0 would get no shadow in the SVG; the tiny dataset has none.
- A border with an alpha below 1, or an element with a border and an opacity below 1, is drawn slightly differently in the border's band, because the SVG has no fill under the outer half of the stroke.
- A corner radius above zero and under half the border width is written with a square corner, because the stroke's own corner radius cannot go below zero. The runtime renderer rounds the border's outer edge there. No visual preset has such an element.
- A colour is written to the nearest of 256 levels a channel.
- The font is named, not embedded. A machine without Inter draws the text in another font.
- A character XML cannot hold (a control character other than tab and line feed) is refused, not dropped.

## Scene model

The scene model ([scene_model.py](src/core_ultra/scene_model.py)) is a small transformer encoder that reads the model inputs of one frame and writes every element of the scene in one pass: one output position for each bound element, and sixteen structural slots, each with a presence probability. Its size comes from `configs/scene-model/v1.json`, which the S0 measurement chose: 10,839,250 parameters. [docs/scene-model.md](docs/scene-model.md) lists, each in its own section, what it is given, what it predicts and what it is trained against.

- **Given:** for each bound element the kind of its identity, its place in reading order, its role, the kind of its action binding, its state, the length and measured width of its text and its relationships; the viewport size; the design condition as factor values; the visual preset as token values.
- **Predicts:** for each bound element its box, its style values and its parent among the structural slots; for each slot its presence, type, parent, box and style values. Text and action bindings are not predicted.
- **Trained against:** the generator's true scene, by the structure loss ([structure_loss.py](src/core_ultra/structure_loss.py)): numbers in normalised units, and type, presence and parent as classifications, with padding left out. Bound elements are compared by identity. Structural slots are matched to the target's structural elements by a minimum-cost assignment for each example, so the order a scene lists them in costs nothing.

It was first fitted to the tiny dataset (issue #15). On 2026-11-28, `train` on `configs/train/tiny-fit-v1.json` took the structure loss from 10.4266 to 0.001119 in 8000 steps on the Apple GPU path (`records/training/20261129T043403Z-tiny-fit-v1-6b5d299af418.json`, with its loss log beside it). The checkpoint, read back from disk, gets every type, presence and parent right on the 82 records it was trained on; 3426 of 3552 of its bound-element box values are within one viewport unit, and the furthest is 7.8 units off. This shows that inputs and targets line up and that gradients reach every output. It says nothing about a scene the model has not seen. Its scenes are validated and drawn by D, Neural Scene (issue #16, above under Scene session): all 82 are valid.

**Trained with pictures as well** (issue #18). The same model was fitted to the same 82 records on the structure loss plus the render loss, twice on 2026-11-29: through stage 2 of the training renderer (`tiny-render-fit-v1`), and again through stage 3, with shadows drawn (`tiny-render-fit-v2`), after that stage merged while the first run was going. Both passed the thresholds written down before they ran. Neither is better than the structure-only fit:

| | Structure only | Plus render, no shadows | Plus render, shadows |
| --- | --- | --- | --- |
| Structure loss after 8000 steps | 0.001119 | 0.001824 | 0.002076 |
| Render loss of the checkpoint, through stage 3 | 0.013648 | 0.024643 | 0.027592 |
| Bound box values within one viewport unit, of 3552 | 3426 | 3168 | 3141 |
| Time | 28 min | 2 h 14 min | 2 h 42 min |
| Median step | 209 ms | 990 ms | 1215 ms |
| Peak memory of the process | 1.67 GiB (300-step probe) | 7.82 GiB | 9.13 GiB |

This shows that the structure-plus-render arm trains and what it costs, with 2 of the 82 records drawn a step at one pixel per unit. It does not show that the render loss helps. The account, the two probes of 300 steps and what each run was judged by are in [records/milestones/S5.md](records/milestones/S5.md). `configs/train/tiny-render-fit-v1.json` names the stage 2 renderer check, and version 2 the stage 3 check made before the shadow's fade moved from the render loss into both renderers ([#51](https://github.com/robdhyman/core-ultra-neural-engine/issues/51)); both are refused now and kept as what was run. Version 3 is version 2 with the check made since, and has not been run. The three checkpoints measure through the changed renderer what the table says, to the last digit (`records/measurements/render-loss/20261129T190219Z-tiny-v1-6b5d299af418.json`).

**The structure-only baseline on the full dataset** (issue #20). Three seeds, 21, 22 and 23, each trained from new weights on the 5,576 records of the split `train` for 16,000 steps of 128 records on the Apple GPU path, about 79 minutes of steps and 3.3 GiB a run, then evaluated on the three result splits. Mean of the three seeds, with the least and the most:

| Split | Records | Valid scenes | Visual fidelity over valid scenes, levels of 255 | Structure loss |
| --- | --- | --- | --- | --- |
| `train` (fitted to) | 5,576 | not evaluated | not evaluated | 0.0019 (0.0018 to 0.0019) |
| `test`: designs not trained on | 830 | 97.9% (96.1% to 99.0%) | 1.63 (1.63 to 1.64) | 0.0057 (0.0056 to 0.0058) |
| `held-out-pairs`: a layout family and a visual preset never trained on together | 2,388 | 77.4% (72.8% to 83.5%) | 7.21 (5.50 to 9.30) | 0.043 (0.029 to 0.055) |
| `held-out-families`: two layout families never trained on | 3,184 | 66.9% (50.0% to 88.2%) | 17.56 (10.01 to 26.85) | 7.86 (2.31 to 16.34) |

Every number is a synthetic-domain result of D, Neural Scene. The three seeds agree on `test`. On the harder split they disagree by whole pairs and whole families, and a scene that passes validation on a family the model never saw is mostly not the right one. No scene is valid as written; each was projected first. The budget was written down and committed before a seed ran, and no run was repeated. To run it again:

```
for seed in 21 22 23; do
  uv run core-ultra train --config configs/train/full-structure-seed-$seed-v1.json --data artifacts/datasets/full-v1
done
uv run core-ultra evaluate --checkpoint artifacts/checkpoints/<run> --data artifacts/datasets/full-v1 --split test
```

and the same `evaluate` with `held-out-pairs` and `held-out-families`. The runs, their records by hash and what limits them are in [records/milestones/S4.md](records/milestones/S4.md), issue 20.

A run on the full dataset must start from new weights. The tiny dataset holds `top-bar-list-left` in `calm-blue`, which the full dataset holds out as a pair, and `train` has no option to start from a checkpoint.

## Training renderer

The training renderer ([training_renderer.py](src/core_ultra/training_renderer.py)) is the second renderer: PyTorch, so that a loss over pixels can pass gradients back to a scene's numbers. It was built in stages, and this is stage 3, the last: every primitive of the scene schema is drawn.

```python
import torch
from core_ultra import training_renderer

elements = training_renderer.elements_of(frame.scene)   # each element's numbers, its text as a mask and its shadow, in drawing order
image = training_renderer.draw(elements, (960, 540), scale=1.0)   # (540, 960, 4), RGBA premultiplied by alpha
loss = (image - target_image).abs().mean()               # the render loss; target_image is drawn the same way
```

| Primitive | Drawn | Gradients reach | No gradient, by design |
| --- | --- | --- | --- |
| Rounded rectangle with fill and opacity | Yes, stage 1 | Position, size, corner radius, fill, opacity | Drawing order |
| Border | Yes, stage 2 | Width and colour; through it the element's position, size, corner radius and opacity | Drawing order |
| Text | Yes, stage 2 | Position, colour, opacity, type size | Font choice (the type weight included), shaping, line wrapping, drawing order |
| Shadow | Yes, stage 3 | Offset, colour, blur; the elevation, which sets the offset and the blur and, below one unit, the alpha; through it the element's position, size, corner radius and opacity | Drawing order; an elevation of zero |

Drawing order is the scene's tree and never receives a gradient.

A border is what the runtime renderer fills: what lies between an element's outline and the outline one border width in.

Text is the application's strings and nothing else. `text_of` makes each text once into a mask, a small picture of its lines in Inter at the nearest of nine weights, 128 texels to the em, and keeps it. `draw` lays the mask into the element's box by the runtime renderer's rule and takes each pixel's share of it, which is smooth in where the text is and how large. So gradients reach the element's position, its type size, its text colour and its opacity. They never reach which glyphs are drawn, where the glyphs sit in their line, or the type weight, and nothing is wrapped, elided or clipped.

A shadow is the one the runtime renderer states: the element's outline moved by an offset, its alpha falling to nothing as a smoothstep of the distance from that outline over a band two blurs wide. The runtime renderer draws it as 32 rings between nested outlines, each at the mean of that alpha across it; the training renderer draws the smooth fall those step along, each pixel's share taken in closed form. A scene holds one value for it, the elevation, and `shadow_of(elevation)` is the runtime renderer's rule, written again: black, moved down by half the elevation, with a blur of the elevation, at alpha 0.24 from one unit of elevation up and 0.24 times the elevation below it, and nothing at an elevation of zero. A caller that draws a prediction gives its predicted elevation to `shadow_of`, and the gradient reaches it through the offset and the blur, and below one unit through the alpha. So an elevation written a hair above a true zero draws next to nothing and the picture pushes it down ([#51](https://github.com/robdhyman/core-ultra-neural-engine/issues/51)); until then both renderers drew a whole shadow there.

`renderer check` verifies what the table claims and writes it as the support matrix, each cell marked verified or not. Every scene of its configuration is about one primitive drawn alone (a border on an element with no fill, text on an element with neither fill nor border, a shadow on an element with none of the three), or about all of them together, and a primitive's cells are verified from its own scenes:

- **Finite differences.** On the CPU in 64-bit floats, autograd's gradient for every number of every element against a central difference.
- **Apple GPU path.** In 32-bit floats, in a process of its own: the forward pass alone against the CPU's image, then the backward pass against the CPU's gradients. Operations PyTorch has not built for the Apple GPU, and any that fall back to the CPU, are listed. There are none.
- **Moves.** An element, a border, a text or a shadow moved toward its target in steps: the render loss falls at every step and is zero on the target.
- **Zero gradients.** Cases where a gradient is rightly zero, such as a text that does not touch its target, the colour of a border of no width or the shadow of an element of no elevation, each told apart from a computation the number is no part of.
- **Agreement.** Each scene drawn by the runtime renderer too, and both compared with exact cover counted from sample points, for each primitive. For a shadow the third opinion is the stated fall of alpha, taken at the same sample points.
- **What the render loss cannot see.** The renderer's own list, for the report: where its picture is not the runtime renderer's, which of a scene's values get no gradient, and what neither renderer draws.

Measured on 2026-11-29, after a shadow was made to fade in below one unit of elevation in both renderers, and again on 2026-12-01 with every number the same (`records/renderer/20261201T223851Z-stage-3-6b5d299af418.json`, on `configs/renderer/check-v5.json`, the record `train` takes; `20261129T190052Z` is the same check of the training renderer's file before [#48](https://github.com/robdhyman/core-ultra-neural-engine/issues/48) corrected two of its texts; `20261129T080009Z` is the check without the fade and its scene, and no other scene's numbers moved but `shadow-small`'s): every cell of all four primitives verified, 5,664 numbers against finite differences, 224 of them in the scene whose elevations lie between 0 and 1. Against exact cover the training renderer is within 16 levels of 255 for fills and borders, on the few pixels of a corner under about two pixels' radius; within 33 for text, 14 at one pixel per unit, which is the softness of a text's mask; and within 4 for a shadow at the visual presets' elevations, 6 on a square corner of a shadow whose blur is a pixel or less (12 before the fade, on the one whose blur is half a pixel and whose alpha is now half), and within 1.2 where a shadow fades in. The two renderers differ by the same amounts and no more: up to 16 levels on fills and borders, 34 on text and 4 on shadows. The runtime renderer is within 4.5 levels of exact cover for fills, borders and text, and within 3 of the stated shadow, over a backdrop and under an opacity as on nothing. Earlier runs of this check found the runtime renderer's corners ([#37](https://github.com/robdhyman/core-ultra-neural-engine/issues/37)), its thin borders ([#40](https://github.com/robdhyman/core-ultra-neural-engine/issues/40)) and its text ([#41](https://github.com/robdhyman/core-ultra-neural-engine/issues/41)) off by up to 31, 141 and 77 levels, and its shadow up to 7.6 levels off over anything painted or under an opacity below 1 ([#46](https://github.com/robdhyman/core-ultra-neural-engine/issues/46)). The first three were fixed before the full dataset was frozen and the fourth before anything was trained on it. The check still sums up a shadow's agreement over paint or under an opacity apart from its agreement on nothing, so that the fourth would show if it came back; its list of what the render loss cannot see said the shadow was wrong there until #48, and no record before `20261201T223851Z` should be quoted for that list.

What a caller must know, from `training_renderer.LIMITS`:

- A gradient in position, size or corner radius comes only from pixels the outline crosses. An element that shares no differing pixel with its target is not pulled toward it.
- A text is pulled toward its target, along its line, only from within about a stroke's width of it.
- A corner radius past half the box's shorter side is drawn as that half and receives no gradient. A border width below zero, or one that already fills the outline, receives none either; a border of no width does.
- A box with a width or height at or below zero draws nothing, and a type size at or below zero draws no text.
- An elevation of zero casts no shadow and receives no gradient: the picture cannot say that a shadow should appear. Above zero a shadow fades in, and is full from one unit of elevation; exactly there the alpha's gradient is one-sided. A blur below zero is drawn as zero.
- A shadow's corner is a little too dark where its blur is under about two pixels, most at a square corner. The blur in pixels is the elevation times the scale the picture is drawn at.
- Text is a little softer than the runtime renderer's, by about a texel of its mask.
- The type weight receives no gradient: it picks one of nine masks.
- Colour channels and opacity are used as given; nothing is clamped or refused, because a training step cannot stop to refuse a prediction.

The full account is [records/milestones/S3.md](records/milestones/S3.md).

## What git keeps

| Location | In git | Holds |
| --- | --- | --- |
| `artifacts/` | No | Weights, datasets, run artifacts and anything else that stays on this machine. |
| `artifacts/**/manifest.json`, `*.manifest.json`, `*.sha256`, `SHA256SUMS` | Yes | The manifests and hashes that describe those artifacts: of each dataset, of the pilot's review gallery, and of each checkpoint. |
| `records/` | Yes | Doctor records, measurement records, training records with their loss logs, evaluation records, reports, pipeline records and milestone records. |
| `configs/` | Yes | Versioned configurations: what was measured, the model size chosen from it, the design the generator draws, the layout families, the dataset configurations, the split rules, the known scenes the training renderer is checked on, the training runs, how a checkpoint is evaluated and the pipelines. |
| `src/core_ultra/assets/` | Yes | The font, with its licence. Recorded in `ASSETS.md`. |

Weight and array files (`*.pt`, `*.safetensors`, `*.npz` and similar) are ignored wherever they land.

## Tests

```bash
uv run pytest
```

The tests run the real commands on the machine at hand; `measure step` is run on a configuration small enough to finish in seconds. The kernel tests ([tests/test_kernel.py](tests/test_kernel.py)) run commands against a real SQLite file and assert on what the kernel then reports, including after the store is closed and reopened. The scene session tests ([tests/test_scene_session.py](tests/test_scene_session.py)) build state in a real kernel and assert on the scene, its validity, the drawn image and hit-test answers; drawn text is judged against Qt's own text-to-path and a drawn shadow against its documented formula, not against the renderer's code. The design tests ([tests/test_design.py](tests/test_design.py)) draw one state in every visual preset and compare the scene with the values DESIGN.md writes, read from its YAML and not through the code that loads the configuration; they also change one value at a time in a copy of either file and assert that `design check` names it. The layout family tests ([tests/test_cli_layout_families.py](tests/test_cli_layout_families.py)) run `data generate` on the families configuration and judge it without the generator: the factor values of each scene are read off its boxes, text fit is measured by Qt's own font metrics, every stress test is judged again from what its own record holds, and all 2 187 combinations of factor values must pass the validators. The data tests ([tests/test_cli_data_generate.py](tests/test_cli_data_generate.py)) run `data generate` on the tiny configuration and judge what it wrote without the generator: each record's state is reached again in a kernel of the test's own from the commands the record lists, its scene is asked of the scene session, its image is drawn again, and ten ways of putting the target or diagnostic metadata into the model inputs must each fail `data check`. The training renderer tests ([tests/test_training_renderer.py](tests/test_training_renderer.py)) call its draw function and nothing else of it, and judge it without it: gradients against finite differences taken by the test, images against the runtime renderer, against cover counted from sample points and, for a shadow, against the stated fall of alpha taken at sample points, and the Apple GPU path against the CPU. The `renderer check` tests ([tests/test_cli_renderer_check.py](tests/test_cli_renderer_check.py)) run the real command and read the record it wrote. The `train` tests ([tests/test_cli_train.py](tests/test_cli_train.py)) generate the tiny dataset, run the real command on it at a size small enough for the CPU, and read what it wrote: the loss log line by line, and the checkpoint, which the test reads back and measures again itself. The structure loss is judged without the network: an output written by the test to say exactly what the targets say must cost nothing in whichever slots it is written, the same scenes listed in another order must cost the same, and one wrong field must raise its own term and no other. The render loss tests ([tests/test_cli_train_render.py](tests/test_cli_train_render.py)) run `train` with a render loss the same way and read both losses and both gradient norms from every line of its log; they judge the render loss on predictions written by the test, against the tiny dataset's true scenes drawn by the training renderer itself; and they read the committed records of the two rounds issue #18 ran on the Apple GPU path, each against what was written down before it ran. `test_report_matches_the_tested_platform` asserts the tested platform above and fails on any other machine on purpose.

The gallery tests ([tests/test_cli_data_gallery.py](tests/test_cli_data_gallery.py)) run `data gallery` on a small dataset in which the validators reject states, and on the pilot. The page is read with the standard library's HTML parser; what each picture should be labelled with and what the coverage summary should count are worked out in the test from the dataset's records; a picture is compared byte for byte with the dataset's file, and a rejected state's picture with the runtime renderer's drawing of the reference layout's scene. They also hold the committed pilot manifest and gallery manifest to what the commands write. The split tests ([tests/test_cli_data_splits.py](tests/test_cli_data_splits.py)) run `data generate` on a small configuration that names split rules and work out, from the rules file and the record files alone, which split each design belongs in and which records are related; they move records between splits in a copy of the manifest and assert that `data check` names each leak; and they hold the committed manifest of the full dataset to the frozen rules. The full dataset is not generated in a test. The generation measurement tests ([tests/test_cli_measure_generation.py](tests/test_cli_measure_generation.py)) run `measure generation` on the tiny configuration and compare its disk figures with a dataset generated in the test and measured with `os.stat`.

The scene export tests ([tests/test_cli_scene_export.py](tests/test_cli_scene_export.py)) run `scene export` on every record of the tiny dataset and judge each SVG by parsing it with the standard library and comparing it with the record's true scene, read from the record's JSON; a refused scene is compared with the scene session refusing the same scene for the same application state; and the numbers `scene compare` reports are computed again from the dataset's own reference images.

The D, Neural Scene tests ([tests/test_scene_session_neural.py](tests/test_scene_session_neural.py)) need a scene model, and no weights are in git, so they make their own: the real `data generate` writes the tiny dataset and the real `train` fits a scene model of 64 dimensions and 2 layers to it on the CPU for 1000 steps from the committed seed, in about 20 seconds. That is the small fixed checkpoint; a second one, after a single step, stands for weights that have learned nothing. The states are the tiny dataset's, reached again through their scripted sessions. Bound elements are compared with the dataset record the generator wrote; drawn text is judged as A, Reference's is, by Qt's own outlines of the same text; a scene is compared number by number with what the scene writer returned, so that nothing differs but the values listed as projected, and the rule that reads the model's output is given numbers written by hand, out of range included, and must hand each one on unchanged; hit targets are judged against a second drawing of the same scene with each shape in a flat colour, at two window sizes and three scales; and one whole run in a process of its own reports its imports, its loaded libraries, the processes it started and what the system charged to any that had ended. The `measure inference` tests ([tests/test_cli_measure_inference.py](tests/test_cli_measure_inference.py)) run the command on such a checkpoint and assert on the record, never on how fast a frame was.

The resume and cap tests ([tests/test_cli_train_resume.py](tests/test_cli_train_resume.py)) interrupt `train` the way a real run is interrupted: the process is killed while it trains. The run is resumed with the command, and its loss log is compared byte for byte with the log of the same configuration run without interruption. A run capped at two seconds must stop there, keep what it had and refuse to be resumed. The smoke tests ([tests/test_cli_smoke.py](tests/test_cli_smoke.py)) run the committed smoke configuration once through `pipeline`, on the Apple GPU path, in about two and a half minutes, and assert on every file it wrote. Each number expected of a report's row is read by the test from the evaluation record or the training record the run wrote, never from `report`; and copies of the records with one file removed or changed must each stop `report`.
