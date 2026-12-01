"""The project's single command-line entry point.

`doctor`, `measure step`, `measure generation`, `measure inference`,
`design check`, `design draw`, `data generate`, `data check`, `data gallery`,
`renderer check`, `train`, `evaluate` and `report` exist. `pipeline` (issue
#19) starts those commands in order from one configuration.

`scene export` and `scene compare` (issue #32) write a scene as an editable
SVG and measure that SVG against the runtime renderer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_DEFAULT_SAVE = object()


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    return args.run(args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="core-ultra",
        description="Core Ultra neural engine.",
    )
    verbs = parser.add_subparsers(dest="verb", required=True, metavar="VERB")

    doctor = verbs.add_parser(
        "doctor",
        help="report the machine every later number is tied to",
        description=(
            "Report OS, Python, accelerators, memory, free disk and usable ML "
            "dependencies. Exits 1 when the report lists a problem."
        ),
    )
    doctor.add_argument(
        "--json",
        action="store_true",
        help="print the report as JSON instead of text",
    )
    doctor.add_argument(
        "--save",
        nargs="?",
        const=_DEFAULT_SAVE,
        default=None,
        metavar="PATH",
        help=(
            "also write the report as a JSON record; without PATH it goes to "
            "records/doctor/<time>-<environment id>.json under the current directory"
        ),
    )
    doctor.set_defaults(run=_doctor)

    measure = verbs.add_parser(
        "measure",
        help="measure what this machine can run",
        description="Measurements that later estimates rest on.",
    )
    kinds = measure.add_subparsers(dest="what", required=True, metavar="WHAT")
    step = kinds.add_parser(
        "step",
        help="time a complete training step and read its peak memory",
        description=(
            "Run a complete training step (forward, loss, backward, optimiser update) of a "
            "placeholder scene model at each size, batch size and device in the configuration, "
            "and save the measurement record with the doctor record it is tied to. Takes "
            "minutes. Exits 1 when doctor lists a problem, another measurement is running or no "
            "starting size could be chosen."
        ),
    )
    step.add_argument(
        "--config",
        type=Path,
        default=None,
        metavar="PATH",
        help="measurement configuration (default: configs/measure/training-step-v1.json)",
    )
    step.add_argument(
        "--records",
        type=Path,
        default=None,
        metavar="DIR",
        help="folder the records are written under (default: records)",
    )
    step.add_argument(
        "--json",
        action="store_true",
        help="print the measurement record as JSON instead of text",
    )
    step.set_defaults(run=_measure_step)
    generation = kinds.add_parser(
        "generation",
        help="time `data generate` and read the disk one example uses",
        description=(
            "Run `data generate` on a dataset configuration several times, each as a process of its own "
            "writing into a new folder that is deleted afterwards, and save a measurement record of the "
            "time, the peak memory and the disk use, in all and per example, with the doctor record it "
            "is tied to. The projections it prints for larger datasets are arithmetic, not measurements. "
            "Exits 1 when doctor lists a problem, another measurement is running or the runs do not "
            "write the same dataset, and 2 when the configuration cannot be used, the dataset cannot be "
            "generated or the record already exists."
        ),
    )
    generation.add_argument("--config", type=Path, required=True, metavar="PATH", help="dataset configuration, such as configs/data/pilot-v1.json")
    generation.add_argument("--runs", type=int, default=None, metavar="N", help="how many times the dataset is generated (default: 3)")
    generation.add_argument("--records", type=Path, default=None, metavar="DIR", help="folder the records are written under (default: records)")
    generation.add_argument("--json", action="store_true", help="print the measurement record as JSON instead of text")
    generation.set_defaults(run=_measure_generation)
    inference = kinds.add_parser(
        "inference",
        help="time a frame of D, Neural Scene with a checkpoint",
        description=(
            "Ask a scene session for every application state of a dataset configuration in D, Neural Scene "
            "with the scene model of a checkpoint, in a process of its own, and save a measurement record of "
            "the time a frame takes on the CPU, the phases of a frame, the forward pass alone on each device, "
            "the peak memory and the count of invalid scenes and projected values, with the doctor record it "
            "is tied to. Exits 1 when doctor lists a problem, another measurement is running or the measuring "
            "process fails, and 2 when the configuration or the checkpoint cannot be used or the record "
            "already exists."
        ),
    )
    inference.add_argument("--checkpoint", type=Path, required=True, metavar="DIR", help="checkpoint folder, such as artifacts/checkpoints/<run>")
    inference.add_argument("--config", type=Path, default=None, metavar="PATH", help="measurement configuration (default: configs/measure/inference-v1.json)")
    inference.add_argument("--records", type=Path, default=None, metavar="DIR", help="folder the records are written under (default: records)")
    inference.add_argument("--json", action="store_true", help="print the measurement record as JSON instead of text")
    inference.set_defaults(run=_measure_inference)

    design = verbs.add_parser(
        "design",
        help="check the design source and draw its visual presets",
        description="The design source: DESIGN.md, the generator configuration and the visual presets.",
    )
    actions = design.add_subparsers(dest="what", required=True, metavar="WHAT")
    check = actions.add_parser(
        "check",
        help="fail when DESIGN.md and the generator configuration disagree",
        description=(
            "Compare DESIGN.md with the generator configuration: every token of every visual "
            "preset, every component and the states. Exits 1 and lists each disagreement when "
            "they differ or either file is malformed."
        ),
    )
    check.add_argument("--design-md", type=Path, default=None, metavar="PATH", help="the written design (default: DESIGN.md)")
    check.add_argument(
        "--config", type=Path, default=None, metavar="PATH", help="generator configuration (default: configs/design/v1.json)"
    )
    check.set_defaults(run=_design_check)
    draw = actions.add_parser(
        "draw",
        help="draw one application state in A, Reference in every visual preset",
        description=(
            "Draw the same application state in A, Reference in every visual preset and save one "
            "PNG per preset, a sheet of all of them and a manifest of hashes. Exits 2 when a file "
            "exists with other contents; nothing is overwritten."
        ),
    )
    draw.add_argument(
        "--out", type=Path, default=None, metavar="DIR", help="folder the images are written to (default: records/design/v<version>)"
    )
    draw.add_argument("--scale", type=float, default=2.0, metavar="N", help="pixels per viewport unit (default: 2)")
    draw.set_defaults(run=_design_draw)

    data = verbs.add_parser(
        "data",
        help="generate a dataset, check a written one and build its review gallery",
        description="Datasets: scripted sessions written as traceable dataset records.",
    )
    actions = data.add_subparsers(dest="what", required=True, metavar="WHAT")
    generate = actions.add_parser(
        "generate",
        help="run scripted sessions and write dataset records and a manifest",
        description=(
            "Run the scripted sessions of a dataset configuration against the application kernel, "
            "write the true scene of every state reached as a dataset record with its reference "
            "image, and write a manifest of hashes. A scene the validators reject is not written; "
            "the manifest lists it with every reason, lists what the records do not cover, and "
            "lists the stress-test set, which is written apart and is never a training target. The "
            "same configuration always gives the same bytes. Exits 2 when the configuration cannot "
            "be used, a stress test is not rejected for the reasons it states, or the folder "
            "already holds a different dataset; a dataset is never overwritten."
        ),
    )
    generate.add_argument("--config", type=Path, required=True, metavar="PATH", help="dataset configuration, such as configs/data/tiny-v1.json")
    generate.add_argument(
        "--out", type=Path, default=None, metavar="DIR", help="folder the dataset is written to (default: artifacts/datasets/<name>-v<version>)"
    )
    generate.set_defaults(run=_data_generate)
    verify = actions.add_parser(
        "check",
        help="check a written dataset against its manifest and regenerate it",
        description=(
            "Check a written dataset: every file has the hash its manifest gives, no record's "
            "model inputs hold the target or diagnostic metadata, every target passes every "
            "validator, every stress test is still rejected for the reasons it records, and "
            "generating the dataset again from its own configuration gives the same bytes. "
            "Exits 1 and lists every problem when it does not hold."
        ),
    )
    verify.add_argument("folder", type=Path, metavar="DIR", help="the dataset folder, the one that holds manifest.json")
    verify.set_defaults(run=_data_check)
    gallery = actions.add_parser(
        "gallery",
        help="build the review gallery of a written dataset",
        description=(
            "Build a local page of a written dataset for a person to judge: every reference image, "
            "labelled with its layout family, visual preset, design condition and state; a coverage "
            "summary by layout family, visual preset, density, content length and element state; and, "
            "apart from the records, every state the validators rejected and the stress-test set, each "
            "with its reasons. The page opens from disk and loads nothing from a network. The same "
            "dataset always gives the same bytes. Exits 2 when the folder is not a dataset whose files "
            "are the ones its manifest lists, or the gallery folder already holds a different gallery; "
            "a gallery is never overwritten."
        ),
    )
    gallery.add_argument("folder", type=Path, metavar="DIR", help="the dataset folder, the one that holds manifest.json")
    gallery.add_argument(
        "--out", type=Path, default=None, metavar="DIR", help="folder the gallery is written to (default: artifacts/galleries/<name>-v<version>)"
    )
    gallery.set_defaults(run=_data_gallery)

    scene = verbs.add_parser(
        "scene",
        help="write a scene as an editable SVG and measure the SVG against the runtime renderer",
        description="A stored scene as an editable vector document. The SVG is an export, never what visual results are measured with.",
    )
    actions = scene.add_subparsers(dest="what", required=True, metavar="WHAT")
    export = actions.add_parser(
        "export",
        help="write a dataset record's true scene, or a scene file, as one SVG",
        description=(
            "Write a validated scene as an SVG of separate objects, made to be opened in a design "
            "tool: one group for each scene element, named by its id and nested by parent, with its "
            "shape as a rectangle and its text as text in Inter. The same scene always gives the same "
            "bytes. Exits 1 when the scene is invalid, listing every problem, or holds text that "
            "cannot be written, and 2 when the file holds no scene or the SVG exists with other "
            "contents; nothing is overwritten."
        ),
    )
    export.add_argument("source", type=Path, metavar="PATH", help="a dataset record (its true scene is exported) or a scene file")
    export.add_argument(
        "--out", type=Path, default=None, metavar="FILE", help="the SVG to write (default: the input's name with .svg, in the current folder)"
    )
    export.set_defaults(run=_scene_export)
    compare = actions.add_parser(
        "compare",
        help="measure every exported SVG of a dataset against the runtime renderer's image",
        description=(
            "For every record of a written dataset, export the true scene as SVG, rasterise the SVG "
            "with Qt's SVG module and compare it pixel by pixel with the runtime renderer's image of "
            "the same scene, whole and with every text emptied. Prints the differences overall and by "
            "visual preset. Exits 2 when the folder is not a dataset whose every record can be "
            "exported, or the record exists with other contents."
        ),
    )
    compare.add_argument("folder", type=Path, metavar="DIR", help="the dataset folder, the one that holds manifest.json")
    compare.add_argument("--out", type=Path, default=None, metavar="FILE", help="also write the comparison as a JSON record")
    compare.add_argument("--json", action="store_true", help="print the comparison as JSON instead of text")
    compare.set_defaults(run=_scene_compare)

    renderer = verbs.add_parser(
        "renderer",
        help="check the training renderer and write its support matrix",
        description="The training renderer: the PyTorch renderer a render loss is taken through.",
    )
    actions = renderer.add_subparsers(dest="what", required=True, metavar="WHAT")
    renderer_check = actions.add_parser(
        "check",
        help="verify the training renderer's gradients and write the support matrix",
        description=(
            "Draw the known scenes of a check configuration with the training renderer and verify it: "
            "gradients against finite differences on the CPU in 64-bit floats; forward and backward, "
            "separately, on the Apple GPU path in 32-bit floats against the CPU, with unsupported "
            "operations and CPU fallbacks listed; a moving element lowering the render loss; zero "
            "gradients told apart from a disconnected computation; and the difference from the runtime "
            "renderer on the same scenes. Saves the record, which holds the support matrix, with the "
            "doctor record it is tied to. Exits 1 when a check fails or a cell of a drawn primitive is "
            "not verified, and 2 when the configuration cannot be used or the record exists."
        ),
    )
    renderer_check.add_argument(
        "--config", type=Path, default=None, metavar="PATH", help="check configuration (default: configs/renderer/check-v5.json)"
    )
    renderer_check.add_argument("--records", type=Path, default=None, metavar="DIR", help="folder the records are written under (default: records)")
    renderer_check.add_argument("--json", action="store_true", help="print the record as JSON instead of text")
    renderer_check.set_defaults(run=_renderer_check)

    train = verbs.add_parser(
        "train",
        help="train the scene model on a written dataset and save the loss log and a checkpoint",
        description=(
            "Start the scene model from new weights at the size its configuration gives, train it on "
            "every record of a written dataset, and save the evidence: "
            "a loss log with one line for each step (step, loss, gradient norm, each term), a checkpoint "
            "with a manifest of its hash, and a record that holds what the checkpoint measured when it "
            "was read back from disk, with the time of a step and the peak memory. A configuration with "
            "the structure loss alone draws no image. One that also gives a render loss trains on both, "
            "through the training renderer, and only when the `renderer check` record it names passed "
            "for the renderer as it is; each loss and its gradient norm are then logged apart. Exits 1 "
            "when the reloaded checkpoint's loss is above what the configuration allows, and 2 when the "
            "configuration, the dataset or the renderer check cannot be used or the run's files exist; "
            "nothing is overwritten."
        ),
    )
    train.add_argument("--config", type=Path, default=None, metavar="PATH", help="training configuration (default: configs/train/tiny-fit-v1.json)")
    train.add_argument(
        "--data", type=Path, default=None, metavar="DIR", help="the dataset folder, the one that holds manifest.json (default: where `data generate` writes the configuration's dataset)"
    )
    train.add_argument("--records", type=Path, default=None, metavar="DIR", help="folder the records are written under (default: records)")
    train.add_argument("--checkpoints", type=Path, default=None, metavar="DIR", help="folder the checkpoint is written under (default: artifacts/checkpoints)")
    train.add_argument(
        "--resume",
        type=Path,
        default=None,
        metavar="DIR",
        help="continue an interrupted run from the resume state in its checkpoint folder, under the same configuration and dataset; never a way to start another run from saved weights",
    )
    train.add_argument("--json", action="store_true", help="print the record as JSON instead of text")
    train.set_defaults(run=_train)

    evaluate = verbs.add_parser(
        "evaluate",
        help="measure a checkpoint on a split of a written dataset, with a random-weights ablation",
        description=(
            "Reach every dataset record of a split again by running its scripted sessions on a kernel, ask a "
            "scene session for each state in D, Neural Scene with the checkpoint's scene model, and hold what "
            "comes back against the record's true scene: scene validity, visual fidelity measured with the "
            "runtime renderer, structural accuracy, text preservation and clipping, agreement between controls "
            "and hit targets, alignment and repetition error, and inference latency, for all the records and "
            "for each layout family, visual preset, density, content length and state. The same records are "
            "asked of a scene model with random weights. Saves the record, a synthetic-domain result, with the "
            "doctor record it is tied to. Exits 2 when the configuration, the checkpoint, the dataset or the "
            "split cannot be used or the record already exists."
        ),
    )
    evaluate.add_argument("--checkpoint", type=Path, required=True, metavar="DIR", help="checkpoint folder, such as artifacts/checkpoints/<run>")
    evaluate.add_argument("--data", type=Path, required=True, metavar="DIR", help="the dataset folder, the one that holds manifest.json")
    evaluate.add_argument("--split", default=None, metavar="NAME", help="the split to measure on, such as held-out-families; left out only for a dataset without splits")
    evaluate.add_argument("--config", type=Path, default=None, metavar="PATH", help="evaluation configuration (default: configs/evaluate/v1.json)")
    evaluate.add_argument("--records", type=Path, default=None, metavar="DIR", help="folder the records are written under (default: records)")
    evaluate.add_argument("--json", action="store_true", help="print the record as JSON instead of text")
    evaluate.set_defaults(run=_evaluate)

    report = verbs.add_parser(
        "report",
        help="lay the arms' rows side by side, from evaluation records on disk",
        description=(
            "Build one row for each evaluation record given: the arm its checkpoint was trained in, what that "
            "training run cost and what `evaluate` measured, with the random-weights ablation and the breakdowns. "
            "Nothing is measured and no model is loaded. A record is used only when it leads back, hash by hash, to "
            "its doctor record, its checkpoint's manifest, its training record and that run's loss log; both arms "
            "must be there for every dataset and split. Saves the report as a JSON record and a Markdown page. "
            "Nothing is claimed from the rows. Exits 2 when a file given cannot be used or the report already exists."
        ),
    )
    report.add_argument("--evaluations", type=Path, required=True, nargs="+", metavar="PATH", help="evaluation records, such as records/evaluations/<record>.json, of both arms")
    report.add_argument("--records", type=Path, default=None, metavar="DIR", help="folder the doctor and training records are read under (default: records)")
    report.add_argument("--checkpoints", type=Path, default=None, metavar="DIR", help="folder the checkpoints' manifests are read under (default: artifacts/checkpoints)")
    report.add_argument("--out", type=Path, default=None, metavar="DIR", help="folder the report is written to (default: <records>/reports)")
    report.add_argument("--json", action="store_true", help="print the report as JSON instead of text")
    report.set_defaults(run=_report)

    pipeline = verbs.add_parser(
        "pipeline",
        help="start the commands from data to report in order, from one configuration",
        description=(
            "Start, each as a process of its own and in this order: `data generate`, `train` for the structure-only "
            "arm, `train` for the structure-plus-render arm, `evaluate` for each checkpoint and `report`, with the "
            "configurations a pipeline configuration names. Saves a record of every command as it was run, its exit "
            "code and time and the files it wrote, with the doctor record it is tied to. A stage that does not exit "
            "with 0 is the last. Exits 1 when a stage failed and 2 when the configuration cannot be used or the "
            "record already exists."
        ),
    )
    pipeline.add_argument("--config", type=Path, required=True, metavar="PATH", help="pipeline configuration, such as configs/pipeline/smoke-v2.json")
    pipeline.add_argument("--records", type=Path, default=None, metavar="DIR", help="folder the records are written under (default: records)")
    pipeline.add_argument("--artifacts", type=Path, default=None, metavar="DIR", help="folder the dataset and the checkpoints are written under (default: artifacts)")
    pipeline.add_argument("--plan", action="store_true", help="print the commands as JSON and start nothing")
    pipeline.add_argument("--json", action="store_true", help="print the record as JSON instead of text")
    pipeline.set_defaults(run=_pipeline)
    return parser


def _doctor(args: argparse.Namespace) -> int:
    from core_ultra import doctor

    report = doctor.collect_report()
    sys.stdout.write(doctor.to_json(report) if args.json else doctor.to_text(report))

    if args.save is not None:
        path = (
            doctor.default_record_path(report)
            if args.save is _DEFAULT_SAVE
            else Path(args.save)
        )
        try:
            digest = doctor.save_record(report, path)
        except FileExistsError:
            print(f"core-ultra: {path} already exists; records are never overwritten", file=sys.stderr)
            return 2
        # With --json, stdout stays a single JSON document.
        notice = sys.stderr if args.json else sys.stdout
        print(f"Saved record       {path}", file=notice)
        print(f"Record SHA-256     {digest}", file=notice)
        print(f"Environment        {report['environment_id']}", file=notice)

    return 1 if report["problems"] else 0


def _measure_step(args: argparse.Namespace) -> int:
    from core_ultra import doctor, step_measurement

    try:
        config = step_measurement.load_config(args.config or step_measurement.DEFAULT_CONFIG)
    except step_measurement.ConfigError as error:
        print(f"core-ultra: {error}", file=sys.stderr)
        return 2

    running = step_measurement.other_measurements()
    if running:
        print(
            "core-ultra: nothing was measured, because another measurement is running "
            f"(process {', '.join(map(str, running))}); overlapping measurements slow each other",
            file=sys.stderr,
        )
        return 1

    report = doctor.collect_report()
    if report["problems"]:
        print("core-ultra: nothing was measured, because doctor lists a problem:", file=sys.stderr)
        for problem in report["problems"]:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    record = step_measurement.measure(
        config, report, progress=lambda message: print(message, file=sys.stderr, flush=True)
    )
    root = args.records or step_measurement.DEFAULT_RECORDS_ROOT
    try:
        saved = step_measurement.save(record, report, root)
    except FileExistsError as error:
        print(f"core-ultra: {error.filename} already exists; records are never overwritten", file=sys.stderr)
        return 2

    sys.stdout.write(
        step_measurement.to_json(record) if args.json else step_measurement.to_text(record)
    )
    # With --json, stdout stays a single JSON document.
    notice = sys.stderr if args.json else sys.stdout
    print(file=notice)
    print(f"Saved record       {saved['measurement']['path']}", file=notice)
    print(f"Record SHA-256     {saved['measurement']['sha256']}", file=notice)
    print(f"Doctor record      {saved['doctor']['path']}", file=notice)
    print(f"Doctor SHA-256     {saved['doctor']['sha256']}", file=notice)
    return 0 if record["selection"]["chosen"] else 1


def _measure_generation(args: argparse.Namespace) -> int:
    from core_ultra import doctor, generation_measurement, generator, step_measurement

    runs = generation_measurement.DEFAULT_RUNS if args.runs is None else args.runs
    if runs < 1:
        print("core-ultra: --runs is not a whole number above zero", file=sys.stderr)
        return 2
    try:
        generator.load_config(args.config)
    except generator.ConfigError as error:
        print(f"core-ultra: the dataset configuration cannot be used ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2

    running = step_measurement.other_measurements()
    if running:
        print(
            "core-ultra: nothing was measured, because another measurement is running "
            f"(process {', '.join(map(str, running))}); overlapping measurements slow each other",
            file=sys.stderr,
        )
        return 1
    report = doctor.collect_report()
    if report["problems"]:
        print("core-ultra: nothing was measured, because doctor lists a problem:", file=sys.stderr)
        for problem in report["problems"]:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    try:
        record = generation_measurement.measure(
            args.config, report, runs, progress=lambda message: print(message, file=sys.stderr, flush=True)
        )
    except (generator.ConfigError, RuntimeError) as error:
        print(f"core-ultra: nothing was measured, because the dataset could not be generated: {error}", file=sys.stderr)
        return 2
    root = args.records or generation_measurement.DEFAULT_RECORDS_ROOT
    try:
        saved = generation_measurement.save(record, report, root)
    except FileExistsError as error:
        print(f"core-ultra: {error.filename} already exists; records are never overwritten", file=sys.stderr)
        return 2

    sys.stdout.write(generation_measurement.to_json(record) if args.json else generation_measurement.to_text(record))
    # With --json, stdout stays a single JSON document.
    notice = sys.stderr if args.json else sys.stdout
    print(file=notice)
    print(f"Saved record       {saved['measurement']['path']}", file=notice)
    print(f"Record SHA-256     {saved['measurement']['sha256']}", file=notice)
    print(f"Doctor record      {saved['doctor']['path']}", file=notice)
    print(f"Doctor SHA-256     {saved['doctor']['sha256']}", file=notice)
    return 0 if record["runs_wrote_the_same_manifest"] else 1


def _measure_inference(args: argparse.Namespace) -> int:
    from core_ultra import doctor, inference_measurement, step_measurement, training

    def unusable(error: inference_measurement.ConfigError) -> int:
        print(f"core-ultra: the measurement configuration cannot be used ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2

    def no_checkpoint(error: training.CheckpointError) -> int:
        print(f"core-ultra: nothing was measured, because the checkpoint cannot be used: {error}", file=sys.stderr)
        return 2

    try:
        config = inference_measurement.load_config(args.config or inference_measurement.DEFAULT_CONFIG)
        # Before doctor and anything else: weights that are not their manifest's stop here.
        training.load_checkpoint(args.checkpoint)
    except inference_measurement.ConfigError as error:
        return unusable(error)
    except training.CheckpointError as error:
        return no_checkpoint(error)

    running = step_measurement.other_measurements()
    if running:
        print(
            "core-ultra: nothing was measured, because another measurement is running "
            f"(process {', '.join(map(str, running))}); overlapping measurements slow each other",
            file=sys.stderr,
        )
        return 1
    report = doctor.collect_report()
    if report["problems"]:
        print("core-ultra: nothing was measured, because doctor lists a problem:", file=sys.stderr)
        for problem in report["problems"]:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    try:
        record = inference_measurement.measure(config, args.checkpoint, report, progress=lambda message: print(message, file=sys.stderr, flush=True))
    except inference_measurement.ConfigError as error:
        return unusable(error)
    except training.CheckpointError as error:
        return no_checkpoint(error)
    except RuntimeError as error:
        print(f"core-ultra: nothing was measured, because the measuring process failed: {error}", file=sys.stderr)
        return 1
    root = args.records or inference_measurement.DEFAULT_RECORDS_ROOT
    try:
        saved = inference_measurement.save(record, report, root)
    except FileExistsError as error:
        print(f"core-ultra: {error.filename} already exists; records are never overwritten", file=sys.stderr)
        return 2

    sys.stdout.write(inference_measurement.to_json(record) if args.json else inference_measurement.to_text(record))
    # With --json, stdout stays a single JSON document.
    notice = sys.stderr if args.json else sys.stdout
    print(file=notice)
    print(f"Saved record       {saved['measurement']['path']}", file=notice)
    print(f"Record SHA-256     {saved['measurement']['sha256']}", file=notice)
    print(f"Doctor record      {saved['doctor']['path']}", file=notice)
    print(f"Doctor SHA-256     {saved['doctor']['sha256']}", file=notice)
    return 0


def _design_check(args: argparse.Namespace) -> int:
    from core_ultra import design

    problems = design.check(args.design_md, args.config)
    if problems:
        print(f"core-ultra: DESIGN.md and the generator configuration do not agree ({len(problems)}):", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print(f"DESIGN.md and the generator configuration agree: {design.summary(args.config)}.")
    return 0


def _design_draw(args: argparse.Namespace) -> int:
    from core_ultra import design, preset_sheet

    try:
        version = design.load().version
    except design.DesignError as error:
        print(f"core-ultra: the generator configuration cannot be used: {error}", file=sys.stderr)
        return 2
    out = args.out or Path("records") / "design" / f"v{version}"
    try:
        manifest = preset_sheet.write(out, args.scale)
    except FileExistsError as error:
        print(f"core-ultra: {error} already exists with other contents; nothing was written", file=sys.stderr)
        return 2
    for image in manifest["images"]:
        print(f"{image['visual_preset']:<16} {out / image['file']}  {image['sha256']}")
    print(f"{'every preset':<16} {out / manifest['sheet']['file']}  {manifest['sheet']['sha256']}")
    print(f"{'manifest':<16} {out / preset_sheet.MANIFEST_NAME}")
    return 0


def _data_generate(args: argparse.Namespace) -> int:
    import hashlib

    from core_ultra import generator

    try:
        config = generator.load_config(args.config)
        out = args.out or generator.default_out(config)
        manifest = generator.write(config, out)
    except generator.ConfigError as error:
        print(f"core-ultra: the dataset configuration cannot be used ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2
    except generator.DatasetDiffers as error:
        print(f"core-ultra: {error}; nothing was written", file=sys.stderr)
        return 2

    counts = manifest["counts"]
    manifest_path = out / generator.MANIFEST_NAME
    print(f"Dataset            {config.name} version {config.version}, seed {config.seed}")
    print(f"Scripted sessions  {counts['sessions']}")
    print(f"Records            {counts['records']} ({counts['application_states']} application states)")
    for name, count in counts["by_visual_preset"].items():
        print(f"  {name:<16} {count}")
    for name, count in counts["by_layout_family"].items():
        print(f"  {name:<22} {count}")
    print(f"Rejected           {counts['rejected']}")
    for rejection in manifest["rejected"]:
        codes = ", ".join(sorted({problem["code"] for problem in rejection["problems"]}))
        print(f"  {rejection['id']:<16} {codes}")
    if counts["sessions_refused"]:
        print(f"Sessions not run   {counts['sessions_refused']} (no viewport size fits)")
        for session in manifest["sessions_refused"]:
            print(f"  {session['id']:<16} {session['layout_family']}, {session['visual_preset']}")
    print(f"Coverage gaps      {counts['coverage_gaps']}")
    for gap in manifest["coverage"]["gaps"]:
        print(f"  {gap['detail']}")
    print(f"Stress-test set    {counts['stress_tests']} (rejected by the validators; never a training target)")
    for case in manifest["stress_tests"]["records"]:
        print(f"  {case['id']:<34} {', '.join(case['codes'])}")
    if "splits" in manifest:
        from core_ultra import splits

        sys.stdout.write(splits.to_text(manifest["splits"]))
    print(f"Written to         {out}")
    print(f"Manifest           {manifest_path}")
    print(f"Manifest SHA-256   {hashlib.sha256(manifest_path.read_bytes()).hexdigest()}")
    return 0


def _data_check(args: argparse.Namespace) -> int:
    from core_ultra import generator

    problems = generator.check(args.folder)
    if problems:
        print(f"core-ultra: {args.folder} is not the dataset its manifest describes ({len(problems)}):", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print(f"{args.folder} is the dataset its manifest describes, and generating it again gives the same bytes.")
    return 0


def _data_gallery(args: argparse.Namespace) -> int:
    import hashlib

    from core_ultra import gallery

    try:
        dataset = gallery.load(args.folder)
        out = args.out or gallery.default_out(dataset)
        manifest = gallery.write(dataset, out)
    except gallery.SourceError as error:
        print(f"core-ultra: {args.folder} is not a dataset a gallery can be built from ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems[:10]:
            print(f"  - {problem}", file=sys.stderr)
        if len(error.problems) > 10:
            print(f"  - and {len(error.problems) - 10} more; `data check` lists every one", file=sys.stderr)
        return 2
    except gallery.GalleryDiffers as error:
        print(f"core-ultra: {error}; nothing was written", file=sys.stderr)
        return 2

    sys.stdout.write(gallery.to_text(manifest))
    manifest_path = out / gallery.MANIFEST_NAME
    print(f"Written to         {out}")
    print(f"Open               {out / gallery.PAGE_NAME}")
    print(f"Manifest           {manifest_path}")
    print(f"Manifest SHA-256   {hashlib.sha256(manifest_path.read_bytes()).hexdigest()}")
    return 0


def _scene_export(args: argparse.Namespace) -> int:
    import hashlib

    from core_ultra import scene_export
    from core_ultra.scene import SceneInvalid
    from core_ultra.typography import TextNotDrawable

    out = args.out or Path(f"{args.source.stem}.svg")
    try:
        scene, source = scene_export.load(args.source)
        data = scene_export.to_svg(scene).encode("utf-8")
    except scene_export.SourceError as error:
        print(f"core-ultra: {error}", file=sys.stderr)
        return 2
    except SceneInvalid as refused:
        print(f"core-ultra: the scene in {args.source} is invalid and was not exported ({len(refused.problems)}):", file=sys.stderr)
        for problem in refused.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    except (TextNotDrawable, scene_export.NotExportable) as refused:
        print(f"core-ultra: the scene in {args.source} was not exported: {refused}", file=sys.stderr)
        return 1
    if not _write_once(out, data):
        return 2
    print(f"Scene              {args.source} ({source})")
    print(f"Elements           {len(scene.elements)} ({len(scene.bound_elements)} bound, {len(scene.structural_elements)} structural)")
    print(f"Written to         {out}")
    print(f"SVG SHA-256        {hashlib.sha256(data).hexdigest()}")
    return 0


def _scene_compare(args: argparse.Namespace) -> int:
    from core_ultra import scene_export_comparison
    from core_ultra.scene_export import SourceError

    try:
        record = scene_export_comparison.measure(args.folder)
    except SourceError as error:
        print(f"core-ultra: {error}", file=sys.stderr)
        return 2
    if args.out is not None and not _write_once(args.out, scene_export_comparison.to_json(record).encode("utf-8")):
        return 2
    sys.stdout.write(scene_export_comparison.to_json(record) if args.json else scene_export_comparison.to_text(record))
    if args.out is not None:
        # With --json, stdout stays a single JSON document.
        print(f"Saved record       {args.out}", file=sys.stderr if args.json else sys.stdout)
    return 0


def _renderer_check(args: argparse.Namespace) -> int:
    from core_ultra import doctor, renderer_check

    try:
        config = renderer_check.load_config(args.config or renderer_check.DEFAULT_CONFIG)
    except renderer_check.ConfigError as error:
        print(f"core-ultra: the check configuration cannot be used ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2

    report = doctor.collect_report()
    record = renderer_check.check(config, report, progress=lambda message: print(message, file=sys.stderr, flush=True))
    try:
        saved = renderer_check.save(record, report, args.records or renderer_check.DEFAULT_RECORDS_ROOT)
    except FileExistsError as error:
        print(f"core-ultra: {error.filename} already exists; records are never overwritten", file=sys.stderr)
        return 2

    sys.stdout.write(renderer_check.to_json(record) if args.json else renderer_check.to_text(record))
    # With --json, stdout stays a single JSON document.
    notice = sys.stderr if args.json else sys.stdout
    print(file=notice)
    print(f"Saved record       {saved['check']['path']}", file=notice)
    print(f"Record SHA-256     {saved['check']['sha256']}", file=notice)
    print(f"Doctor record      {saved['doctor']['path']}", file=notice)
    print(f"Doctor SHA-256     {saved['doctor']['sha256']}", file=notice)
    return 0 if record["passed"] else 1


def _train(args: argparse.Namespace) -> int:
    from core_ultra import doctor, training

    try:
        config = training.load_config(args.config or training.DEFAULT_CONFIG)
    except training.ConfigError as error:
        print(f"core-ultra: the training configuration cannot be used ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2
    try:
        folder = args.data or training.default_dataset_folder(config)
    except ValueError as error:
        print(f"core-ultra: the dataset configuration the training configuration names cannot be used: {error}", file=sys.stderr)
        return 2
    try:
        dataset = training.load_dataset(folder, config)
    except training.DatasetError as error:
        print(f"core-ultra: {folder} cannot be trained on ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems[:10]:
            print(f"  - {problem}", file=sys.stderr)
        if len(error.problems) > 10:
            print(f"  - and {len(error.problems) - 10} more", file=sys.stderr)
        return 2

    report = doctor.collect_report()
    if config.raw["device"] == "mps" and not report["accelerators"]["mps"]["usable"]:
        print("core-ultra: nothing was trained, because the configuration names the Apple GPU path and doctor reports it unusable", file=sys.stderr)
        return 2
    try:
        record = training.run(
            config,
            dataset,
            report,
            args.records or training.DEFAULT_RECORDS_ROOT,
            args.checkpoints or training.DEFAULT_CHECKPOINTS_ROOT,
            progress=lambda message: print(message, file=sys.stderr, flush=True),
            resume=args.resume,
        )
    except FileExistsError as error:
        print(f"core-ultra: {error.filename} already exists; nothing was trained and nothing is overwritten", file=sys.stderr)
        return 2
    except training.ResumeError as error:
        print(f"core-ultra: nothing was trained, because the run cannot be resumed ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2
    except training.RenderError as error:
        print(f"core-ultra: nothing was trained, because the render loss cannot be used ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2
    except FloatingPointError as error:
        print(f"core-ultra: training stopped, and nothing was saved: {error}", file=sys.stderr)
        return 1

    sys.stdout.write(training.to_json(record) if args.json else training.to_text(record))
    # With --json, stdout stays a single JSON document.
    notice = sys.stderr if args.json else sys.stdout
    saved = record["saved"]
    print(file=notice)
    print(f"Saved record       {saved['record']['path']}", file=notice)
    print(f"Record SHA-256     {saved['record']['sha256']}", file=notice)
    print(f"Loss log           {saved['loss_log']['path']}", file=notice)
    print(f"Loss log SHA-256   {saved['loss_log']['sha256']}", file=notice)
    print(f"Checkpoint         {saved['checkpoint']['path']}", file=notice)
    print(f"Checkpoint SHA-256 {saved['checkpoint']['sha256']}", file=notice)
    print(f"Its manifest       {saved['checkpoint_manifest']['path']}", file=notice)
    print(f"Doctor record      {saved['doctor']['path']}", file=notice)
    print(f"Doctor SHA-256     {saved['doctor']['sha256']}", file=notice)
    if record["stopped"] is not None:
        print(f"core-ultra: the run stopped at a cap after step {record['stopped']['after_step']} of {record['steps']} ({record['stopped']['by']}); what it had is saved", file=sys.stderr)
    return 0 if record["passed"] and record["completed"] else 1


def _evaluate(args: argparse.Namespace) -> int:
    from core_ultra import doctor, evaluation, training

    try:
        config = evaluation.load_config(args.config or evaluation.DEFAULT_CONFIG)
    except evaluation.ConfigError as error:
        print(f"core-ultra: the evaluation configuration cannot be used ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2

    def no_source(error: evaluation.SourceError) -> int:
        print(f"core-ultra: nothing was evaluated, because {args.data} cannot be evaluated on ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems[:10]:
            print(f"  - {problem}", file=sys.stderr)
        if len(error.problems) > 10:
            print(f"  - and {len(error.problems) - 10} more", file=sys.stderr)
        return 2

    try:
        # Before anything is read as a tensor: weights that are not their manifest's stop here.
        training.load_checkpoint(args.checkpoint)
        source = evaluation.load_source(args.data, args.split)
        report = doctor.collect_report()
        record = evaluation.evaluate(config, args.checkpoint, source, report, progress=lambda message: print(message, file=sys.stderr, flush=True))
    except training.CheckpointError as error:
        print(f"core-ultra: nothing was evaluated, because the checkpoint cannot be used: {error}", file=sys.stderr)
        return 2
    except evaluation.SourceError as error:
        return no_source(error)
    try:
        saved = evaluation.save(record, report, args.records or evaluation.DEFAULT_RECORDS_ROOT)
    except FileExistsError as error:
        print(f"core-ultra: {error.filename} already exists; records are never overwritten", file=sys.stderr)
        return 2

    sys.stdout.write(evaluation.to_json(record) if args.json else evaluation.to_text(record))
    # With --json, stdout stays a single JSON document.
    notice = sys.stderr if args.json else sys.stdout
    print(file=notice)
    print(f"Saved record       {saved['evaluation']['path']}", file=notice)
    print(f"Record SHA-256     {saved['evaluation']['sha256']}", file=notice)
    print(f"Doctor record      {saved['doctor']['path']}", file=notice)
    print(f"Doctor SHA-256     {saved['doctor']['sha256']}", file=notice)
    return 0


def _report(args: argparse.Namespace) -> int:
    from core_ultra import report

    records = args.records or report.DEFAULT_RECORDS_ROOT
    try:
        record = report.build(args.evaluations, records, args.checkpoints or report.DEFAULT_CHECKPOINTS_ROOT)
    except report.SourceError as error:
        print(f"core-ultra: no report was written, because the evaluations given cannot be used ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2
    try:
        saved = report.save(record, args.out or records / report.REPORTS_DIR)
    except FileExistsError as error:
        print(f"core-ultra: {error.filename} already exists; records are never overwritten", file=sys.stderr)
        return 2

    sys.stdout.write(report.to_json(record) if args.json else report.to_text(record))
    # With --json, stdout stays a single JSON document.
    notice = sys.stderr if args.json else sys.stdout
    print(file=notice)
    print(f"Saved record       {saved['record']['path']}", file=notice)
    print(f"Record SHA-256     {saved['record']['sha256']}", file=notice)
    print(f"Page               {saved['page']['path']}", file=notice)
    print(f"Page SHA-256       {saved['page']['sha256']}", file=notice)
    return 0


def _pipeline(args: argparse.Namespace) -> int:
    import json

    from core_ultra import doctor, pipeline

    try:
        config = pipeline.load_config(args.config)
    except pipeline.ConfigError as error:
        print(f"core-ultra: the pipeline configuration cannot be used ({len(error.problems)}):", file=sys.stderr)
        for problem in error.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2
    records = args.records or pipeline.DEFAULT_RECORDS_ROOT
    artifacts = args.artifacts or pipeline.DEFAULT_ARTIFACTS_ROOT
    if args.plan:
        print(json.dumps(pipeline.plan(config, records, artifacts), ensure_ascii=False, indent=2))
        return 0

    report = doctor.collect_report()
    record = pipeline.run(config, report, records, artifacts, progress=lambda message: print(message, file=sys.stderr, flush=True))
    try:
        saved = pipeline.save(record, report, records)
    except FileExistsError as error:
        print(f"core-ultra: {error.filename} already exists; records are never overwritten", file=sys.stderr)
        return 2

    sys.stdout.write(pipeline.to_json(record) if args.json else pipeline.to_text(record))
    # With --json, stdout stays a single JSON document.
    notice = sys.stderr if args.json else sys.stdout
    print(file=notice)
    print(f"Saved record       {saved['pipeline']['path']}", file=notice)
    print(f"Record SHA-256     {saved['pipeline']['sha256']}", file=notice)
    print(f"Doctor record      {saved['doctor']['path']}", file=notice)
    print(f"Doctor SHA-256     {saved['doctor']['sha256']}", file=notice)
    return 0 if record["completed"] else 1


def _write_once(path: Path, data: bytes) -> bool:
    """Write the file, or leave an identical one alone. False, with the reason
    printed, when it exists with other contents or cannot be written."""
    try:
        if path.exists():
            if path.read_bytes() == data:
                return True
            print(f"core-ultra: {path} already exists with other contents; nothing was written", file=sys.stderr)
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    except OSError as error:
        print(f"core-ultra: {path} cannot be written: {error.strerror or error}", file=sys.stderr)
        return False
    return True
