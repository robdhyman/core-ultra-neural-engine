"""`measure inference`: how long D, Neural Scene takes to give one frame on this machine.

    core-ultra measure inference --checkpoint artifacts/checkpoints/<run>

The measurement reaches every application state of a dataset configuration by
running its scripted sessions again, and asks a scene session for each one in
D, Neural Scene with the given checkpoint. It runs in an interpreter of its
own (`core_ultra.inference_case`), ties the result to a doctor record saved
beside it, and records the state of the machine before it starts, as a
training-step measurement does. The record holds no host name, user name or
absolute path.

What is timed:

- **A frame.** `SceneSession.frame(state, conditioning, "D, Neural Scene")`,
  whole, on the CPU, one state at a time: `FRAME_DEFINITION`. Every state is
  asked for once, and then again in each of the configuration's passes, and
  the two are summarised apart: a state's first frame shapes its texts, and
  the runtime renderer keeps a shaped text, so the frame for a state drawn
  before is the cheaper one. The very first frame of the process is given on
  its own. A frame whose scene is refused ends at the refusal and draws
  nothing, so refused frames are summarised apart too, and so are frames for
  a state the scene model could not be asked for.
- **How far values were projected**, by kind, beside the count of scenes
  valid as written: projection has no limit on distance.
- **Loading** the checkpoint into a scene session, once.
- **The phases of a frame**, in passes of their own: `PHASES_DEFINITION`.
- **The forward pass alone** on each device the configuration names, a batch
  of one: `FORWARD_DEFINITION`. The scene session runs the scene model on the
  CPU; this is the measurement that choice rests on.

The states are a dataset configuration's because that is where application
states come from in this repository. When the checkpoint was fitted on that
very configuration the record says so (`states.fitted_on_these_states`): the
time a frame takes does not depend on whether the model has seen the state,
but the count of invalid scenes does.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from core_ultra import apple_gpu_path, doctor, step_measurement

KIND = "inference-measurement"
CONFIG_KIND = "inference-measurement-config"
SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path("configs") / "measure" / "inference-v1.json"
DEFAULT_RECORDS_ROOT = Path("records")
MEASUREMENTS_DIR = Path("measurements") / "inference"
RENDERING_MODE = "D, Neural Scene"
DEVICES = ("cpu", "mps")

FRAME_DEFINITION = (
    "One frame is one call of the scene session in D, Neural Scene for one application state: the state "
    "described as bound elements, the model inputs built (each text measured) and encoded, one forward pass "
    "of the scene model on the CPU for a batch of one, its output read as a scene, values outside their "
    "bounds projected, the scene validated, and the image drawn by the runtime renderer at the "
    "configuration's scale. Wall-clock seconds. `first_time` is each state's first frame in the process, the "
    "process's very first frame left out and given on its own; `again` is the same states asked for again in "
    "the passes after. Frames whose scene was refused draw nothing and are summarised apart, and so are "
    "frames for a state the scene model could not be asked for, which end before a scene is written."
)
PHASES_DEFINITION = (
    "Extra passes over the same states that call the same functions in the same order with the clock read "
    "between them: inputs (bound elements, model inputs, encoding), forward (one pass, batch of one, CPU), "
    "read (the output as scene JSON), validate (projection and scene validation) and draw (the runtime "
    "renderer). They run after the frames, so every state has been drawn before, and "
    "`scenes_are_the_frames` says that what they write for each state is what a frame writes for it, a valid "
    "scene or the same refusal, compared for `scenes_compared` states in a pass of its own with no clock "
    "running. Nothing but a phase's own work lies between two readings of the clock. They are never part "
    "of the frame time, a scene that is refused is not drawn, and a state the scene model cannot be asked "
    "for has no phases."
)
FORWARD_DEFINITION = (
    "The forward pass alone for a batch of one, inputs already on the device, the clock stopped when the "
    "output is back on the CPU, where a scene is read from it, after `warmup_passes` untimed passes on that "
    "device. On the Apple GPU path the device finishes its queued work before the clock starts, and the CPU "
    "fallback is not allowed."
)
PEAK_MEMORY_DEFINITION = (
    "process_peak_footprint_bytes is the lifetime peak of the measuring process's physical footprint as macOS "
    "accounts it (proc_pid_rusage), read after the timed frames and before the phase and forward passes. It "
    "includes the Python interpreter, PyTorch, Qt and the font."
)
NOT_MEASURED = [
    "A frame in a window: the scene session runs without one, and nothing is put on a screen.",
    "States the configuration's scripted sessions do not reach, other viewport sizes and other scales.",
    "The scene model on the Apple GPU path inside the scene session: only its forward pass alone is timed there.",
    "Several frames at once: every frame is a batch of one.",
    "Whether the scenes are right. That is evaluation; this record counts only valid and invalid scenes.",
]

_FIELDS = ("kind", "name", "version", "dataset", "scale", "passes", "phase_passes", "forward_devices", "forward_passes")
_OPTIONAL = ("note", "case_timeout_seconds")

Progress = Callable[[str], None]


class ConfigError(ValueError):
    """The measurement configuration cannot be used. `problems` lists why."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(problems))


def _is_whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_repository_file(stated: Any) -> bool:
    """A path written from the repository root that stays inside it. A record
    holds the path as written, so it may not name a place on this machine."""
    if not isinstance(stated, str) or not stated or Path(stated).is_absolute() or ".." in Path(stated).parts:
        return False
    return (REPO_ROOT / stated).is_file()


def load_config(path: str | Path) -> dict[str, Any]:
    """The measurement configuration in this file. Raises `ConfigError` with
    every problem."""
    try:
        config = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise ConfigError([f"{path} does not exist"]) from None
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ConfigError([f"{path} is not valid JSON: {error}"]) from None
    if not isinstance(config, dict) or config.get("kind") != CONFIG_KIND:
        raise ConfigError([f"{path} is not an inference measurement configuration (kind {CONFIG_KIND!r})"])
    problems = [f"{name} is missing" for name in _FIELDS if name not in config]
    problems += [f"{name} is not a field of an inference measurement configuration" for name in sorted(set(config) - set(_FIELDS) - set(_OPTIONAL))]
    if problems:
        raise ConfigError(problems)
    if not isinstance(config["name"], str) or not config["name"]:
        problems.append("name is not a name")
    if not _is_whole(config["version"]) or config["version"] < 0:
        problems.append("version is not a whole number")
    if not _is_repository_file(config["dataset"]):
        problems.append("dataset is not a dataset configuration's path from the repository root, inside the repository")
    if isinstance(config["scale"], bool) or not isinstance(config["scale"], (int, float)) or not math.isfinite(config["scale"]) or config["scale"] <= 0:
        problems.append("scale is not a number above zero")
    if not _is_whole(config["passes"]) or config["passes"] < 1:
        problems.append("passes is not a whole number above zero")
    for name in ("phase_passes", "forward_passes"):
        if not _is_whole(config[name]) or config[name] < 0:
            problems.append(f"{name} is not a whole number, zero or more")
    devices = config["forward_devices"]
    if not isinstance(devices, list) or len(set(map(str, devices))) != len(devices) or any(device not in DEVICES for device in devices):
        problems.append(f"forward_devices is not a list of different devices among {', '.join(DEVICES)}")
    elif devices and config["forward_passes"] == 0:
        problems.append("forward_passes is zero while forward_devices names a device")
    if problems:
        raise ConfigError(problems)
    return config


def _states(config: dict[str, Any]) -> tuple[Any, list[dict[str, Any]]]:
    """The dataset configuration and its scripted sessions as the case is
    given them. The generator plans the sessions; the case runs them."""
    from core_ultra import design, generator

    try:
        dataset = generator.load_config(REPO_ROOT / config["dataset"])
    except generator.ConfigError as error:
        raise ConfigError([f"dataset, {config['dataset']}, cannot be used: {problem}" for problem in error.problems]) from None
    if (REPO_ROOT / dataset.design_file).resolve() != design.DEFAULT_CONFIG.resolve():
        raise ConfigError([f"dataset, {config['dataset']}, names the design source {dataset.design_file}; a scene session draws {design.DEFAULT_CONFIG.relative_to(REPO_ROOT)}"])
    sessions = []
    for planned in generator.sessions(dataset):
        if planned.viewport is None:
            raise ConfigError([f"dataset, {config['dataset']}, chooses its viewport sizes while it generates; this measurement needs them dealt"])
        content = dataset.content_lengths.get(planned.content_length, dataset.content)
        sessions.append(
            {
                "id": planned.id,
                "script": list(planned.script),
                "seed": planned.seed,
                "viewport": list(planned.viewport),
                "visual_preset": planned.visual_preset,
                "design_condition": dataset.layout.family(planned.layout_family).design_condition.to_json(),
                "content": json.loads(json.dumps(dataclasses.asdict(content))),
            }
        )
    if not sessions:
        raise ConfigError([f"dataset, {config['dataset']}, has no scripted session, so there is no state to ask for"])
    return dataset, sessions


def measure(config: dict[str, Any], checkpoint: str | Path, doctor_report: dict[str, Any], progress: Progress | None = None) -> dict[str, Any]:
    """Time D, Neural Scene with this checkpoint and return the measurement
    record. Raises `ConfigError` when the configuration's dataset cannot be
    used, `training.CheckpointError` when the checkpoint is not the one its
    manifest names, both before anything is timed, and `RuntimeError` when
    the measuring process fails."""
    from core_ultra import training

    say = progress or (lambda message: None)
    checkpoint = Path(checkpoint)
    dataset, sessions = _states(config)
    _, manifest = training.load_checkpoint(checkpoint)
    manifest_data = (checkpoint / training.MANIFEST_NAME).read_bytes()

    case = {
        "checkpoint": str(checkpoint.resolve()),
        "layout": str((REPO_ROOT / dataset.layout_file).resolve()),
        "sessions": sessions,
        **{name: config[name] for name in ("scale", "passes", "phase_passes", "forward_devices", "forward_passes")},
    }
    conditions = step_measurement.conditions()
    say(f"measuring {RENDERING_MODE} with {manifest['run']} on the states of {config['dataset']}")
    result = _run_child(case, config.get("case_timeout_seconds", 900))
    if not result["ok"]:
        raise RuntimeError(f"{result['error']['type']}: {result['error']['message']}")

    samples = result["samples"]
    first_frame, rest = samples[0], samples[1:]

    def summarised(chosen: list[dict[str, Any]]) -> dict[str, Any] | None:
        valid = [sample["seconds"] for sample in chosen if sample["outcome"] == "valid"]
        return {"frames": len(valid), **_summary(valid)} if valid else None

    def seconds_of(outcome: str) -> dict[str, Any] | None:
        chosen = [sample["seconds"] for sample in samples if sample["outcome"] == outcome]
        return _summary(chosen) if chosen else None

    first_time = summarised([sample for sample in rest if sample["pass"] == 0])
    again_samples = [sample for sample in rest if sample["pass"] > 0]
    again = summarised(again_samples)
    by_viewport = {}
    for viewport in sorted({tuple(sample["viewport"]) for sample in again_samples if sample["outcome"] == "valid"}):
        summary = summarised([sample for sample in again_samples if tuple(sample["viewport"]) == viewport])
        del summary["samples"]
        by_viewport[f"{viewport[0]:g} by {viewport[1]:g}"] = summary
    outcomes = {outcome: sum(sample["outcome"] == outcome for sample in samples) for outcome in ("valid", "invalid", "not_asked")}

    phases = None
    if config["phase_passes"]:
        phases = {
            "passes": config["phase_passes"],
            "scenes_compared": result["phase_scenes_compared"],
            "scenes_are_the_frames": result["phase_scenes_are_the_frames"],
            "seconds": {name: {"frames": len(seconds), **({key: value for key, value in _summary(seconds).items() if key != "samples"} if seconds else {})} for name, seconds in result["phase_seconds"].items()},
        }
    forward = []
    for row in result["forward"]:
        if row["ok"]:
            row = {**row, "seconds": _summary(row["seconds"])}
        forward.append(row)

    return {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project": doctor_report["project"],
        "doctor": {
            "environment_id": doctor_report["environment_id"],
            "sha256": hashlib.sha256(doctor.to_json(doctor_report).encode()).hexdigest(),
            # Relative to the records folder.
            "record": _doctor_record_name(doctor_report),
        },
        "command": "core-ultra measure inference --checkpoint <checkpoint folder>",
        "rendering_mode": RENDERING_MODE,
        "config": config,
        "config_sha256": _canonical_sha256(config),
        "checkpoint": {
            "run": manifest["run"],
            "sha256": manifest["checkpoint"]["sha256"],
            "bytes": manifest["checkpoint"]["bytes"],
            "manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
            "parameters": manifest["scene_model"]["parameters"],
            "architecture": manifest["scene_model"]["architecture"],
            "fitted_to": {name: manifest["fitted_to"][name] for name in ("name", "version", "records")},
        },
        "states": {
            "configuration": {"file": config["dataset"], "name": dataset.name, "version": dataset.version, "sha256": dataset.sha256},
            "sessions": len(sessions),
            "states": result["states"],
            "viewports": sorted({tuple(session["viewport"]) for session in sessions}),
            "visual_presets": sorted({session["visual_preset"] for session in sessions}),
            "reached_by": "running the configuration's scripted sessions again on a real kernel; nothing is read from a dataset folder",
            "fitted_on_these_states": manifest["fitted_to"]["configuration"]["sha256"] == dataset.sha256,
        },
        "definitions": {"frame": FRAME_DEFINITION, "phases": PHASES_DEFINITION, "forward_pass": FORWARD_DEFINITION, "peak_memory": PEAK_MEMORY_DEFINITION},
        "not_measured": NOT_MEASURED,
        "conditions": conditions,
        "measured": {
            "device": result["device"],
            "dtype": result["dtype"],
            "torch_threads": result["torch_threads"],
            "scale": config["scale"],
            "passes": config["passes"],
            "generator_modules_loaded": result["generator_modules_loaded"],
            "load_seconds": result["load_seconds"],
            "first_frame": {"seconds": first_frame["seconds"], "valid": first_frame["outcome"] == "valid"},
            "frames": {"asked": len(samples), **outcomes},
            "frame_seconds": {"first_time": first_time, "again": again},
            "frames_per_second_again": 1 / again["median"] if again else None,
            "frame_seconds_again_by_viewport": by_viewport,
            "refused_seconds": seconds_of("invalid"),
            "not_asked_seconds": seconds_of("not_asked"),
            "texts_shaped": result["texts_shaped"],
            "scenes": result["scenes"],
            "memory": result["memory"],
        },
        "phases": phases,
        "forward_pass_by_device": forward,
    }


def save(record: dict[str, Any], doctor_report: dict[str, Any], root: Path) -> dict[str, Any]:
    """Write the doctor record and the measurement record under `root` and
    return their paths and hashes. Records are evidence, so an existing file
    is never overwritten."""
    doctor_path = root / record["doctor"]["record"]
    doctor_digest = doctor.save_record(doctor_report, doctor_path)
    stamp = re.sub(r"[-:]", "", record["created_at"])
    short_id = record["doctor"]["environment_id"].removeprefix("sha256:")[:12]
    path = root / MEASUREMENTS_DIR / f"{stamp}-{record['config']['name']}-v{record['config']['version']}-{short_id}.json"
    data = to_json(record).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as handle:
        handle.write(data)
    return {
        "measurement": {"path": path, "sha256": hashlib.sha256(data).hexdigest()},
        "doctor": {"path": doctor_path, "sha256": doctor_digest},
    }


def to_json(record: dict[str, Any]) -> str:
    return json.dumps(record, indent=2) + "\n"


def to_text(record: dict[str, Any]) -> str:
    checkpoint, states, measured, conditions = record["checkpoint"], record["states"], record["measured"], record["conditions"]
    architecture = checkpoint["architecture"]
    frames, scenes = measured["frames"], measured["scenes"]
    low = {True: "on", False: "off", None: "unknown"}[conditions["low_power_mode"]]
    free = conditions["memory_available_bytes"]
    lines = [
        f"Core Ultra inference measurement  {record['created_at']}",
        f"Environment        {record['doctor']['environment_id']}",
        f"Doctor record      {record['doctor']['record']}",
        f"Rendering mode     {record['rendering_mode']}, through the scene session, without a window",
        f"Checkpoint         {checkpoint['run']}: {checkpoint['parameters'] / 1e6:.2f}M parameters "
        f"(d_model {architecture['d_model']}, {architecture['layers']} layers), fitted to {checkpoint['fitted_to']['name']} version {checkpoint['fitted_to']['version']}",
        f"States             {states['states']} from {states['sessions']} scripted sessions of {states['configuration']['file']}"
        + ("; the checkpoint was fitted on these states" if states["fitted_on_these_states"] else "; the checkpoint was not fitted on this configuration"),
        f"Conditions         power {conditions['power_source'] or 'unknown'}; Low Power Mode {low}; free memory "
        f"{_gib(free)}; swap in use {_gib(conditions['swap_used_bytes'])}",
        f"Measured           {frames['asked']} frames, one state at a time, on the {measured['device']} with {measured['torch_threads']} PyTorch threads, "
        f"at a scale of {measured['scale']:g}: every state once, then {measured['passes']} times again",
        f"Loading            {1000 * measured['load_seconds']:.1f} ms to read the checkpoint into a scene session; "
        f"the first frame of the process {1000 * measured['first_frame']['seconds']:.1f} ms",
    ]

    def frame_line(label: str, summary: dict[str, Any] | None, note: str) -> str:
        if summary is None:
            return f"{label:<18} no scene was valid, so no frame was drawn and no frame time is given"
        return (
            f"{label:<18} median {1000 * summary['median']:.2f} ms, 90th percentile {1000 * summary['p90']:.2f} ms, "
            f"least {1000 * summary['min']:.2f} ms, most {1000 * summary['max']:.2f} ms, over {summary['frames']} valid frames{note}"
        )

    again = measured["frame_seconds"]["again"]
    rate = f" ({measured['frames_per_second_again']:.0f} frames a second)" if again else ""
    lines.append(frame_line("Frame, again", again, rate))
    for viewport, entry in measured["frame_seconds_again_by_viewport"].items():
        lines.append(f"  {viewport:<16} median {1000 * entry['median']:.2f} ms over {entry['frames']} frames")
    lines.append(frame_line("Frame, first time", measured["frame_seconds"]["first_time"], ""))
    lines.append(f"  texts shaped     {measured['texts_shaped']['first_time']} in the first frames, {measured['texts_shaped']['again']} in the frames again")
    if measured["refused_seconds"] is not None:
        lines.append(f"  refused          median {1000 * measured['refused_seconds']['median']:.2f} ms over {frames['invalid']} frames whose scene was invalid; nothing was drawn")
    if measured["not_asked_seconds"] is not None:
        lines.append(f"  not asked        median {1000 * measured['not_asked_seconds']['median']:.2f} ms over {frames['not_asked']} frames the scene model could not be asked for; no scene was written")
    if record["phases"] is not None:
        lines.append(f"Phases             medians, from {record['phases']['passes']} passes of their own, never part of the frame time")
        for name, entry in record["phases"]["seconds"].items():
            lines.append(f"  {name:<16} " + (f"{1000 * entry['median']:.2f} ms over {entry['frames']} frames" if entry["frames"] else "not reached"))
    if record["forward_pass_by_device"]:
        lines.append("Forward pass alone a batch of one, the output back on the CPU")
        for row in record["forward_pass_by_device"]:
            label = {"cpu": "CPU", "mps": "Apple GPU path"}[row["device"]]
            if row["ok"]:
                lines.append(f"  {label:<16} median {1000 * row['seconds']['median']:.2f} ms, 90th percentile {1000 * row['seconds']['p90']:.2f} ms")
            else:
                lines.append(f"  {label:<16} FAILED {row['error']['type']}: {row['error']['message']}")
    lines.append(f"Peak memory        {_gib(measured['memory']['process_peak_footprint_bytes'])} physical footprint of the measuring process")
    lines.append(
        f"Scenes             {scenes['scenes']} asked for: {scenes['valid']} valid ({scenes['valid_as_written']} of them as written, with nothing projected), {scenes['invalid']} invalid"
        + (" (" + ", ".join(f"{code} in {count}" for code, count in scenes["invalid_by_code"].items()) + ")" if scenes["invalid"] else "")
        + f"; {scenes['values_projected']} values projected into their bounds, in {scenes['scenes_with_projected_values']} scenes"
        + (f"; {frames['not_asked']} not asked: the scene model was not built with what those states hold" if frames["not_asked"] else "")
    )
    if scenes["projection_distances"]:
        lines.append(f"Projected by       for each kind of value; projection has no limit on distance")
        for entry in scenes["projection_distances"]:
            lines.append(f"  {entry['kind']}, in {entry['unit']}: {entry['values']} moved, the largest by {entry['largest']:g}, {entry['by_more_than_one_hundredth']} by more than 0.01")
    return "\n".join(lines) + "\n"


def _run_child(case: dict[str, Any], timeout: float) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        result_path = Path(folder) / "result.json"
        try:
            completed = subprocess.run(
                [sys.executable, "-m", "core_ultra.inference_case", str(result_path)],
                input=json.dumps(case),
                capture_output=True,
                text=True,
                env=apple_gpu_path.environment(),
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": {"type": "Timeout", "message": f"no result after {timeout} seconds"}}
        if not result_path.exists():
            last_line = (completed.stderr.strip().splitlines() or [""])[-1]
            return {"ok": False, "error": {"type": "ProcessDied", "message": f"exit status {completed.returncode}: {last_line.replace(str(Path.home()), '~')}".rstrip(": ")}}
        return json.loads(result_path.read_text())


def _summary(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    return {
        "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "p90": ordered[min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)],
        "samples": samples,
    }


def _doctor_record_name(report: dict[str, Any]) -> str:
    return doctor.default_record_path(report).relative_to(DEFAULT_RECORDS_ROOT).as_posix()


def _canonical_sha256(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _gib(count: int | None) -> str:
    return "unknown" if count is None else f"{count / 1024**3:.2f} GiB"


__all__ = ["ConfigError", "DEFAULT_CONFIG", "DEFAULT_RECORDS_ROOT", "load_config", "measure", "save", "to_json", "to_text"]
