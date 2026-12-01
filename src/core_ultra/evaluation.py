"""`evaluate`: measure a checkpoint on a split of a written dataset.

    core-ultra evaluate --checkpoint artifacts/checkpoints/<run> --data artifacts/datasets/full-v1 --split held-out-families

Every dataset record of the split is reached again and asked of a scene
session in D, Neural Scene with the checkpoint's scene model, and what comes
back is held against what the record says is true. The result is one record,
`records/evaluations/<time>-<configuration>-<split>-<environment>.json`, tied
to a doctor record saved beside it.

Who judges. Nothing here asks the scene model how sure it is, and no metric
is the model's word about itself. What is expected comes from three places:

- **the kernel**: each scripted session of the split is run again on a real
  kernel, and its moments are the application states;
- **the adapter**: the bound elements of each state, held to the ones the
  record stores, and refused when they differ;
- **the generator's declared contract**: the record's true scene, which passed
  every validator, drawn again here by the runtime renderer and held to the
  hash of the reference image the manifest names.

A dataset whose files are not the ones its manifest names, whose sessions do
not reach its records again, or whose true scenes no longer draw to its
reference images is refused before anything is reported.

What is reported, for all the records and then for each value of each
dimension (`DIMENSIONS`): `DEFINITIONS` says how each is taken.

| Metric | From |
| --- | --- |
| scene validity | the scene session: valid, valid as written, invalid by code, not asked, and how far values were projected |
| visual fidelity | the runtime renderer's image of the written scene against its image of the true scene |
| structural accuracy | the scene model's output against the record's target: the structure loss, the choices that are right, the numeric errors with the largest |
| text preservation and clipping | the application's texts in the drawn scene, and the text-fit validator on it |
| controls and hit targets | the hit-target validator on the drawn scene: what a pointer hits where an element is drawn |
| alignment and repetition error | lines and repeats the true scene has, measured in the written scene; the scene model has no output for either |
| inference latency | the time of each frame, taken while evaluating |

A record is in one layout family, one visual preset, one density and one
content length. It is under every element state it shows, as a manifest's own
counts are, so the rows of `state` overlap.

The ablation. The same records are asked of a second scene session whose
scene model has the checkpoint's architecture and new weights drawn from the
configuration's seed. Its validity, fidelity and structure loss are reported
in rows of the same shape, so what the trained weights add is the difference
between two rows and not a claim.

Every result is a synthetic-domain result (`LABEL`): the records are the
generator's, and nothing here was written by hand. The record says whether
the checkpoint was fitted to the records it is measured on (`held_out`), and
says "not known" when its manifest does not settle it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core_ultra import doctor

KIND = "evaluation"
CONFIG_KIND = "evaluation-config"
SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path("configs") / "evaluate" / "v1.json"
DEFAULT_RECORDS_ROOT = Path("records")
EVALUATIONS_DIR = Path("evaluations")
MANIFEST_NAME = "manifest.json"
DATASET_CONFIG_NAME = "config.json"
RENDERING_MODE = "D, Neural Scene"
LABEL = "synthetic-domain result"
WHOLE = "whole dataset"
ALL = "all"
DIMENSIONS = ("layout family", "visual preset", "density", "content length", "state")
ONE_LENGTH = "unnamed"
NOT_KNOWN = "not known"
BATCH_SIZE = 64

DEFINITIONS = {
    "row": (
        "One row is one set of dataset records: all the records of the split, or those with one value of one "
        "dimension. A record has one layout family, one visual preset, one density and one content length, and is "
        "under every element state it shows, so the rows of `state` overlap and their records add up to more than "
        "the split."
    ),
    "validity": (
        "Each record's application state is asked of a scene session in D, Neural Scene once. `valid` scenes passed "
        "scene validation after projection and were drawn; `valid_as_written` needed no projection; `invalid` were "
        "refused, never repaired and never drawn, counted by problem code; `not_asked` are states the scene model "
        "was not built to be asked for, and no scene was written for them. Projection has no limit on distance, so "
        "`projection_distances` gives the largest move of each kind of value."
    ),
    "fidelity": (
        "For each valid scene, the runtime renderer's image of it against the runtime renderer's image of the "
        "record's true scene, at the scale of the dataset's reference images, over every pixel and every channel, "
        "in levels of 255. `mean` is the mean over scenes of a scene's mean absolute difference; `share_of_pixels_over` "
        "is the mean share of a scene's pixels with a channel further apart than the configuration's "
        "`fidelity.levels_apart`. An invalid scene has no image and is not in these numbers: read them beside `validity`."
    ),
    "structure": (
        "The scene model's output for the records it can be asked for, against each record's target, as `train` "
        "measures a fit: the structure loss with every term weighted 1, as one batch of the row's records counts "
        "it; how often each discrete choice is right; and the mean and the largest error of every box value in "
        "viewport units and of every style value in the scene's own units, with the record of the largest box "
        "error. It reads the output before projection and validation, so it is defined for invalid scenes too."
    ),
    "text": (
        "`texts` are the texts the application supplied in the row's records, and `drawn_unchanged` those a valid, "
        "drawn scene carries character for character; a text of a scene that was refused or never written is not "
        "drawn. Clipping is the text-fit validator on each valid scene: a text that runs past its box, is too tall "
        "for it, is covered by something drawn later or has no glyph, counted by code. That validator is exact, so "
        "`texts_past_their_box` says how far as well: the texts that run past their box at all, those past it by "
        "more than one viewport unit, and the furthest."
    ),
    "hit_targets": (
        "The hit-target validator on each valid scene: the runtime renderer is asked what a pointer hits at five "
        "points of every bound element, and the answer must be that element (a status may take one outer point). "
        "`controls` are the bound elements with an action binding; `other_elements` have none."
    ),
    "alignment": (
        "Measured, never written by the scene model. In the record's true scene, every set of two or more bound "
        "elements that share a left edge, a right edge, a top, a bottom or a centre line, within the "
        "configuration's `relations.tolerance`. For each set, how far apart the valid written scene puts that "
        "line: largest minus smallest, in viewport units. `mean` is over all sets of the row."
    ),
    "repetition": (
        "Measured, never written by the scene model. In the true scene, every set of two or more bound elements "
        "with one parent, one role and one size. `size` is, for each set, the larger of the spread of the written "
        "widths and of the written heights. `step` is for sets of three or more that the true scene spaces "
        "evenly: the larger of the spread of the written steps across and down. Viewport units, valid scenes only."
    ),
    "latency": (
        "Wall-clock seconds of one call of the scene session for one state, on the CPU, taken while evaluating: "
        "each state is asked once, so this is a state's first frame, and the very first frame of the process is "
        "left out. `refused` are frames that ended at an invalid scene and drew nothing. `measure inference` is "
        "the measurement in a process of its own, with states asked again."
    ),
    "ablation": (
        "The same records asked of a scene session whose scene model has the checkpoint's architecture and input "
        "vocabulary and new weights drawn from `ablation.seed`; nothing is read from the checkpoint file. "
        "Validity, fidelity and the structure loss are taken exactly as above."
    ),
}

_FIELDS = ("kind", "name", "version", "ablation", "fidelity", "relations", "worst_listed")
_OPTIONAL = ("note",)
_NAME = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")

Progress = Callable[[str], None]


class ConfigError(ValueError):
    """The evaluation configuration cannot be used. `problems` lists why."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(problems))


class SourceError(ValueError):
    """The dataset or the split cannot be evaluated on. `problems` lists why."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(problems))


def _is_whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_config(path: str | Path) -> dict[str, Any]:
    """The evaluation configuration in this file. Raises `ConfigError` with
    every problem."""
    try:
        config = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise ConfigError([f"{path} does not exist"]) from None
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ConfigError([f"{path} is not valid JSON: {error}"]) from None
    if not isinstance(config, dict) or config.get("kind") != CONFIG_KIND:
        raise ConfigError([f"{path} is not an evaluation configuration (kind {CONFIG_KIND!r})"])
    problems = [f"{name} is missing" for name in _FIELDS if name not in config]
    problems += [f"{name} is not a field of an evaluation configuration" for name in sorted(set(config) - set(_FIELDS) - set(_OPTIONAL))]
    if problems:
        raise ConfigError(problems)
    if not isinstance(config["name"], str) or not _NAME.fullmatch(config["name"]):
        problems.append("name is not a name in lower case, with hyphens between its words")
    if not _is_whole(config["version"]) or config["version"] < 0:
        problems.append("version is not a whole number")
    ablation = config["ablation"]
    if not isinstance(ablation, dict) or set(ablation) != {"seed"} or not _is_whole(ablation["seed"]) or ablation["seed"] < 0:
        problems.append("ablation is not {seed}, the whole number the random weights are drawn from")
    fidelity = config["fidelity"]
    if not isinstance(fidelity, dict) or set(fidelity) != {"levels_apart"} or not _is_whole(fidelity["levels_apart"]) or not 0 <= fidelity["levels_apart"] < 255:
        problems.append("fidelity is not {levels_apart}, a whole number of levels from 0 to 254")
    relations = config["relations"]
    if not isinstance(relations, dict) or set(relations) != {"tolerance"} or not _is_number(relations["tolerance"]) or relations["tolerance"] < 0:
        problems.append("relations is not {tolerance}, a number of viewport units, zero or more")
    if not _is_whole(config["worst_listed"]) or config["worst_listed"] < 0:
        problems.append("worst_listed is not a whole number, zero or more")
    if problems:
        raise ConfigError(problems)
    return config


# --- the dataset and its split -------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """The records of one split of a written dataset, each read from a file
    that has the hash its manifest gives."""

    manifest: Mapping[str, Any]
    manifest_sha256: str
    config: Any
    split: str | None
    entries: tuple[Mapping[str, Any], ...]
    records: Mapping[str, Any]


def load_source(folder: str | Path, split: str | None) -> Source:
    """The split `split` of the dataset in `folder`; None for a dataset
    without splits, which is evaluated whole. Raises `SourceError`."""
    from core_ultra import design, generator

    folder = Path(folder)
    try:
        manifest_data = (folder / MANIFEST_NAME).read_bytes()
        manifest = json.loads(manifest_data)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SourceError([f"{folder / MANIFEST_NAME} cannot be read: {error}"]) from None
    if not isinstance(manifest, dict) or manifest.get("kind") != "dataset-manifest" or not isinstance(manifest.get("records"), list):
        raise SourceError([f"{folder / MANIFEST_NAME} is not a dataset manifest"])
    try:
        stated = manifest["configuration"]["sha256"]
        layout_sha256 = manifest["asset_provenance"]["layout"]["sha256"]
        entries = manifest["records"]
        sessions = {session["id"] for session in manifest["sessions"]}
        for entry in entries:
            (entry["id"], entry["file"], entry["sha256"], entry["session"], entry["layout_family"], entry["visual_preset"], entry["viewport"]["width"], entry["image"]["sha256"])
    except (KeyError, TypeError):
        raise SourceError([f"{folder / MANIFEST_NAME} does not hold what a dataset manifest holds"]) from None

    if "splits" in manifest:
        names = list(manifest["splits"]["splits"])
        counted = ", ".join(f"{name} ({sum(entry.get('split') == name for entry in entries)} records)" for name in names)
        if split is None:
            raise SourceError([f"it has splits and none was named; --split takes one of {counted}"])
        if split not in names:
            raise SourceError([f"{split!r} is not one of its splits; they are {counted}"])
        held = [entry for entry in entries if entry.get("split") == split]
        if not held:
            raise SourceError([f"it has no record in the split {split}"])
    else:
        if split is not None:
            raise SourceError([f"it has no splits, so there is no split {split!r}; without --split it is evaluated whole"])
        held = list(entries)
        if not held:
            raise SourceError(["it has no records"])

    try:
        config_data = (folder / DATASET_CONFIG_NAME).read_bytes()
    except OSError as error:
        raise SourceError([f"{folder / DATASET_CONFIG_NAME} cannot be read: {error.strerror or error}"]) from None
    if hashlib.sha256(config_data).hexdigest() != stated:
        raise SourceError([f"{folder / DATASET_CONFIG_NAME} is not the configuration the manifest names by hash"])
    try:
        config = generator.parse_config(config_data)
    except generator.ConfigError as error:
        raise SourceError([f"its configuration cannot be used: {problem}" for problem in error.problems]) from None
    if hashlib.sha256((REPO_ROOT / config.layout_file).read_bytes()).hexdigest() != layout_sha256:
        raise SourceError([f"its layout, {config.layout_file}, is not the file its manifest names by hash"])
    if (REPO_ROOT / config.design_file).resolve() != design.DEFAULT_CONFIG.resolve():
        raise SourceError([f"it names the design source {config.design_file}; a scene session draws {design.DEFAULT_CONFIG.relative_to(REPO_ROOT)}"])

    problems = []
    records = {}
    for entry in held:
        if entry["session"] not in sessions:
            problems.append(f"record {entry['id']} is of the session {entry['session']}, which the manifest does not list")
            continue
        try:
            data = (folder / entry["file"]).read_bytes()
        except OSError as error:
            problems.append(f"{entry['file']} cannot be read: {error.strerror or error}")
            continue
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            problems.append(f"{entry['file']} is not the file the manifest names by hash")
            continue
        records[entry["id"]] = json.loads(data)
    if problems:
        raise SourceError(problems)
    return Source(manifest, hashlib.sha256(manifest_data).hexdigest(), config, split, tuple(held), records)


# --- one scene --------------------------------------------------------------------------------


def image_difference(written: Any, true: Any, levels_apart: int) -> dict[str, Any]:
    """Two images of one size, as fidelity counts them."""
    import numpy as np

    apart = np.abs(written.astype(np.int16) - true.astype(np.int16))
    return {
        "mean": float(apart.mean()),
        "share_of_pixels_over": float((apart.max(axis=2) > levels_apart).mean()),
        "largest": int(apart.max()),
    }


_LINES: dict[str, Callable[[Any], float]] = {
    "left": lambda element: element.x,
    "right": lambda element: element.x + element.width,
    "top": lambda element: element.y,
    "bottom": lambda element: element.y + element.height,
    "centre across": lambda element: element.x + element.width / 2,
    "centre down": lambda element: element.y + element.height / 2,
}


def _spread(values: Sequence[float]) -> float:
    return max(values) - min(values)


def relation_errors(true: Any, written: Any, tolerance: float) -> dict[str, list[float]]:
    """The alignment and repetition errors of one written scene: for each
    line and each repeat the true scene has among its bound elements, how far
    the written scene is from having it. `DEFINITIONS` says what each is."""
    ours = {element.bound.identity: element for element in written.bound_elements}
    pairs = [(element, ours[element.bound.identity]) for element in true.bound_elements if element.bound.identity in ours]

    alignment: list[float] = []
    for at in _LINES.values():
        ordered = sorted(pairs, key=lambda pair: at(pair[0]))
        sets: list[list[Any]] = []
        for pair in ordered:
            if sets and at(pair[0]) - at(sets[-1][-1][0]) <= tolerance:
                sets[-1].append(pair)
            else:
                sets.append([pair])
        alignment += [_spread([at(mine) for _, mine in members]) for members in sets if len(members) >= 2]

    def close(first: float, second: float) -> bool:
        return abs(first - second) <= tolerance

    repeats: list[list[Any]] = []
    for pair in pairs:
        element = pair[0]
        for members in repeats:
            first = members[0][0]
            if first.parent == element.parent and first.bound.role == element.bound.role and close(first.width, element.width) and close(first.height, element.height):
                members.append(pair)
                break
        else:
            repeats.append([pair])
    size: list[float] = []
    step: list[float] = []
    for members in repeats:
        if len(members) < 2:
            continue
        size.append(max(_spread([mine.width for _, mine in members]), _spread([mine.height for _, mine in members])))
        if len(members) < 3:
            continue
        members = sorted(members, key=lambda pair: (pair[0].y, pair[0].x))
        steps = [(after[0].x - before[0].x, after[0].y - before[0].y) for before, after in zip(members, members[1:])]
        if all(close(across, steps[0][0]) and close(down, steps[0][1]) for across, down in steps):
            written_steps = [(after[1].x - before[1].x, after[1].y - before[1].y) for before, after in zip(members, members[1:])]
            step.append(max(_spread([across for across, _ in written_steps]), _spread([down for _, down in written_steps])))
    return {"alignment": alignment, "repetition_size": size, "repetition_step": step}


def text_overhangs(scene: Any) -> list[float]:
    """For each text of a valid scene that runs past its element's box, how
    far past it runs at most, in viewport units: across or down, whichever is
    more. The lines and their places are the runtime renderer's, measured as
    the text-fit validator measures them; that validator says only that a text
    is clipped, and this says by how much."""
    from core_ultra import runtime_renderer, typography

    found = []
    for element in scene.bound_elements:
        if not element.bound.text:
            continue
        style = element.style
        height = typography.line_height(style.type_size, style.type_weight)
        lines = [(x, y, typography.measure(text, style.type_size, style.type_weight)) for text, x, y in runtime_renderer.text_lines(element) if text]
        if not lines:
            continue
        past = max(
            max(max(element.x - x, x + width - (element.x + element.width)) for x, _, width in lines),
            element.y - lines[0][1],
            lines[-1][1] + height - (element.y + element.height),
        )
        if past > 1e-6:
            found.append(past)
    return found


# --- the evaluation ---------------------------------------------------------------------------


def evaluate(
    config: Mapping[str, Any],
    checkpoint: str | Path,
    source: Source,
    doctor_report: Mapping[str, Any],
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Measure the checkpoint on the source's records and return the
    evaluation record. Raises `training.CheckpointError` when the checkpoint is
    not the one its manifest names, and `SourceError` when a session does not
    reach a record again or a true scene does not draw to its reference image."""
    import torch

    from core_ultra import neural_scene, runtime_renderer, scene_model, scripted_session, step_measurement, structure_loss, training, validators
    from core_ultra import scene as scene_schema
    from core_ultra.scene_model import NotEncodable
    from core_ultra.scene_session import Conditioning, RenderingMode, SceneInvalid, SceneSession, projection_distances

    say = progress or (lambda message: None)
    # Every invalid scene and projected value is counted in the record; the
    # scene session's log of each one, thousands with random weights, is not printed as well.
    logging.getLogger("core_ultra.scene_session").addHandler(logging.NullHandler())
    checkpoint = Path(checkpoint)
    model, manifest = training.load_checkpoint(checkpoint)
    checkpoint_manifest_sha256 = hashlib.sha256((checkpoint / training.MANIFEST_NAME).read_bytes()).hexdigest()
    seed = config["ablation"]["seed"]
    layout = source.config.layout
    sessions = {
        "trained": SceneSession(layout, scene_writer=neural_scene.NeuralSceneWriter(model, manifest)),
        "random": SceneSession(layout, scene_writer=neural_scene.NeuralSceneWriter(training.untrained_model(manifest, seed), manifest)),
    }
    conditions = step_measurement.conditions()
    planned = {session["id"]: session for session in source.manifest["sessions"]}
    by_session: dict[str, list[Mapping[str, Any]]] = {}
    for entry in source.entries:
        by_session.setdefault(entry["session"], []).append(entry)
    label = source.split or WHOLE
    say(f"evaluating {manifest['run']} in {RENDERING_MODE} on {len(source.entries)} records ({label}) of {source.manifest['dataset']['name']} version {source.manifest['dataset']['version']}")

    levels_apart = config["fidelity"]["levels_apart"]
    tolerance = config["relations"]["tolerance"]
    positions = manifest["scene_model"]["architecture"]["positions"]
    measured: list[dict[str, Any]] = []
    # For each scene session, the record each of its candidate scenes was written for, in order.
    numbered: dict[str, list[dict[str, Any]]] = {name: [] for name in sessions}
    examples: list[Any] = []
    started = time.perf_counter()

    for session_id, held in by_session.items():
        session = planned[session_id]
        content = source.config.content_lengths.get(session.get("content_length"), source.config.content)
        try:
            script = source.config.scenarios[session["scenario"]]
            moments = {f"{session_id}.{moment.index:03d}": moment for moment in scripted_session.run(script, content, random.Random(session["seed"]))}
        except (KeyError, scripted_session.ScriptError) as error:
            raise SourceError([f"the scripted session {session_id} cannot be run again: {error}"]) from None
        for entry in held:
            record = source.records[entry["id"]]
            moment = moments.get(entry["id"])
            if moment is None or [element.to_json() for element in moment.bound_elements] != record["application"]["bound_elements"]:
                raise SourceError([f"record {entry['id']} is not reached again: running its scripted session on a kernel does not give the bound elements it stores"])
            viewport = (entry["viewport"]["width"], entry["viewport"]["height"])
            scale = record["reference_image"]["pixels_per_viewport_unit"]
            conditioning = Conditioning(*viewport, visual_preset=entry["visual_preset"], design_condition=record["inputs"]["design_condition"])
            item: dict[str, Any] = {
                "id": entry["id"],
                "first_frame": not measured,
                "values": {
                    "layout family": [entry["layout_family"]],
                    "visual preset": [entry["visual_preset"]],
                    "density": [record["inputs"]["design_condition"]["density"]],
                    "content length": [record["diagnostics"]["scenario"].get("content_length") or ONE_LENGTH],
                    "state": sorted({element.state for element in moment.bound_elements}),
                },
                "texts": sum(1 for element in moment.bound_elements if element.text),
                "example": None,
            }
            # The frames first: nothing of the true scene is drawn before the scene model is asked.
            frames = {}
            for name in sessions:
                begun = time.perf_counter()
                try:
                    frames[name] = sessions[name].frame(moment.state, conditioning, RenderingMode.D_NEURAL_SCENE, scale=scale)
                    part = {"outcome": "valid", "codes": []}
                except SceneInvalid as refused:
                    part = {"outcome": "invalid", "codes": sorted(refused.codes)}
                except NotEncodable:
                    part = {"outcome": "not_asked", "codes": []}
                part.update(seconds=time.perf_counter() - begun, projections=(), fidelity=None)
                if part["outcome"] != "not_asked":
                    numbered[name].append(part)
                item[name] = part
            try:
                true = scene_schema.validate(record["target"]["scene"], moment.bound_elements, viewport)
            except SceneInvalid as refused:
                raise SourceError([f"record {entry['id']} holds a true scene that is not valid: {refused}"]) from None
            drawn = runtime_renderer.draw(true, scale)
            if hashlib.sha256(runtime_renderer.png_bytes(drawn)).hexdigest() != entry["image"]["sha256"]:
                raise SourceError([f"record {entry['id']}: the runtime renderer does not draw its true scene to the reference image the manifest names; `core-ultra data check` says what is stale"])
            for name, frame in frames.items():
                item[name]["fidelity"] = image_difference(frame.image, drawn, levels_apart)

            frame = frames.get("trained")
            if frame is not None:
                text_findings = validators.text_fit(frame.scene)
                hit_findings = {finding.element for finding in validators.hit_targets(frame.scene)}
                controls = [element for element in frame.scene.bound_elements if element.bound.binding is not None]
                others = [element for element in frame.scene.bound_elements if element.bound.binding is None]
                item["drawn"] = {
                    "texts_unchanged": sum(1 for element in moment.bound_elements if element.text and frame.scene.element_for(element.identity).bound.text == element.text),
                    "texts_clipped": len({finding.element for finding in text_findings}),
                    "clipping_codes": [finding.code for finding in text_findings],
                    "overhangs": text_overhangs(frame.scene),
                    "controls": len(controls),
                    "controls_agreeing": sum(1 for element in controls if element.id not in hit_findings),
                    "others": len(others),
                    "others_agreeing": sum(1 for element in others if element.id not in hit_findings),
                    **relation_errors(true, frame.scene, tolerance),
                }
            try:
                item["example"] = len(examples)
                examples.append(scene_model.example(record, model.vocabulary, positions["bound"], positions["structural"]))
            except NotEncodable:
                item["example"] = None
            measured.append(item)
            if len(measured) % 200 == 0:
                say(f"  {len(measured)} of {len(source.entries)} records, {time.perf_counter() - started:.0f} s")

    # Projection is the scene session's count: each projected scene is found by its number.
    for name, session in sessions.items():
        for projected in session.report.projected_scenes:
            numbered[name][projected.scene - 1]["projections"] = projected.projections

    unit_weights = {term: 1.0 for term in structure_loss.TERMS}
    outputs = {}
    if examples:
        outputs = {
            "trained": training.model_output(model, examples, "cpu", BATCH_SIZE),
            "random": training.model_output(sessions["random"].scene_writer.model, examples, "cpu", BATCH_SIZE),
        }

    def fit(name: str, items: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
        chosen = [item["example"] for item in items if item["example"] is not None]
        if not chosen:
            return None
        index = torch.tensor(chosen)
        output = {field: values.index_select(0, index) for field, values in outputs[name].items()}
        return {"records": len(chosen), **training.fit_of_output(output, [examples[place] for place in chosen], unit_weights)}

    def validity(name: str, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        parts = [item[name] for item in items]
        codes: dict[str, int] = {}
        for part in parts:
            for code in part["codes"]:
                codes[code] = codes.get(code, 0) + 1
        projections = [projection for part in parts for projection in part["projections"]]
        return {
            "asked": len(parts),
            "valid": sum(part["outcome"] == "valid" for part in parts),
            "valid_as_written": sum(part["outcome"] == "valid" and not part["projections"] for part in parts),
            "invalid": sum(part["outcome"] == "invalid" for part in parts),
            "invalid_by_code": dict(sorted(codes.items())),
            "not_asked": sum(part["outcome"] == "not_asked" for part in parts),
            "scenes_with_projected_values": sum(bool(part["projections"]) for part in parts),
            "values_projected": len(projections),
            "projection_distances": [entry.to_json() for entry in projection_distances(projections)],
        }

    def fidelity(name: str, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        drawn = [(item[name]["fidelity"], item["id"]) for item in items if item[name]["fidelity"] is not None]
        if not drawn:
            return {"scenes": 0}
        means = [entry["mean"] for entry, _ in drawn]
        worst = max(drawn, key=lambda pair: pair[0]["mean"])
        return {
            "scenes": len(drawn),
            "mean": statistics.fmean(means),
            "median": statistics.median(means),
            "largest": worst[0]["mean"],
            "largest_at": worst[1],
            "share_of_pixels_over": statistics.fmean(entry["share_of_pixels_over"] for entry, _ in drawn),
            "largest_pixel_difference": max(entry["largest"] for entry, _ in drawn),
        }

    def spreads(items: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
        found = [(value, item["id"]) for item in items if "drawn" in item for value in item["drawn"][field]]
        if not found:
            return {"sets": 0}
        worst = max(found)
        return {"sets": len(found), "mean": statistics.fmean(value for value, _ in found), "largest": worst[0], "largest_at": worst[1]}

    def row(dimension: str, value: str, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        drawn = [item["drawn"] for item in items if "drawn" in item]
        clipping: dict[str, int] = {}
        for entry in drawn:
            for code in entry["clipping_codes"]:
                clipping[code] = clipping.get(code, 0) + 1
        overhangs = [(past, item["id"]) for item in items if "drawn" in item for past in item["drawn"]["overhangs"]]
        timed = [item["trained"] for item in items if not item["first_frame"]]
        valid_seconds = [part["seconds"] for part in timed if part["outcome"] == "valid"]
        refused_seconds = [part["seconds"] for part in timed if part["outcome"] == "invalid"]
        return {
            "dimension": dimension,
            "value": value,
            "records": len(items),
            "validity": validity("trained", items),
            "fidelity": fidelity("trained", items),
            "structure": fit("trained", items),
            "text": {
                "texts": sum(item["texts"] for item in items),
                "drawn_unchanged": sum(entry["texts_unchanged"] for entry in drawn),
                "scenes_judged": len(drawn),
                "texts_judged": sum(item["texts"] for item in items if "drawn" in item),
                "texts_clipped": sum(entry["texts_clipped"] for entry in drawn),
                "scenes_with_a_clipped_text": sum(bool(entry["texts_clipped"]) for entry in drawn),
                "clipped_by_code": dict(sorted(clipping.items())),
                "texts_past_their_box": len(overhangs),
                "texts_past_their_box_by_more_than_one_viewport_unit": sum(past > 1.0 for past, _ in overhangs),
                **({"furthest_past_its_box": max(overhangs)[0], "furthest_past_its_box_at": max(overhangs)[1]} if overhangs else {}),
            },
            "hit_targets": {
                "scenes_judged": len(drawn),
                "controls": sum(entry["controls"] for entry in drawn),
                "controls_agreeing": sum(entry["controls_agreeing"] for entry in drawn),
                "other_elements": sum(entry["others"] for entry in drawn),
                "other_elements_agreeing": sum(entry["others_agreeing"] for entry in drawn),
                "scenes_with_a_disagreement": sum(entry["controls_agreeing"] + entry["others_agreeing"] < entry["controls"] + entry["others"] for entry in drawn),
            },
            "alignment": {"scenes_judged": len(drawn), **spreads(items, "alignment")},
            "repetition": {"scenes_judged": len(drawn), "size": spreads(items, "repetition_size"), "step": spreads(items, "repetition_step")},
            "latency": {
                "frames": len(valid_seconds),
                **(_seconds(valid_seconds) if valid_seconds else {}),
                "refused": {"frames": len(refused_seconds), **(_seconds(refused_seconds) if refused_seconds else {})},
            },
        }

    def ablation_row(dimension: str, value: str, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        measured_fit = fit("random", items)
        return {
            "dimension": dimension,
            "value": value,
            "records": len(items),
            "validity": validity("random", items),
            "fidelity": fidelity("random", items),
            "structure": None if measured_fit is None else {"records": measured_fit["records"], "structure_loss": measured_fit["structure_loss"]},
        }

    groups: list[tuple[str, str, list[dict[str, Any]]]] = [(ALL, ALL, measured)]
    for dimension in DIMENSIONS:
        for value in sorted({value for item in measured for value in item["values"][dimension]}):
            groups.append((dimension, value, [item for item in measured if value in item["values"][dimension]]))
    say(f"measuring {len(groups)} rows")
    rows = [row(*group) for group in groups]
    ablation_rows = [ablation_row(*group) for group in groups]

    worst = sorted((item for item in measured if item["trained"]["fidelity"] is not None), key=lambda item: -item["trained"]["fidelity"]["mean"])[: config["worst_listed"]]
    fitted = manifest["fitted_to"]
    held_out, why = _held_out(fitted, source, training.inputs_and_targets_sha256(source.manifest))
    dataset_json = {
        "name": source.manifest["dataset"]["name"],
        "version": source.manifest["dataset"]["version"],
        "seed": source.manifest["seed"],
        "generator": source.manifest["generator"],
        "manifest_sha256": source.manifest_sha256,
        "configuration_sha256": source.manifest["configuration"]["sha256"],
        "split": source.split,
        "split_rules": source.manifest["splits"]["rules"] if "splits" in source.manifest else None,
        "opened_to_measure_a_result": source.split is not None and source.split not in source.manifest["splits"]["training_splits"],
        "records": len(source.entries),
        "sessions": len(by_session),
        "pixels_per_viewport_unit": sorted({source.records[entry["id"]]["reference_image"]["pixels_per_viewport_unit"] for entry in source.entries}),
        "held_out": held_out,
        "held_out_because": why,
    }
    checkpoint_json = {
        "run": manifest["run"],
        "sha256": manifest["checkpoint"]["sha256"],
        "manifest_sha256": checkpoint_manifest_sha256,
        "parameters": manifest["scene_model"]["parameters"],
        "architecture": manifest["scene_model"]["architecture"],
        # The configuration by name and hash, never by path: one written outside the repository is named by a place on this machine.
        "training": {
            "configuration": {name: manifest["training"]["configuration"][name] for name in ("name", "version", "sha256")},
            **{name: manifest["training"][name] for name in ("seed", "steps", "losses")},
        },
        "fitted_to": {name: fitted[name] for name in ("name", "version", "records", "splits", "manifest_sha256", "inputs_and_targets_sha256") if name in fitted},
    }
    doctor_json = {
        "environment_id": doctor_report["environment_id"],
        "sha256": hashlib.sha256(doctor.to_json(dict(doctor_report)).encode()).hexdigest(),
        # Relative to the records folder.
        "record": doctor.default_record_path(dict(doctor_report)).relative_to(DEFAULT_RECORDS_ROOT).as_posix(),
    }
    (device,) = {parameter.device.type for parameter in model.parameters()}
    return {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project": doctor_report["project"],
        "label": LABEL,
        "command": "core-ultra evaluate --checkpoint <checkpoint folder> --data <dataset folder>" + (" --split <split>" if source.split else ""),
        "rendering_mode": RENDERING_MODE,
        "doctor": doctor_json,
        # What every number below was produced by.
        "tied_to": {
            "hardware": {"environment_id": doctor_report["environment_id"], "doctor_record": doctor_json["record"], "device": device, "torch_threads": torch.get_num_threads()},
            "checkpoint": {"run": manifest["run"], "sha256": manifest["checkpoint"]["sha256"]},
            "dataset": {"name": dataset_json["name"], "version": dataset_json["version"], "manifest_sha256": source.manifest_sha256},
            "split": label,
            "seeds": {"training": manifest["training"]["seed"], "ablation": seed, "dataset": source.manifest["seed"]},
        },
        "config": dict(config),
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "checkpoint": checkpoint_json,
        "dataset": dataset_json,
        "judged_by": {
            "application_states": "each scripted session of the split run again on a kernel",
            "bound_elements": "the documents app adapter, equal to the ones every record stores",
            "true_scenes": "each record's target, valid and drawn again by the runtime renderer to the reference image its manifest names by hash",
            "the_scene_models_own_confidence": "not read",
        },
        "definitions": DEFINITIONS,
        "dimensions": list(DIMENSIONS),
        "conditions": conditions,
        "seconds": time.perf_counter() - started,
        "rows": rows,
        "worst_fidelity": [
            {"record": item["id"], "mean": item["trained"]["fidelity"]["mean"], "layout_family": item["values"]["layout family"][0], "visual_preset": item["values"]["visual preset"][0]}
            for item in worst
        ],
        "ablation": {"weights": "random", "seed": seed, "rows": ablation_rows},
    }


def _held_out(fitted: Mapping[str, Any], source: Source, teaches: str) -> tuple[bool | str, str]:
    """Whether the checkpoint was fitted without the evaluated records, by
    what its manifest says it was fitted to. `fitted_to.splits`, where a
    training run on a part of a dataset states it, is the list of the splits
    it read."""
    if fitted.get("manifest_sha256") == source.manifest_sha256 or fitted.get("inputs_and_targets_sha256") == teaches:
        trained_on = fitted.get("splits")
        if source.split is None or trained_on is None:
            return False, "the checkpoint was fitted to every record of this dataset"
        if source.split in trained_on:
            return False, f"the checkpoint was fitted to the split {source.split} of this dataset"
        return True, f"the checkpoint was fitted to {', '.join(trained_on)} of this dataset, and the splits of a dataset share no design"
    return NOT_KNOWN, (
        f"the checkpoint was fitted to another dataset, {fitted.get('name')} version {fitted.get('version')}; "
        "its manifest does not say whether that dataset holds these designs"
    )


def _seconds(samples: Sequence[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "p90": ordered[min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)],
        "max": ordered[-1],
    }


# --- the record on disk and on screen ---------------------------------------------------------


def record_path(record: Mapping[str, Any], root: Path) -> Path:
    """Where an evaluation record is written under `root`."""
    stamp = re.sub(r"[-:]", "", record["created_at"])
    short_id = record["doctor"]["environment_id"].removeprefix("sha256:")[:12]
    split = record["dataset"]["split"] or "whole"
    return root / EVALUATIONS_DIR / f"{stamp}-{record['config']['name']}-v{record['config']['version']}-{split}-{short_id}.json"


def save(record: Mapping[str, Any], doctor_report: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Write the doctor record and the evaluation record under `root` and
    return their paths and hashes. Records are evidence, so an existing file
    is never overwritten."""
    doctor_path = root / record["doctor"]["record"]
    doctor_digest = doctor.save_record(dict(doctor_report), doctor_path)
    path = record_path(record, root)
    data = to_json(record).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as handle:
        handle.write(data)
    return {
        "evaluation": {"path": path, "sha256": hashlib.sha256(data).hexdigest()},
        "doctor": {"path": doctor_path, "sha256": doctor_digest},
    }


def to_json(record: Mapping[str, Any]) -> str:
    return json.dumps(record, indent=2) + "\n"


def to_text(record: Mapping[str, Any]) -> str:
    checkpoint, dataset, tied = record["checkpoint"], record["dataset"], record["tied_to"]
    held = {True: "held out", False: "NOT held out", NOT_KNOWN: "held out or not is not known"}[dataset["held_out"]]
    lines = [
        f"Core Ultra evaluation  {record['created_at']}  ({record['label']})",
        f"Environment        {record['doctor']['environment_id']}",
        f"Doctor record      {record['doctor']['record']}",
        f"Rendering mode     {record['rendering_mode']}, through the scene session, on the {tied['hardware']['device']}",
        f"Checkpoint         {checkpoint['run']}: {checkpoint['parameters'] / 1e6:.2f}M parameters, training seed {checkpoint['training']['seed']}, "
        f"fitted to {checkpoint['fitted_to']['name']} version {checkpoint['fitted_to']['version']}",
        f"Dataset            {dataset['name']} version {dataset['version']}, seed {dataset['seed']}, manifest {dataset['manifest_sha256'][:12]}",
        f"Split              {tied['split']}: {dataset['records']} records of {dataset['sessions']} scripted sessions; {held}: {dataset['held_out_because']}",
        f"Ablation           random weights from seed {record['ablation']['seed']}, the same records",
        f"Took               {record['seconds']:.0f} s",
        "",
        "Columns: records; states the scene model could not be asked for; valid scenes, and those valid as written; fidelity, the mean difference in levels of 255 over valid scenes; structure loss; "
        "largest box error in viewport units; texts clipped of texts judged; controls whose hit target agrees; alignment and repetition (size) error, "
        "mean in viewport units; median frame in ms. A dash is a number that no scene of the row gives.",
    ]

    def number(value: Any, form: str) -> str:
        return "-" if value is None else format(value, form)

    def cells(entry: Mapping[str, Any]) -> list[str]:
        validity, fidelity, structure, text, hits = entry["validity"], entry["fidelity"], entry["structure"], entry["text"], entry["hit_targets"]
        return [
            str(entry["records"]),
            str(validity["not_asked"]),
            f"{validity['valid']} ({validity['valid_as_written']})",
            number(fidelity.get("mean"), ".3f"),
            number(structure and structure["structure_loss"], ".4f"),
            number(structure and structure["largest_box_error"], ".1f"),
            f"{text['texts_clipped']}/{text['texts_judged']}",
            f"{hits['controls_agreeing']}/{hits['controls']}",
            number(entry["alignment"].get("mean"), ".2f"),
            number(entry["repetition"]["size"].get("mean"), ".2f"),
            number(entry["latency"].get("median") and 1000 * entry["latency"]["median"], ".1f"),
        ]

    heads = ["records", "not asked", "valid", "fidelity", "structure", "box", "clipped", "controls", "align", "repeat", "ms"]
    random_rows = {(entry["dimension"], entry["value"]): entry for entry in record["ablation"]["rows"]}
    for dimension in (ALL, *record["dimensions"]):
        chosen = [entry for entry in record["rows"] if entry["dimension"] == dimension]
        if not chosen:
            continue
        table = [[entry["value"], *cells(entry)] for entry in chosen]
        widths = [max(len(line[place]) for line in [["", *heads], *table]) for place in range(len(heads) + 1)]
        lines.append("")
        lines.append("  ".join([f"{'By ' + dimension if dimension != ALL else 'All records':<{widths[0]}}", *(f"{head:>{widths[place + 1]}}" for place, head in enumerate(heads))]))
        for line in table:
            lines.append("  ".join([f"{line[0]:<{widths[0]}}", *(f"{cell:>{widths[place + 1]}}" for place, cell in enumerate(line[1:]))]))
        lines.append("  with random weights:")
        for entry in chosen:
            other = random_rows[(entry["dimension"], entry["value"])]
            validity = other["validity"]
            lines.append(
                f"    {entry['value']:<{widths[0]}}  valid {validity['valid']} of {validity['asked'] - validity['not_asked']} asked, fidelity {number(other['fidelity'].get('mean'), '.3f')}, "
                f"structure loss {number(other['structure'] and other['structure']['structure_loss'], '.4f')}"
            )

    overall = record["rows"][0]
    validity = overall["validity"]
    lines.append("")
    lines.append(
        f"Scenes             {validity['asked']} states: {validity['valid']} valid ({validity['valid_as_written']} as written), {validity['invalid']} invalid"
        + (" (" + ", ".join(f"{code} in {count}" for code, count in validity["invalid_by_code"].items()) + ")" if validity["invalid"] else "")
        + f", {validity['not_asked']} the scene model could not be asked for; {validity['values_projected']} values projected in {validity['scenes_with_projected_values']} scenes"
    )
    for entry in validity["projection_distances"]:
        lines.append(f"  projected        {entry['kind']}, in {entry['unit']}: {entry['values']} moved, the largest by {entry['largest']:g}, {entry['by_more_than_one_hundredth']} by more than 0.01")
    if overall["structure"] is not None:
        at = max((part["largest_box_error_at"] for part in (overall["structure"]["errors"]["bound"], overall["structure"]["errors"]["structural"])), key=lambda where: abs(where["written"] - where["true"]))
        lines.append(f"Largest box error  {overall['structure']['largest_box_error']:.2f} viewport units, {at['field']} in record {at['record']}: written {at['written']:.2f}, true {at['true']:.2f}")
    text = overall["text"]
    lines.append(f"Texts              {text['drawn_unchanged']} of {text['texts']} supplied texts drawn unchanged; {text['texts_clipped']} clipped in {text['scenes_with_a_clipped_text']} of {text['scenes_judged']} valid scenes")
    if text["texts_past_their_box"]:
        lines.append(
            f"  past their box   {text['texts_past_their_box']} texts, {text['texts_past_their_box_by_more_than_one_viewport_unit']} by more than one viewport unit, "
            f"the furthest by {text['furthest_past_its_box']:.2f} in record {text['furthest_past_its_box_at']}"
        )
    for item in record["worst_fidelity"]:
        lines.append(f"  least like       {item['record']} ({item['layout_family']}, {item['visual_preset']}): {item['mean']:.3f} levels")
    return "\n".join(lines) + "\n"


__all__ = ["ConfigError", "DEFAULT_CONFIG", "DEFAULT_RECORDS_ROOT", "DIMENSIONS", "LABEL", "SourceError", "evaluate", "load_config", "load_source", "relation_errors", "save", "to_json", "to_text"]
