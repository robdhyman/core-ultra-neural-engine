"""Run one inference measurement in this process and write what was measured.

`inference_measurement` starts one fresh interpreter for it
(`python -m core_ultra.inference_case RESULT_PATH`, the case as JSON on
stdin), so that the peak memory is this run's own and the process holds what a
D, Neural Scene run holds: the reference layout engine and the design
source's module are never loaded here.
The application states are reached by running the case's scripted sessions on
a real kernel; nothing is read from a dataset folder.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from core_ultra.step_case import process_memory

PHASES = ("inputs", "forward", "read", "validate", "draw")
# Untimed forward passes on a device before its timed ones.
FORWARD_WARMUP_PASSES = 5
GENERATOR_MODULES = ("core_ultra.reference_layout", "core_ultra.generator", "core_ultra.design", "core_ultra.validators")


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    """Load the checkpoint, reach every state, then time: whole frames through
    the scene session, every state for the first time and then again; the
    phases of a frame in passes of their own; and the forward pass alone on
    each device asked for."""
    footprint_at_start = process_memory()["footprint_bytes"]

    import torch

    from core_ultra import documents_adapter, layout_family, neural_scene, runtime_renderer, scene_model, scripted_session, typography
    from core_ultra import scene as scene_schema
    from core_ultra.scene_session import Conditioning, RenderingMode, SceneInvalid, SceneSession

    layout = layout_family.load(case["layout"])
    scale = case["scale"]
    started = time.perf_counter()
    session = SceneSession(layout, checkpoint=case["checkpoint"])
    load_seconds = time.perf_counter() - started

    states = []
    for planned in case["sessions"]:
        conditioning = Conditioning(*planned["viewport"], visual_preset=planned["visual_preset"], design_condition=planned["design_condition"])
        content = scripted_session.Content.from_json(planned["content"])
        for moment in scripted_session.run(planned["script"], content, random.Random(planned["seed"])):
            states.append((moment.state, conditioning))

    def frame(state: Any, conditioning: Any) -> tuple[float, bool]:
        started = time.perf_counter()
        try:
            session.frame(state, conditioning, RenderingMode.D_NEURAL_SCENE, scale=scale)
            valid = True
        except SceneInvalid:
            valid = False
        return time.perf_counter() - started, valid

    (frame_device,) = {parameter.device.type for parameter in session.scene_writer.model.parameters()}
    # The first pass meets every state for the first time in this process; the
    # passes after it draw states it has drawn before.
    before = session.report
    shaped_before = typography.shape.cache_info().misses
    samples = []
    for number in range(1 + case["passes"]):
        for state, conditioning in states:
            seconds, valid = frame(state, conditioning)
            samples.append({"seconds": seconds, "valid": valid, "viewport": list(conditioning.viewport), "pass": number})
        if number == 0:
            shaped_first = typography.shape.cache_info().misses
    after = session.report
    shaped_after = typography.shape.cache_info().misses
    # Read before the passes below, so the peak belongs to plain frames.
    memory_after_frames = process_memory()

    invalid = [entry for entry in after.invalid_scenes if entry.scene > before.scenes]
    projected = [entry for entry in after.projected_scenes if entry.scene > before.scenes]
    codes: dict[str, int] = {}
    for entry in invalid:
        for code in sorted({problem.code for problem in entry.problems}):
            codes[code] = codes.get(code, 0) + 1
    scenes = {
        "scenes": after.scenes - before.scenes,
        "valid": after.scenes - before.scenes - len(invalid),
        "valid_as_written": after.valid_as_written - before.valid_as_written,
        "invalid": len(invalid),
        "invalid_by_code": dict(sorted(codes.items())),
        "scenes_with_projected_values": len(projected),
        "values_projected": sum(len(entry.projections) for entry in projected),
        "not_asked": len(after.not_asked) - len(before.not_asked),
    }

    # The phases of a frame, by the same functions in the same order, on the
    # session's own scene model. The clock is read between them, so these
    # passes are never frame times.
    writer = session.scene_writer
    scenes_are_the_frames = True
    phase_samples: dict[str, list[float]] = {phase: [] for phase in PHASES}
    encoded_states = []
    for index in range(max(case["phase_passes"], 1)):
        timed = index < case["phase_passes"]
        for state, conditioning in states:
            marks = [time.perf_counter()]
            bound = documents_adapter.describe(state)
            tokens = neural_scene.preset_tokens(conditioning.visual_preset)
            encoded = writer.encode(bound, conditioning.viewport, layout.condition(conditioning.design_condition).to_json(), tokens)
            marks.append(time.perf_counter())
            output = writer.forward(encoded)
            marks.append(time.perf_counter())
            candidate = neural_scene.scene_from_output(output, bound, conditioning.viewport)
            marks.append(time.perf_counter())
            if index == 0:
                encoded_states.append(encoded)
                # Outside the clock: what these phases write is what a frame
                # writes for the same state, or they are not its phases.
                try:
                    whole = session.frame(state, conditioning, RenderingMode.D_NEURAL_SCENE, scale=scale).scene.to_json()
                    alone = scene_schema.validate(scene_schema.project(candidate, conditioning.viewport)[0], bound, conditioning.viewport).to_json()
                    scenes_are_the_frames &= whole == alone
                except SceneInvalid:
                    pass
            if not timed:
                continue
            try:
                candidate, _ = scene_schema.project(candidate, conditioning.viewport)
                scene = scene_schema.validate(candidate, bound, conditioning.viewport)
            except SceneInvalid:
                scene = None
            marks.append(time.perf_counter())
            if scene is not None:
                runtime_renderer.draw(scene, scale)
                marks.append(time.perf_counter())
            for place, phase in enumerate(PHASES[: len(marks) - 1]):
                phase_samples[phase].append(marks[place + 1] - marks[place])

    forward = []
    for name in case["forward_devices"]:
        row: dict[str, Any] = {"device": name, "batch_size": 1, "passes": case["forward_passes"]}
        try:
            device = torch.device(name)
            on_mps = device.type == "mps"
            model = writer.model.to(device)
            batches = [scene_model.stack([encoded], device) for encoded in encoded_states]

            def one(batch: Any) -> float:
                if on_mps:
                    torch.mps.synchronize()
                started = time.perf_counter()
                with torch.no_grad():
                    output = model(batch)
                # The scene is read on the CPU, so the pass ends with its output there.
                output = {field: values.cpu() for field, values in output.items()}
                return time.perf_counter() - started

            for batch in batches[:FORWARD_WARMUP_PASSES]:
                one(batch)
            row["warmup_passes"] = len(batches[:FORWARD_WARMUP_PASSES])
            row["seconds"] = [one(batch) for _ in range(case["forward_passes"]) for batch in batches]
            row["ok"] = True
        except Exception as error:  # a device that cannot run it is a result
            row.update(ok=False, error={"type": type(error).__name__, "message": _scrub(str(error).splitlines()[0] if str(error) else "")})
        row["mps_fallback_enabled"] = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
        forward.append(row)
    writer.model.to("cpu")

    dtypes = sorted({str(parameter.dtype).removeprefix("torch.") for parameter in writer.model.parameters()})
    return {
        # Where the session's scene model was while the frames were timed.
        "device": frame_device,
        "dtype": dtypes[0] if len(dtypes) == 1 else dtypes,
        "torch_threads": torch.get_num_threads(),
        "states": len(states),
        "load_seconds": load_seconds,
        "samples": samples,
        "texts_shaped": {"first_time": shaped_first - shaped_before, "again": shaped_after - shaped_first},
        "scenes": scenes,
        "phase_seconds": phase_samples,
        "phase_scenes_are_the_frames": scenes_are_the_frames,
        "forward": forward,
        # The teacher and the modules that hold it, had this process loaded any.
        "generator_modules_loaded": sorted(name for name in GENERATOR_MODULES if name in sys.modules),
        "memory": {
            "process_footprint_at_start_bytes": footprint_at_start,
            "process_peak_footprint_bytes": memory_after_frames["peak_footprint_bytes"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    result_path = Path(arguments[0])
    case = json.load(sys.stdin)
    try:
        result: dict[str, Any] = {"ok": True, **run_case(case)}
    except Exception as error:  # reported as a result, never as a traceback
        result = {"ok": False, "error": {"type": type(error).__name__, "message": _scrub(str(error).splitlines()[0] if str(error) else "")}}
    result_path.write_text(json.dumps(result))
    return 0


def _scrub(text: str) -> str:
    return text.replace(str(Path.home()), "~")


if __name__ == "__main__":
    sys.exit(main())
