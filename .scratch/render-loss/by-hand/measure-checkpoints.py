"""By hand: the render loss of models that were not trained on it.

Measures, over every record of the tiny dataset, drawn at scale 1 through
`render_loss.RenderLoss`, exactly as `train` measures a fit:

- the scene model at new weights of seed 15, which is where every run of
  `configs/train/tiny-render-fit-v*.json` starts;
- each checkpoint whose folder is given, in the order given: issue #15's
  structure-only fit first, then any earlier render fit.

The render loss is the one the code has now, vouched for by the renderer
check record named, which must be a passed check of the training renderer's
stage as loaded. It trains nothing. It writes one record under
`records/measurements/render-loss/`. Run from the repository root:

    uv run python .scratch/render-loss/by-hand/measure-checkpoints.py artifacts/datasets/tiny-v1-generator-4 <renderer check record> [checkpoint folder ...]

The first record, of 2026-11-29T06:14:24Z, was written by this script before
it took the check record as an argument: it named the stage 2 record.
The second, of 08:43:52Z, is through stage 3 with every shadow at its full
alpha, before the render loss faded a shadow in; a record written since
lists the relaxations it was measured under. The fourth, of 19:02:19Z, is of
issue #51: the fade is the training renderer's own, the render loss adds
none, and the check record named holds the hash of the renderer's source.
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from core_ultra import doctor, render_loss, scene_model, training, training_renderer

CHECK = Path(sys.argv[2])
SCALE = 1.0
SEED = 15

folder = sys.argv[1]
config = training.load_config("configs/train/tiny-fit-v1.json")
dataset = training.load_dataset(folder, config)
vouched = render_loss.vouch(json.loads(CHECK.read_bytes()), SCALE)
report = doctor.collect_report()
device = torch.device("mps")
weights = dict(config.raw["loss"]["structure"])
target = scene_model.stack([item.target for item in dataset.examples], device)
frames = [render_loss.frame(scene, given, 32, SCALE) for given, scene in dataset.sources]
renderer = render_loss.RenderLoss(frames, target, SCALE, device)


def measured(model) -> dict:
    fit = training.measure_fit(model.to(device), dataset, device, weights, len(dataset.examples), renderer)
    return {"structure_loss": fit["structure_loss"], "render_loss": fit["render_loss"], "render": fit["render"], "every_choice_right": fit["every_choice_right"]}


torch.manual_seed(SEED)
new = training._build(dataset.vocabulary, {**config.scene_model["model"], "dropout": 0.0, "positions": dict(config.scene_model["positions"])})
models = [{"model": f"new weights of seed {SEED}, the scene model of {config.scene_model_file}", **measured(new)}]
for checkpoint in sys.argv[3:]:
    loaded, manifest = training.load_checkpoint(checkpoint)
    models.append(
        {
            "model": f"the checkpoint of run {manifest['run']}",
            "checkpoint_sha256": manifest["checkpoint"]["sha256"],
            "losses_trained_on": manifest["training"]["losses"],
            **measured(loaded),
        }
    )

created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
record = {
    "kind": "render-loss-measurement",
    "schema_version": 1,
    "created_at": created_at,
    "by": ".scratch/render-loss/by-hand/measure-checkpoints.py, run by hand; nothing was trained",
    "environment_id": report["environment_id"],
    "torch": torch.__version__,
    "device": "mps",
    "dataset": dataset.identity,
    "renderer_check": {"record": CHECK.as_posix(), "sha256": hashlib.sha256(CHECK.read_bytes()).hexdigest(), **vouched},
    "training_renderer_stage": training_renderer.STAGE,
    "draws": list(render_loss.DRAWS),
    "relaxations": list(render_loss.RELAXATIONS),
    "scale": SCALE,
    "measured_as": "training.measure_fit: the model in evaluation mode, the structure loss over all the records as one batch, the render loss of every record under that assignment, its mean over the records",
    "models": models,
}
stamp = created_at.replace("-", "").replace(":", "")
path = Path("records/measurements/render-loss") / f"{stamp}-tiny-v1-{report['environment_id'].removeprefix('sha256:')[:12]}.json"
path.parent.mkdir(parents=True, exist_ok=True)
with open(path, "x") as handle:
    handle.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
for entry in models:
    print(f"{entry['model']}: structure loss {entry['structure_loss']:.6f}, render loss {entry['render_loss']:.6f} (least {entry['render']['least']:.6f}, largest {entry['render']['largest']:.6f})")
print(path)
