"""By hand: do the SVGs the committed scene-export manifest lists come out the same (issue #51)?

`artifacts/scene-export/tiny-v1/manifest.json` holds the SHA-256 of eight SVGs
exported from records of the tiny dataset. Each of those records is found in
the folder given by the hash the manifest holds for it, exported again with
the code as it is, and the SVG's hash compared. A record's own hash may
differ from the one listed: a record holds its image's hash and the
generator's version, and the manifest was written from another generation of
the same scenes. Writes nothing.

    uv run python .scratch/shadow-fade/by-hand/scene-export-manifest.py <a folder holding the tiny dataset>
"""

import hashlib
import json
import sys
from pathlib import Path

from core_ultra import scene_export

manifest = json.loads(Path("artifacts/scene-export/tiny-v1/manifest.json").read_text())
folder = Path(sys.argv[1])
same = 0
for entry in manifest["files"]:
    path = folder / "records" / f"{entry['record']}.json"
    data = path.read_bytes()
    record = json.loads(data)
    svg = scene_export.to_svg(scene_export.from_record(record, path))
    found = hashlib.sha256(svg.encode()).hexdigest()
    elevations = sorted({element["style"]["elevation"] for element in record["target"]["scene"]["elements"]})
    print(f"{entry['file']:<32} record hash {'as listed' if hashlib.sha256(data).hexdigest() == entry['record_sha256'] else 'NOT as listed'}; elevations {elevations}; SVG {'the same' if found == entry['sha256'] else 'DIFFERENT'}")
    same += found == entry["sha256"]
print(f"{same} of {len(manifest['files'])} SVGs have the hash the manifest holds")
