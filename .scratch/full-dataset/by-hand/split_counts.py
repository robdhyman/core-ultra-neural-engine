"""The size of each split of a written dataset under given split rules (issue #11, by hand).

    uv run python .scratch/full-dataset/by-hand/split_counts.py configs/splits/v1.json <dataset folder> ...

Reads a dataset's manifest and applies the rules to the designs of its
records, whatever rules the dataset was generated with. Used to compare the
candidate sizes of the full dataset under the rules as they were frozen.
"""
import collections, json, sys
from pathlib import Path
from core_ultra import splits

rules = splits.load(sys.argv[1])
for folder in sys.argv[2:]:
    manifest = json.loads((Path(folder) / "manifest.json").read_text())
    entries = manifest["records"]
    assignment = splits.assign(rules, (splits.design_of(entry) for entry in entries))
    records = collections.Counter(assignment[splits.design_of(entry)] for entry in entries)
    designs = collections.Counter(assignment.values())
    near = collections.defaultdict(set)
    for entry in entries:
        if "near_duplicate_sha256" in entry:
            near[entry["near_duplicate_sha256"]].add(entry["session"])
    shared = sum(1 for entry in entries if len(near.get(entry.get("near_duplicate_sha256"), ())) > 1)
    print(Path(folder).name, "records", len(entries), "designs", len(assignment), "| near-duplicate in another session", shared)
    for split in splits.SPLITS:
        print(f"  {split:<18} {records[split]:>6} records {designs[split]:>4} designs")
