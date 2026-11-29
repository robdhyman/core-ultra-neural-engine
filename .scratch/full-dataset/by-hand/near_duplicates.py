"""How near the near-duplicates of a written dataset are (issue #11, by hand).

    uv run python .scratch/full-dataset/by-hand/near_duplicates.py artifacts/datasets/full-v1

For every group of near-duplicates (records whose model inputs are equal once
the length and measured width of every text are left out), each record's
target scene is compared with the group's first: how many elements have another
box, which elements they are, and whether any style value differs. It also says
what a split made session by session would have divided.
"""
import collections, json, sys
from pathlib import Path

folder = Path(sys.argv[1])
manifest = json.loads((folder / "manifest.json").read_text())
groups = collections.defaultdict(list)
for entry in manifest["records"]:
    groups[entry["near_duplicate_sha256"]].append(entry)
shared = [members for members in groups.values() if len({e["session"] for e in members}) > 1]
print("records", len(manifest["records"]), "near-duplicate groups", len(groups), "of them in more than one session", len(shared), "holding", sum(map(len, shared)), "records")
print("largest group", max(map(len, groups.values())), "records")

compared = differing = 0
moved = collections.Counter(); per_pair = collections.Counter(); styles = 0; total_elements = 0; worst = 0.0
for members in groups.values():
    if len(members) < 2:
        continue
    scenes = [json.loads((folder / e["file"]).read_text())["target"]["scene"]["elements"] for e in members]
    first = {element["id"]: element for element in scenes[0]}
    for scene in scenes[1:]:
        compared += 1
        changed = 0
        assert [element["id"] for element in scene] == list(first)
        for element in scene:
            base = first[element["id"]]
            total_elements += 1
            distance = max(abs(element["box"][k] - base["box"][k]) for k in ("x", "y", "width", "height"))
            if distance > 0:
                changed += 1; moved[element["id"].split(":")[0]] += 1; worst = max(worst, distance)
            if element["style"] != base["style"]:
                styles += 1
        per_pair[changed] += 1
        differing += bool(changed)
print("targets compared with their group's first", compared, "| with any box that differs", differing)
print("elements with another box, per compared target", dict(sorted(per_pair.items())))
print("which elements", dict(moved), "| largest difference of a box, in viewport units", round(worst, 1))
print("elements whose style differs", styles, "of", total_elements)
by_session_split = sum(len(members) for members in shared)
print("records a split by session could have separated from a near-duplicate", by_session_split, f"({by_session_split / len(manifest['records']):.1%})")
