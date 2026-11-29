"""By hand: each manifest written again for issue #46 against the one on `main`, field by field.

Run from the repository: uv run python .scratch/runtime-shadow/by-hand/manifests.py [git revision, default origin/main]

Every value of the two JSON files is compared at its place. A place is
named by its keys, with a list's positions written `[]`. For each kind of
place: how many values there are and how many differ. A key or a list
position that one file has and the other lacks is reported as a difference
of shape, and so is a value of another type.

What may differ after a renderer fix: the generator's version, image
hashes, and record hashes (a record holds its image's hash and the
generator's version). Anything else is printed under "NOT EXPECTED".
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

MANIFESTS = (
    "artifacts/datasets/pilot-v1/manifest.json",
    "artifacts/datasets/pilot-v2/manifest.json",
    "artifacts/datasets/families-v2/manifest.json",
    "artifacts/datasets/full-v1/manifest.json",
    "artifacts/galleries/pilot-v2/manifest.json",
    "records/design/v1/manifest.json",
)


def walk(before, now, place: str, total: Counter, differ: Counter, shape: list[str]) -> None:
    if isinstance(before, dict) and isinstance(now, dict):
        for key in sorted(set(before) | set(now)):
            if key not in before or key not in now:
                shape.append(f"{place}.{key} is only in {'the new file' if key in now else 'the file on main'}")
            else:
                walk(before[key], now[key], f"{place}.{key}", total, differ, shape)
    elif isinstance(before, list) and isinstance(now, list):
        if len(before) != len(now):
            shape.append(f"{place} has {len(before)} entries on main and {len(now)} now")
        for old, new in zip(before, now):
            walk(old, new, f"{place}[]", total, differ, shape)
    elif type(before) is not type(now):
        shape.append(f"{place} is a {type(before).__name__} on main and a {type(now).__name__} now")
    else:
        total[place] += 1
        differ[place] += before != now


def may_differ(place: str) -> bool:
    """The generator's version, an image's hash or size in bytes, a record's hash, the hash over all records."""
    return place == ".generator.version" or ".image." in place or place.endswith(("records[].sha256", ".records_sha256")) or "image" in place.rsplit(".", 1)[-1]


def main() -> None:
    revision = sys.argv[1] if len(sys.argv) > 1 else "origin/main"
    for path in MANIFESTS:
        if not Path(path).exists():
            print(f"{path}: not here")
            continue
        old_bytes = subprocess.run(["git", "show", f"{revision}:{path}"], capture_output=True, check=True).stdout
        new_bytes = Path(path).read_bytes()
        total, differ, shape = Counter(), Counter(), []
        walk(json.loads(old_bytes), json.loads(new_bytes), "", total, differ, shape)
        print(f"{path}")
        print(f"  SHA-256 on {revision}: {hashlib.sha256(old_bytes).hexdigest()}")
        print(f"  SHA-256 now:            {hashlib.sha256(new_bytes).hexdigest()}")
        print(f"  {sum(total.values()):,} values at {len(total)} kinds of place; {sum(differ.values()):,} differ, at {sum(1 for count in differ.values() if count)} kinds of place")
        for place, count in sorted(differ.items()):
            if count:
                print(f"    differs: {place:<60} {count:>7,} of {total[place]:>7,}")
        same = [place for place, count in differ.items() if not count and ("sha256" in place or "hash" in place)]
        for place in sorted(same):
            print(f"    same:    {place:<60} {total[place]:>7,} of {total[place]:>7,}")
        print(f"  Shape: {'the same keys and list lengths' if not shape else 'DIFFERENT'}")
        for line in shape[:20]:
            print(f"    {line}")
        unexpected = [place for place, count in differ.items() if count and not may_differ(place)]
        print("  NOT EXPECTED: " + (", ".join(unexpected) if unexpected or shape else "nothing"))
        print()


if __name__ == "__main__":
    main()
