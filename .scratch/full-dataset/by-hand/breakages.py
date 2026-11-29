"""Deliberate breakages of the split rules, one at a time (issue #11, by hand).

Each entry changes one place in the code, runs tests/test_cli_data_splits.py
and puts the code back. CAUGHT means a test failed, which is what is wanted.
Run from the repository root, with nothing else running the tests or
generating a dataset:

    uv run python .scratch/full-dataset/by-hand/breakages.py

Words after the command run only the entries whose names hold one of them.
PYTEST_K, if set, is passed to pytest as -k: on 2026-11-28 the script was run
in a copy of the repository that is no git checkout, with PYTEST_K="not full",
which leaves out the tests that read the committed manifest of the full
dataset and ask git what it keeps.

The patterns are the code as it was on 2026-11-28. A pattern that no longer
matches is reported as SKIPPED, never as caught.
"""
import os, subprocess, sys
from pathlib import Path
S = Path('src/core_ultra/splits.py'); G = Path('src/core_ultra/generator.py'); C = Path('src/core_ultra/cli.py')
M = [
 ("a held-out family is trained on", S, "held = dict.fromkeys(given, HELD_OUT_FAMILIES)", "held = dict.fromkeys(given, TRAIN)"),
 ("held-out pairs are not held out", S, "elif (family, preset) in rules.held_out_pairs:\n            held = dict.fromkeys(given, HELD_OUT_PAIRS)", "elif False:\n            held = {}"),
 ("no viewport size goes to validation", S, "if len(ranked) >= 3:\n                held[ranked[1]] = VALIDATION", "if False:\n                pass"),
 ("the last viewport size is not left to train on", S, "if len(ranked) >= 2:\n                held[ranked[0]] = TEST", "if len(ranked) >= 1:\n                held[ranked[0]] = TEST"),
 ("viewport sizes ranked without the seed", S, 'f"{seed}/{family}/{preset}/{float(viewport[0])!r}x{float(viewport[1])!r}"', 'f"{family}/{preset}/{float(viewport[0])!r}x{float(viewport[1])!r}"'),
 ("viewport sizes ranked without the pair", S, 'f"{seed}/{family}/{preset}/{float(viewport[0])!r}x{float(viewport[1])!r}"', 'f"{seed}/{float(viewport[0])!r}x{float(viewport[1])!r}"'),
 ("a split decided session by session", G, "            entry[\"split\"] = assignment[split_rules.design_of(entry)]", "            entry[\"split\"] = assignment[split_rules.design_of(entry)] if int(entry[\"session\"].rsplit('-', 1)[1]) % 2 or assignment[split_rules.design_of(entry)] != 'train' else 'test'"),
 ("divided records are written all the same", G, "        if divided or manifest[\"splits\"][\"stress_tests\"][\"records_in_a_split\"]:", "        if False:"),
 ("near-duplicates are identical inputs only", S, "{name: value for name, value in element.items() if name not in NEAR_DUPLICATE_IGNORES} for element", "dict(element) for element"),
 ("near-duplicates ignore the text's length only", S, 'NEAR_DUPLICATE_IGNORES = ("text_length", "text_width")', 'NEAR_DUPLICATE_IGNORES = ("text_length",)'),
 ("the check does not look for divided groups", S, "            if len(held) > 1:\n                where", "            if False:\n                where"),
 ("the check does not look for divided sessions", S, "zip(RELATIONS, (session, state, identical, near), strict=True)", "zip(RELATIONS, (record_id, state, identical, near), strict=True)"),
 ("the check does not look for divided application states", S, "zip(RELATIONS, (session, state, identical, near), strict=True)", "zip(RELATIONS, (session, record_id, identical, near), strict=True)"),
 ("the check does not look for identical inputs", S, "zip(RELATIONS, (session, state, identical, near), strict=True)", "zip(RELATIONS, (session, state, record_id, near), strict=True)"),
 ("the check does not look for near-duplicates", S, "zip(RELATIONS, (session, state, identical, near), strict=True)", "zip(RELATIONS, (session, state, identical, identical), strict=True)"),
 ("the check does not hold a record to the rules", S, "        if record_id in split_of and split_of[record_id] != expected:", "        if False:"),
 ("the check takes a record's design from the manifest", S, "        designs[record_id] = design\n", "        designs[record_id] = design_of(entry)\n"),
 ("the check does not hold the manifest's entry to the record", S, '        if design_of(entry) != design or entry["session"] != session or entry["application_state"] != state:', "        if False:"),
 ("the check does not compare the near-duplicate hash", S, '        if entry.get("near_duplicate_sha256") != near:', "        if False:"),
 ("the check does not compare the rules' hash", S, '    if named["sha256"] != rules.sha256:', "    if False:"),
 ("the check does not compare the counts", S, "    if recorded != counted:", "    if False:"),
 ("the check lets a held-out family into another split", S, "        if family in rules.held_out_families and split != HELD_OUT_FAMILIES:", "        if False:"),
 ("the check lets a stress test into a split", S, '        if entry.get("split") is not None:\n            found.append(f"stress test', '        if False:\n            found.append(f"stress test'),
 ("a manifest that cannot be read gives a traceback", S, "    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:\n        return [f\"the manifest's splits", "    except KeyError as error:\n        return [f\"the manifest's splits"),
 ("data check does not check the splits", G, '            problems += [f"splits: {problem}" for problem in split_rules.problems(manifest, read, config.splits)]', "            pass"),
 ("splits without rules are let through", G, '            problems.append("the manifest has splits and the configuration names no split rules")', "            pass"),
 ("rules that do not fit the dataset are used", G, 'problems += [f"splits: {problem}" for problem in split_rules.fits(rules, raw["layout_families"], raw["visual_presets"])]', "pass"),
 ("rules that leave nothing to train on fit", S, "    if not trained:\n        problems.append", "    if False:\n        problems.append"),
 ("a family held out pair by pair fits", S, "            if not any(other == family for other, _ in trained):", "            if False:"),
 ("a preset held out in every family fits", S, "            if not any(other == preset for _, other in trained):", "            if False:"),
 ("a pair held out twice over is allowed", S, "        if family in families:\n            problems.append", "        if False:\n            problems.append"),
 ("an unknown field of the rules is allowed", S, "problems = [f\"{name!r} is not a field of split rules\" for name in sorted(set(raw) - set(_FIELDS), key=str)]", "problems = []"),
 ("a folder named as the rules gives a traceback", S, "    except OSError as error:\n        raise SplitRulesError", "    except ZeroDivisionError as error:\n        raise SplitRulesError"),
 ("rules that are no JSON give a traceback", S, "    except (ValueError, RecursionError) as error:", "    except json.JSONDecodeError as error:"),
 ("sessions counted as records", S, '                "sessions": len({entry["session"] for entry in held}),', '                "sessions": len(held),'),
 ("designs counted as sessions", S, '                "designs": len({design_of(entry) for entry in held}),', '                "designs": len({entry["session"] for entry in held}),'),
 ("application states counted as sessions", S, '                "application_states": len({entry["application_state"] for entry in held}),', '                "application_states": len({entry["session"] for entry in held}),'),
 ("density counted as content length", S, '"by_density": by(lambda entry: facets[entry["id"]]["density"]),', '"by_density": by(lambda entry: str(facets[entry["id"]]["content_length"])),'),
 ("one element state counted for a record", S, 'for state in facets[entry["id"]]["element_states"]).items()))', 'for state in facets[entry["id"]]["element_states"][:1]).items()))'),
 ("what is never trained on left empty", S, '"never_trained_on": never_trained_on(rules, conditions, trained, presets),', '"never_trained_on": {"factor_values": [], "factor_value_pairs": {}, "visual_preset_with_factor_value": []},'),
 ("held-out pairs counted as trained on", S, "    trained_pairs = [(family, preset) for family in trained for preset in presets if (family, preset) not in rules.held_out_pairs]", "    trained_pairs = [(family, preset) for family in trained for preset in presets]"),
 ("the rules named without their hash", S, '"file": rules_file, "sha256": rules.sha256}', '"file": rules_file, "sha256": ""}'),
 ("the hash is of the parsed rules, not the file", S, "sha256=hashlib.sha256(data).hexdigest(),", "sha256=hashlib.sha256(json.dumps(raw).encode()).hexdigest(),"),
 ("the split written into the record", G, '            record_file = f"records/{record_id}.json"\n            record_bytes = _json_bytes(record)', '            record_file = f"records/{record_id}.json"\n            record_bytes = _json_bytes({**record, "split": "train"} if config.splits else record)'),
 ("a stress test given a split", G, '        "codes": list(codes),\n    }', '        "codes": list(codes),\n        **({"split": "train"} if config.splits else {}),\n    }'),
 ("the splits not printed", C, '        sys.stdout.write(splits.to_text(manifest["splits"]))', "        pass"),
 ("groups in more than one session not counted", S, 'shared = [members for members in groups.values() if len({entry["session"] for entry in members}) > 1]', "shared = []"),
 ("held-out viewport sizes not listed", S, "            if assignment[(family, preset, viewport)] in (VALIDATION, TEST)", "            if assignment[(family, preset, viewport)] in (TEST,)"),
 ("splits written for a dataset that names no rules", G, '    if config.splits is not None:\n        conditions =', '    if True:\n        conditions ='),
]
only = sys.argv[1:]
for name, path, old, new in M:
    if only and not any(word in name for word in only):
        continue
    original = path.read_text()
    if original.count(old) != 1:
        print(f"SKIPPED  {name}: pattern found {original.count(old)} times", flush=True); continue
    path.write_text(original.replace(old, new))
    try:
        select = ["-k", os.environ["PYTEST_K"]] if os.environ.get("PYTEST_K") else []
        r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_cli_data_splits.py", "-q", "-x", "--no-header", "-p", "no:cacheprovider", *select], capture_output=True, text=True)
    finally:
        path.write_text(original)
    last = [l for l in r.stdout.splitlines() if l.startswith("FAILED") or l.startswith("ERROR")]
    print(("CAUGHT   " if r.returncode else "MISSED   ") + name + (": " + last[0][:150] if last else ""), flush=True)
