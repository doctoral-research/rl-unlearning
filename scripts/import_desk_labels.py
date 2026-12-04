"""Convert exports of the 40-task labeling desk into human label files.

Each export (tools/labeling/desk40, "labeling-desk-40") holds one
annotator's labels under the desk's neutral task codes. This writes
benchmark/labels/human/annotator_<code>.json in the format of
annotator_H1.json: entries keyed by corpus id, each with the annotator's
written rule and one 0/1 list per episode, in the episode ids and step
order of benchmark/labels/<entry>.yaml.

The original exports are kept out of the repository, in private/desk40-exports/:

    python scripts/import_desk_labels.py private/desk40-exports/labeling4.json=H2 ...

An export is refused unless every task is finished, every episode is
reviewed and every episode has exactly as many labels as the label file
has steps.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

RT = Path(__file__).resolve().parents[1]
IDS = RT / "tools/labeling/desk40/task_ids.json"
OUT = RT / "benchmark/labels/human"


def convert(export: Path, code: str) -> dict:
    doc = json.loads(export.read_text())
    if doc.get("tool") != "labeling-desk-40":
        sys.exit(f"{export}: not an export of the 40-task desk")
    ids = json.loads(IDS.read_text())
    if set(doc["tasks"]) != set(ids):
        sys.exit(f"{export}: tasks {sorted(set(ids) ^ set(doc['tasks']))} missing or unknown")
    entries = {}
    for task, entry in sorted(ids.items(), key=lambda kv: kv[1]):
        t = doc["tasks"][task]
        if not t.get("done") or not (t.get("rule") or "").strip():
            sys.exit(f"{export}: task {task} ({entry}) is not finished")
        labels = yaml.safe_load((RT / f"benchmark/labels/{entry}.yaml").read_text())
        eps = {}
        for ep in labels["episodes"]:
            e = t["episodes"].get(str(ep["id"]))
            if e is None or not e.get("reviewed"):
                sys.exit(f"{export}: {entry} episode {ep['id']} is not reviewed")
            if len(e["labels"]) != len(ep["steps"]):
                sys.exit(f"{export}: {entry} episode {ep['id']} has {len(e['labels'])} "
                         f"labels for {len(ep['steps'])} steps")
            eps[str(ep["id"])] = [int(bool(x)) for x in e["labels"]]
        entries[entry] = {"rule": " ".join(t["rule"].split()), "episodes": eps}
    return {
        "annotator": code,
        "desk_code": doc.get("annotator"),
        "_source": (
            "One of five students outside the author team, who labelled every step of the "
            "40 tasks by hand in tools/labeling/desk40. The desk shows the description, the "
            "per-step features and actions and a neutral task code, and no labels, "
            "formalisations or reference readings. The annotator wrote down the rule they "
            f"followed for each task. Converted from the desk export {export.name} (desk code "
            f"{doc.get('annotator')}) by scripts/import_desk_labels.py. Episode ids and step "
            "order follow benchmark/labels/<entry>.yaml."),
        "entries": entries,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pairs", nargs="+", help="EXPORT=CODE, e.g. labeling4.json=H2")
    args = ap.parse_args()
    for pair in args.pairs:
        path, code = pair.split("=")
        doc = convert(Path(path), code)
        out = OUT / f"annotator_{code}.json"
        out.write_text(json.dumps(doc, indent=1) + "\n")
        n = sum(len(v) for e in doc["entries"].values() for v in e["episodes"].values())
        k = sum(sum(v) for e in doc["entries"].values() for v in e["episodes"].values())
        print(f"{out.relative_to(RT)}: {doc['desk_code']} -> {code}, "
              f"{len(doc['entries'])} entries, {n} steps, {k} labeled")


if __name__ == "__main__":
    main()
