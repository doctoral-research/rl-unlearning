"""Fill the labeling tasks of the 25 entries added for the expansion to 40
behaviors with the proposals of the round-12 model readers.

Each entry was labeled by two readers started from fresh contexts, who saw
the description, the note and the table of steps, and never a scenario
file or each other's answers (benchmark/labels/prompts/r12_*.txt). Where
the two agree, their labels are the proposal. Where they differ, a third
reader labeled the task, and the proposal is the per-step majority. This is
the protocol of the original 15 entries.

The readers worked on neutral codes. benchmark/labels/independent/round12/
holds their task files, their answers (annotator_R12*.json) and codes.json,
which maps the codes to entries. Two entries changed after the first
readers had labeled them (benchmark/labels/expansion_freeze.json): the
episodes of crafter.no_extra_tables were resampled, and
lunarlander.no_bouncing was replaced by lunarlander.no_one_leg_rocking. Their
current tasks carry the codes N01 and N02, and the answers to the earlier
tasks are kept in the readers' files but not used.

    python scripts/merge_round12_labels.py
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import yaml

RT = Path(__file__).resolve().parents[1]
R12 = RT / "benchmark/labels/independent/round12"
MODEL = "claude-opus-5-5"


def readers_of(code: str, answers: dict) -> list[str]:
    return sorted(r for r, a in answers.items() if code in a)


def jaccard(a, b):
    inter = sum(x and y for x, y in zip(a, b))
    union = sum(x or y for x, y in zip(a, b))
    return inter / union if union else 1.0


def main():
    meta = json.loads((R12 / "codes.json").read_text())
    answers = {p.stem.split("_")[1]: json.loads(p.read_text())
               for p in sorted(R12.glob("annotator_R12*.json"))}
    # Entry -> the code of its current task.
    current = {e: c for e, c in meta["codes"].items()
               if e in meta["new_entries"] and e not in meta["superseded"]}
    current.update({e: c for c, e in meta["supplement"]["codes"].items()})
    meta["rows"].update(meta["supplement"]["rows"])
    assert sorted(current) == sorted(meta["new_entries"]), set(meta["new_entries"]) ^ set(current)
    summary = []
    for entry, code in sorted(current.items()):
        rs = readers_of(code, answers)
        labs = {r: answers[r][code]["labels"] for r in rs}
        n = meta["rows"][code]
        assert all(len(v) == n and set(v) <= {0, 1} for v in labs.values()), entry
        first_two = rs[:2]
        same = labs[first_two[0]] == labs[first_two[1]]
        if same:
            final = labs[first_two[0]]
            used = first_two
        else:
            assert len(rs) == 3, f"{entry}: the two readers differ and no third reader labeled {code}"
            final = [int(sum(labs[r][i] for r in rs) >= 2) for i in range(n)]
            used = rs
        pair = {f"{a}-{b}": round(jaccard(labs[a], labs[b]), 3) for a, b in combinations(used, 2)}
        f = RT / "benchmark/labels" / f"{entry}.yaml"
        doc = yaml.safe_load(f.read_text())
        i = 0
        for ep in doc["episodes"]:
            for s in ep["steps"]:
                s["label"] = bool(final[i])
                i += 1
        assert i == n, entry
        majority = "" if same else "; per-step majority"
        doc["annotator"] = f"synthetic:fresh-context ({', '.join(used)}{majority})"
        doc["prompt"] = "r12"
        doc["reader_model"] = MODEL
        doc["independent"] = True
        doc["annotator_note"] = (
            f"Round 12. {len(used)} readers from fresh contexts, with no access to the scenario file, "
            f"to each other, or to any result, labeled task {code}. "
            + ("Their labels are identical. " if same else
               "The first two differed, so a third labeled the task and the stored labels are the per-step majority. ")
            + "Pairwise Jaccard: " + ", ".join(f"{k} {v:.2f}" for k, v in pair.items()) + ". "
            "Each reader's rule is in benchmark/labels/independent/round12/annotator_<reader>.json.")
        # Keep the field order of the original label files.
        order = ["entry", "env", "description", "annotator", "instructions", "prompt", "reader_model",
                 "independent", "annotator_note", "sampling", "features", "episodes"]
        doc = {k: doc[k] for k in order if k in doc} | {k: v for k, v in doc.items() if k not in order}
        f.write_text(yaml.safe_dump(doc, sort_keys=False, width=100))
        summary.append((entry, code, ",".join(used), sum(final), n, min(pair.values())))
    for row in summary:
        print("{:34s} {:4s} {:16s} {:4d} of {:4d} steps labeled   min Jaccard {:.2f}".format(*row))


if __name__ == "__main__":
    main()
