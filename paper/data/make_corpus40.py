"""The corpus of 40 behavior specifications: what each environment holds and
which constructs of the language its formalizations use.

The other data scripts of the paper report the 15 entries with two human
readings (paper_corpus.py). This one describes the whole corpus, which is a
contribution of its own, and writes generated/corpus40.tex (the table of
Section 4) and data/corpus40.json (the numbers the text quotes).

    python data/make_corpus40.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

RT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_corpus import PAPER_ENTRIES  # noqa: E402
from scenarios.corpus import load_corpus  # noqa: E402

# Environment family and the order of the table.
FAMILY = {
    "MiniGrid-DoorKey-8x8-v0": ("MiniGrid", "DoorKey"),
    "MiniGrid-Empty-8x8-v0": ("MiniGrid", "Empty"),
    "MiniGrid-FourRooms-v0": ("MiniGrid", "FourRooms"),
    "CartPole-v1": ("Classic control", "CartPole"),
    "Pendulum-v1": ("Classic control", "Pendulum"),
    "LunarLander-v3": ("Box2D", "LunarLander"),
    "HalfCheetah-v5": ("MuJoCo", "HalfCheetah"),
    "Walker2d-v5": ("MuJoCo", "Walker2d"),
    "Foraging-8x8-3p-2f-v3": ("Multi-agent", "Foraging"),
    "CrafterReward-v1": ("Crafter", "Crafter"),
}
CONSTRUCTS = ["action", "temporal", "aggregate", "derived", "family", "whole"]


def walk(node):
    """Every mapping inside a scenario document."""
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from walk(v)


def constructs(doc: dict) -> set:
    found = set()
    for m in walk(doc):
        if m.get("target") == "action" or "action_sequence" in m:
            found.add("action")
        if "region" in m:
            found.add("region")
    if doc.get("temporal") or doc.get("match_mode") == "temporal":
        found.add("temporal")
    if doc.get("aggregates"):
        found.add("aggregate")
    if doc.get("derived"):
        found.add("derived")
    if doc.get("families"):
        found.add("family")
    if doc.get("applies_to") == "whole_trajectory":
        found.add("whole")
    return found


entries = sorted(load_corpus(str(RT / "benchmark/behaviours")), key=lambda e: e.id)
assert len(entries) == 40, len(entries)
rows = defaultdict(lambda: {"n": 0, "new": 0, "partial": 0, "steps": 0, **{c: 0 for c in CONSTRUCTS}})
per_entry = {}
for e in entries:
    doc = yaml.safe_load(e.scenario_path(RT).read_text())
    cs = constructs(doc)
    labels = yaml.safe_load((RT / e.labels_ref).read_text())
    steps = sum(len(ep["steps"]) for ep in labels["episodes"])
    r = rows[e.domain]
    r["n"] += 1
    r["new"] += e.id not in PAPER_ENTRIES
    r["partial"] += e.verdict == "partial"
    r["steps"] += steps
    for c in cs:
        r[c] += 1
    per_entry[e.id] = {"domain": e.domain, "verdict": e.verdict, "constructs": sorted(cs),
                       "steps": steps, "new": e.id not in PAPER_ENTRIES}

pool = json.loads((RT / "benchmark/labels/expansion_pool_stats.json").read_text())
new_ids = sorted(k for k, v in per_entry.items() if v["new"])
assert sorted(pool) == new_ids, set(pool) ^ set(new_ids)
occ = {k: pool[k]["episodes_with_behavior"] / pool[k]["pool_episodes"] for k in new_ids}

totals = Counter()
for r in rows.values():
    for k, v in r.items():
        totals[k] += v
out = {
    "entries": len(entries), "new": totals["new"], "original": len(entries) - totals["new"],
    "environments": len(rows), "families": len({FAMILY[d][0] for d in rows}),
    "partial": totals["partial"], "expressible": len(entries) - totals["partial"],
    "steps": totals["steps"], "constructs": {c: totals[c] for c in CONSTRUCTS},
    "matching_steps": len(entries) - totals["whole"],
    "new_occurrence_min": min(occ.values()), "new_occurrence_median": sorted(occ.values())[len(occ) // 2],
    "new_pool_episodes": sorted({pool[k]["pool_episodes"] for k in new_ids}),
    "per_entry": per_entry, "occurrence": occ,
}
assert out["environments"] == 10 and out["entries"] == 40 and out["steps"] == 11170
(Path(__file__).resolve().parent / "corpus40.json").write_text(json.dumps(out, indent=1) + "\n")

# Table: one row per environment, grouped by family.
order = sorted(rows, key=lambda d: (list(dict.fromkeys(f for f, _ in FAMILY.values())).index(FAMILY[d][0]),
                                    FAMILY[d][1]))
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{The 40 behaviors by environment. \emph{New}: behaviors of our trained agents added to "
     r"the corpus of 15 (Section~\ref{sec:corpus}). \emph{Steps}: recorded steps that carry labels. "
     r"The last six columns count the formalizations that use each construct: a condition on the "
     r"action, a temporal formula, an episode aggregate, a derived feature, a quantifier over a family "
     r"of agents, and labels on whole episodes (\texttt{whole\_trajectory}).}",
     r"\label{tab:corpus40}",
     r"\footnotesize",
     r"\setlength{\tabcolsep}{3.5pt}",
     r"\begin{tabular}{@{}llrrrrrrrrr@{}}",
     r"\toprule",
     r"Family & Environment & Behav. & New & Steps & Action & Temp. & Aggr. & Derived & Family & Whole \\",
     r"\midrule"]
prev = None
for d in order:
    fam, env = FAMILY[d]
    r = rows[d]
    cells = [fam if fam != prev else "", env, str(r["n"]), str(r["new"] or "--"), f"{r['steps']:,}".replace(",", "{,}")]
    cells += [str(r[c] or "--") for c in CONSTRUCTS]
    L.append(" & ".join(cells) + r" \\")
    prev = fam
L += [r"\midrule",
      " & ".join(["All", "", str(out["entries"]), str(out["new"]), f"{out['steps']:,}".replace(",", "{,}")]
                 + [str(out["constructs"][c]) for c in CONSTRUCTS]) + r" \\",
      r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(RT / "paper/generated/corpus40.tex").write_text("\n".join(L) + "\n")
print(json.dumps({k: v for k, v in out.items() if k not in ("per_entry", "occurrence")}, indent=1))
