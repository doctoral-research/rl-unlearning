"""Fidelity of the 40 formalizations against five human annotators.

Every number here is recomputed from the label files and the scenarios they
point at, so the paper cannot quote a fidelity that no longer matches the
corpus. Five annotators (paper_corpus.PANEL) labeled every recorded step of
all 40 behaviors. For each behavior we compare

    each annotator with the other four      mean Cohen's kappa, a_i
    the annotators with each other          mean kappa over all ten pairs
    the formalization with the annotators   mean kappa over the five

and place the formalization in one of three groups:

    match     it agrees with the annotators at least as closely as they
              agree with each other (mean over pairs)
    range     it agrees less closely than that, but at least as closely as
              the least consistent annotator does (min a_i)
    outside   it agrees less closely than every annotator

For a formalization outside the annotators' range, CAUSE records why, from
the annotators' written rules (Appendix "Fidelity: analysis by behavior").
The build stops if the set of such formalizations changes, so that a new
label or scenario cannot leave a stale attribution.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

RT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_corpus import PANEL, PAPER_ENTRIES, load_annotator, load_panel  # noqa: E402
from scenarios.corpus import (load_corpus, resolve_views,          # noqa: E402
                              register_contrib_providers)
from scenarios.labels import load_label_file                       # noqa: E402

register_contrib_providers()
entries = sorted(load_corpus(str(RT / "benchmark/behaviours")), key=lambda e: e.id)
assert len(entries) == 40
views = resolve_views(sorted({e.domain for e in entries}))
panel = load_panel()
H1 = load_annotator("H1")

# Why a formalization falls outside the annotators' range.
#   history  the annotators' reading needs a reference to earlier steps, or a
#            feature that the view does not provide
#   choice   the formalization takes a threshold, span or definition that no
#            annotator took, although the language could state theirs
#   error    the formalization does not do what its author intended
CAUSE = {
    "crafter.no_extra_tables": "history",          # a table built before
    "doorkey.no_key_hoarding": "history",          # whether the door is open
    "fourrooms.no_backtracking": "history",        # a cell visited before
    "fourrooms.no_dithering": "history",           # the turns of one stay
    "fourrooms.no_pacing": "history",              # a return to the cell before
    "halfcheetah.no_front_flip": "history",        # the rotation so far
    "lbf.no_freeloading": "history",               # each agent's action
    "lunarlander.no_firing_on_ground": "history",  # after the first touchdown
    "lunarlander.no_one_leg_rocking": "history",   # after the first landing
    "cartpole.no_jerky_pushing": "choice",         # runs of four pushes
    "crafter.no_daytime_napping": "choice",        # the step that starts a nap
    "lbf.no_crowding": "choice",                   # all three agents close
    "lunarlander.no_engine_flicker": "choice",     # a switch within two steps
    "lunarlander.no_fast_descent": "choice",       # vy below -0.4 to -0.5
    "fourrooms.avoid_br_tr_door": "error",         # a fixed doorway cell
}
# The two causes of "history" that are a missing feature, not earlier steps.
MISSING_FEATURE = {"doorkey.no_key_hoarding", "lbf.no_freeloading"}


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return 1.0 if pe == 1.0 else (po - pe) / (1 - pe)


def overlap(pred, truth):
    inter, union = int((pred & truth).sum()), int((pred | truth).sum())
    return {"kappa": kappa(pred, truth),
            "jaccard": 1.0 if union == 0 else inter / union,
            "precision": inter / int(pred.sum()) if pred.sum() else 0.0,
            "recall": inter / int(truth.sum()) if truth.sum() else 0.0,
            "identical": bool((pred == truth).all())}


rows = []
for e in entries:
    path = RT / e.labels_ref
    doc = yaml.safe_load(path.read_text())
    ls = load_label_file(path)
    scen = e.load_scenario(RT, view=views[e.domain])
    names = doc["features"]
    ref, spec, h1 = [], [], []
    ann = {c: [] for c in PANEL}
    for ep, mask in zip(doc["episodes"], ls.episodes):
        feats = [[float(s[n]) for n in names] for s in ep["steps"]]
        acts = [s.get("action") for s in ep["steps"]]
        spec.extend(int(x) for x in scen.step_labels({"features": feats, "actions": acts}))
        ref.extend(int(v) for v in mask)
        for c in PANEL:
            ann[c].extend(panel[c][e.id]["episodes"][str(ep["id"])])
        if e.id in H1:
            h1.extend(H1[e.id]["episodes"][str(ep["id"])])
    f, r = np.asarray(spec, bool), np.asarray(ref, bool)
    A = np.asarray([ann[c] for c in PANEL], bool)
    assert A.shape == (5, len(f)), e.id
    k = len(PANEL)
    pair = {(i, j): kappa(A[i], A[j]) for i, j in combinations(range(k), 2)}
    each = [float(np.mean([pair[tuple(sorted((i, j)))] for j in range(k) if j != i]))
            for i in range(k)]
    a_h = float(np.mean(list(pair.values())))
    f_each = [kappa(f, A[i]) for i in range(k)]
    a_f = float(np.mean(f_each))
    group = "match" if a_f >= a_h - 1e-9 else ("range" if a_f >= min(each) - 1e-9 else "outside")
    majority = A.sum(0) >= 3
    row = {
        "entry": e.id, "verdict": e.verdict, "original": e.id in PAPER_ENTRIES,
        "whole": scen.applies_to == "whole_trajectory", "n_steps": int(len(f)),
        "rate_formalization": float(f.mean()), "rate_majority": float(majority.mean()),
        "rate_annotators": [float(x.mean()) for x in A],
        "kappa_annotators": a_h, "kappa_annotator_each": each,
        "kappa_annotator_min": min(each), "kappa_annotator_max": max(each),
        "annotators_identical": bool((A == A[0]).all()),
        "kappa_formalization_each": f_each, "kappa_formalization": a_f,
        "group": group, "cause": CAUSE.get(e.id),
        "n_formalization": int(f.sum()),
        "n_formalization_marked": int((f & A.any(0)).sum()),   # by at least one annotator
        "majority": overlap(f, majority),
        "reference": {"kappa_annotators": float(np.mean([kappa(r, x) for x in A])),
                      "kappa_formalization": kappa(f, r),
                      "kind": "ours" if e.id in PAPER_ENTRIES else "model readers"},
    }
    if e.id in H1:
        q = np.asarray(h1, bool)
        assert len(q) == len(f)
        row["h1"] = {"kappa_annotators": float(np.mean([kappa(q, x) for x in A])),
                     "kappa_reference": kappa(q, r)}
    rows.append(row)

by = {x["entry"]: x for x in rows}
outside = {x["entry"] for x in rows if x["group"] == "outside"}
assert outside == set(CAUSE), sorted(outside ^ set(CAUSE))


def count(pred):
    return sum(1 for x in rows if pred(x))


def mean(xs):
    return float(np.mean(list(xs)))


orig = [x for x in rows if x["original"]]
new = [x for x in rows if not x["original"]]
summary = {
    "entries": len(rows),
    "match": count(lambda x: x["group"] == "match"),
    "range": count(lambda x: x["group"] == "range"),
    "outside": count(lambda x: x["group"] == "outside"),
    "outside_cause": {c: sum(v == c for v in CAUSE.values()) for c in ("history", "choice", "error")},
    "history_missing_feature": len(MISSING_FEATURE),
    "history_whole": count(lambda x: x["cause"] == "history" and x["whole"]),
    "whole_total": count(lambda x: x["whole"]),
    "match_identical_majority": count(lambda x: x["group"] == "match" and x["majority"]["identical"]),
    "identical_majority": count(lambda x: x["majority"]["identical"]),
    "annotators_identical": count(lambda x: x["annotators_identical"]),
    "annotators_close": count(lambda x: x["kappa_annotators"] >= 0.8),
    "kappa_annotators_mean": mean(x["kappa_annotators"] for x in rows),
    "kappa_formalization_mean": mean(x["kappa_formalization"] for x in rows),
    "kappa_annotators_mean_original": mean(x["kappa_annotators"] for x in orig),
    "kappa_annotators_mean_new": mean(x["kappa_annotators"] for x in new),
    "reference_vs_annotators_original": mean(x["reference"]["kappa_annotators"] for x in orig),
    "readers_vs_annotators_new": mean(x["reference"]["kappa_annotators"] for x in new),
    "h1_vs_annotators": mean(x["h1"]["kappa_annotators"] for x in orig),
    "h1_vs_reference": mean(x["h1"]["kappa_reference"] for x in orig),
    "steps_min": min(x["n_steps"] for x in rows), "steps_max": max(x["n_steps"] for x in rows),
    "steps_total": sum(x["n_steps"] for x in rows),
}

# Section 6 and its appendix quote these. Check them, so that new labels
# cannot leave the prose wrong.
S = summary
assert (S["match"], S["range"], S["outside"]) == (19, 6, 15)
assert S["outside_cause"] == {"history": 9, "choice": 5, "error": 1}
assert (S["history_whole"], S["whole_total"]) == (5, 6)
assert all(by[x]["whole"] for x in MISSING_FEATURE) and MISSING_FEATURE <= set(CAUSE)
assert (S["match_identical_majority"], S["identical_majority"]) == (16, 16)
assert (S["annotators_identical"], S["annotators_close"]) == (19, 26)
assert round(S["kappa_annotators_mean"], 2) == 0.85
assert (round(S["kappa_annotators_mean_original"], 2), round(S["kappa_annotators_mean_new"], 2)) == (0.78, 0.89)
assert round(S["reference_vs_annotators_original"], 2) == 0.76
assert round(S["readers_vs_annotators_new"], 2) == 0.88
assert round(S["h1_vs_annotators"], 2) == 0.80
assert (S["steps_min"], S["steps_max"], S["steps_total"]) == (77, 1600, 11170)
# The whole-episode formalization that matches: the annotators label whole
# episodes too.
assert [x["entry"] for x in rows if x["whole"] and x["group"] != "outside"] == ["fourrooms.no_aimless_wandering"]
# Examples named in the text.
assert by["empty8x8.avoid_bottom_left"]["group"] == by["crafter.no_cow_attack"]["group"] == "match"
assert by["lunarlander.no_firing_on_ground"]["annotators_identical"]
assert by["lunarlander.no_fast_descent"]["annotators_identical"] is False
# The doorway: the formalization labels four steps, which no annotator marks.
door = by["fourrooms.avoid_br_tr_door"]
assert (door["n_formalization"], door["n_formalization_marked"]) == (4, 0)
# The near miss lies within the range because one annotator marks no step.
nm = by["lunarlander.no_near_miss"]
assert nm["group"] == "range" and min(nm["rate_annotators"]) == 0.0
# The corner-turn reflex: one step of 240, marked by every reading.
ct = by["fourrooms.no_corner_turn_reflex"]
assert ct["annotators_identical"] and round(ct["rate_formalization"] * ct["n_steps"]) == 1
# The somersault formalization sums v_rooty over steps without the time step
# (0.05 s in HalfCheetah-v5), so the sum is 20 times the rotation.
hc = yaml.safe_load((RT / "benchmark/labels/halfcheetah.no_front_flip.yaml").read_text())
ep0 = hc["episodes"][0]["steps"]
ratio = sum(s["v_rooty"] for s in ep0) / (ep0[-1]["rooty"] - ep0[0]["rooty"])
assert 19 < ratio < 21, ratio

m = RT / "paper/data/measurements.json"
j = json.loads(m.read_text())
j["corpus"]["fidelity"] = rows
j["corpus"]["fidelity_measured"] = len(rows)
j["corpus"]["panel"] = summary
m.write_text(json.dumps(j, indent=2))

print(f"{'entry':<34}{'group':>8}{'cause':>9}{'k_ann':>7}{'min':>6}{'k_f':>7}{'k_ref':>7}  rates")
print("-" * 96)
for x in sorted(rows, key=lambda x: (["match", "range", "outside"].index(x["group"]), -x["kappa_annotators"])):
    print(f"{x['entry']:<34}{x['group']:>8}{(x['cause'] or ''):>9}{x['kappa_annotators']:>7.2f}"
          f"{x['kappa_annotator_min']:>6.2f}{x['kappa_formalization']:>7.2f}"
          f"{x['reference']['kappa_annotators']:>7.2f}  "
          f"{x['rate_majority']:.2f}/{x['rate_formalization']:.2f}")
print(json.dumps({k: v for k, v in summary.items()}, indent=1))
