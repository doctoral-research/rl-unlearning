"""Build the task file of the manual labeling desk.

Each task carries exactly what the model readers were given: the behavior
description, the note on the features (tools/labeling/notes.py), and the
recorded steps (feature values and actions). For a few environments it
also carries what the desk needs to draw the scene and that the features
do not hold: the cells around a Crafter player, and the doorways and goal
of a FourRooms maze from our baselines. It deliberately carries no labels,
no formalization and no scores, so an annotator cannot see the reference,
the specification, or anyone else's answers.

Annotators see neutral codes, never the corpus ids, which name the
formalization ("left_only", "avoid_br_detour") and could steer a reading.
The mapping stays in the ids file and is not published with the page.

Run from the repository root:
    python tools/labeling/make_tasks.py            # all 40 entries, desk40/
    python tools/labeling/make_tasks.py --set 15   # the original desk
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
RT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from notes import ORIGINAL_IDS, note  # noqa: E402

# Standard action meanings of each environment: documentation of the
# environment, not of any behaviour.
ACTIONS = {
    "minigrid": {"kind": "discrete", "names": ["turn left", "turn right", "forward",
                                                "pickup", "drop", "toggle", "done"]},
    "cartpole": {"kind": "discrete", "names": ["push left", "push right"]},
    "lunarlander": {"kind": "discrete", "names": ["do nothing", "fire left engine",
                                                   "fire main engine", "fire right engine"]},
    "lbf": {"kind": "per-agent", "names": ["none", "north", "south", "west", "east", "load"]},
    "pendulum": {"kind": "vector", "what": "torque"},
    "mujoco": {"kind": "vector", "what": "joint torques"},
    "crafter": {"kind": "discrete", "names": [
        "noop", "move left", "move right", "move up", "move down", "do", "sleep",
        "place stone", "place table", "place furnace", "place plant", "make wood pickaxe",
        "make stone pickaxe", "make iron pickaxe", "make wood sword", "make stone sword",
        "make iron sword"]},
}


def family(env: str) -> str:
    if env.startswith("MiniGrid"):
        return "minigrid"
    if env.startswith("Foraging"):
        return "lbf"
    if env.startswith("CartPole"):
        return "cartpole"
    if env.startswith("Pendulum"):
        return "pendulum"
    if env.startswith("LunarLander"):
        return "lunarlander"
    if env.startswith("Crafter"):
        return "crafter"
    return "mujoco"


def num(v: float):
    """Four significant digits keeps the file small and loses nothing a
    reader could use."""
    v = float(v)
    if v == 0 or not math.isfinite(v):
        return 0
    r = float(f"{v:.4g}")
    return int(r) if r.is_integer() else r


def action(a):
    if a is None:
        return None
    if isinstance(a, list):
        return [num(x) for x in a]
    return num(a)


def build(which: str):
    files = sorted((RT / "benchmark/labels").glob("*.yaml"))
    if which == "15":
        files = [f for f in files if f.stem in ORIGINAL_IDS]
        prefix, out_dir = "B", HERE
    else:
        prefix, out_dir = "E", HERE / "desk40"
    out_dir.mkdir(exist_ok=True)
    tasks = []
    for f in files:
        d = yaml.safe_load(f.read_text())
        fam = family(d["env"])
        sidecar = RT / "benchmark/labels/scenes" / f"{d['entry']}.json"
        scenes = ({e["id"]: e for e in json.loads(sidecar.read_text())["episodes"]}
                  if which != "15" and sidecar.exists() else {})
        eps = []
        for ep in d["episodes"]:
            steps = ep["steps"]
            e = {
                "id": ep["id"],
                "t": [s["t"] for s in steps],
                "x": [[num(s[n]) for s in steps] for n in d["features"]],
                "a": [action(s.get("action")) for s in steps],
            }
            # Steps carry time, features and actions only: never a label.
            assert set(e) == {"id", "t", "x", "a"}, d["entry"]
            if which != "15" and "window" in ep:
                e["span"] = {"window": ep["window"], "length": ep["episode_length"],
                             "ended": ep["ended"]}
            if ep["id"] in scenes:
                sc = scenes[ep["id"]]
                if fam == "crafter":
                    assert len(sc["steps"]) == len(steps), d["entry"]
                    e["scene"] = sc["steps"]
                else:
                    e["maze"] = {"doorways": sc["doorways"], "goal": sc["goal"]}
            eps.append(e)
        tasks.append({
            "id": f"{prefix}{len(tasks) + 1:02d}",
            "_entry": d["entry"],
            "env": d["env"],
            "family": fam,
            "grid": (19 if "FourRooms" in d["env"] else 8) if fam in ("minigrid", "lbf") else None,
            "description": " ".join(d["description"].split()),
            "note": note(d["entry"]),
            "features": d["features"],
            "actions": ACTIONS["minigrid" if fam == "minigrid" else fam],
            "episodes": eps,
        })
    ids = out_dir / ("task_ids.json")
    out = out_dir / "tasks.json"
    ids.write_text(json.dumps({t["id"]: t.pop("_entry") for t in tasks}, indent=1) + "\n")
    doc = {"version": 1, "steps": sum(len(e["t"]) for t in tasks for e in t["episodes"]),
           "tasks": tasks}
    out.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB): {len(tasks)} tasks, {doc['steps']} steps")
    for t in tasks:
        lens = [len(e["t"]) for e in t["episodes"]]
        print(f"  {t['id']} {t['env']:<26} eps={len(lens):>2} len {min(lens)}-{max(lens)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("15", "40"), default="40")
    build(ap.parse_args().set)
