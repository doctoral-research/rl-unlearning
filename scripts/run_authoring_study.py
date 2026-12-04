"""Authoring study: can a model write the scenario a description asks for?

For every labelled corpus entry and every cell of a 2x2x2 design, a model
writes a scenario from the entry's one-sentence description, repairing
against the validator for up to `--max-attempts` candidates. The three
factors are the help the author gets:

    docs      the meaning of every feature, the environment's layout and
              its action encoding (benchmark/views/*.yaml)
    examples  the formalisations of the other corpus entries, each with
              its one-sentence description (leave-one-out)
    preview   after a candidate passes the validator, the model sees what
              it selects on the recorded episodes and replies ACCEPT or
              corrects it

The cell with none of them is the original stress test. The empirical
gate and the preview run on the entry's recorded episodes, the same
episodes the reference labels were made on. The final scenario is scored
on those episodes against the reference labels and against the
independent annotator's labels (H1), with Cohen's kappa and Jaccard
similarity. An entry with no accepted scenario scores as an empty
selection. The author never sees either set of labels.

Usage:
    python scripts/run_authoring_study.py --backend ollama:qwen2.5-coder:7b
    python scripts/run_authoring_study.py --backend ollama:qwen2.5-coder:7b --resume
    python scripts/run_authoring_study.py --dry-run /tmp/prompts
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

RT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RT / "src"))

from scenarios.authoring import author_scenario, build_prompt     # noqa: E402
from scenarios.backends import (                                   # noqa: E402
    BackendError, make_backend, ollama_model_info,
)
from scenarios.corpus import (                                     # noqa: E402
    PARTIAL, load_corpus, register_contrib_providers, resolve_views,
)
from scenarios.labels import load_label_file                       # noqa: E402
from scenarios.preview import label_preview                        # noqa: E402
from scenarios.viewdocs import check_docs_match_view, load_view_docs  # noqa: E402

CELLS = {
    "none": (False, False, False),
    "docs": (True, False, False),
    "examples": (False, True, False),
    "preview": (False, False, True),
    "docs+examples": (True, True, False),
    "docs+preview": (True, False, True),
    "examples+preview": (False, True, True),
    "docs+examples+preview": (True, True, True),
}
H1_FILE = RT / "benchmark/labels/human/annotator_H1.json"
OUT_DIR = RT / "experiments/outputs/authoring_study"
DRY_ENTRY = "fourrooms.avoid_br_detour"


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa, as in paper/data/make_fidelity_table.py."""
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return 1.0 if pe == 1.0 else (po - pe) / (1 - pe)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter, union = int((a & b).sum()), int((a | b).sum())
    return 1.0 if union == 0 else inter / union


def scenario_mask(scenario, trajectories) -> np.ndarray:
    if scenario is None:
        return np.zeros(sum(len(t["actions"]) for t in trajectories), bool)
    return np.concatenate([np.asarray(scenario.step_labels(t), bool)
                           for t in trajectories])


def score(mask, ref, h1) -> dict:
    return {
        "kappa_reference": kappa(mask, ref), "jaccard_reference": jaccard(mask, ref),
        "kappa_h1": kappa(mask, h1), "jaccard_h1": jaccard(mask, h1),
        "rate": float(mask.mean()), "rate_reference": float(ref.mean()),
        "rate_h1": float(h1.mean()), "n_steps": int(mask.size),
        "h1_labelled_none": bool(not h1.any()),
    }


def example_text(entry) -> str:
    """The entry's formalisation without comments, described by its
    corpus sentence."""
    doc = yaml.safe_load(entry.scenario_path(RT).read_text())
    doc["description"] = entry.description.strip()
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def prepare(entries, view_docs, person):
    """Everything an authoring run and its scoring need, per entry."""
    out = {}
    for e in entries:
        view = resolve_views([e.domain])[e.domain]
        docs = view_docs.get(e.domain)
        if docs is None:
            raise SystemExit(f"no view documentation for {e.domain}")
        check_docs_match_view(docs, view)
        doc = yaml.safe_load((RT / e.labels_ref).read_text())
        if doc["features"] != list(view.names):
            raise SystemExit(f"{e.id}: label features differ from the view")
        ls = load_label_file(RT / e.labels_ref)
        trajs, ref, h1 = [], [], []
        for ep, mask in zip(doc["episodes"], ls.episodes):
            trajs.append({
                "features": [[float(s[n]) for n in doc["features"]]
                             for s in ep["steps"]],
                "actions": [s.get("action") for s in ep["steps"]],
            })
            ref.extend(bool(v) for v in mask)
            h1.extend(bool(v) for v in person[e.id]["episodes"][str(ep["id"])])
        ref, h1 = np.asarray(ref, bool), np.asarray(h1, bool)
        assert len(ref) == len(h1)
        ours = e.load_scenario(RT, view=view)
        out[e.id] = {
            "entry": e, "view": view, "docs": docs, "trajectories": trajs,
            "ref": ref, "h1": h1, "partial": e.verdict == PARTIAL,
            "scenario_file": str(e.scenario_path(RT).resolve()),
            "formalization": score(scenario_mask(ours, trajs), ref, h1),
            "ours": ours,
        }
    return out


def examples_for(target_id, data):
    """Leave-one-out examples. An entry that shares the target's scenario
    file is left out too, since it would show the target's own
    formalisation under another description."""
    target_file = data[target_id]["scenario_file"]
    return [(d["entry"].description, example_text(d["entry"]))
            for k, d in sorted(data.items())
            if k != target_id and d["scenario_file"] != target_file]


def docs_digest() -> str:
    h = hashlib.sha256()
    for p in sorted((RT / "benchmark/views").glob("*.yaml")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def summarize(results, data, cells) -> str:
    """Per-cell summary. Kappa against H1 leaves out entries on which H1
    labelled no step, because there an empty selection (a failed entry)
    would score a perfect 1.0."""
    no_h1 = sorted(k for k, d in data.items() if not d["h1"].any())
    lines = [f"{'cell':<24}{'accepted':>9}{'k_ref med':>11}{'k_ref mean':>11}"
             f"{'k_H1 med':>10}{'k_H1 mean':>10}"]
    for cell in cells:
        rows = [r for r in results.get(cell, {}).values()]
        if not rows:
            continue
        kr = [r["scores"]["kappa_reference"] for r in rows]
        kh = [r["scores"]["kappa_h1"] for r in rows if r["entry"] not in no_h1]
        acc = sum(r["accepted"] for r in rows)
        lines.append(f"{cell:<24}{f'{acc}/{len(rows)}':>9}{np.median(kr):>11.2f}"
                     f"{np.mean(kr):>11.2f}{np.median(kh):>10.2f}{np.mean(kh):>10.2f}")
    fr = [d["formalization"]["kappa_reference"] for d in data.values()]
    fh = [d["formalization"]["kappa_h1"] for k, d in data.items() if k not in no_h1]
    lines.append(f"{'(our formalizations)':<24}{'':>9}{np.median(fr):>11.2f}"
                 f"{np.mean(fr):>11.2f}{np.median(fh):>10.2f}{np.mean(fh):>10.2f}")
    if no_h1:
        lines.append(f"k_H1 leaves out entries H1 labelled no step of: {', '.join(no_h1)}")
    return "\n".join(lines)


def dry_run(out_dir: Path, entry_id: str, data, cells) -> None:
    """Write the first prompt of every cell, plus an example of the
    confirmation prompt built from our own formalisation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    d = data[entry_id]
    e = d["entry"]
    for cell in cells:
        use_docs, use_ex, _ = CELLS[cell]
        prompt = build_prompt(
            e.description, view=d["view"], env_id=e.domain,
            docs=d["docs"] if use_docs else None,
            examples=examples_for(entry_id, data) if use_ex else None)
        path = out_dir / f"{entry_id}__{cell}.txt"
        path.write_text(prompt)
        print(f"{path}  ~{len(prompt) / 3.6:.0f} tokens")
    shown = label_preview(d["ours"], d["trajectories"], d["view"])
    confirm = build_prompt(
        e.description, view=d["view"], env_id=e.domain, docs=d["docs"],
        examples=examples_for(entry_id, data),
        previous=example_text(e), preview=shown)
    path = out_dir / f"{entry_id}__confirm_step_example.txt"
    path.write_text(confirm)
    print(f"{path}  ~{len(confirm) / 3.6:.0f} tokens "
          "(confirmation prompt, built from our own formalization)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", help="provider:model, e.g. ollama:qwen2.5-coder:7b")
    ap.add_argument("--cells", default="all",
                    help=f"comma-separated subset of {list(CELLS)}, or all")
    ap.add_argument("--entries", default="",
                    help="comma-separated entry ids (default: every labelled entry)")
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--gate", choices=("labels", "coverage"), default="labels",
                    help="labels: non-vacuity from step_labels, for every match "
                         "mode. coverage: the original gate, step modes only.")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--num-predict", type=int, default=1200,
                    help="raise for reasoning models (e.g. 8192 for gpt-oss)")
    ap.add_argument("--think", default=None,
                    help="ollama think option: true, false, low, medium, high")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", metavar="DIR", default=None,
                    help="write the first prompt of every cell and exit")
    ap.add_argument("--dry-run-entry", default=DRY_ENTRY)
    args = ap.parse_args()

    cells = list(CELLS) if args.cells == "all" else args.cells.split(",")
    unknown = [c for c in cells if c not in CELLS]
    if unknown:
        ap.error(f"unknown cells {unknown}; valid: {list(CELLS)}")

    register_contrib_providers()
    corpus = {e.id: e for e in load_corpus(str(RT / "benchmark/behaviours"))}
    ids = (args.entries.split(",") if args.entries
           else sorted(k for k, e in corpus.items() if e.labels_ref))
    person = json.loads(H1_FILE.read_text())["entries"]
    # Every labelled entry is prepared, even for a subset run, because the
    # leave-one-out examples come from all of them.
    data = prepare([e for e in corpus.values() if e.labels_ref],
                   load_view_docs(RT), person)
    missing = [i for i in ids if i not in data]
    if missing:
        ap.error(f"not labelled corpus entries: {missing}")

    if args.dry_run:
        dry_run(Path(args.dry_run), args.dry_run_entry, data, cells)
        return
    if not args.backend:
        ap.error("--backend is required unless --dry-run is given")

    provider, _, model = args.backend.partition(":")
    kwargs = {"temperature": args.temperature}
    think = {"true": True, "false": False}.get(str(args.think).lower(), args.think)
    if provider == "ollama":
        kwargs.update(num_ctx=args.num_ctx, num_predict=args.num_predict,
                      seed=args.seed, think=think)
    backend = make_backend(args.backend, **kwargs)

    slug = model.replace(":", "_").replace("/", "_") or provider
    out = Path(args.out) if args.out else OUT_DIR / f"{slug}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = {"max_attempts": args.max_attempts, "gate": args.gate,
                "temperature": args.temperature, "seed": args.seed,
                "num_ctx": args.num_ctx, "num_predict": args.num_predict,
                "think": think, "view_docs_sha256_16": docs_digest()}
    if args.resume and out.exists():
        record = json.loads(out.read_text())
        if record.get("settings") != settings:
            raise SystemExit(f"{out} was written with other settings: "
                             f"{record.get('settings')}")
    else:
        info = {}
        if provider == "ollama":
            try:
                info = ollama_model_info(model)
            except BackendError as exc:
                raise SystemExit(f"ollama is not reachable: {exc}")
        record = {"backend": args.backend, "model_info": info,
                  "settings": settings,
                  "started": datetime.now(timezone.utc).isoformat(),
                  "formalization": {k: d["formalization"] for k, d in data.items()},
                  "results": {}}

    for entry_id in ids:
        d = data[entry_id]
        e = d["entry"]
        for cell in cells:
            if args.resume and entry_id in record["results"].get(cell, {}):
                continue
            use_docs, use_ex, use_prev = CELLS[cell]
            t0 = time.time()
            try:
                res = author_scenario(
                    e.description, backend, view=d["view"], env_id=e.domain,
                    trajectories=d["trajectories"],
                    max_attempts=args.max_attempts,
                    docs=d["docs"] if use_docs else None,
                    examples=examples_for(entry_id, data) if use_ex else None,
                    preview=use_prev, rate_from_labels=args.gate == "labels")
            except BackendError as exc:
                out.write_text(json.dumps(record, indent=1))
                raise SystemExit(f"backend failed on {entry_id} / {cell}: {exc}")
            mask = scenario_mask(res.scenario, d["trajectories"])
            final = (res.attempts[res.final_attempt - 1].text
                     if res.final_attempt else None)
            record["results"].setdefault(cell, {})[entry_id] = {
                "entry": entry_id, "domain": e.domain, "partial": d["partial"],
                "cell": cell, "docs": use_docs, "examples": use_ex,
                "preview": use_prev, "accepted": res.accepted,
                "confirmed": res.confirmed, "n_candidates": res.n_attempts,
                "n_calls": len(res.calls), "final_attempt": res.final_attempt,
                "final_yaml": final,
                "rejections": [a.rejection for a in res.attempts],
                "match_rates": [a.match_rate for a in res.attempts],
                "scores": score(mask, d["ref"], d["h1"]),
                "calls": [{"kind": c.kind, "attempt": c.attempt,
                           "prompt": c.prompt, "raw": c.raw} for c in res.calls],
                "seconds": round(time.time() - t0, 1),
            }
            record["updated"] = datetime.now(timezone.utc).isoformat()
            out.write_text(json.dumps(record, indent=1))
            s = record["results"][cell][entry_id]["scores"]
            print(f"{entry_id:<34} {cell:<22} "
                  f"{'ok ' if res.accepted else 'NO '} calls={len(res.calls)} "
                  f"k_ref={s['kappa_reference']:+.2f} k_H1={s['kappa_h1']:+.2f}",
                  flush=True)

    print()
    print(summarize(record["results"], data, cells))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
