"""What a scenario selects on recorded episodes.

The validator can say that a scenario is well formed and not vacuous. It
cannot say whether the scenario labels the steps its description refers
to, and neither can an author who only sees the YAML. A preview closes
part of that gap: it runs the scenario on recorded episodes and reports
how many steps it selects, where they fall, and how the selected steps
differ from the others on every feature. An author who meant "the
bottom-right room" and sees `agent_y` between 1 and 8 on the selected
steps knows the scenario is wrong.

The preview is computed from the scenario's own labels and the recorded
feature values only. It never sees reference labels.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .scenario import ForgetScenario, _feature_seq
from .views import BOOLEAN, CATEGORICAL, FeatureView

MAX_EPISODES = 6
MAX_RUNS = 8
MAX_VALUES = 6


def _fmt(x: float) -> str:
    if float(x).is_integer():
        return str(int(x))
    return f"{x:.3g}"


def _runs(mask: np.ndarray) -> List[str]:
    """Run-length spans of True values, as '12-19' or '33'."""
    out: List[str] = []
    t, n = 0, len(mask)
    while t < n:
        if mask[t]:
            s = t
            while t + 1 < n and mask[t + 1]:
                t += 1
            out.append(f"{s}" if s == t else f"{s}-{t}")
        t += 1
    return out


def _shares(values: np.ndarray) -> str:
    if values.size == 0:
        return "none"
    counts = Counter(_fmt(v) for v in values)
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    parts = [f"{k}:{100 * c / values.size:.0f}%" for k, c in items[:MAX_VALUES]]
    if len(items) > MAX_VALUES:
        parts.append("...")
    return " ".join(parts)


def _spread(values: np.ndarray) -> str:
    if values.size == 0:
        return "none"
    return (f"{_fmt(values.min())}..{_fmt(values.max())} "
            f"(mean {_fmt(round(float(values.mean()), 3))})")


def _discrete_actions(actions: Sequence[Any]) -> Optional[np.ndarray]:
    """Actions as an (n, k) integer array, or None when they are
    continuous or missing."""
    if not actions or any(a is None for a in actions):
        return None
    arr = np.asarray([np.atleast_1d(np.asarray(a, dtype=float))
                      for a in actions])
    if arr.ndim != 2 or not np.all(np.mod(arr, 1) == 0):
        return None
    return arr


def label_preview(
    scenario: ForgetScenario,
    trajectories: Sequence[Dict[str, Any]],
    view: Optional[FeatureView] = None,
) -> str:
    """A short report of the steps `scenario` labels on `trajectories`.

    Each trajectory is one episode: {"features": [[...], ...],
    "actions": [...]}, with features in the view's order.
    """
    masks = [np.asarray(scenario.step_labels(t), dtype=bool)
             for t in trajectories]
    feats = [np.asarray(_feature_seq(t), dtype=float).reshape(len(m), -1)
             for t, m in zip(trajectories, masks)]
    n_total = int(sum(len(m) for m in masks))
    n_sel = int(sum(int(m.sum()) for m in masks))
    n_eps = sum(1 for m in masks if m.any())
    pct = 100.0 * n_sel / n_total if n_total else 0.0
    lines = [f"Selected {n_sel} of {n_total} steps ({pct:.1f}%), in "
             f"{n_eps} of {len(masks)} episodes."]
    if n_sel == 0:
        lines.append("The scenario selects no step of these episodes.")
        return "\n".join(lines)

    lines.append("Selected steps per episode (t counts from 0):")
    shown = 0
    for i, m in enumerate(masks):
        if not m.any():
            continue
        if shown == MAX_EPISODES:
            lines.append(f"  ... and {n_eps - shown} more episodes")
            break
        runs = _runs(m)
        tail = ", ..." if len(runs) > MAX_RUNS else ""
        lines.append(f"  episode {i} ({len(m)} steps): "
                     f"{', '.join(runs[:MAX_RUNS])}{tail}")
        shown += 1

    sel = np.concatenate(masks)
    X = np.concatenate(feats, axis=0)
    names = (list(view.names) if view is not None
             else [f"dim {j}" for j in range(X.shape[1])])
    dtypes = (list(view.dtypes) if view is not None
              else ["continuous"] * X.shape[1])
    lines.append("Feature values on selected | unselected steps:")
    for j, name in enumerate(names[:X.shape[1]]):
        a, b = X[sel, j], X[~sel, j]
        if dtypes[j] in (CATEGORICAL, BOOLEAN):
            lines.append(f"  {name}: {_shares(a)} | {_shares(b)}")
        else:
            lines.append(f"  {name}: {_spread(a)} | {_spread(b)}")

    acts = _discrete_actions([a for t in trajectories
                              for a in (t.get("actions") or [None] * len(_feature_seq(t)))])
    if acts is not None and len(acts) == len(sel):
        for k in range(acts.shape[1]):
            label = "action" if acts.shape[1] == 1 else f"action[{k}]"
            lines.append(f"  {label}: {_shares(acts[sel, k])} | "
                         f"{_shares(acts[~sel, k])}")
    return "\n".join(lines)
