#!/usr/bin/env python3
"""Check the layout of matplotlib figures before they go into a paper.

Text that collides with other text or with data, legends that cover data,
labels cut off at the canvas edge, type that prints too small, and figures
that LaTeX will rescale are all measurable from the drawn figure. This
script measures them.

Two ways to use it:

  # Run a figure script unchanged. Every figure it saves is checked first.
  python check_figure.py fig_results.py --target-width 5.5 --debug-dir /tmp/chk
  python check_figure.py fig_results.py -- --script-flag   # args for the script

  # Or call it from code, e.g. inside the project's save() helper.
  from check_figure import check, format_report
  issues = check(fig, target_width=5.5)
  print(format_report(issues, "fig_results"))

Exit status (script mode): 1 if any figure has an error, else 0.

Escape hatch: give an artist a gid containing "allow-overlap" (for example
value labels placed inside bars on purpose) and it is skipped by the
collision checks. Give a text a gid containing "allow-color" to silence the
coloured-text warning. Use both sparingly. Most flagged collisions are real.

With --debug-dir, each checked figure is also written as a PNG with the
offending boxes outlined in red, so the problem is visible at a glance.
"""

from __future__ import annotations

import argparse
import colorsys
import runpy
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")

import numpy as np  # noqa: E402
from matplotlib.collections import (Collection, LineCollection,  # noqa: E402
                                    PathCollection, PolyCollection)
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.image import AxesImage  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

ALLOW_OVERLAP = "allow-overlap"
ALLOW_COLOR = "allow-color"

# Captured at import, so that debug_png still works while script mode has
# replaced Figure.savefig with its checking wrapper.
_ORIG_SAVEFIG = Figure.savefig

MIN_PT_ERROR = 6.0     # below this, type is unreadable in print
MIN_PT_WARN = 7.0      # below this, only acceptable for dense tick labels
MAX_SIZES = 3          # distinct type sizes in one figure
TOL_PT = 0.5           # overlaps smaller than this are ignored


@dataclass
class Issue:
    severity: str            # "error" or "warning"
    kind: str
    message: str
    boxes: list = field(default_factory=list)   # display-space Bboxes


# --------------------------------------------------------------- helpers
def _gid(a) -> str:
    return (a.get_gid() or "") if hasattr(a, "get_gid") else ""


def _short(s: str, n: int = 40) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _axes_name(fig, ax) -> str:
    if ax is None:
        return "figure"
    i = fig.axes.index(ax) if ax in fig.axes else -1
    lab = ax.get_label()
    if lab and not lab.startswith("<"):
        return f"axes {i} '{lab}'"
    return f"axes {i}"


def _drawn_ticks(axis):
    """The ticks matplotlib actually draws (inside the view interval)."""
    try:
        return list(axis._update_ticks())          # stable since mpl 3.1
    except Exception:                               # pragma: no cover
        lo, hi = sorted(axis.get_view_interval())
        out = []
        for t in axis.get_major_ticks() + axis.get_minor_ticks():
            if lo - 1e-9 <= t.get_loc() <= hi + 1e-9:
                out.append(t)
        return out


def _collect_texts(fig):
    """(Text, owner axes or None, role) for every visible, non-empty text."""
    out = []
    seen = set()

    def add(t, ax, role):
        # suptitle and supxlabel live both in fig.texts and in their own
        # slot, so count each Text object once.
        if t is None or not t.get_visible() or id(t) in seen:
            return
        s = t.get_text()
        if not s or not s.strip():
            return
        seen.add(id(t))
        out.append((t, ax, role))

    for name in ("_suptitle", "_supxlabel", "_supylabel"):
        add(getattr(fig, name, None), None, name.strip("_"))
    for t in fig.texts:
        add(t, None, "figure text")
    for leg in fig.legends:
        if leg.get_visible():
            for t in leg.get_texts():
                add(t, None, "legend")
            add(leg.get_title(), None, "legend title")
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for t in ax.texts:
            add(t, ax, "annotation" if hasattr(t, "xyann") else "text")
        for t in (ax.title, getattr(ax, "_left_title", None),
                  getattr(ax, "_right_title", None)):
            add(t, ax, "title")
        for axis, nm in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            if not axis.get_visible():
                continue
            add(axis.label, ax, f"{nm}-label")
            add(axis.get_offset_text(), ax, f"{nm}-offset")
            for tick in _drawn_ticks(axis):
                for lab in (tick.label1, tick.label2):
                    add(lab, ax, f"{nm}-tick")
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            for t in leg.get_texts():
                add(t, ax, "legend")
            add(leg.get_title(), ax, "legend title")
    return out


def _collect_legends(fig):
    legs = [(leg, None) for leg in fig.legends if leg.get_visible()]
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None and leg.get_visible() and ax.get_visible():
            legs.append((leg, ax))
    return legs


def _is_reference(artist, ax) -> bool:
    """axhline/axvline/axvspan and friends: drawn in a blended transform."""
    try:
        tr = (artist.get_offset_transform() if isinstance(artist, PathCollection)
              else artist.get_transform())
        return not tr.contains_branch(ax.transData)
    except Exception:
        return False


def _describe_mark(m) -> str:
    lab = m.get_label() if hasattr(m, "get_label") else ""
    lab = "" if (not lab or lab.startswith("_")) else f" '{_short(lab, 24)}'"
    if isinstance(m, Line2D):
        return f"line{lab}"
    if isinstance(m, PathCollection):
        return f"scatter points{lab}"
    if isinstance(m, LineCollection):
        return f"line segments{lab} (e.g. error bars)"
    if isinstance(m, PolyCollection):
        return f"filled band{lab}"
    if isinstance(m, Rectangle):
        return f"bar/rectangle{lab}"
    return f"{type(m).__name__}{lab}"


def _data_marks(ax):
    marks = []
    for m in list(ax.lines) + list(ax.collections) + list(ax.patches):
        if not m.get_visible() or ALLOW_OVERLAP in _gid(m):
            continue
        if isinstance(m, Collection) and not isinstance(
                m, (PathCollection, LineCollection, PolyCollection)):
            continue                     # QuadMesh etc.: heatmaps carry labels
        marks.append(m)
    return marks


def _pts_to_px(fig, pts: float) -> float:
    return pts * fig.dpi / 72.0


def _hits(fig, mark, box: Bbox, ax) -> bool:
    """Does this data mark pass through the display-space box?"""
    if mark.get_clip_on():
        clip = mark.get_clip_box() or ax.bbox
        box = Bbox.intersection(box, clip)
        if box is None or box.width <= 0 or box.height <= 0:
            return False
    if isinstance(mark, Line2D):
        path = mark.get_transform().transform_path(mark.get_path())
        ls = mark.get_linestyle()
        if ls not in ("None", "", " ", None) and mark.get_linewidth() > 0:
            pad = _pts_to_px(fig, mark.get_linewidth()) / 2
            if path.intersects_bbox(box.padded(pad), filled=False):
                return True
        if mark.get_marker() not in (None, "None", "", " "):
            r = _pts_to_px(fig, mark.get_markersize()) / 2
            v = path.vertices
            v = v[np.isfinite(v).all(1)]
            b = box.padded(r)
            if len(v) and ((v[:, 0] >= b.x0) & (v[:, 0] <= b.x1)
                           & (v[:, 1] >= b.y0) & (v[:, 1] <= b.y1)).any():
                return True
        return False
    if isinstance(mark, PathCollection):
        offs = np.asarray(mark.get_offsets(), dtype=float)
        if offs.size == 0:
            return False
        pts = mark.get_offset_transform().transform(offs)
        sizes = mark.get_sizes()
        s = float(np.max(sizes)) if len(sizes) else 36.0
        r = _pts_to_px(fig, np.sqrt(s)) / 2
        b = box.padded(r)
        pts = pts[np.isfinite(pts).all(1)]
        return bool(((pts[:, 0] >= b.x0) & (pts[:, 0] <= b.x1)
                     & (pts[:, 1] >= b.y0) & (pts[:, 1] <= b.y1)).any())
    if isinstance(mark, (LineCollection, PolyCollection)):
        filled = isinstance(mark, PolyCollection)
        tr = mark.get_transform()
        lws = mark.get_linewidths()
        pad = _pts_to_px(fig, float(np.max(lws)) if len(lws) else 0) / 2
        for p in mark.get_paths():
            if tr.transform_path(p).intersects_bbox(box.padded(pad), filled=filled):
                return True
        return False
    if isinstance(mark, Patch):
        path = mark.get_transform().transform_path(mark.get_path())
        return bool(path.intersects_bbox(box, filled=mark.get_fill()))
    return False


def _overlap(a: Bbox, b: Bbox, tol: float) -> bool:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w > tol and h > tol


def _is_twin(a, b) -> bool:
    pa, pb = a.get_position(), b.get_position()
    return np.allclose(pa.bounds, pb.bounds, atol=1e-3)


def _is_colorful(color) -> bool:
    r, g, b = to_rgb(color)
    _, light, sat = colorsys.rgb_to_hls(r, g, b)
    return sat > 0.30 and 0.12 < light < 0.88


# ----------------------------------------------------------------- check
def check(fig: Figure, target_width: float | None = None,
          savefig_kwargs: dict | None = None) -> list[Issue]:
    """Measure layout problems in a figure. Returns a list of Issues."""
    savefig_kwargs = savefig_kwargs or {}
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tol = _pts_to_px(fig, TOL_PT)
    W, H = fig.get_size_inches()
    canvas = Bbox.from_bounds(0, 0, fig.bbox.width, fig.bbox.height)
    issues: list[Issue] = []

    # ---- size and scaling
    bbox_mode = savefig_kwargs.get("bbox_inches",
                                   matplotlib.rcParams["savefig.bbox"])
    saved_w = W
    if bbox_mode == "tight":
        pad = savefig_kwargs.get("pad_inches", matplotlib.rcParams["savefig.pad_inches"])
        pad = 0.1 if pad in (None, "layout") else float(pad)
        saved_w = fig.get_tightbbox(renderer).width + 2 * pad
    scale = (target_width / saved_w) if target_width else 1.0
    if bbox_mode == "tight":
        issues.append(Issue("warning", "tight-bbox",
            "saved with bbox_inches='tight', which changes the figure's size. "
            "LaTeX then rescales it and every font size with it. Fix the "
            "layout with constrained layout at the final size instead."))
    if target_width and abs(saved_w - target_width) > 0.02:
        issues.append(Issue("warning", "figure-width",
            f"figure is saved {saved_w:.2f} in wide but will print at {target_width:.2f} in, "
            f"so all type is scaled by {scale:.2f}. Create it at the final width."))

    texts = _collect_texts(fig)
    boxes = []
    for t, ax, role in texts:
        try:
            bb = t.get_window_extent(renderer)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        boxes.append((t, ax, role, bb))

    def name(t, ax, role):
        return f"{role} \"{_short(t.get_text())}\" ({_axes_name(fig, ax)})"

    # ---- type size
    sizes = {}
    for t, ax, role, bb in boxes:
        pt = t.get_fontsize() * scale
        sizes.setdefault(round(pt, 1), []).append(role)
        if pt < MIN_PT_ERROR:
            issues.append(Issue("error", "font-too-small",
                f"{name(t, ax, role)} prints at {pt:.1f} pt (minimum {MIN_PT_ERROR:g}).",
                [bb]))
        elif pt < MIN_PT_WARN and not role.endswith("tick"):
            issues.append(Issue("warning", "font-small",
                f"{name(t, ax, role)} prints at {pt:.1f} pt. Use {MIN_PT_WARN:g} pt or "
                "more for anything but tick labels.", [bb]))
    if len(sizes) > MAX_SIZES:
        desc = ", ".join(f"{s:g} pt ({len(r)} texts)" for s, r in sorted(sizes.items()))
        issues.append(Issue("warning", "font-sizes",
            f"{len(sizes)} different type sizes: {desc}. Use at most {MAX_SIZES} "
            "(e.g. labels, ticks, and one smaller size for annotations)."))

    # ---- clipped by the canvas
    outside = [(t, ax, role, bb) for t, ax, role, bb in boxes
               if (bb.x0 < -tol or bb.y0 < -tol or bb.x1 > canvas.x1 + tol
                   or bb.y1 > canvas.y1 + tol)]
    if outside and bbox_mode == "tight":
        # The tight box grows the canvas to include these, so nothing is cut
        # off. The cost is the rescaling reported above.
        issues.append(Issue("warning", "outside-canvas",
            f"{len(outside)} texts lie outside the {W:.2f} x {H:.2f} in canvas "
            "and are only kept because the tight box enlarges it, e.g. "
            f"{name(*outside[0][:3])}.", [o[3] for o in outside]))
    else:
        for t, ax, role, bb in outside:
            issues.append(Issue("error", "text-clipped",
                f"{name(t, ax, role)} extends past the figure edge and will be cut off.",
                [bb]))

    # ---- text on text
    for i in range(len(boxes)):
        ti, ai, ri, bi = boxes[i]
        if ALLOW_OVERLAP in _gid(ti):
            continue
        for j in range(i + 1, len(boxes)):
            tj, aj, rj, bj = boxes[j]
            if ALLOW_OVERLAP in _gid(tj):
                continue
            if _overlap(bi, bj, tol):
                issues.append(Issue("error", "text-overlap",
                    f"{name(ti, ai, ri)} overlaps {name(tj, aj, rj)}.", [bi, bj]))

    # ---- text on data, and text inside another panel
    axes = [a for a in fig.axes if a.get_visible()]
    for t, ax, role, bb in boxes:
        if ALLOW_OVERLAP in _gid(t) or role in ("legend", "legend title"):
            continue
        for other in axes:
            if not _overlap(bb, other.bbox, tol):
                continue
            if (ax is not None and other is not ax and not _is_twin(ax, other)
                    and not role.endswith("tick") and role != "figure text"):
                issues.append(Issue("error", "text-in-other-panel",
                    f"{name(t, ax, role)} reaches into the plotting area of "
                    f"{_axes_name(fig, other)}.", [bb]))
            hit, ref = [], []
            for m in _data_marks(other):
                if _hits(fig, m, bb, other):
                    (ref if _is_reference(m, other) else hit).append(m)
            if hit:
                what = ", ".join(sorted({_describe_mark(m) for m in hit}))
                issues.append(Issue("error", "text-on-data",
                    f"{name(t, ax, role)} sits on data: {what}. Move it to empty "
                    "space, label at the line end, or put it in the caption.",
                    [bb]))
            elif ref:
                what = ", ".join(sorted({_describe_mark(m) for m in ref}))
                issues.append(Issue("warning", "text-on-reference",
                    f"{name(t, ax, role)} crosses a reference line or span: {what}.",
                    [bb]))

    # ---- legends
    for leg, owner in _collect_legends(fig):
        lb = leg.get_window_extent(renderer)
        if bbox_mode != "tight" and (lb.x0 < -tol or lb.y0 < -tol
                                     or lb.x1 > canvas.x1 + tol
                                     or lb.y1 > canvas.y1 + tol):
            issues.append(Issue("error", "legend-clipped",
                "legend extends past the figure edge.", [lb]))
        for other in axes:
            if not _overlap(lb, other.bbox, tol):
                continue
            hit = [m for m in _data_marks(other)
                   if not _is_reference(m, other) and _hits(fig, m, lb, other)]
            if hit:
                what = ", ".join(sorted({_describe_mark(m) for m in hit}))
                issues.append(Issue("error", "legend-on-data",
                    f"legend ({_axes_name(fig, owner)}) covers data in "
                    f"{_axes_name(fig, other)}: {what}. Place it outside the "
                    "axes or label the series directly.", [lb]))
        for t, ax, role, bb in boxes:
            if role in ("legend", "legend title"):
                continue
            if _overlap(lb, bb, tol):
                issues.append(Issue("error", "legend-on-text",
                    f"legend ({_axes_name(fig, owner)}) overlaps {name(t, ax, role)}.",
                    [lb, bb]))

    # ---- panels on panels
    for i, a in enumerate(axes):
        for b in axes[i + 1:]:
            if _is_twin(a, b):
                continue
            if _overlap(a.bbox, b.bbox, tol):
                issues.append(Issue("warning", "axes-overlap",
                    f"{_axes_name(fig, a)} and {_axes_name(fig, b)} overlap. "
                    "Fine for a deliberate inset, otherwise a layout bug.",
                    [a.bbox, b.bbox]))

    # ---- text that wears a series colour
    for t, ax, role, bb in boxes:
        if ALLOW_COLOR in _gid(t) or role.endswith("tick"):
            continue
        if _is_colorful(t.get_color()):
            issues.append(Issue("warning", "colored-text",
                f"{name(t, ax, role)} is set in colour {t.get_color()}. Text "
                "should stay in ink or grey and let a mark carry the colour.",
                [bb]))

    # de-duplicate (the same pair can be reported from two directions)
    seen, out = set(), []
    for iss in issues:
        key = (iss.kind, iss.message)
        if key not in seen:
            seen.add(key)
            out.append(iss)
    return out


def format_report(issues: list[Issue], label: str = "figure",
                  fig: Figure | None = None, target_width: float | None = None) -> str:
    head = label
    if fig is not None:
        w, h = fig.get_size_inches()
        head += f"  ({w:.2f} x {h:.2f} in"
        if target_width:
            head += f", printed at {target_width:.2f} in"
        head += ")"
    errs = [i for i in issues if i.severity == "error"]
    warns = [i for i in issues if i.severity == "warning"]
    lines = [f"{head}: {len(errs)} error(s), {len(warns)} warning(s)"]
    for i in errs + warns:
        lines.append(f"  [{i.severity}] {i.kind}: {i.message}")
    if not issues:
        lines.append("  layout OK")
    return "\n".join(lines)


def debug_png(fig: Figure, issues: list[Issue], path, savefig_kwargs=None) -> None:
    """Write the figure as it will be saved, with every flagged box outlined
    (red for errors, orange for warnings)."""
    added = []
    fw, fh = fig.bbox.width, fig.bbox.height
    for iss in issues:
        col = "#E00000" if iss.severity == "error" else "#E08000"
        for bb in iss.boxes:
            # Figure-fraction coordinates stay aligned when a tight box crops
            # the canvas, unlike raw display coordinates.
            r = Rectangle((bb.x0 / fw, bb.y0 / fh), bb.width / fw, bb.height / fh,
                          transform=fig.transFigure, fill=False, ec=col, lw=1.0,
                          zorder=1e6)
            r.set_in_layout(False)
            fig.add_artist(r)
            added.append(r)
    kw = {k: v for k, v in (savefig_kwargs or {}).items()
          if k in ("bbox_inches", "pad_inches")}
    try:
        _ORIG_SAVEFIG(fig, path, dpi=max(fig.dpi, 200), facecolor="white", **kw)
    finally:
        for r in added:
            r.remove()


# ------------------------------------------------------------ script mode
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("script", help="figure script to run")
    ap.add_argument("--target-width", type=float, default=None,
                    help="width in inches at which the figure prints")
    ap.add_argument("--debug-dir", default=None,
                    help="write <name>.check.png with flagged boxes outlined")
    ap.add_argument("--no-save", action="store_true",
                    help="check only, do not write the script's outputs")
    # Options may come before or after the script. Anything after "--" is
    # passed to the script.
    argv = list(sys.argv[1:] if argv is None else argv)
    passthru = []
    if "--" in argv:
        k = argv.index("--")
        argv, passthru = argv[:k], argv[k + 1:]
    a = ap.parse_args(argv)
    a.script_args = passthru

    script = Path(a.script).resolve()
    orig = _ORIG_SAVEFIG
    failed = []

    def patched(self, fname, *args, **kwargs):
        label = Path(str(fname)).name
        issues = check(self, a.target_width, kwargs)
        print(format_report(issues, label, self, a.target_width))
        if a.debug_dir:
            d = Path(a.debug_dir)
            d.mkdir(parents=True, exist_ok=True)
            debug_png(self, issues, d / (Path(label).stem + ".check.png"), kwargs)
        if any(i.severity == "error" for i in issues):
            failed.append(label)
        if not a.no_save:
            return orig(self, fname, *args, **kwargs)

    Figure.savefig = patched
    sys.argv = [str(script)] + a.script_args
    sys.path.insert(0, str(script.parent))
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        Figure.savefig = orig
    if failed:
        print(f"layout errors in: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
