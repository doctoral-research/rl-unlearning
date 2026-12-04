"""What each feature of a view means.

A feature view supplies names, types and ranges. That is enough to write
a scenario that validates, but not one that means the right thing:
`agent_y` with range [0, 18] does not say that row 0 is at the top, so
"the bottom-right room" can be written with the wrong sign and still
pass every check.

The files under `benchmark/views/` hold the facts a person authoring a
scenario would know from looking at the environment: axes, units, sign
conventions, the layout and the action encoding. They say nothing about
any particular behaviour. Each file documents exactly the features of
one domain's view, and `check_docs_match_view` refuses a file whose
feature names have drifted from the view it documents.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml

from .views import FeatureView

DOCS_DIR = Path("benchmark") / "views"


class ViewDocsError(Exception):
    """Raised when a documentation file is malformed or does not match
    the view it documents."""


@dataclass(frozen=True)
class ViewDocs:
    domain: str
    notes: str
    actions: str
    features: Tuple[Tuple[str, str], ...]
    path: Optional[Path] = None

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(n for n, _ in self.features)

    def meaning(self, name: str) -> Optional[str]:
        for n, text in self.features:
            if n == name:
                return text
        return None


def _clean(text) -> str:
    """Folded YAML scalars keep line breaks and a trailing newline."""
    return " ".join(str(text or "").split())


def parse_view_docs(doc: dict, path: Optional[Path] = None) -> ViewDocs:
    where = f"{path}: " if path else ""
    if not isinstance(doc, dict):
        raise ViewDocsError(f"{where}top level must be a mapping")
    for key in ("domain", "notes", "actions", "features"):
        if key not in doc:
            raise ViewDocsError(f"{where}missing required key {key!r}")
    feats = doc["features"]
    if not isinstance(feats, dict) or not feats:
        raise ViewDocsError(f"{where}features must be a non-empty mapping")
    return ViewDocs(
        domain=str(doc["domain"]),
        notes=_clean(doc["notes"]),
        actions=_clean(doc["actions"]),
        features=tuple((str(k), _clean(v)) for k, v in feats.items()),
        path=path,
    )


def load_view_docs(root: Path | str = ".",
                   directory: Path | str = DOCS_DIR) -> Dict[str, ViewDocs]:
    """Every documentation file under `root/directory`, keyed by domain."""
    base = Path(root) / directory
    out: Dict[str, ViewDocs] = {}
    for path in sorted(base.glob("*.yaml")):
        docs = parse_view_docs(yaml.safe_load(path.read_text()), path)
        if docs.domain in out:
            raise ViewDocsError(
                f"{path}: domain {docs.domain!r} is already documented in "
                f"{out[docs.domain].path}")
        out[docs.domain] = docs
    return out


def check_docs_match_view(docs: ViewDocs, view: FeatureView) -> None:
    """Raise unless `docs` documents exactly the view's features, in the
    view's order."""
    if docs.names == tuple(view.names):
        return
    missing = [n for n in view.names if n not in docs.names]
    extra = [n for n in docs.names if n not in view.names]
    detail = []
    if missing:
        detail.append(f"undocumented: {missing}")
    if extra:
        detail.append(f"not in the view: {extra}")
    if not detail:
        detail.append("same names in a different order")
    raise ViewDocsError(
        f"documentation for {docs.domain} ({docs.path}) does not match the "
        f"bound view ({view.provenance}): " + "; ".join(detail))
