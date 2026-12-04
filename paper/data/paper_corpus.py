"""The parts of the corpus and of its labels that the paper reports.

The corpus has 40 behaviors. Five annotators (H2 to H6) labeled every
recorded step of all 40 in the 40-task desk, and the fidelity analysis
compares each formalization with them. The 15 original entries also carry
our reference labels, which model readers of rounds 1 to 11 proposed and
we checked, and the labels of one more annotator (H1). Every data script
of the paper selects its entries, rounds and annotators here, so that the
paper changes only when this file does.
"""
import json
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RT / "tools/labeling"))
from notes import ORIGINAL_IDS  # noqa: E402

PAPER_ENTRIES = frozenset(ORIGINAL_IDS)
assert len(PAPER_ENTRIES) == 15

# The annotators whose labels the fidelity analysis uses, in the order of
# benchmark/labels/human/annotator_<code>.json.
PANEL = ("H2", "H3", "H4", "H5", "H6")
# Labeled the 15 original entries only, in the 15-task desk.
EXTRA_ANNOTATOR = "H1"


def in_paper(entries):
    """The original entries of `entries` (corpus entries or ids), i.e. those
    with reference labels and model readers."""
    return [e for e in entries if (e if isinstance(e, str) else e.id) in PAPER_ENTRIES]


def paper_round(stem: str) -> bool:
    """Whether a reader prompt file (by its stem, e.g. 'r07_NO') belongs to
    the rounds the paper reports."""
    return int(stem[1:3]) <= 11


def load_annotator(code: str) -> dict:
    """An annotator's labels: entry id -> {"rule", "episodes": {id: [0/1]}}."""
    path = RT / f"benchmark/labels/human/annotator_{code}.json"
    return json.loads(path.read_text())["entries"]


def load_panel() -> dict:
    """The five annotators' labels, keyed by annotator code."""
    panel = {code: load_annotator(code) for code in PANEL}
    for code, entries in panel.items():
        assert len(entries) == 40, (code, len(entries))
    return panel
