"""View documentation, the label preview, and the preview step of the
authoring loop.

The loop is driven by scripted backends, so these tests show that the
mechanics work. They say nothing about how often a real model gets the
scenario right.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scenarios.authoring import (
    _is_accept,
    _strip_think,
    author_scenario,
    build_prompt,
    describe_view,
)
from scenarios.preview import label_preview
from scenarios.scenario import ForgetScenario
from scenarios.viewdocs import (
    ViewDocs,
    ViewDocsError,
    check_docs_match_view,
    load_view_docs,
    parse_view_docs,
)
from scenarios.views import FeatureView

ROOT = Path(__file__).resolve().parents[1]

VIEW = FeatureView(
    names=("agent_x", "agent_y", "direction"),
    extract_fn=lambda o, i, e: list(o),
    dtypes=("ordinal", "ordinal", "categorical"),
    ranges=((0.0, 18.0), (0.0, 18.0), (0.0, 3.0)),
    provenance="auto:minigrid",
)

DOCS = parse_view_docs({
    "domain": "Toy-v0",
    "notes": "A grid.\n  Rows are counted from the top.\n",
    "actions": "0 = left, 1 = right.",
    "features": {
        "agent_x": "column, 0 at the left.",
        "agent_y": "row, 0 at the top.",
        "direction": "0 = right, 1 = down.",
    },
})

GOOD = """
name: avoid_br
description: Forget routing through the bottom-right room.
match_mode: any_step
applies_to: matching_steps
groups:
  - conditions:
      - dim: agent_x
        op: ">"
        value: 9.5
      - dim: agent_y
        op: ">"
        value: 9.5
"""

REVISED = GOOD.replace("name: avoid_br", "name: avoid_br_v2").replace(
    'op: ">"\n        value: 9.5\n      - dim: agent_y',
    'op: ">"\n        value: 10.5\n      - dim: agent_y')

BAD = "name: [unclosed"

# Two episodes, the second of which enters the bottom-right room.
TRAJS = [
    {"features": [[2.0, 3.0, 0.0], [3.0, 3.0, 0.0], [4.0, 3.0, 1.0]],
     "actions": [2, 2, 1]},
    {"features": [[8.0, 12.0, 0.0], [10.0, 12.0, 0.0], [12.0, 13.0, 1.0],
                  [13.0, 14.0, 1.0]],
     "actions": [2, 2, 1, 2]},
]


def _scripted(*responses):
    it = iter(responses)
    seen = []

    def call(prompt):
        seen.append(prompt)
        return next(it)

    call.prompts = seen
    return call


# ----------------------------------------------------------------------
# View documentation
# ----------------------------------------------------------------------


class TestViewDocs:
    def test_folded_text_is_one_line(self):
        assert DOCS.notes == "A grid. Rows are counted from the top."

    def test_missing_key_is_an_error(self):
        with pytest.raises(ViewDocsError, match="actions"):
            parse_view_docs({"domain": "x", "notes": "n", "features": {"a": "b"}})

    def test_matching_view_passes(self):
        check_docs_match_view(DOCS, VIEW)

    def test_undocumented_feature_is_an_error(self):
        short = ViewDocs("Toy-v0", "n", "a", (("agent_x", "c"), ("agent_y", "r")))
        with pytest.raises(ViewDocsError, match="undocumented.*direction"):
            check_docs_match_view(short, VIEW)

    def test_reordered_features_are_an_error(self):
        swapped = ViewDocs("Toy-v0", "n", "a", tuple(reversed(DOCS.features)))
        with pytest.raises(ViewDocsError, match="different order"):
            check_docs_match_view(swapped, VIEW)

    def test_every_labelled_domain_is_documented_and_matches_its_view(self):
        pytest.importorskip("minigrid")
        pytest.importorskip("mujoco")
        pytest.importorskip("lbforaging")
        from scenarios.corpus import (load_corpus, register_contrib_providers,
                                      resolve_views)
        register_contrib_providers()
        docs = load_view_docs(ROOT)
        domains = sorted({e.domain for e in load_corpus(str(ROOT / "benchmark/behaviours"))
                          if e.labels_ref})
        assert domains
        views = resolve_views(domains)
        for d in domains:
            assert d in docs, f"no documentation for {d}"
            check_docs_match_view(docs[d], views[d])


class TestDescribeView:
    def test_without_docs_text_is_unchanged(self):
        assert describe_view(VIEW, None) == "\n".join([
            "Available features (view provenance: auto:minigrid):",
            "  - agent_x (ordinal, range [0, 18])",
            "  - agent_y (ordinal, range [0, 18])",
            "  - direction (categorical, range [0, 3])",
            "Use these names exactly. Any other name is an error.",
        ])

    def test_docs_add_meanings_notes_and_actions(self):
        text = describe_view(VIEW, DOCS)
        assert "agent_y (ordinal, range [0, 18]): row, 0 at the top." in text
        assert "Rows are counted from the top." in text
        assert "0 = left, 1 = right." in text
        assert "target: action" in text

    def test_mismatched_docs_are_refused(self):
        other = ViewDocs("Toy-v0", "n", "a", (("x", "y"),))
        with pytest.raises(ViewDocsError):
            describe_view(VIEW, other)

    def test_prompt_without_options_is_unchanged(self):
        assert build_prompt("Avoid it.", view=VIEW, docs=None, examples=None,
                            preview=None) == build_prompt("Avoid it.", view=VIEW)

    def test_examples_follow_the_grammar(self):
        p = build_prompt("Avoid it.", view=VIEW,
                         examples=[("Stop going left.", "name: left")])
        assert p.index("Scenario grammar") < p.index("Behaviour: Stop going left.")
        assert "name: left" in p


# ----------------------------------------------------------------------
# Preview
# ----------------------------------------------------------------------


class TestPreview:
    def scenario(self, text=GOOD):
        import yaml
        return ForgetScenario(yaml.safe_load(text), view=VIEW)

    def test_counts_steps_and_episodes(self):
        text = label_preview(self.scenario(), TRAJS, VIEW)
        assert text.splitlines()[0] == "Selected 3 of 7 steps (42.9%), in 1 of 2 episodes."

    def test_lists_runs_per_episode(self):
        text = label_preview(self.scenario(), TRAJS, VIEW)
        assert "episode 1 (4 steps): 1-3" in text
        assert "episode 0" not in text

    def test_contrasts_selected_and_unselected_values(self):
        text = label_preview(self.scenario(), TRAJS, VIEW)
        assert "agent_x: 10..13 (mean 11.7) | 2..8 (mean 4.25)" in text
        assert "direction: 1:67% 0:33% | 0:75% 1:25%" in text
        assert "action: 2:67% 1:33% | 2:75% 1:25%" in text

    def test_empty_selection_says_so(self):
        far = GOOD.replace("9.5", "17.5")
        text = label_preview(self.scenario(far), TRAJS, VIEW)
        assert "selects no step" in text

    def test_stays_short_for_a_wide_view(self):
        names = tuple(f"f{i}" for i in range(14))
        wide = FeatureView(names=names, extract_fn=lambda o, i, e: list(o),
                           provenance="test")
        rng = np.random.default_rng(0)
        trajs = [{"features": rng.normal(size=(50, 14)).tolist(),
                  "actions": rng.integers(0, 4, 50).tolist()} for _ in range(10)]
        import yaml
        scen = ForgetScenario(yaml.safe_load(
            "name: x\ndescription: x\nmatch_mode: any_step\n"
            "applies_to: matching_steps\n"
            "groups:\n  - conditions:\n      - {dim: f0, op: '>', value: 0.5}\n"),
            view=wide)
        assert len(label_preview(scen, trajs, wide).splitlines()) <= 30

    def test_continuous_vector_actions_are_skipped(self):
        trajs = [{"features": t["features"],
                  "actions": [[0.3, -0.2]] * len(t["features"])} for t in TRAJS]
        text = label_preview(self.scenario(), trajs, VIEW)
        assert "action" not in text.split("Feature values")[1]


# ----------------------------------------------------------------------
# The preview step of the loop
# ----------------------------------------------------------------------


class TestPreviewLoop:
    def run(self, *responses, **kw):
        backend = _scripted(*responses)
        kw.setdefault("max_attempts", 4)
        r = author_scenario("Stop routing through the bottom-right room.",
                            backend, view=VIEW, trajectories=TRAJS,
                            preview=True, **kw)
        return r, backend.prompts

    def test_accept_ends_the_loop(self):
        r, prompts = self.run(GOOD, "ACCEPT")
        assert r.accepted and r.confirmed
        assert r.scenario.name == "avoid_br"
        assert [c.kind for c in r.calls] == ["candidate", "confirm"]
        assert "passed the validator" in prompts[1]
        assert "Selected 3 of 7 steps" in prompts[1]

    def test_correction_after_the_preview_replaces_the_candidate(self):
        r, prompts = self.run(GOOD, REVISED, "ACCEPT")
        assert r.confirmed and r.n_attempts == 2
        assert r.scenario.name == "avoid_br_v2"
        assert r.final_attempt == 2
        assert "name: avoid_br_v2" in prompts[2]

    def test_rejection_then_acceptance(self):
        r, prompts = self.run(BAD, GOOD, "ACCEPT")
        assert r.confirmed and r.scenario.name == "avoid_br"
        assert "was rejected" in prompts[1]
        assert "passed the validator" in prompts[2]

    def test_rejected_correction_keeps_the_last_accepted_candidate(self):
        r, prompts = self.run(GOOD, BAD, BAD, BAD)
        assert r.accepted and not r.confirmed
        assert r.scenario.name == "avoid_br" and r.final_attempt == 1
        assert r.n_attempts == 4
        assert "was rejected" in prompts[3]

    def test_candidates_are_capped(self):
        r, _ = self.run(*([GOOD, REVISED] * 10), max_attempts=3)
        assert r.n_attempts == 3
        assert len(r.calls) <= 6
        assert not r.confirmed
        assert r.scenario.name == "avoid_br"     # the third candidate is GOOD

    def test_decorated_accept_counts(self):
        r, _ = self.run(GOOD, "**ACCEPT**")
        assert r.confirmed

    def test_accept_before_any_candidate_is_just_a_bad_candidate(self):
        r, _ = self.run("ACCEPT", GOOD, "ACCEPT")
        assert r.attempts[0].rejection and r.confirmed

    def test_without_trajectories_preview_is_a_no_op(self):
        backend = _scripted(GOOD)
        r = author_scenario("x", backend, view=VIEW, preview=True)
        assert r.accepted and not r.confirmed and len(r.calls) == 1

    def test_default_loop_never_confirms(self):
        backend = _scripted(GOOD)
        r = author_scenario("x", backend, view=VIEW, trajectories=TRAJS)
        assert r.accepted and [c.kind for c in r.calls] == ["candidate"]


class TestThinkAndAccept:
    def test_think_block_is_stripped_before_parsing(self):
        backend = _scripted("<think>name: wrong\nop: >\n</think>\n" + GOOD)
        r = author_scenario("x", backend, view=VIEW)
        assert r.accepted and r.scenario.name == "avoid_br"

    def test_strip_think_is_case_insensitive_and_multiline(self):
        assert _strip_think("<THINK>a\nb</THINK>yaml") == "yaml"

    @pytest.mark.parametrize("reply,expected", [
        ("ACCEPT", True), ("accept.", True), ("**ACCEPT**", True),
        ("I ACCEPT this selection", True), (GOOD, False), ("", False),
        ("name: accept_all", False),
    ])
    def test_is_accept(self, reply, expected):
        assert _is_accept(reply) is expected


class TestLabelGate:
    def test_label_rate_rejects_an_empty_selection(self):
        far = GOOD.replace("9.5", "17.5")
        r = author_scenario("x", _scripted(far), view=VIEW, trajectories=TRAJS,
                            max_attempts=1, rate_from_labels=True)
        assert not r.accepted
        assert "matches no steps" in r.attempts[0].rejection[0]

    def test_label_rate_covers_temporal_modes(self):
        temporal = """
name: t
description: t
match_mode: temporal
applies_to: matching_steps
temporal:
  always: {conditions: [{dim: agent_x, op: ">", value: 17.5}]}
"""
        r = author_scenario("x", _scripted(temporal), view=VIEW,
                            trajectories=TRAJS, max_attempts=1,
                            rate_from_labels=True)
        assert not r.accepted and r.attempts[0].match_rate == 0.0


class TestOllamaOptions:
    def test_context_and_seed_are_sent(self, monkeypatch):
        from scenarios import backends
        sent = {}

        def fake(url, payload, headers=None, timeout=300.0):
            sent.update(payload)
            return {"message": {"content": "ok"}}

        monkeypatch.setattr(backends, "_post_json", fake)
        call = backends.ollama_backend("m", num_ctx=8192, seed=3, think=False)
        assert call("hi") == "ok"
        assert sent["options"]["num_ctx"] == 8192
        assert sent["options"]["seed"] == 3
        assert sent["think"] is False

    def test_think_is_omitted_by_default(self, monkeypatch):
        from scenarios import backends
        sent = {}
        monkeypatch.setattr(backends, "_post_json",
                            lambda url, payload, **kw: sent.update(payload) or
                            {"message": {"content": ""}})
        backends.ollama_backend("m")("hi")
        assert "think" not in sent and sent["options"]["num_ctx"] == 16384
