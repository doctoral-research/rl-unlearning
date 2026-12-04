"""The CLI's trajectory round trip: `collect` writes what `coverage` reads.

`coverage`, `drift`, `mine` and `author --against` all take a pickled list
of trajectories, and `collect` is the only thing in the repository that
writes one.
"""
from __future__ import annotations

import pickle

import pytest
import yaml

from scenarios import views as _views
from scenarios.cli import main


@pytest.fixture(autouse=True)
def _restore_providers():
    # Resolving a view registers the optional domain adapters globally.
    before = list(_views._PROVIDERS)
    yield
    _views._PROVIDERS[:] = before


def test_collect_writes_trajectories_that_coverage_reads(tmp_path, capsys):
    out = tmp_path / "rollouts.pkl"
    assert main(["collect", "CartPole-v1", "--out", str(out),
                 "--episodes", "3", "--max-steps", "20"]) == 0
    trajectories = pickle.loads(out.read_bytes())
    assert len(trajectories) == 3
    for t in trajectories:
        assert len(t["features"]) == len(t["actions"]) == len(t["dones"])
        assert len(t["features"][0]) == 4

    scenario = tmp_path / "right_side.yaml"
    scenario.write_text(yaml.safe_dump({
        "name": "right_side",
        "description": "Stop drifting to the right.",
        "env_id": "CartPole-v1",
        "match_mode": "proportion",
        "match_threshold": 0.3,
        "groups": [{"name": "right", "conditions": [
            {"dim": 0, "op": ">", "value": 0.0, "target": "state"}]}],
    }))
    assert main(["coverage", str(scenario), "--against", str(out)]) == 0
    assert "Trajectories:       3" in capsys.readouterr().out


def _right_side(tmp_path):
    path = tmp_path / "right_side.yaml"
    path.write_text(yaml.safe_dump({
        "name": "right_side",
        "description": "Stop drifting to the right.",
        "env_id": "CartPole-v1",
        "match_mode": "any_step",
        "applies_to": "matching_steps",
        "groups": [{"conditions": [{"dim": "cart_position", "op": ">",
                                    "value": 0.0, "target": "state"}]}],
    }))
    return path


def test_preview_reads_collected_trajectories(tmp_path, capsys):
    out = tmp_path / "rollouts.pkl"
    assert main(["collect", "CartPole-v1", "--out", str(out),
                 "--episodes", "3", "--max-steps", "20"]) == 0
    capsys.readouterr()
    assert main(["preview", str(_right_side(tmp_path)),
                 "--against", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("Selected ")
    assert "of 3 episodes" in text


def test_preview_reads_a_label_file(tmp_path, capsys):
    labels = tmp_path / "episodes.yaml"
    steps = [{"t": t, "cart_position": x, "cart_velocity": 0.0,
              "pole_angle": 0.0, "pole_angular_velocity": 0.0, "action": 1}
             for t, x in enumerate([-0.2, -0.1, 0.1, 0.2])]
    labels.write_text(yaml.safe_dump({
        "features": ["cart_position", "cart_velocity", "pole_angle",
                     "pole_angular_velocity"],
        "episodes": [{"id": 0, "steps": steps}]}))
    assert main(["preview", str(_right_side(tmp_path)),
                 "--against", str(labels)]) == 0
    text = capsys.readouterr().out
    assert "Selected 2 of 4 steps (50.0%), in 1 of 1 episodes." in text
    assert "episode 0 (4 steps): 2-3" in text


def test_preview_refuses_features_that_do_not_match_the_view(tmp_path, capsys):
    labels = tmp_path / "episodes.yaml"
    labels.write_text(yaml.safe_dump({
        "features": ["x", "y"],
        "episodes": [{"id": 0, "steps": [{"t": 0, "x": 0.0, "y": 0.0}]}]}))
    assert main(["preview", str(_right_side(tmp_path)),
                 "--against", str(labels)]) == 2
    assert "records features" in capsys.readouterr().err


def test_describe_prints_documented_features(capsys):
    assert main(["describe", "CartPole-v1"]) == 0
    text = capsys.readouterr().out
    assert "cart_position (continuous): position of the cart" in text
    assert "About the environment:" in text
    assert "0 = push the cart to the left" in text
