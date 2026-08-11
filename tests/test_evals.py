"""The eval harness has to be a CI gate, not something run by hand."""

import pytest

from agentlab.agent import FailureMode
from scenarios.evals import SCENARIOS, run_all, run_scenario


def test_every_scenario_classifies_correctly():
    misses = [o for o in run_all() if not o.correct]
    assert not misses, [f"{o.name}: expected {o.expected} got {o.actual}" for o in misses]


def test_every_failure_mode_is_exercised():
    """A classifier is only meaningful if each mode has a scenario that
    produces it. Otherwise an unused branch is untested by construction."""
    covered = {s.expected for s in SCENARIOS}
    assert covered == set(FailureMode)


def test_success_scenarios_are_not_flagged():
    """The other half of the claim: no false positives on healthy runs."""
    clean = [o for o in run_all() if o.expected is FailureMode.NONE]
    assert len(clean) >= 3
    assert all(o.actual is FailureMode.NONE for o in clean)


def test_loop_detection_beats_the_budget():
    """A stuck agent must be caught by the loop detector, not by eventually
    running out of steps -- otherwise the classification is right by accident
    and the run wasted its whole budget getting there."""
    outcome = run_scenario(next(s for s in SCENARIOS if s.name == "stuck-in-a-loop"))
    assert outcome.actual is FailureMode.REPEATED_CALL
    assert outcome.steps_used < 10


def test_depth_guard_beats_the_budget():
    outcome = run_scenario(next(s for s in SCENARIOS if s.name == "runaway-delegation"))
    assert outcome.actual is FailureMode.SUBAGENT_DEPTH
    assert outcome.steps_used < 10


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_scenario(scenario):
    outcome = run_scenario(scenario)
    assert outcome.correct, f"{scenario.name}: {scenario.note}"


def test_scenarios_have_unique_names():
    names = [s.name for s in SCENARIOS]
    assert len(set(names)) == len(names)
