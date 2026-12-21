from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from akasha_model.catalog import CatalogPolicy
from akasha_model.evidence_freshness import Evidence, Invalidation
from akasha_model.gate import GateSignals
from akasha_model.hybrid_plan import Observation, Step, next_step
from akasha_model.tool_calling import ToolSpec


def test_review_send():
    at = datetime.now(timezone.utc)
    check = Step("a", "check", {"who": "p"})
    send = Step("b", "send", {"who": "p"}, ("a",))
    catalog = {
        "check": ToolSpec("check"),
        "send": ToolSpec(
            "send",
            requires_confirmation=True,
            parameters={"required": ["who"], "properties": {"who": {"type": "string"}}},
        ),
    }
    consent = GateSignals(1.0, 1.0, confirmation_given=True)
    evidence = Evidence("acl:p", 1, at, at + timedelta(seconds=5), True)
    obs = Observation(check, "1", True)
    defaults = dict(
        steps=[send, check],
        tools=catalog,
        revision="1",
        observations=[obs],
        signals={"a": GateSignals(1.0, 1.0), "b": consent},
        evidence=[evidence],
        invalidations=[],
        at=at,
        required={"send": ("acl:p",), "check": ()},
    )

    def run(**kwargs):
        return next_step(**(defaults | kwargs))

    assert run(observations=[], evidence=[]).step_id == "a"
    assert run().decision.executable
    assert run(observations=[obs, Observation(send, "1", True)]).decision is None
    for changes in [
        dict(cancelled=True),
        dict(evidence=[]),
        dict(revision="2"),
        dict(observations=[replace(obs, success=False)]),
        dict(vetoes={"b"}),
        dict(at=evidence.valid_until),
        dict(invalidations=[Invalidation("acl:p", 1, at)]),
        dict(evidence=[replace(evidence, value=False)]),
        dict(tools={"check": catalog["check"]}),
        dict(signals={"b": replace(consent, budget_remaining=0)}),
        dict(signals={"b": GateSignals(1.0, 1.0)}),
        dict(signals={"b": GateSignals(0.0, 1.0)}),
        dict(steps=[check, replace(send, arguments={"who": 3})]),
        dict(policy=CatalogPolicy(denylist=frozenset({"send"}))),
        dict(probabilities={"b": {"send": 0.1, "check": 0.9}}),
    ]:
        assert not run(**changes).decision.executable
    for steps in [[send], [check, check], [replace(check, after=("b",)), send], [check] * 33]:
        with pytest.raises(ValueError):
            run(steps=steps)


def test_typed_proposal_is_host_bound():
    from akasha_model.hybrid_plan import propose_steps

    check = Step("verify", "check", {"who": "p"})
    send = Step("deliver", "send", {"who": "p"}, ("verify",), ("acl:p",))
    templates = {"verify": {"check": check}, "deliver": {"send": send}}
    answers = {
        "verify": {"type": "choice", "value": "check"},
        "deliver": {"type": "choice", "value": "send", "arguments": {"who": "other"}},
    }
    assert propose_steps(answers, templates) == (check, send)
    answers["deliver"]["status"] = "no_candidate"
    assert not propose_steps(answers, templates)
    assert not propose_steps({}, templates)


def test_mutated_observation_not_reusable():
    args = {"who": ["p"]}
    step = Step("verify", "check", args)
    obs = Observation(step, "1", True)
    args["who"].append("other")
    assert obs.step != step
