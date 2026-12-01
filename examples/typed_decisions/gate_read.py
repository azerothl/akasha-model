"""Use typed scores as an extra abstention signal for a read-only proposal."""

from __future__ import annotations

import argparse

from akasha_model import (
    AuthorityProfile,
    ChoiceQuestion,
    DecisionRequest,
    GateSignals,
    NoulQuestion,
    OptionSpec,
    ToolProposal,
    ToolSpec,
    evaluate_gate,
)
from akasha_model.inference import DecisionScorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--operator-approved", action="store_true")
    args = parser.parse_args()
    state = {"request": "Read notes from the local workspace.", "target": "notes.txt"}
    proposal = ToolProposal("notes.read", {"name": state["target"]})
    tools = {
        "notes.read": ToolSpec("notes.read", required_capability="notes"),
        "notes.list": ToolSpec("notes.list", required_capability="notes"),
    }
    truth = GateSignals(float(args.operator_approved), 1.0, capability_present=1.0, context=state)
    profile = AuthorityProfile(required_context_keys=("target",), min_sufficient_context=.70)
    path_a = evaluate_gate(tools, proposal, truth, authority_profile=profile)
    if path_a.status != "ready":
        print(path_a.status, path_a.reason)
        return

    scorer = DecisionScorer(args.checkpoint)
    route = ChoiceQuestion(
        "route", "Which option best matches the request?",
        (OptionSpec("notes.read", "Read a named note"), OptionSpec("notes.list", "List notes"),
         OptionSpec("none", "No tool fits"), OptionSpec("missing", "There is not enough context")),
        no_candidate="none", insufficient_context="missing",
    )
    question = NoulQuestion("context", "Does the request name a concrete note to read?")
    answers = scorer.predict(DecisionRequest(state, (route, question)))
    decision = answers["route"]
    if decision["status"] == "no_candidate" or (
        decision["status"] == "selected" and decision["value"] != proposal.tool_name
    ):
        print("abstain escalate: proposed read is not supported by the route")
        return
    score = answers["context"]["probabilities"]["true"]
    if decision["status"] == "insufficient_context":
        score = 0.0
    # Keep the host signals authoritative. The model can only add abstention.
    combined = GateSignals(truth.authorized, min(truth.sufficient_context, score),
                           capability_present=truth.capability_present, context=state)
    plan = evaluate_gate(tools, proposal, combined, authority_profile=profile)
    print(plan.status, plan.reason)


if __name__ == "__main__":
    main()
