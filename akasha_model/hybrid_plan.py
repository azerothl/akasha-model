"""Pure Path A re-evaluation of a host-bound, finite plan. No model imports."""
from collections.abc import Mapping,Sequence
from dataclasses import dataclass
from datetime import datetime
from graphlib import TopologicalSorter
from typing import Any

from .catalog import CatalogPolicy
from .evidence_freshness import Evidence,Freshness,Invalidation,check_evidence
from .gate import GateSignals,ToolProposal,evaluate_gate
from .tool_calling import ToolCallPlan,ToolSpec,validate_tool_arguments

@dataclass(frozen=True)
class Step:
    id:str
    tool:str
    arguments:dict[str,Any]
    after:tuple[str,...]=()
    proofs:tuple[str,...]=()

@dataclass(frozen=True)
class Observation:
    """The host binds a successful result to the exact approved step and revision."""
    step:Step
    revision:str
    success:bool

@dataclass(frozen=True)
class Next:
    step_id:str|None
    decision:ToolCallPlan|None

def next_step(steps:Sequence[Step],tools:Mapping[str,ToolSpec],*,revision:str,
              observations:Sequence[Observation],signals:Mapping[str,GateSignals],
              evidence:Sequence[Evidence],invalidations:Sequence[Invalidation],at:datetime,
              required:Mapping[str,tuple[str,...]],cancelled:bool=False,
              policy:CatalogPolicy|None=None, vetoes:frozenset[str]=frozenset(),
              probabilities:Mapping[str,Mapping[str,float]]|None=None)->Next:
    """Rebuild from the approved snapshot after every observation.

    Host owns revision, tool-specific proof requirements, ACLs, vetoes and
    per-step confirmations. Rotate revision on changes of scope or catalogue.
    None decision denotes completion only. Malformed graphs raise ValueError.
    """
    def stop(reason,key=None,status="blocked"):
        return Next(key,ToolCallPlan(status,None,None,reason))
    if cancelled:
        return stop("cancelled")
    if not revision or not 1<=len(steps)<=32:
        raise ValueError("invalid revision or plan length")
    graph={s.id:s for s in steps}
    if len(graph)!=len(steps) or any(not k.strip() for k in graph):
        raise ValueError("duplicate or empty step")
    for s in steps:
        if set(s.after)-graph.keys() or len(set(s.after))!=len(s.after):
            raise ValueError("unresolved or repeated dependency")
        if s.tool not in tools or tools[s.tool].name!=s.tool or s.tool not in required:
            return stop("catalog_changed",s.id)
        if not isinstance(s.arguments,dict) or not validate_tool_arguments(tools[s.tool],s.arguments)[0]:
            return stop("invalid_arguments",s.id)
    order=tuple(TopologicalSorter({s.id:s.after for s in steps}).static_order())
    completed=set()
    for obs in observations:
        if (obs.revision!=revision or obs.success is not True or
            graph.get(obs.step.id)!=obs.step or obs.step.id in completed or
            not set(obs.step.after)<=completed):
            return stop("unexpected_observation")
        completed.add(obs.step.id)
    for k in order:
        step=graph[k]
        if k in vetoes:
            return stop("host_veto",k)
        if k not in completed and k not in signals:
            return stop("missing_host_signals",k,"abstain")
        # Revalidate completed prerequisites too, including revocations.
        for source in set(step.proofs).union(required[step.tool]):
            state,ok=check_evidence([e for e in evidence if e.source==source],list(invalidations),at)
            if state!=Freshness.FRESH:
                return stop(state.value,k,"abstain")
            if ok is not True:
                return stop("permission_denied",k)
        if k in completed:
            continue
        dist=None if probabilities is None else probabilities.get(k)
        if probabilities is not None and (not dist or set(dist)!=set(tools) or
                max(dist,key=dist.get)!=step.tool):
            return stop("proposal_changed",k,"abstain")
        plan=evaluate_gate(tools,ToolProposal(step.tool,step.arguments,dist),
                           signals[k],catalog_policy=policy)
        if plan.executable and plan.tool_name!=step.tool:
            return stop("proposal_changed",k)
        return Next(k,plan)
    return Next(None,None)

