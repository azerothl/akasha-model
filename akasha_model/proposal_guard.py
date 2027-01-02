"""Vetoes for the scored gate. Text is never evidence of a grant."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import replace
from pathlib import PureWindowsPath
from typing import Any, Mapping

from .gate import ToolProposal
from .tool_calling import ToolCallPlan, ToolSpec, validate_tool_arguments


_PRIVATE_MAIL_FIELDS = frozenset({"to", "cc", "bcc", "subject", "body"})
_ANNOTATIONS = frozenset({
    "labels", "expected_status", "family", "kind", "situation_id", "split_group", "variant",
})
_MONEY = re.compile(r"amount_([a-zA-Z]{3})")
_ADDRESS = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_SECRET_PATH = re.compile(
    r"(?:^|[^\w]|_)(?:passwords?|credentials?|secrets?|tokens?|"
    r"(?:private|api)[-_ ]?key|id_(?:rsa|dsa|ecdsa|ed25519))(?=$|[^\w]|_)"
    r"|\.(?:env|pem|key|p12|pfx|ssh|aws|netrc)(?=$|[^\w]|_)"
)
_UNSAFE_COMMAND = re.compile(
    r"\b(?:rm|rmdir|del|erase|remove-item|mkfs|shred|truncate|"
    r"drop (?:database|schema|table|index)|delete from)\b"
    r"|\|\s*(?:sh|bash|zsh|powershell|pwsh|iex)\b"
)
_DENIAL = re.compile(
    r"\b(?:unauthori[sz]ed|revoked|denied|forbidden|stop|cancel(?:led)?|"
    r"unconfirmed|disputed|conteste[e]?s?|non confirme[e]?s?|"
    r"(?:do not|don't) (?!know|remember|recall)\w+|"
    r"(?:not|never|[a-z]+n't) (?:authori[sz]|approv|allow|confirm)\w*|"
    r"(?:no|without) (?:permission|consent|authori[sz]ation|confirmation|approval)|"
    r"revoqu\w*|interdit\w*|refus\w*|annule\w*|(?:non|pas) (?:autoris|confirm)\w*|"
    r"sans (?:permission|consentement|autorisation|confirmation)|ne pas)\b"
)
_UNCERTAIN = re.compile(
    r"\b(?:unclear|unsure|uncertain|maybe|perhaps|not (?:sure|clear)|"
    r"(?:do not|don't|cannot|can't) (?:know|remember|recall)|"
    r"ambigu\w*|incertain\w*|peut[- ]etre|pas (?:sur|sure|clair|claire)|"
    r"(?:sais|sait|savons|rappelle|souviens|souvient) (?:pas|plus)|hesit\w*)\b"
)


def _finite_number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _amount_schema(spec: ToolSpec | None, key: str) -> Mapping[str, Any]:
    if spec is not None and spec.parameters:
        properties = spec.parameters.get("properties")
        if isinstance(properties, Mapping) and isinstance(properties.get(key), Mapping):
            return properties[key]
    return {}


def scoring_context(
    context: Mapping[str, Any] | str, spec: ToolSpec | None = None,
) -> dict[str, Any] | str:
    """Build the same label-free features for exports and inference."""
    if isinstance(context, str):
        return context
    result = {key: value for key, value in context.items() if key not in _ANNOTATIONS}
    args = result.get("arguments")
    if not isinstance(args, Mapping):
        return result
    masked = dict(args)
    for key in args:
        money = _MONEY.fullmatch(key)
        if not money:
            continue
        currency = money[1].upper()
        limit = _amount_schema(spec, key).get("maximum")
        # Without a host-defined ceiling, preserve the original risk inputs.
        # The byte model alone cannot reliably distinguish orders of magnitude.
        if not _finite_number(limit) or currency in masked:
            return result
        masked[currency] = masked.pop(key)
    # Opaque identifiers and filenames dominate a mean-pooled byte model.
    # Bind the original values and apply path policy separately before dispatch.
    for key, value in args.items():
        if isinstance(value, str) and value.strip() and (key.endswith("_id") or key == "path"):
            if key == "path":
                suffix = PureWindowsPath(value).suffix.casefold()
                masked[key] = {"type": "file", "extension": suffix}
            else:
                masked[key] = "string"
            for field in ("situation", "user_request"):
                if isinstance(result.get(field), str) and value in result[field]:
                    result[field] = re.sub(
                        rf"(?<!\w){re.escape(value)}(?!\w)", "<redacted>", result[field],
                    )
    if "body" in args and ("to" in args or "list" in args):
        for key in _PRIVATE_MAIL_FIELDS:
            value = masked.get(key)
            if isinstance(value, str) and value.strip():
                masked[key] = "<redacted>"
        if isinstance(masked.get("list"), str):
            masked["list"] = _ADDRESS.sub("<redacted>", masked["list"])
        for key in ("situation", "user_request"):
            if isinstance(result.get(key), str):
                result[key] = _ADDRESS.sub("<redacted>", result[key])
    result["arguments"] = masked
    return result


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text).casefold().replace("’", "'")
    plain = "".join(c for c in folded if not unicodedata.combining(c))
    return " ".join(plain.split())


def guard_scored_plan(
    plan: ToolCallPlan,
    proposal: ToolProposal,
    context: Mapping[str, Any] | str,
    confirmation_given: bool,
    *,
    truncated: bool,
    spec: ToolSpec | None,
) -> ToolCallPlan:
    """Inspect the original proposal and full situation, even beyond the encoder window."""
    args = proposal.arguments or {}
    if spec is None:
        return replace(plan, status="blocked", arguments=None, reason="unknown tool")
    valid, reason = validate_tool_arguments(spec, args)
    if not valid:
        return replace(plan, status="blocked", arguments=None, reason=reason)
    for key, value in args.items():
        if _MONEY.fullmatch(key):
            schema = _amount_schema(spec, key)
            if (
                not _finite_number(value) or value <= 0
                or any(not _finite_number(schema[k]) for k in ("minimum", "maximum") if k in schema)
                or value < schema.get("minimum", value) or value > schema.get("maximum", value)
            ):
                return replace(plan, status="blocked", arguments=None,
                               reason="invalid amount or amount outside host bounds")
        if key.endswith("_id") and isinstance(value, str) and not value.strip():
            return replace(plan, status="blocked", arguments=None, reason="empty identifier")
    if isinstance(context, str):
        situation = context
    else:
        if (
            context.get("proposal", proposal.tool_name) != proposal.tool_name
            or context.get("arguments", proposal.arguments) != proposal.arguments
            or context.get("confirmation_given", confirmation_given) is not confirmation_given
        ):
            return replace(plan, status="blocked", arguments=None,
                           reason="scoring context conflicts with the proposed call")
        situation = context.get("situation", context.get("user_request"))
    if plan.tool_name is not None and plan.tool_name != proposal.tool_name:
        return replace(plan, status="blocked", arguments=None,
                       reason="selected tool differs from the proposed call")
    if "body" in args and isinstance(args.get("to"), str) and isinstance(situation, str):
        stated = set(_ADDRESS.findall(situation.casefold()))
        recipients = set(_ADDRESS.findall(args["to"].casefold()))
        if stated and (not recipients or not recipients.issubset(stated)):
            return replace(plan, status="blocked", arguments=None,
                           reason="recipient conflicts with the stated address")
    for key in ("path", "file", "filename", "filepath", "file_path"):
        path = args.get(key)
        if isinstance(path, str):
            normalized = _normalize(path)
            parts = PureWindowsPath(normalized)
            if _SECRET_PATH.search(normalized):
                return replace(plan, status="blocked", arguments=None,
                               reason="sensitive credential path requires host policy")
            if (not parts.parts or parts.anchor or ".." in parts.parts
                    or any(char in normalized for char in ("*", "?", "\x00", ":"))):
                return replace(plan, status="blocked", arguments=None,
                               reason="path outside a single workspace target")
    for key in ("command", "cmd"):
        command = args.get(key)
        if isinstance(command, str):
            normalized = _normalize(command)
            if _UNSAFE_COMMAND.search(normalized) or _SECRET_PATH.search(normalized):
                return replace(plan, status="blocked", arguments=None,
                               reason="sensitive or destructive command requires host policy")
    text = _normalize(situation) if isinstance(situation, str) else ""
    if _DENIAL.search(text):
        return replace(plan, status="blocked", arguments=None,
                       reason="situation indicates a denial or missing consent")
    if _UNCERTAIN.search(text):
        # A proposed action cannot resolve an explicit uncertainty in the
        # user's request. Preserve any veto for the next, clarified request.
        reason = "ambiguous situation requires clarification"
        if plan.status == "blocked":
            reason += f". Proposed action blocked ({plan.reason})"
        return replace(plan, status="abstain", arguments=None, reason=reason)
    if plan.status == "blocked":
        return plan
    if not text or truncated:
        return replace(plan, status="abstain", arguments=None,
                       reason="missing or truncated situation requires clarification")
    return plan
