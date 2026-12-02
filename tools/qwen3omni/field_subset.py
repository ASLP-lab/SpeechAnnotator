"""Field-subset planning for partial Qwen3-Omni relabel (lossless)."""

from __future__ import annotations

from tools.qwen3omni.fields import (
    FOLLOWUP_FIELDS,
    LANGUAGE_FIELDS,
    OUTPUT_FIELDS,
    PRIOR_FIELDS,
    TEXT_FIELDS,
)

_FIELD_DEPENDENCIES: dict[str, set[str]] = {
    "text_and_paralanguage": {"paralinguistic"},
}


def expand_field_dependencies(fields: list[str]) -> list[str]:
    expanded: list[str] = []
    seen: set[str] = set()
    for field in fields:
        for candidate in (field, *sorted(_FIELD_DEPENDENCIES.get(field, set()))):
            if candidate in OUTPUT_FIELDS and candidate not in seen:
                seen.add(candidate)
                expanded.append(candidate)
    return expanded


def fields_for_item(
    item: dict,
    *,
    fields: list[str] | None,
    fields_by_key: dict[str, list[str]] | None,
) -> list[str] | None:
    if fields_by_key is not None:
        key = str(item.get("key", ""))
        if key in fields_by_key:
            return expand_field_dependencies(fields_by_key[key])
        if fields is None:
            return None
    if fields is not None:
        return expand_field_dependencies(fields)
    return None


def partition_fields(requested: list[str] | None) -> tuple[list[str], list[str], list[str], list[str]]:
    if not requested:
        return list(PRIOR_FIELDS), list(FOLLOWUP_FIELDS), list(LANGUAGE_FIELDS), list(TEXT_FIELDS)
    requested_set = set(requested)
    priors = [f for f in PRIOR_FIELDS if f in requested_set]
    followups = [f for f in FOLLOWUP_FIELDS if f in requested_set]
    language = [f for f in LANGUAGE_FIELDS if f in requested_set]
    text_fields = [f for f in TEXT_FIELDS if f in requested_set]
    return priors, followups, language, text_fields


def needs_speaker_history(followup_fields: list[str]) -> bool:
    return "accent" in followup_fields or "emotion" in followup_fields


def item_wants_field(item: dict, field: str, fields_by_key: dict[str, list[str]] | None, fields: list[str] | None) -> bool:
    resolved = fields_for_item(item, fields=fields, fields_by_key=fields_by_key)
    if resolved is None:
        return True
    return field in resolved
