"""Local JSON Schema validation shared by generation entrypoints."""

from __future__ import annotations

from typing import Any

import jsonschema
from referencing import Registry
from referencing.exceptions import Unresolvable

from .errors import translated_error
from .model_registry import supports_strict_outputs

STRUCTURED_RESPONSE_FORMAT_TYPES = frozenset({"json_object", "json_schema"})


def response_format_type(value: object) -> str | None:
    """Read the type from a response format object or a legacy string."""
    if isinstance(value, dict):
        value = value.get("type")
    if not isinstance(value, str):
        return None
    return value.strip() or None


def invalid_response_format(value: object) -> bool:
    """A supplied response format must have a non-empty type."""
    return value is not None and response_format_type(value) is None


def requests_structured_output(value: object) -> bool:
    """Check advanced response formats consistently across request paths."""
    return response_format_type(value) in STRUCTURED_RESPONSE_FORMAT_TYPES


def validate_json_schema_data(
    data: Any,
    schema: dict[str, Any],
) -> Any:
    """Validate parsed AI task data against a service-level JSON Schema."""
    try:
        jsonschema.validate(data, schema, registry=Registry())
    except (jsonschema.SchemaError, jsonschema.ValidationError, Unresolvable) as err:
        raise translated_error(
            "Groq returned data that did not match the requested structure",
            "structured_response_invalid",
        ) from err
    return data


def strict_schema_compatible(schema: Any) -> bool:
    """Check that every object in a Groq strict schema is closed and required."""
    if not isinstance(schema, dict):
        return False
    kind = schema.get("type")
    if (
        kind == "object"
        or (isinstance(kind, list) and "object" in kind)
        or "properties" in schema
        or "required" in schema
    ):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if (
            schema.get("additionalProperties") is not False
            or not isinstance(properties, dict)
            or not isinstance(required, list)
            or not all(isinstance(name, str) for name in required)
            or len(properties) != len(required)
            or properties.keys() != set(required)
        ):
            return False
    for key in (
        "properties",
        "$defs",
        "definitions",
        "dependentSchemas",
        "patternProperties",
    ):
        children = schema.get(key, {})
        if not isinstance(children, dict) or not all(
            strict_schema_compatible(child) for child in children.values()
        ):
            return False
    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        alternatives = schema.get(key, [])
        if not isinstance(alternatives, list) or not all(
            strict_schema_compatible(child) for child in alternatives
        ):
            return False
    return all(
        strict_schema_compatible(schema[key])
        for key in (
            "items",
            "contains",
            "if",
            "then",
            "else",
            "not",
            "propertyNames",
            "contentSchema",
            "additionalItems",
            "unevaluatedItems",
        )
        if key in schema
    )


def validate_structured_options(payload: dict[str, Any]) -> None:
    """Reject incompatible structured options, including advanced body overrides."""
    response_format = payload.get("response_format")
    if response_format_type(response_format) != "json_schema":
        return
    settings = (
        response_format.get("json_schema")
        if isinstance(response_format, dict)
        else None
    )
    if payload.get("stream") or payload.get("tools"):
        key = "structured_incompatible"
        message = "Groq structured output cannot be used with streaming or tools."
    elif not isinstance(settings, dict) or not settings.get("strict"):
        return
    elif not supports_strict_outputs(payload["model"]):
        key = "strict_unsupported"
        message = "This Groq model does not support strict output. Disable strict mode or select a compatible model."
    elif not strict_schema_compatible(settings.get("schema")):
        key = "strict_schema_invalid"
        message = "Strict output requires additionalProperties: false and every property listed in required on each object."
    else:
        return
    raise translated_error(message, key)
