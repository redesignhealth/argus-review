"""The schemas sent to LLM providers must not change when pipeline metadata is added.

``tests/golden/llm_response_formats.json`` is a copy taken from the release before
``reviewer_models`` existed. Pipeline-populated fields (``reviewer_models``,
``stage_costs``, ``scope``, ``halt``, ...) are kept out of the writer/lite-review
extraction schema by ``graph._PIPELINE_ONLY_RESPONSE_FIELDS`` (and the ``$defs`` only
they reference by ``graph._PIPELINE_ONLY_RESPONSE_DEFS``); populate them on the final
result object after the model call, never through a schema an LLM fills.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from argus import graph
from argus.llm.output_models import pydantic_to_response_format
from argus.models import ReviewResponse
from argus.pipeline_models import ReviewPlan

_GOLDEN = json.loads((Path(__file__).parent / "golden" / "llm_response_formats.json").read_text())


def test_writer_extraction_schema_is_identical_to_the_golden_copy() -> None:
    assert graph._review_response_format() == _GOLDEN["writer_review_response"]


def test_planner_schema_is_identical_to_the_golden_copy() -> None:
    assert pydantic_to_response_format(ReviewPlan, "review_plan") == _GOLDEN["planner_review_plan"]


def test_writer_schema_has_no_pipeline_metadata_properties_or_defs() -> None:
    schema = graph._review_response_format()["schema"]
    assert not set(schema["properties"]) & set(graph._PIPELINE_ONLY_RESPONSE_FIELDS)
    assert not set(schema.get("$defs", {})) & set(graph._PIPELINE_ONLY_RESPONSE_DEFS)


def _strict_violations(node: Any, path: str = "$") -> list[str]:
    """OpenAI strict structured-output rules, checked on the real schema object."""
    bad: list[str] = []
    if isinstance(node, dict):
        if node.get("type") == "object" or "properties" in node:
            props = node.get("properties", {})
            if set(node.get("required", [])) != set(props):
                bad.append(f"{path}: required != properties")
            if node.get("additionalProperties") is not False:
                bad.append(f"{path}: additionalProperties is not false")
            if not props and node.get("type") == "object":
                bad.append(f"{path}: free-form object (no properties)")
        for key, value in node.items():
            bad += _strict_violations(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            bad += _strict_violations(value, f"{path}[{i}]")
    return bad


def test_writer_schema_satisfies_openai_strict_rules() -> None:
    fmt = graph._review_response_format()
    assert fmt["strict"] is True
    assert _strict_violations(fmt["schema"]) == []


def test_strict_checker_catches_a_free_form_map() -> None:
    """Guard the guard: the unexcluded response model really is rejected."""
    full = pydantic_to_response_format(ReviewResponse, "review_response", strict=False)
    assert any(
        isinstance(v.get("additionalProperties"), dict)
        for v in full["schema"]["properties"].values()
        if isinstance(v, dict)
    )
    strict_full = pydantic_to_response_format(ReviewResponse, "review_response")
    free_form_maps = {
        name
        for name, v in full["schema"]["properties"].items()
        if isinstance(v, dict) and isinstance(v.get("additionalProperties"), dict)
    }
    assert free_form_maps >= {"stage_costs", "stage_seconds", "reviewer_models"}
    violations = _strict_violations(strict_full["schema"])
    assert violations
    # Every violation is a free-form map field, and every free-form map field is caught.
    assert {v.split(":")[0] for v in violations} == {
        f"$.properties.{name}" for name in free_form_maps
    }
    assert all("free-form object" in v for v in violations)


def test_strict_checker_descends_into_any_of_members() -> None:
    schema = {
        "type": "object",
        "properties": {"x": {"anyOf": [{"type": "object"}, {"type": "null"}]}},
        "required": ["x"],
        "additionalProperties": False,
    }
    assert _strict_violations(schema) == [
        "$.properties.x.anyOf[0]: additionalProperties is not false",
        "$.properties.x.anyOf[0]: free-form object (no properties)",
    ]


def test_llm_payload_without_pipeline_fields_validates_with_defaults() -> None:
    """What the extraction model returns (no pipeline fields) validates; they default."""
    base = ReviewResponse(verdict="APPROVE", risk_level="LOW", review_comment="ok")
    payload = {
        k: v
        for k, v in base.model_dump(mode="json").items()
        if k not in graph._PIPELINE_ONLY_RESPONSE_FIELDS
    }
    response = ReviewResponse.model_validate(payload)
    assert response.reviewer_models == {}
    assert response.stage_costs == {}
