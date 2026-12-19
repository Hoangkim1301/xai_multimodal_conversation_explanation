"""Python spec validation matches ``validateSpec`` of generative-frame on the golden cases that
``npm run genui:export`` writes into ``catalog.json`` (docs/adr/0009)."""

import json

import pytest
from src.agent.tools.genui.core.catalog import CATALOG_PATH, components, load_catalog
from src.agent.tools.genui.core.spec import apply_patch_lines, build_spec, empty_spec
from src.agent.tools.genui.core.validate import format_issues, validate_spec

GOLDEN = load_catalog()["golden"]


@pytest.mark.parametrize("case", GOLDEN, ids=[case["name"] for case in GOLDEN])
def test_issues_match_the_javascript_validator(case):
    got = {(i["code"], i["path"], i["severity"]) for i in validate_spec(case["spec"])}
    want = {(i["code"], i["path"], i["severity"]) for i in case["issues"]}
    assert got == want


def test_the_catalog_has_the_default_vocabulary_and_the_tool_result_component():
    names = set(components())
    assert len(names) == 36
    assert {"Card", "Fact", "Table", "Chart", "ToolResult"} <= names


def test_the_exported_file_is_committed_json_and_the_guide_is_a_skill():
    data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    assert data["tool"]["name"] == "render_spec"
    assert "guide" not in data and "guide_tool" not in data
    skill = (CATALOG_PATH.parent.parent.parent / "skills" / "generative-ui" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert skill.startswith("---\nname: generative-ui\n") and "ToolResult" in skill


def test_patches_build_the_same_spec_as_the_javascript_parser():
    golden = load_catalog()["golden_patches"]
    spec, issues = apply_patch_lines(empty_spec(), golden["source"])
    assert issues == []
    assert spec["root"] == golden["spec"]["root"]
    assert spec["elements"] == golden["spec"]["elements"]


def test_a_bad_line_is_skipped_and_the_rest_applies():
    source = "\n".join(
        [
            '{"op":"add","path":"/root","value":"a"}',
            "not json",
            '{"op":"add","path":"/nowhere/deep","value":1}',
            '{"op":"add","path":"/elements/a","value":{"type":"Divider","props":{}}}',
        ]
    )
    spec, issues = apply_patch_lines(empty_spec(), source)
    assert [i["code"] for i in issues] == ["invalid-patch", "invalid-patch"]
    assert spec["root"] == "a" and "a" in spec["elements"]
    assert validate_spec(spec) == []


def test_code_fences_blank_lines_and_operation_lists_are_accepted():
    source = (
        '```\n\n[{"op":"add","path":"/root","value":"a"},'
        '{"op":"add","path":"/elements/a","value":{"type":"Divider","props":{}}}]\n```'
    )
    spec, issues = apply_patch_lines(empty_spec(), source)
    assert issues == [] and spec["root"] == "a"


def test_patches_apply_onto_the_previous_spec_and_a_full_spec_replaces_it():
    before, _ = apply_patch_lines(
        empty_spec(),
        '{"op":"add","path":"/root","value":"a"}\n'
        '{"op":"add","path":"/elements/a","value":{"type":"Text","props":{"value":"old"}}}',
    )
    patched, issues = build_spec(
        before, '{"op":"replace","path":"/elements/a/props/value","value":"new"}', None
    )
    assert issues == [] and patched["elements"]["a"]["props"]["value"] == "new"
    assert before["elements"]["a"]["props"]["value"] == "old"  # the input is not changed
    replaced, _ = build_spec(before, "", {"root": "z", "elements": {}, "state": {}})
    assert replaced["root"] == "z"


def test_a_value_computed_by_an_expression_is_not_checked_as_a_literal():
    spec = {
        "root": "c",
        "elements": {"c": {"type": "Card", "props": {"padding": {"$state": "/pad"}}}},
        "state": {"pad": 2},
    }
    assert validate_spec(spec) == []


def test_partial_validation_skips_unreachable_elements():
    spec = {
        "root": "a",
        "elements": {"a": {"type": "Divider", "props": {}}, "b": {"type": "Divider", "props": {}}},
        "state": {},
    }
    assert [i["code"] for i in validate_spec(spec)] == ["unreachable"]
    assert validate_spec(spec, partial=True) == []


def test_unknown_actions_and_slots_are_reported():
    spec = {
        "root": "c",
        "elements": {
            "c": {
                "type": "Card",
                "props": {},
                "slots": {"sidebar": []},
                "on": {"confirm": {"action": "launch_rocket"}},
            }
        },
        "state": {},
    }
    codes = {i["code"] for i in validate_spec(spec)}
    assert codes == {"unknown-slot", "unknown-action"}


def test_feedback_text_lists_errors_before_warnings():
    issues = validate_spec(GOLDEN[[c["name"] for c in GOLDEN].index("missing_root")]["spec"])
    text = format_issues(issues)
    assert text.startswith("The spec has 1 error.") and "Warnings:" in text
    assert format_issues([]) == ""
