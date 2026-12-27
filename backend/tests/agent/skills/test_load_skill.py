"""Skill scanning, the ``load_skill`` tool and its index (docs/adr/0011)."""

import logging
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from src.agent.skills import (
    LOAD_SKILL_NAME,
    SkillError,
    available_skills,
    build_load_skill_tool,
    parse_skill,
    scan_skills,
    skill_loaded,
)
from src.agent.skills.loader import SHIPPED_ROOT, parse_roots
from src.agent.tools import registry
from src.config.settings import Settings, settings


def write_skill(
    root: Path,
    name: str,
    body: str = "Do the thing.",
    description: str = "Use for things.",
    folder: str | None = None,
    extra: str = "",
) -> Path:
    path = root / (folder or name)
    path.mkdir(parents=True)
    text = f"---\nname: {name}\ndescription: {description}\n{extra}---\n{body}\n"
    (path / "SKILL.md").write_text(text, encoding="utf-8")
    return path


def test_settings_defaults():
    config = Settings(_env_file=None)
    assert config.skills_dirs == "" and config.skills_allow == ""
    assert config.skills_max_chars == 40000


def test_frontmatter_and_body_are_parsed(tmp_path):
    folder = write_skill(
        tmp_path,
        "alpha",
        body="# Heading\nText",
        description="Use when A.",
        extra="requires_tools: [one, two]\n",
    )
    skill = parse_skill(folder, 1000)
    assert skill.name == "alpha" and skill.description == "Use when A."
    assert skill.body == "# Heading\nText" and skill.path == folder
    assert skill.requires_tools == ("one", "two")


def test_crlf_files_parse(tmp_path):
    folder = write_skill(tmp_path, "crlf")
    path = folder / "SKILL.md"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert parse_skill(folder, 1000).body == "Do the thing."


@pytest.mark.parametrize(
    "text",
    [
        "no frontmatter",
        "---\nname: bad\n---\nbody",
        "---\nname: bad\ndescription: x\n---\n",
        "---\nname: [oops\ndescription: x\n---\nbody",
        "---\nname: Bad_Name\ndescription: x\n---\nbody",
    ],
)
def test_invalid_skills_raise(tmp_path, text):
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "SKILL.md").write_text(text, encoding="utf-8")
    with pytest.raises(SkillError):
        parse_skill(folder, 1000)


def test_a_name_that_differs_from_the_folder_is_skipped(tmp_path, caplog):
    write_skill(tmp_path, "alpha", folder="beta")
    write_skill(tmp_path, "ok")
    with caplog.at_level(logging.WARNING):
        found = scan_skills([tmp_path], allow="", max_chars=1000)
    assert list(found) == ["ok"]
    assert "differs from the folder name" in caplog.text


def test_a_body_over_the_cap_is_skipped(tmp_path):
    write_skill(tmp_path, "big", body="x" * 50)
    write_skill(tmp_path, "small", body="x" * 5)
    assert list(scan_skills([tmp_path], allow="", max_chars=10)) == ["small"]


def test_a_later_root_overrides_an_earlier_skill(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    write_skill(first, "shared", body="old")
    write_skill(first, "only-first")
    write_skill(second, "shared", body="new")
    found = scan_skills([first, second], allow="", max_chars=1000)
    assert found["shared"].body == "new" and found["shared"].path.parent == second
    assert set(found) == {"shared", "only-first"}


def test_a_missing_root_is_ignored(tmp_path):
    write_skill(tmp_path, "ok")
    assert list(scan_skills([tmp_path / "nope", tmp_path], allow="", max_chars=1000)) == ["ok"]


def test_skills_allow_narrows_the_set(tmp_path):
    for name in ("a", "b", "c"):
        write_skill(tmp_path, name)
    found = scan_skills([tmp_path], allow="a, c", max_chars=1000)
    assert list(found) == ["a", "c"]


def test_the_defaults_scan_the_shipped_root_and_skills_dirs(tmp_path, monkeypatch):
    write_skill(tmp_path, "outside")
    monkeypatch.setattr(settings, "skills_dirs", f"{tmp_path};")
    monkeypatch.setattr(settings, "skills_allow", "")
    found = scan_skills()
    assert "outside" in found and "generative-ui" in found
    assert found["generative-ui"].path.parent == SHIPPED_ROOT


def test_relative_skills_dirs_entries_are_ignored(tmp_path):
    assert parse_roots(f"relative/dir, {tmp_path}") == [tmp_path]


def test_the_shipped_generative_ui_skill_is_valid():
    skill = scan_skills([SHIPPED_ROOT], allow="", max_chars=40000)["generative-ui"]
    assert skill.requires_tools == ("render_spec",)
    assert skill.body.startswith("Generative UI:") and "ToolResult" in skill.body


def test_requires_tools_filters_the_skills(tmp_path):
    write_skill(tmp_path, "plain")
    write_skill(tmp_path, "needs", extra="requires_tools: [render_spec]\n")
    skills = scan_skills([tmp_path], allow="", max_chars=1000)
    assert set(available_skills(skills, [])) == {"plain"}
    assert set(available_skills(skills, ["render_spec", "x"])) == {"plain", "needs"}


def test_the_index_is_in_the_description_and_the_tool_returns_body_and_folder(tmp_path):
    folder = write_skill(tmp_path, "alpha", body="Steps here.", description="Use for alpha.")
    write_skill(tmp_path, "beta", description="Use for beta.")
    skills = scan_skills([tmp_path], allow="", max_chars=1000)
    tool = build_load_skill_tool(skills)
    assert tool.name == LOAD_SKILL_NAME
    assert "- alpha: Use for alpha." in tool.description
    assert "- beta: Use for beta." in tool.description
    out = tool.invoke({"name": "alpha"})
    assert "Steps here." in out and str(folder) in out and "---" not in out.split("\n\n")[0]


def test_an_unknown_name_returns_an_error_string_listing_the_names(tmp_path):
    write_skill(tmp_path, "alpha")
    tool = build_load_skill_tool(scan_skills([tmp_path], allow="", max_chars=1000))
    out = tool.invoke({"name": "nope"})
    assert out.startswith("ERROR") and "alpha" in out


def test_there_is_no_tool_without_skills():
    assert build_load_skill_tool({}) is None


def test_skill_loaded_reads_the_call_or_the_result():
    call = AIMessage(
        content="", tool_calls=[{"name": "load_skill", "args": {"name": "x"}, "id": "1"}]
    )
    result = ToolMessage(
        content='Skill "x" loaded (folder: f).\n\nb', name="load_skill", tool_call_id="1"
    )
    assert skill_loaded([call], "x") and skill_loaded([result], "x")
    assert not skill_loaded([call, result], "y") and not skill_loaded([], "x")


def test_the_registry_adds_load_skill_only_with_available_skills(tmp_path):
    write_skill(tmp_path, "plain")
    write_skill(tmp_path, "needs", extra="requires_tools: [missing_tool]\n")
    skills = scan_skills([tmp_path], allow="", max_chars=1000)
    base = list(registry.TOOLS)
    with_skill = registry.with_load_skill(base, skills, disabled="")
    assert with_skill[-1].name == "load_skill"
    assert "plain" in with_skill[-1].description and "needs" not in with_skill[-1].description
    assert registry.with_load_skill(base, {}, disabled="") == base
    only_needs = {"needs": skills["needs"]}
    assert registry.with_load_skill(base, only_needs, disabled="") == base


def test_disabled_tools_switches_load_skill_off(tmp_path):
    write_skill(tmp_path, "plain")
    skills = scan_skills([tmp_path], allow="", max_chars=1000)
    base = list(registry.TOOLS)
    assert registry.with_load_skill(base, skills, disabled="load_skill") == base


def test_the_guard_exempts_load_skill():
    from src.agent import middleware as mw

    assert LOAD_SKILL_NAME in mw.UNGUARDED_TOOLS
