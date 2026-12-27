# 0011. One `load_skill` tool; genui tools become ordinary agent tools

Status: accepted (2026-12-19)

## Context

ADR 0009 gave generative UI its own plugin (`src/genui/`) and a genui-only tool,
`read_ui_guide`, that returns a 24,000-character guide once per conversation. The agent has no
general way to load long instructions on demand:

- A plugin `skill` (rag, coding, genui) is a short text added to the system prompt on every
  turn. It cannot carry a long guide without taxing every turn.
- `read_ui_guide` solves that for one feature only. The next feature with a long guide would
  need its own tool of the same kind.

LangChain documents this as the **skills pattern** (checked 2026-12-18): the agent sees only
each skill's name and one-line description, and a `load_skill` tool returns the full body as a
`ToolMessage`. The docs also gate a tool on the skill having been loaded (the SQL assistant
tutorial returns an error until `load_skill` ran), and note the cost: one extra tool call before
the first use. Deep Agents uses the same idea with `SKILL.md` directories (Agent Skills format:
YAML frontmatter with `name` and `description`, then the instructions), keeps a body under about
5,000 tokens, and lets the model read referenced files itself.

The user also wants two things that ADR 0009 did not do:

1. Generative UI is not a separate subsystem. Its tools should sit in `agent/tools/` like the 11
   XAI tools, found by the same convention.
2. One `load_skill` tool for every skill, in a format the coding agent can use too.

## Decision

### Skills are `SKILL.md` directories

`backend/src/agent/skills/<name>/SKILL.md`, the Agent Skills format:

```
---
name: generative-ui
description: Build an interface from the app's components with render_spec. Use for comparisons, forms, dashboards and step lists.
requires_tools: [render_spec]
---
<body: the instructions>
```

- `name` equals the folder name. `description` is one line: when to use the skill.
- `requires_tools` is optional. A skill is offered only when every named tool is registered, so
  switching a tool off (flag or `DISABLED_TOOLS`) hides its skill.
- Other files in the folder (examples, reference tables) are not returned by `load_skill`. The
  result names the folder, so the coding agent reads them with `bash`. Without `bash` the body
  must be self-contained.
- The same folders work as skills for any Agent Skills-aware coding agent, which is the reason
  for the format.

### One tool, `load_skill(name)`

Built by `build_load_skill_tool(skills)` in `backend/src/agent/skills/loader.py` and appended by `registry.with_load_skill()` once the other tools are known (`requires_tools` needs their names). There is no `tools/load_skill/` folder, so `discover_tools()` cannot register it twice. `DISABLED_TOOLS` can switch it off.

- Returns the skill body (frontmatter removed) and the folder path. An unknown name returns an
  error string listing the available names; the tool never raises.
- Its description is built at import and holds the **index**: one line per available skill
  (`name: description`). The system prompt is not touched, and there is no per-turn plumbing.
- It is in `UNGUARDED_TOOLS`: no model, image or `FunctionSpec` check applies.
- It is registered only when at least one skill is available, so an install with no skills shows
  the model no extra tool.

### Genui moves into `agent/tools/`

| Today | After |
|---|---|
| `src/genui/plugin.py` (`render_spec`, `read_ui_guide`, `PLUGIN`) | `src/agent/tools/genui/tool.py` (`render_spec` only) |
| `src/genui/core/` | `src/agent/tools/genui/core/` (still pure Python) |
| `src/genui/catalog.json` | `src/agent/tools/genui/catalog.json` (schema, rules, golden cases) |
| `read_ui_guide` and the `guide` key | `src/agent/skills/generative-ui/SKILL.md` |
| `SKILL` text in the plugin | the skill's `description` and the first lines of its body |
| `tests/genui/` | `tests/agent/tools/genui/` |

- `frontend/scripts/export-genui-catalog.mjs` writes both files: `catalog.json` (without the
  guide) and `SKILL.md` (frontmatter plus the generated guide). `npm run genui:check` compares
  both. Nobody edits either by hand.
- `render_spec` refuses to run until `load_skill("generative-ui")` appears in the thread's
  messages: it returns an error string telling the model to load the skill and retry. It reads
  `runtime.state["messages"]` as it already does to find the previous spec, so it stays
  stateless. A spec composed without the guide is invalid most of the time, so the check turns
  a likely failure into one corrective call.
- Flag: the XAI benchmarks and the paper metrics must not see a larger tool list, so genui stays
  off by default. `GENUI_ENABLED` stays. `discover_tools()` gets one convention: a tool module
  may define `ENABLED`, and its tools are left out when it is false. The module reads
  `genui_enabled()` into `ENABLED` and imports `jsonschema` and `jsonpatch` inside function
  bodies, so an off tool costs no import. Both libraries move into the base dependencies (small,
  pure Python) and the `genui` extra goes away.
- `Plugin` keeps its `skill` field for the short always-on texts of `rag` and `coding`. Moving
  those into `SKILL.md` files is possible later, one at a time, and is not part of this change.

### Skill sources and trust

Skills come from roots scanned in order; a later root overrides an earlier skill of the same name:

1. `backend/src/agent/skills/` (shipped with the app, always scanned).
2. `SKILLS_DIRS` (setting, a list of absolute paths separated by `;` or `,`, empty by default).
   Point it at `~/.agents/skills` or a project `.agents/skills` to use skills installed with
   `npx skills add` (skills.sh) or written for a coding agent. Nothing outside the repo is
   scanned unless it is listed here.

- A skill body is text the model follows, so an outside skill is a prompt-injection path. Outside
  roots are opt-in, and `SKILLS_ALLOW` (comma-separated names, empty = all found) can narrow the
  offered set.
- Loading checks: valid frontmatter, `name` equal to the folder name (lowercase, digits, `-`), a
  body cap (`SKILLS_MAX_CHARS`, default 40,000). A failing folder is skipped with a warning.
- Bundled scripts never run on load. The result names the folder; the coding agent may run them
  through `bash`, under the existing guard tiers.
- The scan runs once at startup, like plugin loading. A new skill needs a server restart.

### What does not change

The wire format to the browser (`ToolMessage.artifact`), the frontend renderer, `SandboxFrame`,
the catalog contract between `catalog.js` and the backend, and the tool name `render_spec`.

## Consequences

- `read_ui_guide` is removed. Its content reaches the model as a skill, once per conversation,
  through the same tool every future skill uses (a widget-writing skill for ADR 0010 phase 3, a
  coding skill).
- The first genui turn costs one more tool call, as in LangChain's docs. A thread that never
  renders a UI pays only the one-line index.
- The skill index sits in a tool description, which a model may weigh less than the system
  prompt. The `render_spec` guard is the backstop. If a live run shows the model skipping the
  index for other skills, move the index into the system prompt through `TurnPlugins`.
- The skill body stays in the thread history as a tool result. If threads get long, the history
  hook can stub it after use, the way `rag/history.py` stubs search results. Not built.
- Moving files changes import paths (`src.genui.*` becomes `src.agent.tools.genui.*`). ADR 0009
  and `docs/agents/genui.md` need a note, and `AGENTS.md` files lose the "Generative UI plugin"
  section in favour of a tool and skill section.
- Tool gating by loaded skill (Deep Agents' `include_tools`, where a skill's tools appear only
  after it is read) is not built. `render_spec` is always bound when enabled, and its guard
  covers the one case that matters today.

## Not decided here

- Skills written by the agent itself at run time (for example in the coding workspace) and a
  rescan without restart. Both need their own look at trust.
- A content scan of outside skill bodies (the `L3T` injection classifier is tuned for tool
  output, not skill text).
- Paginated or searched loading for very large skills. The genui guide is about 6,000 tokens,
  above the 5,000-token advice, and is one body for now.
