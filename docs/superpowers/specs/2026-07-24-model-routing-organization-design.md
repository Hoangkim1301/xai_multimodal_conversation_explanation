# Model Routing Organization Design

## Goal

Make `backend/src/agent/model_routing.py` easier to scan by placing private helper
functions before the public/main functions and labeling the two sections.

## Scope

- Keep all runtime behavior, signatures, imports, and data flow unchanged.
- Move underscore-prefixed helpers into a `# Helper functions` section near the
  top of the function definitions.
- Keep public functions in a `# Main functions` section below the helpers.
- Preserve existing unrelated working-tree changes in the file.

## Organization

The helper section will contain `_invoke_router_llm`, `_router_system_prompt`,
`_router_user_prompt`, `_resolve_candidates`, `_candidate_payload`, and
`_last_user_text`. The main section will contain
`build_runtime_model_catalog`, `should_route_tool_call`, `route_model_for_state`,
and `maybe_activate_selected_model`.

Only function ordering and comments change. Validation will use a diff review and
the relevant backend test suite or a compile check if the full suite is not
practical.
