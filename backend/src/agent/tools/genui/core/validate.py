"""Spec validation in Python, matching ``validateSpec`` of ``generative-frame`` (docs/adr/0009).

The browser repair loop of ``render_spec`` is JavaScript, so the Python tool validates here.
Parity with the JavaScript codes and paths is pinned by the golden cases in ``catalog.json``
(``tests/agent/tools/genui/test_validate.py``). Not checked here: formulas
(``invalid-formula``), unfilled placeholders and ``repeat`` shapes. The renderer shows a
placeholder for those.
"""

from typing import Any

from src.agent.tools.genui.core.catalog import components, props_validator

Issue = dict[str, Any]

MAX_ELEMENTS = 5000
MAX_DEPTH = 64

# Built-in actions: name -> required string params. Host actions of the catalog are none.
BUILTIN_ACTIONS: dict[str, tuple[str, ...]] = {
    "setState": ("path",),
    "sendMessage": ("text",),
    "updateModelContext": (),
    "copyText": ("text",),
}


def _issue(code: str, path: str, message: str, severity: str = "error") -> Issue:
    return {"code": code, "severity": severity, "path": path, "message": message}


def validate_spec(spec: Any, *, partial: bool = False) -> list[Issue]:
    """Issues of ``spec`` (errors and warnings). ``partial`` is for a spec still being built:
    unreachable elements are not reported."""
    if not isinstance(spec, dict):
        return [_issue("invalid-spec", "", "The spec must be an object.")]
    issues: list[Issue] = []
    state = spec.get("state", {})
    if state is not None and not isinstance(state, dict):
        issues.append(_issue("invalid-state", "/state", "`state` must be an object."))
    elements = spec.get("elements")
    if not isinstance(elements, dict):
        return issues + [_issue("invalid-spec", "/elements", "`elements` must be an object.")]
    root = spec.get("root")
    if not isinstance(root, str) or not root:
        issues.append(_issue("missing-root", "/root", "The spec has no `root` element id."))
    elif root not in elements:
        issues.append(
            _issue("unknown-root", "/root", f'Root "{root}" is not an element of the spec.')
        )
    for element_id, element in elements.items():
        issues.extend(_check_element(element_id, element, elements))
    issues.extend(_check_graph(root, elements, partial))
    return sorted(issues, key=lambda issue: issue["severity"] != "error")


def _check_element(element_id: str, element: Any, elements: dict[str, Any]) -> list[Issue]:
    base = f"/elements/{element_id}"
    if not isinstance(element, dict):
        return [_issue("invalid-element", base, f'Element "{element_id}" must be an object.')]
    kind = element.get("type")
    known = components()
    if kind not in known:
        names = ", ".join(known)
        return [
            _issue(
                "unknown-type",
                f"{base}/type",
                f'Element "{element_id}" has unknown type "{kind}". Known: {names}.',
            )
        ]
    definition = known[kind]
    issues = _check_props(element_id, kind, element.get("props"), base)
    issues += _check_children(element_id, element, definition, elements, base)
    issues += _check_events(element_id, element, definition, base)
    return issues


def _has_expression(value: Any) -> bool:
    return isinstance(value, dict) and any(str(key).startswith("$") for key in value)


def _check_props(element_id: str, kind: str, props: Any, base: str) -> list[Issue]:
    if props is None:
        props = {}
    if not isinstance(props, dict):
        return [
            _issue(
                "invalid-props",
                f"{base}/props",
                f'Element "{element_id}": props must be an object.',
            )
        ]
    issues: list[Issue] = []
    for error in props_validator(kind).iter_errors(props):
        path = list(error.absolute_path)
        if error.validator == "required":
            missing = [name for name in error.validator_value if name not in error.instance]
            paths = [path + [name] for name in missing] or [path]
        else:
            paths = [path]
        for entry in paths:
            if _inside_expression(props, entry):
                continue
            pointer = "/".join([base + "/props", *map(str, entry)]).rstrip("/")
            issues.append(
                _issue(
                    "invalid-props",
                    pointer,
                    f'Element "{element_id}" ({kind}) has invalid props: {error.message}',
                )
            )
    return issues


def _inside_expression(props: Any, path: list[Any]) -> bool:
    """Whether ``path`` lies in or under a value the renderer computes (``{"$state": ...}``)."""
    node = props
    for part in path:
        if _has_expression(node):
            return True
        try:
            node = node[part]
        except (KeyError, IndexError, TypeError):
            return False
    return _has_expression(node)


def _child_ids(element: dict[str, Any]) -> list[tuple[str, Any]]:
    """Every child reference as (path suffix, id): default children and named slots."""
    found: list[tuple[str, Any]] = []
    children = element.get("children")
    if isinstance(children, list):
        found += [(f"/children/{i}", child) for i, child in enumerate(children)]
    slots = element.get("slots")
    if isinstance(slots, dict):
        for name, ids in slots.items():
            if isinstance(ids, list):
                found += [(f"/slots/{name}/{i}", child) for i, child in enumerate(ids)]
    return found


def _check_children(
    element_id: str,
    element: dict[str, Any],
    definition: dict[str, Any],
    elements: dict[str, Any],
    base: str,
) -> list[Issue]:
    issues: list[Issue] = []
    slot_names = set(definition.get("slots") or [])
    if element.get("children") and "default" not in slot_names:
        issues.append(
            _issue(
                "children-not-allowed",
                f"{base}/children",
                f'Element "{element_id}" ({element["type"]}) takes no children.',
            )
        )
    slots = element.get("slots")
    if isinstance(slots, dict):
        issues.extend(
            _issue(
                "unknown-slot",
                f"{base}/slots/{name}",
                f'Element "{element_id}" ({element["type"]}) has no slot "{name}".',
            )
            for name in slots
            if name not in slot_names
        )
    for suffix, child in _child_ids(element):
        if child not in elements:
            issues.append(
                _issue(
                    "missing-child",
                    f"{base}{suffix}",
                    f'Element "{element_id}" lists child "{child}", which is not in `elements`.',
                )
            )
    return issues


def _actions_of(binding: Any) -> list[Any]:
    return binding if isinstance(binding, list) else [binding]


def _check_events(
    element_id: str, element: dict[str, Any], definition: dict[str, Any], base: str
) -> list[Issue]:
    issues: list[Issue] = []
    events = set(definition.get("events") or [])
    handlers = element.get("on")
    if not isinstance(handlers, dict):
        return issues
    for event, binding in handlers.items():
        path = f"{base}/on/{event}"
        if event not in events:
            issues.append(
                _issue(
                    "unknown-event",
                    path,
                    f'Element "{element_id}" ({element["type"]}) has no event "{event}".',
                )
            )
        for action in _actions_of(binding):
            issues.extend(_check_action(element_id, action, path))
    return issues


def _check_action(element_id: str, action: Any, path: str) -> list[Issue]:
    name = action.get("action") if isinstance(action, dict) else None
    if name not in BUILTIN_ACTIONS:
        return [
            _issue("unknown-action", path, f'Element "{element_id}" binds unknown action "{name}".')
        ]
    params = action.get("params") if isinstance(action.get("params"), dict) else {}
    missing = [p for p in BUILTIN_ACTIONS[name] if not isinstance(params.get(p), str)]
    return [
        _issue("invalid-params", f"{path}/params/{p}", f'Action "{name}" needs a string `{p}`.')
        for p in missing
    ]


def _check_graph(root: Any, elements: dict[str, Any], partial: bool) -> list[Issue]:
    issues: list[Issue] = []
    if len(elements) > MAX_ELEMENTS:
        issues.append(_issue("too-large", "/elements", f"More than {MAX_ELEMENTS} elements."))
        return issues
    reachable: set[str] = set()
    done: set[str] = set()
    if isinstance(root, str) and root in elements:
        deepest = _walk(root, elements, [], reachable, done, issues)
        if deepest > MAX_DEPTH:
            issues.append(_issue("too-large", "/root", f"More than {MAX_DEPTH} levels deep."))
    if not partial:
        issues.extend(
            _issue(
                "unreachable",
                f"/elements/{element_id}",
                f'"{element_id}" is not reachable from the root.',
                "warning",
            )
            for element_id in elements
            if element_id not in reachable
        )
    return issues


def _walk(
    node: str,
    elements: dict[str, Any],
    stack: list[str],
    reachable: set[str],
    done: set[str],
    issues: list[Issue],
) -> int:
    """Depth-first walk from ``node``; returns the deepest level reached. Reports a cycle at
    the element whose child points back to an element on the current path."""
    reachable.add(node)
    if node in done:
        return len(stack) + 1
    stack.append(node)
    deepest = len(stack)
    element = elements.get(node)
    if isinstance(element, dict):
        for _, child in _child_ids(element):
            if child not in elements or not isinstance(child, str):
                continue
            if child in stack:
                issues.append(
                    _issue(
                        "cycle", f"/elements/{node}", f'Element "{node}" leads back to "{child}".'
                    )
                )
                continue
            deepest = max(deepest, _walk(child, elements, stack, reachable, done, issues))
    stack.pop()
    done.add(node)
    return deepest


def format_issues(issues: list[Issue]) -> str:
    """The repair text for the model, shaped like ``formatSpecIssues`` of generative-frame."""
    errors = [issue for issue in issues if issue["severity"] == "error"]
    warnings = [issue for issue in issues if issue["severity"] != "error"]
    if not errors and not warnings:
        return ""
    parts: list[str] = []
    if errors:
        noun = "error" if len(errors) == 1 else "errors"
        lines = "\n".join(f"- {i['path']}: {i['message']}" for i in errors)
        parts.append(
            f"The spec has {len(errors)} {noun}. Fix them with patches on the paths shown:\n{lines}"
        )
    if warnings:
        lines = "\n".join(f"- {i['path']}: {i['message']}" for i in warnings)
        parts.append(f"Warnings:\n{lines}")
    return "\n\n".join(parts)
