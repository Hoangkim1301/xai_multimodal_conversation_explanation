"""The catalog exported by the frontend (``npm run genui:export``).

``catalog.json`` sits next to this package and is the contract between the browser renderer and
the Python validator (docs/adr/0009). Nothing here edits it.
"""

import json
from functools import cache, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from jsonschema import Draft202012Validator


CATALOG_PATH = Path(__file__).resolve().parent.parent / "catalog.json"


class CatalogMissing(RuntimeError):
    """The exported catalog file is not there (or not valid JSON)."""


@lru_cache(maxsize=1)
def load_catalog() -> dict[str, Any]:
    try:
        return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CatalogMissing(
            f"{CATALOG_PATH} is missing or unreadable: run `npm run genui:export` in frontend/."
        ) from exc


def components() -> dict[str, dict[str, Any]]:
    return load_catalog()["components"]


@cache
def props_validator(component_type: str) -> "Draft202012Validator":
    """JSON Schema validator for one component's props."""
    from jsonschema import Draft202012Validator

    return Draft202012Validator(components()[component_type]["props"])
