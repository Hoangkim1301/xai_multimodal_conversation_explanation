"""Tool manifest schema and validation for manifest-driven discovery."""

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, ConfigDict


class ToolManifest(BaseModel):
    """Metadata for a tool discovered from a manifest.json file."""

    name: str = Field(..., description="Unique tool identifier")
    description: str = Field(..., description="Tool description for LLM selection")
    enabled: bool = Field(default=True, description="Whether this tool is enabled")
    class_name: str = Field(default="Tool", description="Python class name in tool.py")
    manifest_version: str = Field(default="1", description="Schema version for future migration")
    input_schema: Optional[dict] = Field(default=None, description="Optional JSON schema for tool inputs")

    model_config = ConfigDict(extra="forbid")  # Reject unknown fields


def load_manifest_from_file(manifest_path: Path) -> Optional[ToolManifest]:
    """Load and validate a manifest from a JSON file.

    Args:
        manifest_path: Path to manifest.json

    Returns:
        ToolManifest if valid, None if file not found.

    Raises:
        ValueError: If JSON is malformed or schema validation fails.
    """
    if not manifest_path.exists():
        return None

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ToolManifest(**data)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {manifest_path}: {e}")
    except TypeError as e:
        raise ValueError(f"Schema validation failed for {manifest_path}: {e}")
