"""Package-level smoke tests for langfuse_eval."""

from __future__ import annotations

import langfuse
import langfuse_eval


def test_package_imports() -> None:
    assert langfuse_eval is not None
    assert langfuse_eval.__doc__ is not None


def test_langfuse_major_version_is_5() -> None:
    version = langfuse.__version__
    assert version.split(".")[0] == "5", f"expected langfuse 5.x, got {version!r}"
