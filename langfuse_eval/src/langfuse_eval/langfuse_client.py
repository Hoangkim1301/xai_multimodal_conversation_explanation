"""Thin factory for the Langfuse client used by ``push``.

Reads the credentials from the environment (the same variables the local
stack's ``langfuse/.env`` documents): ``LANGFUSE_PUBLIC_KEY``,
``LANGFUSE_SECRET_KEY`` and ``LANGFUSE_HOST`` (or ``LANGFUSE_BASE_URL``).
"""

from __future__ import annotations

import os

_MISSING_ENV_MESSAGE = (
    "Langfuse credentials are not configured: set LANGFUSE_PUBLIC_KEY, "
    "LANGFUSE_SECRET_KEY and LANGFUSE_HOST (or LANGFUSE_BASE_URL) in the "
    "environment."
)


def get_client():
    """Return the Langfuse SDK client, or raise a clear error when unset."""
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
    host = os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL")
    if not public_key or not secret_key or not host:
        raise RuntimeError(_MISSING_ENV_MESSAGE)
    from langfuse import get_client as sdk_get_client

    return sdk_get_client()
