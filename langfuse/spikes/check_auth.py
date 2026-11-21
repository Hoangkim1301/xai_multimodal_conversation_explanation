"""Checks that the keys from langfuse/.env are accepted by the local Langfuse server.

Usage: set LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, then
    python langfuse/spikes/check_auth.py
"""

from langfuse import get_client

print("auth ok:", get_client().auth_check())
