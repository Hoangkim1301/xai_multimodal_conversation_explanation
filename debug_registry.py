#!/usr/bin/env python
"""Quick debug script for registry discovery."""

import sys
sys.path.insert(0, 'backend')

from pathlib import Path
import logging

# Enable logging
logging.basicConfig(level=logging.DEBUG)

from src.agent.tools.registry import discover_tools

print("=" * 60)
print("Testing discover_tools()...")
print("=" * 60)

tools, result = discover_tools()

print(f"\nResults:")
print(f"  Tools found: {len(tools)}")
print(f"  Loaded: {[(name, m.name) for name, m in result.loaded]}")
print(f"  Skipped: {result.skipped}")
print(f"  Failed: {result.failed}")
print(f"  Summary: {result.summary()}")
