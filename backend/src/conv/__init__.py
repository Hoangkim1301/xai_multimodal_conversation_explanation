"""Conv layer — SIMXAI 6-step algorithm specification.

Pydantic-only + stdlib. No framework imports. Importable from anywhere.
"""

from src.conv.algorithm import find_missing_arguments
from src.conv.function_spec import FUNCTION_SPECS, ArgSpec, FunctionSpec, get_spec
from src.conv.validator import ValidationResult, validate_args

__all__ = [
    "ArgSpec",
    "FunctionSpec",
    "FUNCTION_SPECS",
    "get_spec",
    "validate_args",
    "ValidationResult",
    "find_missing_arguments",
]
