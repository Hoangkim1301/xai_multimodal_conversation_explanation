"""Argument validation against FunctionSpec."""

from pydantic import BaseModel


class ValidationResult(BaseModel):
    """Result of validating tool call arguments against a FunctionSpec."""

    valid: bool
    missing_args: list[str] = []
    type_errors: list[str] = []
    coerced_args: dict = {}  # args after type coercion


def validate_args(
    provided_args: dict,
    spec_name: str,
    feature_names: list[str] | None = None,
) -> ValidationResult:
    """Validate tool arguments against the function spec.

    Args:
        provided_args: Dict of argument name -> value from LLM tool call.
        spec_name: Name of the function (matches FUNCTION_SPECS keys).
        feature_names: Available feature names for instance validation.

    Returns:
        ValidationResult with validity and any missing/invalid params.
    """
    from src.conv.function_spec import FUNCTION_SPECS

    spec = FUNCTION_SPECS.get(spec_name)
    if spec is None:
        return ValidationResult(
            valid=False,
            type_errors=[f"Unknown function: {spec_name}"],
        )

    # Check required params
    missing = [arg.name for arg in spec.args if arg.required and arg.name not in provided_args]
    if missing:
        return ValidationResult(
            valid=False,
            missing_args=missing,
        )

    # An instance must be a non-empty mapping; the tool cannot predict on anything else.
    if "instance" in provided_args:
        instance = provided_args["instance"]
        if not isinstance(instance, dict) or not instance:
            return ValidationResult(
                valid=False,
                type_errors=["instance must be a non-empty object of feature names to values"],
            )

    # Validate instance params have known feature names
    if "instance" in provided_args and feature_names:
        instance = provided_args["instance"]
        if isinstance(instance, dict):
            unknown = set(instance.keys()) - set(feature_names)
            if unknown:
                return ValidationResult(
                    valid=False,
                    type_errors=[f"Unknown features in instance: {sorted(unknown)}"],
                )

    # Basic type coercion
    coerced = dict(provided_args)
    for arg in spec.args:
        if arg.name not in coerced:
            continue
        val = coerced[arg.name]
        if arg.dtype == "float" and isinstance(val, (int, str)):
            try:
                coerced[arg.name] = float(val)
            except (ValueError, TypeError):
                return ValidationResult(
                    valid=False,
                    type_errors=[f"Cannot coerce {arg.name} to float: {val!r}"],
                )
        elif arg.dtype == "int" and isinstance(val, (float, str)):
            try:
                coerced[arg.name] = int(val)
            except (ValueError, TypeError):
                return ValidationResult(
                    valid=False,
                    type_errors=[f"Cannot coerce {arg.name} to int: {val!r}"],
                )

    return ValidationResult(valid=True, coerced_args=coerced)
