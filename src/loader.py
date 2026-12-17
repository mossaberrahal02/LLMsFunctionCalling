"""Load and validate the two input files.

Every problem (missing file, broken JSON, wrong shape) becomes an
InputError with a message a user can act on, instead of a crash.
"""

import json
from typing import Any, TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError

from src.models import FunctionDefinition, PromptItem

Item = TypeVar("Item", bound=BaseModel)

# "A JSON list of FunctionDefinition" and "a JSON list of PromptItem".
_FUNCTIONS_SHAPE = TypeAdapter(list[FunctionDefinition])
_PROMPTS_SHAPE = TypeAdapter(list[PromptItem])


class InputError(Exception):
    """Raised when an input file is missing, unreadable or invalid."""


def load_json(path: str) -> Any:
    """Read and parse a JSON file.

    Args:
        path: Path to the file.

    Returns:
        The parsed JSON content.

    Raises:
        InputError: If the file cannot be read or is not valid JSON.
    """
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError as err:
        raise InputError(f"file not found: '{path}'") from err
    except OSError as err:
        raise InputError(f"cannot read '{path}': {err}") from err
    except json.JSONDecodeError as err:
        raise InputError(
            f"invalid JSON in '{path}' (line {err.lineno}, "
            f"column {err.colno}): {err.msg}"
        ) from err


def _describe(err: ValidationError) -> str:
    """Turn pydantic's error into short lines like 'item 2 -> name: ...'."""
    lines = []
    for problem in err.errors():
        where = " -> ".join(
            f"item {part}" if isinstance(part, int) else str(part)
            for part in problem["loc"]
        )
        lines.append(f"  {where}: {problem['msg']}")
    return "\n".join(lines)


def _validate_list(path: str, shape: TypeAdapter[list[Item]]) -> list[Item]:
    """Load a file and check it is a JSON list matching `shape`."""
    data = load_json(path)
    try:
        return shape.validate_python(data)
    except ValidationError as err:
        raise InputError(
            f"invalid content in '{path}':\n{_describe(err)}"
        ) from err


def load_functions(path: str) -> list[FunctionDefinition]:
    """Load the function definitions file.

    Args:
        path: Path to functions_definition.json.

    Returns:
        The validated function definitions.

    Raises:
        InputError: If the file is invalid, empty, or repeats a name.
    """
    functions = _validate_list(path, _FUNCTIONS_SHAPE)
    if not functions:
        raise InputError(f"'{path}' defines no functions")
    seen: set[str] = set()
    for function in functions:
        if function.name in seen:
            raise InputError(
                f"'{path}' defines '{function.name}' more than once"
            )
        seen.add(function.name)
    return functions


def load_prompts(path: str) -> list[PromptItem]:
    """Load the prompts file.

    Args:
        path: Path to function_calling_tests.json.

    Returns:
        The validated prompts (possibly an empty list).

    Raises:
        InputError: If the file is invalid.
    """
    return _validate_list(path, _PROMPTS_SHAPE)
