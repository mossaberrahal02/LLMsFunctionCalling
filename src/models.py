"""Data shapes of the input files, checked by pydantic.

Each class describes what a valid entry looks like. When a file does not
match, pydantic refuses it and tells us exactly which field is wrong.
"""

from typing import Literal

from pydantic import BaseModel, field_validator

# The value types our constrained decoder knows how to generate.
ParamType = Literal["number", "integer", "string", "boolean"]


class ParameterSpec(BaseModel):
    """The type of one function argument (or of a return value).

    Attributes:
        type: One of 'number', 'integer', 'string' or 'boolean'.
    """

    type: ParamType


class FunctionDefinition(BaseModel):
    """One function the model is allowed to call.

    Attributes:
        name: The function name, e.g. 'fn_add_numbers'.
        description: What the function does; shown to the model.
        parameters: Argument names mapped to their type, in order.
        returns: The type of the result, if given.
    """

    name: str
    description: str = ""
    parameters: dict[str, ParameterSpec]
    returns: ParameterSpec | None = None

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, value: str) -> str:
        """Refuse an empty or blank function name."""
        if not value.strip():
            raise ValueError("function name must not be empty")
        return value


class PromptItem(BaseModel):
    """One natural-language request to turn into a function call.

    Attributes:
        prompt: The request, e.g. 'What is the sum of 2 and 3?'.
    """

    prompt: str
