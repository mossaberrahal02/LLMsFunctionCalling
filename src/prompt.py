"""Build the text we send to the model.

Qwen is a chat model: it was trained on conversations written with
special marker tokens. Using the same format makes it understand us.
"""

from src.models import FunctionDefinition

SYSTEM_INSTRUCTIONS = (
    "You are a function-calling assistant. You never answer the user "
    "directly. Instead, you choose the one function below that fulfils "
    "the request, and you extract its arguments from the request.\n"
    'Reply with JSON only: {"name": <function name>, '
    '"parameters": {<argument>: <value>, ...}}\n'
    "\n"
    "Available functions:\n"
)


def describe_function(function: FunctionDefinition) -> str:
    """Write one function as a single readable line.

    Args:
        function: The function to describe.

    Returns:
        A line such as
        '- fn_add_numbers(a: number, b: number): Add two numbers...'.
    """
    arguments = ", ".join(
        f"{name}: {spec.type}" for name, spec in function.parameters.items()
    )
    return f"- {function.name}({arguments}): {function.description}"


def build_prompt(functions: list[FunctionDefinition], request: str) -> str:
    """Build the full chat-formatted prompt for one user request.

    Args:
        functions: The functions the model may call.
        request: The user's natural-language request.

    Returns:
        The prompt text, ending where the assistant's reply begins.
    """
    catalogue = "\n".join(describe_function(f) for f in functions)
    return (
        "<|im_start|>system\n"
        f"{SYSTEM_INSTRUCTIONS}{catalogue}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{request}<|im_end|>\n"
        "<|im_start|>assistant\n"
        # An empty "thinking" block tells Qwen3 to answer right away
        # instead of writing out its reasoning first.
        "<think>\n\n</think>\n\n"
    )
