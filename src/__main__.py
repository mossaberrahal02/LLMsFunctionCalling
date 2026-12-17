"""Step 4 experiment: let the model write JSON with NO constraints.

We ask nicely for JSON and check how often we actually get a valid call.
This file is temporary; it becomes the real entry point in Step 8.
"""

import json
import time
from typing import Any

import numpy as np
from llm_sdk import Small_LLM_Model

from src.loader import load_functions, load_prompts
from src.models import FunctionDefinition
from src.prompt import build_prompt
from src.vocab import Vocabulary

MAX_NEW_TOKENS = 80


def generate_freely(
    model: Small_LLM_Model, vocab: Vocabulary, prompt: str
) -> str:
    """Greedy generation with no filter: always take the top token.

    Args:
        model: The language model.
        vocab: The vocabulary, to turn IDs back into text.
        prompt: The full prompt text.

    Returns:
        The text the model wrote, up to its end-of-message token.
    """
    ids: list[int] = model.encode(prompt)[0].tolist()
    stop = vocab.special["<|im_end|>"]
    written = ""
    for _ in range(MAX_NEW_TOKENS):
        scores = model.get_logits_from_input_ids(ids)
        best = int(np.argmax(scores))
        if best == stop:
            break
        ids.append(best)
        written += vocab.id_to_text.get(best, "")
    return written


def matches_type(value: Any, expected: str) -> bool:
    """Tell whether a JSON value has the type the schema asks for."""
    if expected == "boolean":
        return isinstance(value, bool)
    if isinstance(value, bool):  # in Python, True is also an int
        return False
    if expected == "number":
        return isinstance(value, (int, float))
    if expected == "integer":
        return isinstance(value, int)
    return isinstance(value, str)


def check_call(text: str, functions: list[FunctionDefinition]) -> str:
    """Check the model's text against the rules of the output file.

    Returns:
        'OK', or the first problem found.
    """
    try:
        call = json.loads(text)
    except json.JSONDecodeError:
        return "not valid JSON"
    if not isinstance(call, dict) or set(call) != {"name", "parameters"}:
        return "wrong keys"
    by_name = {f.name: f for f in functions}
    if call["name"] not in by_name:
        return f"unknown function {call['name']!r}"
    expected = by_name[call["name"]].parameters
    arguments = call["parameters"]
    if not isinstance(arguments, dict) or set(arguments) != set(expected):
        return "wrong argument names"
    for name, spec in expected.items():
        if not matches_type(arguments[name], spec.type):
            return f"argument {name!r} is not a {spec.type}"
    return "OK"


def main() -> None:
    """Run every test prompt without constraints and report the results."""
    functions = load_functions("data/input/functions_definition.json")
    prompts = load_prompts("data/input/function_calling_tests.json")
    model = Small_LLM_Model()
    vocab = Vocabulary.from_files(
        model.get_path_to_vocab_file(), model.get_path_to_tokenizer_file()
    )

    print("\n--- The prompt sent for the first request ---")
    print(build_prompt(functions, prompts[0].prompt))

    valid = 0
    start = time.time()
    for item in prompts:
        text = generate_freely(
            model, vocab, build_prompt(functions, item.prompt)
        )
        verdict = check_call(text, functions)
        valid += verdict == "OK"
        print(f"\n{item.prompt}\n   model wrote: {text!r}\n   -> {verdict}")
    print(f"\nValid calls: {valid}/{len(prompts)} "
          f"in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
