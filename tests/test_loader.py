"""Check that input files load correctly and bad files fail cleanly."""

from pathlib import Path

import pytest

from src.loader import InputError, load_functions, load_prompts

DATA = Path("data/input")


def write(tmp_path: Path, content: str) -> str:
    """Write `content` to a temporary file and return its path."""
    path = tmp_path / "input.json"
    path.write_text(content, encoding="utf-8")
    return str(path)


def test_real_files_load() -> None:
    """The provided example files are valid."""
    functions = load_functions(str(DATA / "functions_definition.json"))
    prompts = load_prompts(str(DATA / "function_calling_tests.json"))
    assert functions[0].name == "fn_add_numbers"
    assert list(functions[0].parameters) == ["a", "b"]
    assert functions[0].parameters["a"].type == "number"
    assert prompts[0].prompt == "What is the sum of 2 and 3?"


def test_missing_file() -> None:
    """A missing file gives a clear message."""
    with pytest.raises(InputError, match="file not found"):
        load_functions("does/not/exist.json")


def test_broken_json(tmp_path: Path) -> None:
    """Broken JSON reports where the problem is."""
    where = r"invalid JSON .*\(line 1, column 18\)"
    with pytest.raises(InputError, match=where):
        load_prompts(write(tmp_path, '[{"prompt": "hi",}]'))


def test_not_a_list(tmp_path: Path) -> None:
    """The file must contain a list."""
    with pytest.raises(InputError, match="invalid content"):
        load_prompts(write(tmp_path, '{"prompt": "hi"}'))


def test_missing_field(tmp_path: Path) -> None:
    """A function without parameters is refused, naming the field."""
    with pytest.raises(InputError, match="item 0 -> parameters"):
        load_functions(write(tmp_path, '[{"name": "fn_x"}]'))


def test_unknown_type(tmp_path: Path) -> None:
    """A parameter type we cannot generate is refused."""
    content = '[{"name": "fn_x", "parameters": {"a": {"type": "banana"}}}]'
    with pytest.raises(InputError, match="item 0 -> parameters -> a"):
        load_functions(write(tmp_path, content))


def test_duplicate_names(tmp_path: Path) -> None:
    """Two functions with the same name are refused."""
    one = '{"name": "fn_x", "parameters": {}}'
    with pytest.raises(InputError, match="more than once"):
        load_functions(write(tmp_path, f"[{one}, {one}]"))


def test_no_functions(tmp_path: Path) -> None:
    """An empty function list is refused."""
    with pytest.raises(InputError, match="no functions"):
        load_functions(write(tmp_path, "[]"))


def test_empty_prompt_allowed(tmp_path: Path) -> None:
    """An empty prompt string is still a valid entry."""
    assert load_prompts(write(tmp_path, '[{"prompt": ""}]'))[0].prompt == ""
