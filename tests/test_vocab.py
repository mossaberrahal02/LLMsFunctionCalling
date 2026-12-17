"""Check our vocabulary against the SDK's own decoder."""

import pytest
from llm_sdk import Small_LLM_Model

from src.vocab import Vocabulary, VocabularyError, token_to_text


@pytest.fixture(scope="module")
def model() -> Small_LLM_Model:
    """Load the model once for every test in this file."""
    return Small_LLM_Model()


def test_byte_characters() -> None:
    """The stand-in characters turn back into the real bytes."""
    assert token_to_text("ĠParis") == " Paris"
    assert token_to_text("Ċ") == "\n"
    assert token_to_text("Ġ") == " "


def test_matches_sdk_decode(model: Small_LLM_Model) -> None:
    """Every readable token decodes exactly like the SDK does."""
    vocab = Vocabulary.from_files(
        model.get_path_to_vocab_file(), model.get_path_to_tokenizer_file()
    )
    mismatches = [
        token_id
        for token_id, text in vocab.id_to_text.items()
        if model.decode([token_id]) != text
    ]
    assert mismatches == []
    assert vocab.special["<|im_start|>"] == 151644


def test_missing_file() -> None:
    """A missing file gives a clear VocabularyError, not a crash."""
    with pytest.raises(VocabularyError, match="cannot read"):
        Vocabulary.from_files("nope.json", "nope.json")
