"""Token vocabulary: maps every token ID to the real text it represents.

The model only speaks in token IDs. To decide which tokens are allowed
during constrained decoding, we need to know the text behind each ID.
"""

import json
from typing import Any

from pydantic import BaseModel


class VocabularyError(Exception):
    """Raised when the vocabulary files are missing or malformed."""


def _build_char_to_byte() -> dict[str, int]:
    """Build the GPT-2 table that maps stored characters back to bytes.

    Byte-level tokenizers store each byte as a visible character.
    Printable bytes keep their own character; every other byte (space,
    newline, control codes...) is moved to character 256 + k, where k
    counts those bytes in order. That is why a space shows up as 'Ġ'.

    Returns:
        A dict from the stored character to the original byte value.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    table: dict[str, int] = {}
    shifted = 0
    for byte in range(256):
        if byte in printable:
            table[chr(byte)] = byte
        else:
            table[chr(256 + shifted)] = byte
            shifted += 1
    return table


_CHAR_TO_BYTE = _build_char_to_byte()


def token_to_text(token: str) -> str | None:
    """Convert a token as stored in vocab.json to its real text.

    Args:
        token: The stored token, e.g. 'ĠParis'.

    Returns:
        The real text, e.g. ' Paris', or None when the token holds only
        part of a multi-byte character (half of an emoji, for example)
        and so is not readable text on its own.
    """
    try:
        raw = bytes(_CHAR_TO_BYTE[char] for char in token)
        return raw.decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


def _load_json(path: str) -> Any:
    """Read a JSON file, turning any failure into a VocabularyError."""
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except OSError as err:
        raise VocabularyError(f"cannot read '{path}': {err}") from err
    except json.JSONDecodeError as err:
        raise VocabularyError(f"invalid JSON in '{path}': {err}") from err


class Vocabulary(BaseModel):
    """Two-way lookup between token IDs and their text.

    Attributes:
        id_to_text: Real text of every readable token.
        special: Special tokens such as '<|im_start|>', by name.
    """

    id_to_text: dict[int, str]
    special: dict[str, int]

    @classmethod
    def from_files(cls, vocab_path: str, tokenizer_path: str) -> "Vocabulary":
        """Load the vocabulary from the model's tokenizer files.

        Args:
            vocab_path: Path to vocab.json (normal tokens).
            tokenizer_path: Path to tokenizer.json (holds special tokens).

        Returns:
            The loaded Vocabulary.

        Raises:
            VocabularyError: If a file is missing or malformed.
        """
        raw_vocab = _load_json(vocab_path)
        if not isinstance(raw_vocab, dict):
            raise VocabularyError(f"'{vocab_path}' is not a JSON object")

        # vocab.json maps text -> ID; we flip it to ID -> text.
        id_to_text: dict[int, str] = {}
        for token, token_id in raw_vocab.items():
            text = token_to_text(token)
            if text is not None:
                id_to_text[int(token_id)] = text

        tokenizer = _load_json(tokenizer_path)
        try:
            special = {
                entry["content"]: int(entry["id"])
                for entry in tokenizer["added_tokens"]
            }
        except (TypeError, KeyError, ValueError) as err:
            raise VocabularyError(
                f"no valid 'added_tokens' in '{tokenizer_path}'"
            ) from err

        return cls(id_to_text=id_to_text, special=special)
