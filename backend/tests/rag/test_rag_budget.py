"""Token budget of search results: never exceeded, whole passages or one marked cut."""

import random
import re

import pytest

from src.rag.core.format import estimate_tokens, format_passages
from src.rag.core.types import Chunk

_ALPHABET = "ab cdé\n[]()-.0123456789"


def _chunk(number: int, text: str, *, start: int = 0, section: str = "") -> Chunk:
    return Chunk(
        chunk_id=f"doc:{number}",
        document_id="doc",
        text=text,
        source="notes.md",
        scope="global",
        start=start,
        end=start + len(text),
        section=section,
    )


def _random_chunks(rng: random.Random) -> list[Chunk]:
    count = rng.randint(0, 12)
    chunks = []
    for number in range(count):
        length = rng.choice([0, 1, 40, 400, 1000, 3000, rng.randint(0, 6000)])
        text = "".join(rng.choice(_ALPHABET) for _ in range(length))
        section = rng.choice(["", "1 Intro > 1.1 Setup"])
        chunks.append(_chunk(number, text, start=number * 6000, section=section))
    return chunks


def test_the_estimate_rounds_up_one_token_per_four_characters():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


@pytest.mark.parametrize("budget", [1, 5, 40, 300, 1500])
def test_output_never_exceeds_the_token_budget_for_arbitrary_chunk_sizes(budget):
    rng = random.Random(budget)  # noqa: S311 - seeded, reproducible test data
    for _ in range(150):
        chunks = _random_chunks(rng)
        mode = rng.choice(["hybrid", "bm25 (no embedder)"])

        result = format_passages(chunks, mode=mode, max_tokens=budget)

        assert estimate_tokens(result.text) <= budget


@pytest.mark.parametrize("budget", [5, 40, 300])
def test_kept_passages_are_a_numbered_prefix(budget):
    rng = random.Random(1000 + budget)  # noqa: S311 - seeded, reproducible test data
    for _ in range(100):
        chunks = _random_chunks(rng)

        result = format_passages(chunks, mode="dense", max_tokens=budget)

        assert 0 <= result.included <= len(chunks)
        numbers = [int(m) for m in re.findall(r"^\[(\d+)\] ", result.text, re.MULTILINE)]
        assert numbers == list(range(1, result.included + 1))


@pytest.mark.parametrize("budget", [40, 300])
def test_a_note_says_how_many_passages_were_left_out(budget):
    rng = random.Random(2000 + budget)  # noqa: S311 - seeded, reproducible test data
    for _ in range(100):
        chunks = _random_chunks(rng)

        result = format_passages(chunks, mode="dense", max_tokens=budget)

        if result.included < len(chunks):
            assert f"({len(chunks) - result.included} more passages omitted" in result.text
        else:
            assert "omitted" not in result.text


def test_a_passage_that_fits_is_kept_whole():
    text = "SHAP is additive."
    result = format_passages([_chunk(0, text)], mode="dense", max_tokens=1500)

    assert result.included == 1
    assert text in result.text
    assert not result.text.rstrip().endswith("...")


def test_an_oversized_first_passage_is_cut_and_marked():
    result = format_passages([_chunk(0, "y" * 5000)], mode="dense", max_tokens=200)

    assert result.included == 1
    assert result.text.endswith("...")
    assert estimate_tokens(result.text) <= 200


def test_later_passages_are_dropped_whole_not_cut():
    chunks = [_chunk(i, "x" * 400, start=i * 400) for i in range(6)]

    result = format_passages(chunks, mode="dense", max_tokens=150)

    assert 1 <= result.included < 6
    assert "xxx..." not in result.text
    assert f"[{result.included + 1}] notes.md" not in result.text


def test_no_chunks_keeps_the_no_passages_message_within_budget():
    result = format_passages([], mode="dense", max_tokens=20)

    assert "no passages" in result.text.lower()
    assert result.included == 0
    assert estimate_tokens(result.text) <= 20
