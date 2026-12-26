"""Step 2: write rag/chunker.py until these pass.   pytest tests/test_2_chunker.py"""
import dataclasses

import pytest

from rag.chunker import Chunk, chunk_pages
from rag.pdf_reader import Page


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_short_text_is_one_chunk():
    chunks = chunk_pages([Page(1, "hello world")], size=100, overlap=10)
    assert chunks == [Chunk("hello world", (1,))]


def test_no_pages_means_no_chunks():
    assert chunk_pages([]) == []


def test_long_text_is_split_and_no_chunk_is_longer_than_size():
    chunks = chunk_pages([Page(1, words(200))], size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c.text) <= 100 for c in chunks)


def test_words_are_never_cut_in_half():
    original = set(words(200).split())
    chunks = chunk_pages([Page(1, words(200))], size=100, overlap=20)
    for chunk in chunks:
        assert set(chunk.text.split()) <= original


def test_every_word_of_the_document_is_in_some_chunk():
    chunks = chunk_pages([Page(1, words(200))], size=100, overlap=20)
    covered = set()
    for chunk in chunks:
        covered |= set(chunk.text.split())
    assert covered == set(words(200).split())


def test_neighbouring_chunks_overlap():
    chunks = chunk_pages([Page(1, words(200))], size=100, overlap=30)
    for before, after in zip(chunks, chunks[1:]):
        assert set(before.text.split()) & set(after.text.split())


def test_chunks_are_stripped_and_not_empty():
    chunks = chunk_pages([Page(1, words(200))], size=100, overlap=20)
    assert all(c.text and c.text == c.text.strip() for c in chunks)


def test_chunk_that_crosses_a_page_boundary_lists_both_pages():
    chunks = chunk_pages([Page(1, "alpha beta"), Page(2, "gamma delta")], size=200, overlap=20)
    assert len(chunks) == 1
    assert chunks[0].pages == (1, 2)


def test_original_page_numbers_are_kept_when_a_page_is_missing():
    chunks = chunk_pages([Page(1, "alpha"), Page(3, "gamma")], size=200, overlap=20)
    assert chunks[0].pages == (1, 3)


def test_first_chunk_is_page_one_and_last_chunk_reaches_page_two():
    chunks = chunk_pages([Page(1, words(60, "a")), Page(2, words(60, "b"))], size=100, overlap=20)
    assert chunks[0].pages == (1,)
    assert 2 in chunks[-1].pages


@pytest.mark.parametrize("size,overlap", [(0, 0), (-5, 0), (100, -1), (100, 100), (100, 150)])
def test_bad_settings_raise_value_error(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([Page(1, "text")], size=size, overlap=overlap)


def test_chunk_is_immutable():
    chunk = chunk_pages([Page(1, "hello")])[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        chunk.text = "changed"