"""Step 1: write rag/pdf_reader.py until these pass.   pytest tests/test_1_pdf_reader.py"""
import dataclasses

import pytest

from rag.pdf_reader import Page, read_pdf


def test_one_page_object_per_page_with_number_and_text(make_pdf):
    pages = read_pdf(make_pdf(["alpha", "beta", "gamma"]))
    assert [(p.number, p.text) for p in pages] == [(1, "alpha"), (2, "beta"), (3, "gamma")]


def test_returns_page_objects(make_pdf):
    assert all(isinstance(p, Page) for p in read_pdf(make_pdf(["alpha"])))


def test_page_is_immutable(make_pdf):
    page = read_pdf(make_pdf(["alpha"]))[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        page.text = "changed"


def test_text_is_stripped_of_surrounding_whitespace(make_pdf):
    assert read_pdf(make_pdf(["   padded   "]))[0].text == "padded"


def test_blank_pages_are_skipped_but_numbers_stay_original(make_pdf):
    pages = read_pdf(make_pdf(["first", "", "third"]))
    assert [p.number for p in pages] == [1, 3]      # page 3 is still called page 3


def test_accepts_a_string_path_as_well_as_a_path_object(make_pdf):
    path = make_pdf(["alpha"])
    assert read_pdf(str(path)) == read_pdf(path)


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_pdf(tmp_path / "nope.pdf")


def test_a_file_that_is_not_a_pdf_raises_value_error(tmp_path):
    fake = tmp_path / "notes.pdf"
    fake.write_text("this is just text, not a PDF")
    with pytest.raises(ValueError, match="not a valid PDF"):
        read_pdf(fake)