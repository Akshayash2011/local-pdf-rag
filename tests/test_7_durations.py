from datetime import date

import pytest

from rag.chunker import chunk_pages
from rag.durations import add_durations
from rag.pdf_reader import Page


@pytest.mark.parametrize("text,length", [
    ("December 2017 - November 2020", "3 years"),
    ("November 2020 - May 2022", "1 year 7 months"),
    ("June 2022 – June 2023", "1 year 1 month"),
    ("Jan 2024 to Mar 2024", "3 months"),
    ("July 2023 -\nDecember 2024", "1 year 6 months"),
])
def test_length_is_written_after_the_range(text, length):
    assert add_durations(text) == f"{text} ({length})"


def test_present_counts_up_to_today():
    assert add_durations("May 2025 - Present", today=date(2026, 4, 1)) == "May 2025 - Present (1 year)"


@pytest.mark.parametrize("text", ["2014 - 2017", "May 2022 - June 2020", "no dates here"])
def test_other_text_is_left_alone(text):
    assert add_durations(text) == text


def test_chunks_carry_the_length():
    chunks = chunk_pages([Page(1, "Acme May 2020 - June 2020")])
    assert chunks[0].text == "Acme May 2020 - June 2020 (2 months)"
