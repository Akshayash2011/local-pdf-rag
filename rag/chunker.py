from dataclasses import dataclass

from .durations import add_durations
from .pdf_reader import Page


@dataclass(frozen=True)
class Chunk:
    text: str
    pages: tuple[int, ...]      # every page this chunk touches, e.g. (1, 2)


def chunk_pages(pages: list[Page], size: int = 250, overlap: int = 40) -> list[Chunk]:
    """Group words into chunks of about `size` characters. Neighbours share a few words."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    # every word in the document, with the page it came from
    words = []
    for page in pages:
        for word in add_durations(page.text).split():
            words.append((word, page.number))

    chunks = []
    current = []                                 # words in the chunk we are building
    for word, number in words:
        if current and len(join(current + [(word, number)])) > size:
            chunks.append(make_chunk(current))

            # keep the last few words, so the next chunk overlaps this one
            current = current[1:]
            while current and (len(join(current)) > overlap
                               or len(join(current + [(word, number)])) > size):
                current = current[1:]

        current.append((word, number))

    if current:
        chunks.append(make_chunk(current))
    return chunks


def join(words):
    return " ".join(word for word, _ in words)


def make_chunk(words):
    pages = sorted({number for _, number in words})
    return Chunk(join(words), tuple(pages))
