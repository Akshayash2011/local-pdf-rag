from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


@dataclass(frozen=True)
class Page:
    number: int      # real page number, starting at 1
    text: str


def read_pdf(path) -> list[Page]:
    """Read a PDF and return one Page per page that has text."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    try:
        reader = PdfReader(path)
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:                                  # skip blank pages...
                pages.append(Page(number, text))      # ...but keep the real number
        return pages
    except PdfReadError as e:
        raise ValueError(f"{path.name} is not a valid PDF") from e