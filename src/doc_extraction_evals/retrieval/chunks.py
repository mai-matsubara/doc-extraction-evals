"""Split a laid-out contract into chunks with a page and a character range.

The input is the line layout the CUAD importer prints (``public.cuad.layout``):
each line knows its page and its offsets into the contract text, so a chunk's
text is exactly ``text[start:end]`` and is the text printed on its page.

Rules, in order (ADR-0013):

1. A chunk never crosses a page.
2. A paragraph (text between two newlines) is kept whole when it fits in the
   chunk being built; otherwise the chunk is closed before it.
3. A paragraph longer than ``max_chars`` is split at line ends.
4. Short paragraphs on the same page are packed together up to ``max_chars``.

No overlap between chunks: every printed character belongs to exactly one
chunk, so "the chunk that holds this clause" is well defined.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from doc_extraction_evals.public.cuad import Line

DEFAULT_MAX_CHARS = 800


@dataclass(frozen=True)
class Chunk:
    index: int  # 0-based position in the contract
    page: int  # 1-based
    start: int  # offsets into the contract text, end exclusive
    end: int

    def to_dict(self) -> dict:
        return asdict(self)


def _paragraph_of(text: str, lines: list[Line]) -> list[int]:
    """Paragraph number of each line (count of newlines before its start)."""
    out, para, pos = [], 0, 0
    for line in lines:
        para += text.count("\n", pos, line.start)
        pos = line.start
        out.append(para)
    return out


def chunk_lines(text: str, lines: list[Line], max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    paras = _paragraph_of(text, lines)
    # end offset of each paragraph's last line on the same page, to test rule 2
    para_end: dict[tuple[int, int], int] = {}
    for line, p in zip(lines, paras):
        para_end[(line.page, p)] = line.end

    chunks: list[Chunk] = []
    cur: list[Line] = []

    def close() -> None:
        if cur:
            chunks.append(Chunk(len(chunks), cur[0].page, cur[0].start, cur[-1].end))
            cur.clear()

    prev_para = None
    for line, p in zip(lines, paras):
        if cur:
            new_page = line.page != cur[0].page
            too_long = line.end - cur[0].start > max_chars
            new_para_wont_fit = (
                p != prev_para and para_end[(line.page, p)] - cur[0].start > max_chars
            )
            if new_page or too_long or new_para_wont_fit:
                close()
        cur.append(line)
        prev_para = p
    close()
    return chunks
