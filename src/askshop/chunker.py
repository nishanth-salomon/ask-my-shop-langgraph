"""Heading-aware chunker. A chunk never crosses a heading boundary, carries its heading path for citation, and long
sections are split on paragraph/sentence edges with overlap so a fact on a boundary is retrievable from either side."""
import re
from dataclasses import dataclass

from .corpus import Document

TARGET_CHARS = 1400
MAX_CHARS = 1900
OVERLAP_CHARS = 200
HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
# plain-text listing copy uses UPPERCASE or "Label:" lines as section headers
LABEL = re.compile(r"^(?:[A-Z][A-Z0-9 &/\-]{3,40}|(?:TITLE|TAGS|DESCRIPTION|PRICE|FORMAT|KEYWORDS)\s*):?\s*$")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    ordinal: int
    heading: str
    text: str
    doc_type: str
    product: str
    content_hash: str

    @property
    def embed_text(self) -> str:
        """What gets embedded: the heading path is prepended so 'Pricing' under product X is not just 'Pricing'."""
        return f"{self.product} | {self.heading}\n{self.text}" if self.heading else f"{self.product}\n{self.text}"


def _sections(text: str):
    path, buf = [], []
    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            if "".join(buf).strip():
                yield " > ".join(path), "\n".join(buf).strip()
            buf = []
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2)]
        elif LABEL.match(line.strip()) and len(line.strip()) < 45 and not path:
            if "".join(buf).strip():
                yield " > ".join(path), "\n".join(buf).strip()
            buf, path = [], [line.strip().rstrip(":")]
        else:
            buf.append(line)
    if "".join(buf).strip():
        yield " > ".join(path), "\n".join(buf).strip()


def _hard_split(part: str):
    """Last resort for blocks with no sentence edges (tables, JSON, code): split on lines, then fixed windows."""
    if len(part) <= MAX_CHARS:
        yield part
        return
    cur = ""
    for line in part.splitlines():
        while len(line) > MAX_CHARS:
            if cur:
                yield cur
                cur = ""
            yield line[:TARGET_CHARS]
            line = line[TARGET_CHARS - OVERLAP_CHARS:]
        if cur and len(cur) + len(line) + 1 > TARGET_CHARS:
            yield cur
            cur = ""
        cur = f"{cur}\n{line}" if cur else line
    if cur:
        yield cur


def _split_long(text: str):
    if len(text) <= MAX_CHARS:
        yield text
        return
    paras = re.split(r"\n\s*\n", text)
    cur = ""
    for para in paras:
        if len(para) > MAX_CHARS:  # a single huge paragraph: fall back to sentence edges
            parts = re.split(r"(?<=[.!?])\s+", para)
        else:
            parts = [para]
        parts = [w for part in parts for w in _hard_split(part)]
        for part in parts:
            if cur and len(cur) + len(part) + 2 > TARGET_CHARS:
                yield cur
                cur = cur[-OVERLAP_CHARS:].split(" ", 1)[-1] + "\n\n" + part  # overlap starts on a word boundary
            else:
                cur = f"{cur}\n\n{part}" if cur else part
    if cur.strip():
        yield cur


def chunk_document(doc: Document) -> list[Chunk]:
    out, n = [], 0
    for heading, body in _sections(doc.text):
        for piece in _split_long(body):
            piece = piece.strip()
            if len(piece) < 40:
                continue  # headings with a one-line body add noise, not answers
            out.append(Chunk(f"{doc.doc_id}#{n}", doc.doc_id, n, heading, piece, doc.doc_type, doc.product, doc.content_hash))
            n += 1
    return out
