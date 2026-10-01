"""Document ingestion: PDFs (via pypdf) and plain text / Markdown files."""

import re
from pathlib import Path

from pypdf import PdfReader

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".rst"}


def read_pdf(path):
    """Extract text from a PDF, joining pages with blank lines."""
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def read_text_file(path):
    """Read a plain-text file, tolerating unknown encodings."""
    raw = Path(path).read_bytes()
    for encoding in ("utf-8", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_document(path):
    """Return the text of a supported document, else raise ValueError."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix in TEXT_EXTENSIONS:
        return read_text_file(path)
    raise ValueError(f"Unsupported file type: {path.suffix} ({path.name})")


def chunk_text(text, target_words=150, max_words=220):
    """Split text into paragraph-ish chunks of roughly target_words words.

    Paragraphs are merged until they reach the target size; oversized
    paragraphs are split on sentence boundaries so chunks stay coherent.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks = []
    current = []
    current_words = 0

    def flush():
        if current:
            chunks.append("\n\n".join(current))
            current.clear()

    for para in paragraphs:
        words = para.split()
        if len(words) > max_words:
            flush()
            # Split long paragraphs on sentence boundaries; fall back to
            # word windows when a single sentence is still too long.
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf, buf_words = [], 0
            for sent in sentences:
                pieces = [sent]
                if len(sent.split()) > max_words:
                    sent_words = sent.split()
                    pieces = [
                        " ".join(sent_words[i : i + max_words])
                        for i in range(0, len(sent_words), max_words)
                    ]
                for piece in pieces:
                    n = len(piece.split())
                    if buf and buf_words + n > max_words:
                        chunks.append(" ".join(buf))
                        buf, buf_words = [], 0
                    buf.append(piece)
                    buf_words += n
            if buf:
                chunks.append(" ".join(buf))
            current_words = 0
            continue
        if current and current_words + len(words) > max_words:
            flush()
            current_words = 0
        current.append(para)
        current_words += len(words)
        if current_words >= target_words:
            flush()
            current_words = 0
    flush()
    return chunks


def title_from_path(path):
    """Human-friendly title derived from the file name."""
    stem = Path(path).stem
    title = re.sub(r"[-_]+", " ", stem).strip().title()
    return title or stem


def ingest_paths(paths):
    """Ingest files into (docs, chunks).

    Returns (docs, chunks) where each doc is
    {"id", "title", "filename", "text"} and each chunk is
    {"doc_id", "doc_title", "source", "text"}.
    """
    docs = []
    chunks = []
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"Not a file: {path}")
        text = read_document(path)
        if not text.strip():
            raise ValueError(f"No extractable text in: {path}")
        doc = {
            "id": f"doc-{len(docs) + 1}",
            "title": title_from_path(path),
            "filename": path.name,
            "text": text,
        }
        docs.append(doc)
        for chunk_text_ in chunk_text(text):
            chunks.append(
                {
                    "doc_id": doc["id"],
                    "doc_title": doc["title"],
                    "source": doc["filename"],
                    "text": chunk_text_,
                }
            )
    return docs, chunks
