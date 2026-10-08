"""Tiny JSON-backed document store.

The CLI keeps its state in a directory (default ``.documind`` in the
current working directory) containing ``docs.json`` and ``chunks.json``.
TF-IDF vectors are rebuilt in memory on load — fast for personal corpora
and keeps the on-disk format human-inspectable.
"""

import json
from pathlib import Path


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.docs = []
        self.chunks = []

    @property
    def docs_path(self):
        return self.directory / "docs.json"

    @property
    def chunks_path(self):
        return self.directory / "chunks.json"

    def exists(self):
        return self.docs_path.is_file()

    def save(self, docs, chunks):
        """Persist docs and chunks as JSON; repoints this store at them."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.docs_path.write_text(json.dumps(docs, indent=2), encoding="utf-8")
        self.chunks_path.write_text(json.dumps(chunks, indent=2), encoding="utf-8")
        self.docs = docs
        self.chunks = chunks

    def load(self):
        """Load docs.json and chunks.json; raises FileNotFoundError when empty."""
        if not self.exists():
            raise FileNotFoundError(
                f"No DocuMind store at {self.directory} — run "
                f"'python -m documind ingest <files>' first."
            )
        self.docs = json.loads(self.docs_path.read_text(encoding="utf-8"))
        self.chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        return self

    def find_doc(self, query):
        """Find a document by title, filename, or id (case-insensitive)."""
        q = query.lower()
        for doc in self.docs:
            if q in (doc["title"].lower(), doc["filename"].lower(), doc["id"].lower()):
                return doc
        matches = [
            doc
            for doc in self.docs
            if q in doc["title"].lower() or q in doc["filename"].lower()
        ]
        if len(matches) == 1:
            return matches[0]
        if matches:
            names = ", ".join(f"'{d['title']}'" for d in matches)
            raise ValueError(f"'{query}' matches several documents: {names}")
        names = ", ".join(f"'{d['title']}'" for d in self.docs) or "(none)"
        raise ValueError(f"No document matching '{query}'. Available: {names}")
