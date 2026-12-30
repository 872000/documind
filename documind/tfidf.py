"""TF-IDF retrieval over document chunks with cosine similarity.

The corpus is split into paragraph-sized chunks at ingest time. Each chunk
becomes a sparse TF-IDF vector (L2-normalized); a question is vectorized the
same way and ranked by cosine similarity. Pure NumPy — no sklearn.
"""

import math

import numpy as np

from .textrank import content_tokens


class TfIdfIndex:
    """In-memory TF-IDF index over a list of chunk dicts."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.vocab = {}
        doc_freq = {}
        chunk_tokens = []
        for chunk in self.chunks:
            tokens = content_tokens(chunk["text"])
            chunk_tokens.append(tokens)
            for token in set(tokens):
                doc_freq[token] = doc_freq.get(token, 0) + 1
                if token not in self.vocab:
                    self.vocab[token] = len(self.vocab)

        n_docs = len(self.chunks)
        # idf ordered by vocab index
        idf = np.zeros(len(self.vocab))
        for token, idx in self.vocab.items():
            idf[idx] = math.log((1 + n_docs) / (1 + doc_freq[token])) + 1.0
        self.idf = idf

        matrix = np.zeros((n_docs, len(self.vocab)))
        for i, tokens in enumerate(chunk_tokens):
            counts = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for token, count in counts.items():
                matrix[i, self.vocab[token]] = count
        matrix = matrix * idf
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self.matrix = matrix / norms

    def _vectorize(self, text):
        vector = np.zeros(len(self.vocab))
        for token in set(content_tokens(text)):
            if token in self.vocab:
                vector[self.vocab[token]] = 1.0
        vector = vector * self.idf
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

    def query(self, text, top_k=3):
        """Return [(chunk, cosine_score), ...], best first."""
        if not self.chunks or top_k <= 0:
            return []
        query_vec = self._vectorize(text)
        scores = self.matrix @ query_vec
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order]
