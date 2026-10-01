"""Extractive Q&A: retrieve top chunks with TF-IDF, return cited answer spans.

The answer is never generated — it is extracted verbatim from the source
documents, and every answer carries its source file name so claims can be
verified.
"""

from .textrank import content_tokens, split_sentences
from .tfidf import TfIdfIndex


def best_span(chunk_text, question, max_sentences=2):
    """Pick the sentences in a chunk that best match the question terms."""
    sentences = split_sentences(chunk_text)
    if not sentences:
        return chunk_text[:300]
    query_terms = set(content_tokens(question))
    if not query_terms:
        return " ".join(sentences[:max_sentences])
    scored = []
    for i, sentence in enumerate(sentences):
        overlap = len(query_terms & set(content_tokens(sentence)))
        scored.append((overlap, -i, sentence))
    scored.sort(reverse=True)
    top = [s for _, _, s in scored[:max_sentences] if s]
    # Keep original order for readability.
    order = {s: i for i, s in enumerate(sentences)}
    top.sort(key=lambda s: order[s])
    return " ".join(top)


def ask(question, chunks, top_k=3):
    """Answer a question from indexed chunks.

    Returns a list of {"doc_title", "source", "score", "span"} dicts.
    """
    index = TfIdfIndex(chunks)
    results = []
    for chunk, score in index.query(question, top_k=top_k):
        results.append(
            {
                "doc_title": chunk["doc_title"],
                "source": chunk["source"],
                "score": round(score, 3),
                "span": best_span(chunk["text"], question),
            }
        )
    return results
