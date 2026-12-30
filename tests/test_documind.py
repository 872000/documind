"""Real tests for DocuMind's from-scratch algorithms and ingestion."""

from pathlib import Path

import pytest

from documind import ingest, keywords, qa, textrank, tfidf
from documind.ingest import chunk_text, ingest_paths
from documind.store import Store

DATA = Path(__file__).resolve().parent.parent / "data"

TINY_DOC = (
    "Solar panels convert sunlight into electricity through photovoltaic cells. "
    "The installation crew arrived early on Tuesday morning. "
    "Photovoltaic cells in modern solar panels reach over twenty percent efficiency. "
    "Electricity from solar panels can power homes during daylight hours. "
    "The crew ate lunch at noon before finishing the installation."
)


# --- TextRank / PageRank ----------------------------------------------------


def test_pagerank_converges_to_probability_distribution():
    weights = textrank.build_graph(
        [textrank.content_tokens(s) for s in textrank.split_sentences(TINY_DOC)]
    )
    scores = textrank.pagerank(weights)
    assert len(scores) == 5
    assert all(s >= 0 for s in scores)
    assert abs(sum(scores) - 1.0) < 1e-6


def test_pagerank_ranks_topical_sentences_highest():
    ranked = textrank.rank_sentences(TINY_DOC)
    top_two = {s for s, _ in ranked[:2]}
    # The solar/electricity sentences share vocabulary; at least one must rank top-2.
    assert any("solar" in s.lower() for s in top_two)


def test_summarize_returns_n_sentences_in_original_order():
    summary = textrank.summarize(TINY_DOC, n_sentences=2)
    assert len(summary) == 2
    positions = [TINY_DOC.index(s) for s in summary]
    assert positions == sorted(positions), "summary must preserve original order"
    for sentence in summary:
        assert sentence in TINY_DOC, "extractive: sentences quoted verbatim"


def test_summarize_short_doc_returns_everything():
    assert textrank.summarize("Only one sentence here.", n_sentences=5) == [
        "Only one sentence here."
    ]


def test_sentence_similarity_is_zero_for_disjoint_sentences():
    a = textrank.content_tokens("Cats sleep on warm radiators.")
    b = textrank.content_tokens("Quantum computers use qubits.")
    assert textrank.sentence_similarity(a, b) == 0.0


# --- Key phrases ------------------------------------------------------------


def test_extract_keywords_finds_topical_phrases():
    phrases = keywords.extract_keywords(TINY_DOC, top_n=5)
    assert len(phrases) == 5
    top_words = " ".join(p for p, _ in phrases)
    assert "solar" in top_words
    assert "photovoltaic" in top_words


def test_extract_keywords_scores_descending():
    phrases = keywords.extract_keywords(TINY_DOC, top_n=8)
    scores = [s for _, s in phrases]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)


def test_extract_keywords_empty_text():
    assert keywords.extract_keywords("", top_n=5) == []


def test_extract_keywords_nonpositive_top_n_returns_empty():
    assert keywords.extract_keywords(TINY_DOC, top_n=0) == []
    assert keywords.extract_keywords(TINY_DOC, top_n=-1) == []


# --- TF-IDF retrieval -------------------------------------------------------


def _chunks():
    return [
        {
            "doc_id": "doc-1",
            "doc_title": "Quantum Batteries",
            "source": "batteries.md",
            "text": "Quantum batteries charge exponentially faster than lithium cells. "
            "Researchers demonstrated a quantum battery prototype with supercharging.",
        },
        {
            "doc_id": "doc-2",
            "doc_title": "Sourdough Bread",
            "source": "bread.md",
            "text": "Sourdough bread needs a lively starter culture. "
            "Feed the starter with flour and water twice daily for best rise.",
        },
    ]


def test_tfidf_ranks_relevant_chunk_first():
    index = tfidf.TfIdfIndex(_chunks())
    results = index.query("how fast do quantum batteries charge?", top_k=2)
    assert results[0][0]["doc_title"] == "Quantum Batteries"
    assert results[0][1] > results[1][1]


def test_tfidf_query_unrelated_terms_scores_low():
    index = tfidf.TfIdfIndex(_chunks())
    results = index.query("quantum battery charging speed", top_k=2)
    bread_score = next(s for c, s in results if c["doc_title"] == "Sourdough Bread")
    assert bread_score == pytest.approx(0.0, abs=1e-9)


def test_tfidf_query_nonpositive_top_k_returns_empty():
    index = tfidf.TfIdfIndex(_chunks())
    assert index.query("quantum battery", top_k=0) == []
    assert index.query("quantum battery", top_k=-1) == []


def test_ask_returns_cited_verbatim_spans():
    answers = qa.ask("quantum battery charging", _chunks(), top_k=1)
    assert len(answers) == 1
    ans = answers[0]
    assert ans["source"] == "batteries.md"
    assert ans["span"] in _chunks()[0]["text"]


# --- Ingestion --------------------------------------------------------------


def test_ingest_pdf_extracts_text():
    docs, chunks = ingest_paths([DATA / "whitepaper.pdf"])
    assert len(docs) == 1
    assert len(chunks) >= 2
    assert len(docs[0]["text"]) > 2000
    assert "edge computing" in docs[0]["text"].lower()
    assert "latency target" in docs[0]["text"].lower()


def test_ingest_markdown_and_text():
    docs, chunks = ingest_paths(
        [DATA / "terms-of-service.md", DATA / "product-manual.md"]
    )
    assert len(docs) == 2
    titles = {d["title"] for d in docs}
    assert "Terms Of Service" in titles
    assert all(len(c["text"].split()) <= 220 for c in chunks)


def test_ingest_rejects_unsupported_type(tmp_path):
    bad = tmp_path / "notes.docx"
    bad.write_text("hello")
    with pytest.raises(ValueError):
        ingest_paths([bad])


def test_chunk_text_respects_max_words():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 300 for i in range(3))
    chunks = chunk_text(text, target_words=150, max_words=220)
    assert len(chunks) > 3  # long paragraphs got split
    assert all(len(c.split()) <= 220 for c in chunks)


def test_store_roundtrip(tmp_path):
    docs, chunks = ingest_paths([DATA / "sustainability-report.md"])
    store = Store(tmp_path / "store")
    store.save(docs, chunks)
    loaded = Store(tmp_path / "store").load()
    assert loaded.docs[0]["title"] == docs[0]["title"]
    assert len(loaded.chunks) == len(chunks)
    assert loaded.find_doc("sustainability")["id"] == docs[0]["id"]


def test_store_find_doc_ambiguous_raises(tmp_path):
    docs = [
        {"id": "doc-1", "title": "Alpha Report", "filename": "a.md", "text": "x"},
        {"id": "doc-2", "title": "Alpha Notes", "filename": "b.md", "text": "y"},
    ]
    store = Store(tmp_path / "s")
    store.save(docs, [])
    with pytest.raises(ValueError, match="several documents"):
        store.load().find_doc("alpha")


def test_summarize_nonpositive_n_sentences_returns_empty():
    assert textrank.summarize(TINY_DOC, n_sentences=0) == []
    assert textrank.summarize(TINY_DOC, n_sentences=-3) == []
