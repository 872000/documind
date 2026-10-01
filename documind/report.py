"""Self-contained HTML report: summaries, key phrases, Q&A examples."""

import base64
import html
import io
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .keywords import extract_keywords
from .qa import ask
from .textrank import summarize

SAMPLE_QUESTIONS = [
    "What is the latency target for edge inference?",
    "How do I reset the thermostat Wi-Fi connection?",
    "What is the 2030 emissions reduction target?",
    "Can I get a refund after the trial period?",
]


def _keyword_chart_base64(docs, top_n=12):
    corpus = "\n\n".join(doc["text"] for doc in docs)
    phrases = extract_keywords(corpus, top_n=top_n)
    if not phrases:
        return ""
    labels = [p for p, _ in phrases][::-1]
    scores = [s for _, s in phrases][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(labels, scores, color="#4f7cff")
    ax.set_xlabel("Key-phrase score (frequency × position)")
    ax.set_title("Top key phrases across the corpus")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _pick_questions(chunks):
    questions = list(SAMPLE_QUESTIONS)
    # Prefer questions that actually retrieve something relevant.
    from .tfidf import TfIdfIndex

    index = TfIdfIndex(chunks)
    kept = []
    for q in questions:
        results = index.query(q, top_k=1)
        if results and results[0][1] > 0.05:
            kept.append(q)
    return kept or questions[:2]


def build_report(docs, chunks, n_summary_sentences=4, n_keywords=8):
    """Return the full HTML report as a string."""
    chart_b64 = _keyword_chart_base64(docs)
    questions = _pick_questions(chunks)

    doc_sections = []
    for doc in docs:
        summary = summarize(doc["text"], n_sentences=n_summary_sentences)
        keywords = extract_keywords(doc["text"], top_n=n_keywords)
        chips = " ".join(
            f'<span class="chip">{html.escape(p)}</span>' for p, _ in keywords
        )
        items = "\n".join(f"<li>{html.escape(s)}</li>" for s in summary)
        doc_sections.append(
            f"""
            <section class="doc">
              <h2>{html.escape(doc['title'])}</h2>
              <p class="meta">Source: <code>{html.escape(doc['filename'])}</code></p>
              <h3>Summary (TextRank extractive)</h3>
              <ul class="summary">{items}</ul>
              <h3>Key phrases</h3>
              <div class="chips">{chips}</div>
            </section>
            """
        )

    qa_sections = []
    for question in questions:
        answers = ask(question, chunks, top_k=2)
        cards = "\n".join(
            f"""
            <div class="answer">
              <p class="span">“{html.escape(a['span'])}”</p>
              <p class="cite">Source: <code>{html.escape(a['source'])}</code>
              · {html.escape(a['doc_title'])} · score {a['score']}</p>
            </div>
            """
            for a in answers
        )
        qa_sections.append(
            f"""
            <section class="qa">
              <h3 class="question">Q: {html.escape(question)}</h3>
              {cards}
            </section>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DocuMind Report — {html.escape(str(date.today()))}</title>
<style>
  body {{ font-family: -apple-system, "Segoe UI", Roboto, sans-serif; max-width: 860px;
         margin: 2rem auto; padding: 0 1.2rem; color: #1c2333; line-height: 1.6; }}
  header {{ border-bottom: 3px solid #4f7cff; padding-bottom: 1rem; margin-bottom: 2rem; }}
  h1 {{ margin: 0 0 0.3rem; }} h2 {{ color: #243; }} h3 {{ color: #4f7cff; }}
  .meta, .cite {{ color: #5b6478; font-size: 0.9rem; }}
  .doc {{ background: #f7f9ff; border-radius: 10px; padding: 1.2rem 1.4rem; margin-bottom: 1.6rem; }}
  .chip {{ display: inline-block; background: #e3eaff; color: #2b3a67; border-radius: 999px;
           padding: 0.15rem 0.7rem; margin: 0.15rem; font-size: 0.85rem; }}
  .summary li {{ margin-bottom: 0.5rem; }}
  .answer {{ border-left: 4px solid #4f7cff; padding: 0.4rem 1rem; margin: 0.8rem 0;
             background: #fafbff; border-radius: 0 8px 8px 0; }}
  .question {{ color: #1c2333; }}
  img.chart {{ max-width: 100%; border-radius: 8px; }}
  footer {{ margin-top: 2.5rem; color: #8a93a8; font-size: 0.85rem;
            border-top: 1px solid #dfe4f0; padding-top: 1rem; }}
</style>
</head>
<body>
<header>
  <h1>🧠 DocuMind Report</h1>
  <p class="meta">Local document intelligence · {html.escape(str(date.today()))} ·
  {len(docs)} documents · extractive summaries · cited Q&amp;A · no cloud, no API keys</p>
</header>

<h2>Corpus key phrases</h2>
<img class="chart" alt="Top key phrases bar chart"
     src="data:image/png;base64,{chart_b64}">

<h2>Documents</h2>
{''.join(doc_sections)}

<h2>Q&amp;A examples (TF-IDF retrieval, answers quoted verbatim)</h2>
{''.join(qa_sections)}

<footer>Generated locally by DocuMind — TextRank + PageRank summarization,
frequency/position key-phrase extraction, TF-IDF cosine retrieval.</footer>
</body>
</html>
"""
