"""Extractive summarization with TextRank-lite.

Implements the Mihalcea & Tarau (2004) TextRank algorithm from scratch in
pure Python — no ML libraries:

1. Split the document into sentences.
2. Build a fully-connected sentence graph weighted by token-overlap
   similarity:  sim(A, B) = |A ∩ B| / (log|A| + log|B|).
3. Run PageRank iterations over the graph until convergence.
4. Return the top-ranked sentences in their original order.

This is genuinely extractive summarization: every returned sentence is
quoted verbatim from the source document.
"""

import math
import re

STOPWORDS = frozenset(
    """
    a about above after again against all almost also always am an and any are
    as at be because been before being below between both but by can cannot
    could did do does doing done down during each either else even ever every
    few for from further had has have having he her here hers herself him his
    how however i if in into is it its itself just like made many may me more
    most much must my myself no nor not now of off often on once only or
    other ought our ours ourselves out over own same she should since so some
    such than that the their theirs them themselves then there these they this
    those though through to too under until up upon us use used using very via
    was we were what whatever when where whether which while who whom whose
    why will with within without would yet you your yours yourself
    per etc eg ie
    """.split()
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9])")
_WORD = re.compile(r"[a-zA-Z]+")


def split_sentences(text):
    """Split text into sentences with a regex-based segmenter."""
    # Light markup cleanup so markdown/PDF artifacts don't glue to sentences.
    text = re.sub(r"(?m)^#{1,6}\s*", "", text)
    text = text.replace("**", "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = [s.strip() for s in _SENTENCE_SPLIT.split(text)]
    return [p for p in parts if p]


def content_tokens(sentence):
    """Lower-cased alphabetic tokens with stopwords and short words removed."""
    return [
        w.lower()
        for w in _WORD.findall(sentence)
        if len(w) > 2 and w.lower() not in STOPWORDS
    ]


def sentence_similarity(tokens_a, tokens_b):
    """Token-overlap similarity from the TextRank paper."""
    if not tokens_a or not tokens_b:
        return 0.0
    common = len(set(tokens_a) & set(tokens_b))
    if not common:
        return 0.0
    return common / (math.log(len(tokens_a)) + math.log(len(tokens_b)))


def build_graph(tokenized_sentences):
    """Symmetric weighted adjacency matrix of sentence similarities."""
    n = len(tokenized_sentences)
    weights = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            sim = sentence_similarity(tokenized_sentences[i], tokenized_sentences[j])
            weights[i][j] = sim
            weights[j][i] = sim
    return weights


def pagerank(weights, damping=0.85, max_iter=100, tol=1e-6):
    """Power-iteration PageRank over a weighted undirected graph.

    Dangling nodes (zero out-weight) distribute their rank uniformly,
    which keeps the scores a valid probability distribution.
    """
    n = len(weights)
    if n == 0:
        return []
    scores = [1.0 / n] * n
    out_weight = [sum(row) for row in weights]
    for _ in range(max_iter):
        new_scores = [(1.0 - damping) / n] * n
        for j in range(n):
            if out_weight[j] == 0.0:
                share = damping * scores[j] / n
                for i in range(n):
                    new_scores[i] += share
                continue
            for i in range(n):
                if weights[j][i]:
                    new_scores[i] += damping * scores[j] * weights[j][i] / out_weight[j]
        delta = sum(abs(new_scores[i] - scores[i]) for i in range(n))
        scores = new_scores
        if delta < tol:
            break
    return scores


def rank_sentences(text):
    """Return (sentence, score) pairs ranked by TextRank score, best first."""
    sentences = split_sentences(text)
    if not sentences:
        return []
    tokenized = [content_tokens(s) for s in sentences]
    scores = pagerank(build_graph(tokenized))
    ranked = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    return [(sentences[i], scores[i]) for i in ranked]


def summarize(text, n_sentences=3):
    """Return the n_sentences most important sentences, in original order."""
    n_sentences = max(0, n_sentences)
    ranked = rank_sentences(text)
    if len(ranked) <= n_sentences:
        return [s for s, _ in ranked]
    sentences = split_sentences(text)
    index_of = {}
    for i, s in enumerate(sentences):
        index_of.setdefault(s, i)
    chosen = sorted(index_of[s] for s, _ in ranked[:n_sentences])
    return [sentences[i] for i in chosen]
