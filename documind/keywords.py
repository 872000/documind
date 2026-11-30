"""Key-phrase extraction with frequency + position heuristics.

No POS tagger, no external models. The intuition, backed by the
keyword-extraction literature (e.g. YAKE-style heuristics), is simple:

* Phrases that appear often are probably topical (frequency).
* Phrases that appear early in a document are usually definitional or
  framing the subject (position).

Score(phrase) = frequency × (1 + 1 / (1 + normalized_first_position))
"""

import re
from collections import Counter

from .textrank import STOPWORDS

_TOKEN = re.compile(r"[a-zA-Z][a-zA-Z'\-]*")


def _is_content_word(token):
    return len(token) > 2 and token not in STOPWORDS


def extract_keywords(text, top_n=10, max_phrase_len=3):
    """Return [(phrase, score), ...] for the top_n key phrases in text."""
    if top_n <= 0:
        return []
    tokens = [
        cleaned
        for w in _TOKEN.findall(text)
        for cleaned in [w.lower().strip("-'")]
        if cleaned
    ]
    if not tokens:
        return []
    freq = Counter()
    first_pos = {}
    for i in range(len(tokens)):
        for n in range(1, max_phrase_len + 1):
            if i + n > len(tokens):
                break
            phrase_tokens = tokens[i : i + n]
            if not all(_is_content_word(t) for t in phrase_tokens):
                continue
            phrase = " ".join(phrase_tokens)
            freq[phrase] += 1
            if phrase not in first_pos:
                first_pos[phrase] = i / len(tokens)
    scored = [
        (phrase, count * (1.0 + 1.0 / (1.0 + first_pos[phrase])))
        for phrase, count in freq.items()
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_n]
