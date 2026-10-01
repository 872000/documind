"""Generate docs/keyphrases.png: top key phrases across the bundled corpus.

Run:  python tools/make_chart.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from documind.ingest import ingest_paths  # noqa: E402
from documind.keywords import extract_keywords  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    data_files = sorted((ROOT / "data").glob("*.*"))
    data_files = [
        f for f in data_files if f.suffix.lower() in {".pdf", ".txt", ".md"}
    ]
    docs, _ = ingest_paths(data_files)
    corpus = "\n\n".join(doc["text"] for doc in docs)
    phrases = extract_keywords(corpus, top_n=12)
    labels = [p for p, _ in phrases][::-1]
    scores = [s for _, s in phrases][::-1]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(labels, scores, color="#4f7cff", edgecolor="#2b3a67")
    ax.bar_label(bars, fmt="%.1f", fontsize=9)
    ax.set_xlabel("Key-phrase score  (frequency × position)")
    ax.set_title("DocuMind — top key phrases across the bundled corpus", pad=14)
    fig.tight_layout()
    out = ROOT / "docs" / "keyphrases.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
