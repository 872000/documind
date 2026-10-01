"""DocuMind command-line interface."""

import argparse
import sys
from pathlib import Path

from . import __version__
from .ingest import ingest_paths
from .keywords import extract_keywords
from .qa import ask
from .report import build_report
from .store import Store
from .textrank import summarize

BUNDLED_DATA = Path(__file__).resolve().parent.parent / "data"


def _store(args):
    return Store(args.store)


def cmd_ingest(args):
    docs, chunks = ingest_paths(args.files)
    store = _store(args)
    store.save(docs, chunks)
    print(f"Ingested {len(docs)} document(s), {len(chunks)} chunks -> {store.directory}")
    for doc in docs:
        print(f"  • {doc['title']}  ({doc['filename']})")


def cmd_summarize(args):
    store = _store(args).load()
    doc = store.find_doc(args.doc)
    sentences = summarize(doc["text"], n_sentences=args.sentences)
    print(f"Summary — {doc['title']} ({doc['filename']})\n")
    for i, sentence in enumerate(sentences, 1):
        print(f"{i}. {sentence}")


def cmd_keywords(args):
    store = _store(args).load()
    doc = store.find_doc(args.doc)
    phrases = extract_keywords(doc["text"], top_n=args.top)
    print(f"Key phrases — {doc['title']} ({doc['filename']})\n")
    for phrase, score in phrases:
        print(f"  {score:6.2f}  {phrase}")


def cmd_ask(args):
    store = _store(args).load()
    answers = ask(args.question, store.chunks, top_k=args.top)
    print(f"Q: {args.question}\n")
    for i, ans in enumerate(answers, 1):
        print(f"[{i}] {ans['doc_title']}  (source: {ans['source']}, score: {ans['score']})")
        print(f"    “{ans['span']}”\n")


def cmd_report(args):
    store = _store(args).load()
    html = build_report(store.docs, store.chunks)
    out = Path(args.out)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote self-contained HTML report -> {out}  ({len(store.docs)} docs)")


def cmd_demo(args):
    """End-to-end demo on the bundled sample documents."""
    data_files = sorted(BUNDLED_DATA.glob("*.*"))
    data_files = [f for f in data_files if f.suffix.lower() in {".pdf", ".txt", ".md"}]
    if not data_files:
        print("No bundled sample documents found.", file=sys.stderr)
        return 1
    print("=" * 64)
    print("DocuMind demo — local document intelligence, no API keys")
    print("=" * 64)

    print("\n[1/4] Ingesting bundled sample documents…")
    ingest_args = argparse.Namespace(files=[str(f) for f in data_files], store=args.store)
    cmd_ingest(ingest_args)

    store = _store(args).load()

    print("\n[2/4] Summarizing…")
    first = store.docs[0]
    for i, sentence in enumerate(summarize(first["text"], n_sentences=3), 1):
        print(f"  {i}. {sentence}")

    print("\n[3/4] Key phrases…")
    for phrase, score in extract_keywords(first["text"], top_n=6):
        print(f"  {score:6.2f}  {phrase}")

    print("\n[4/4] Asking questions (TF-IDF retrieval, cited answers)…")
    for question in [
        "What is the latency target for edge inference?",
        "How do I reset the thermostat Wi-Fi connection?",
    ]:
        print(f"\n  Q: {question}")
        for ans in ask(question, store.chunks, top_k=1):
            print(f"  A: “{ans['span']}”")
            print(f"     — {ans['doc_title']} ({ans['source']})")

    report_path = Path("documind-demo-report.html")
    report_path.write_text(build_report(store.docs, store.chunks), encoding="utf-8")
    print(f"\n✓ HTML report written to {report_path}")
    print("✓ Demo complete — everything ran locally, offline.")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="documind",
        description="DocuMind — local document intelligence (summarize, keywords, Q&A).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--store",
        default=".documind",
        help="Document store directory (default: ./.documind)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="Ingest PDF / text / Markdown files into the store.")
    p.add_argument("files", nargs="+", help="Files to ingest.")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("summarize", help="Extractive TextRank summary of a document.")
    p.add_argument("doc", help="Document title, filename, or id (substring match).")
    p.add_argument("-n", "--sentences", type=int, default=4)
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("keywords", help="Key-phrase extraction for a document.")
    p.add_argument("doc", help="Document title, filename, or id (substring match).")
    p.add_argument("--top", type=int, default=10)
    p.set_defaults(func=cmd_keywords)

    p = sub.add_parser("ask", help="Ask a question; answers are quoted with sources.")
    p.add_argument("question", help="The question to answer.")
    p.add_argument("--top", type=int, default=3, help="Number of answer chunks.")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("report", help="Write a self-contained HTML report.")
    p.add_argument("--out", default="documind-report.html")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("demo", help="End-to-end demo on bundled sample documents.")
    p.set_defaults(func=cmd_demo)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        result = args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
