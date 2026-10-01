"""Generate data/whitepaper.pdf from data/whitepaper.txt.

A minimal, dependency-free PDF 1.4 writer: enough for a clean,
text-selectable sample document with headings, body text, and page
numbers. Run:  python tools/make_pdf.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "tools" / "whitepaper-source.txt"
DST = ROOT / "data" / "whitepaper.pdf"

PAGE_W, PAGE_H = 612, 792
MARGIN = 72
BODY_SIZE, TITLE_SIZE, H_SIZE = 11, 20, 14
LEADING = 15
CHARS_PER_LINE = 92


def escape(text):
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def wrap(line, width=CHARS_PER_LINE):
    words, lines, current = line.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width and current:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines or [""]


def main():
    raw_lines = SRC.read_text(encoding="utf-8").splitlines()
    # Layout: list of (font_size, bold, text)
    blocks = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            blocks.append(("gap",))
            continue
        if stripped.startswith("---"):
            continue
        if stripped and stripped == stripped.upper() or (
            stripped and len(stripped) < 60 and not stripped.endswith(".")
            and (stripped[0].isdigit() or stripped in ("Abstract",))
        ):
            # Headings: title-case short lines, numbered sections, "Abstract".
            is_title = not stripped[0].isdigit() and stripped != "Abstract"
            blocks.append(("title" if is_title else "heading", stripped))
        else:
            blocks.append(("body", stripped))

    pages = []
    current, y = [], PAGE_H - MARGIN
    for block in blocks:
        if block[0] == "gap":
            y -= LEADING * 0.7
            continue
        kind, text = block
        size = {"title": TITLE_SIZE, "heading": H_SIZE, "body": BODY_SIZE}[kind]
        bold = kind in ("title", "heading")
        for wrapped in wrap(text):
            if y < MARGIN + 40:
                pages.append(current)
                current, y = [], PAGE_H - MARGIN
            current.append((size, bold, wrapped))
            y -= LEADING * (1.6 if kind != "body" else 1.0)
        y -= LEADING * 0.4
    if current:
        pages.append(current)

    objects = []
    # 1: catalog, 2: pages, then per page: page obj, content obj; fonts at end.
    n_pages = len(pages)
    page_obj_nums = []
    num = 3
    for _ in pages:
        page_obj_nums.append((num, num + 1))
        num += 2
    font_regular = num
    font_bold = num + 1

    kids = " ".join(f"{p} 0 R" for p, _ in page_obj_nums)
    objects.append((1, "<< /Type /Catalog /Pages 2 0 R >>"))
    objects.append((2, f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>"))

    for idx, (page_num, content_num) in enumerate(page_obj_nums, start=1):
        objects.append(
            (
                page_num,
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] "
                f"/Resources << /Font << /F1 {font_regular} 0 R /F2 {font_bold} 0 R >> >> "
                f"/Contents {content_num} 0 R >>",
            )
        )
        lines = ["BT"]
        y = PAGE_H - MARGIN
        for size, bold, text in pages[idx - 1]:
            font = "F2" if bold else "F1"
            # Tm sets an absolute text position, avoiding drift from Tj advances.
            lines.append(f"/{font} {size} Tf 1 0 0 1 {MARGIN} {y:.1f} Tm ({escape(text)}) Tj")
            y -= LEADING * (1.6 if bold and size > BODY_SIZE else 1.0)
        lines.append(f"/F1 9 Tf 1 0 0 1 {PAGE_W/2:.0f} 40 Tm (Page {idx}) Tj")
        lines.append("ET")
        stream = "\n".join(lines).encode("latin-1", errors="replace")
        objects.append(
            (content_num, f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
             + stream + b"\nendstream")
        )

    objects.append((font_regular, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"))
    objects.append((font_bold, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"))

    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for obj_num, body in sorted(objects):
        offsets[obj_num] = len(out)
        out += f"{obj_num} 0 obj\n".encode("ascii")
        out += body if isinstance(body, bytes) else body.encode("ascii")
        out += b"\nendobj\n"
    xref_pos = len(out)
    size = max(offsets) + 1
    out += f"xref\n0 {size}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for i in range(1, size):
        out += f"{offsets.get(i, 0):010d} 00000 n \n".encode("ascii")
    out += (
        f"trailer\n<< /Size {size} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    DST.write_bytes(bytes(out))
    print(f"Wrote {DST} ({len(pages)} pages)")


if __name__ == "__main__":
    main()
