"""Render docs/cli-demo.png: a terminal screenshot from REAL CLI output.

Runs actual `python -m documind` commands, captures stdout, and draws it
with PIL in a terminal style. Run:  python tools/make_screenshot.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

SESSION = [
    ("$ python -m documind ingest data/*.pdf data/*.md", "cmd"),
    (None, "run:ingest"),
    ("$ python -m documind summarize whitepaper -n 2", "cmd"),
    (None, "run:summarize"),
    ("$ python -m documind ask \"What is the 2030 emissions reduction target?\"", "cmd"),
    (None, "run:ask"),
]


def run_cli(args, cwd):
    env = {"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}
    proc = subprocess.run(
        [sys.executable, "-m", "documind", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=env,
    )
    return (proc.stdout + proc.stderr).strip()


def collect_lines():
    with tempfile.TemporaryDirectory() as tmp:
        outputs = {
            "run:ingest": run_cli(
                ["--store", ".documind", "ingest",
                 "data/whitepaper.pdf", "data/terms-of-service.md",
                 "data/product-manual.md", "data/sustainability-report.md"],
                ROOT,
            ),
            "run:summarize": run_cli(
                ["--store", ".documind", "summarize", "whitepaper", "-n", "2"], ROOT
            ),
            "run:ask": run_cli(
                ["--store", ".documind", "ask",
                 "What is the 2030 emissions reduction target?", "--top", "1"],
                ROOT,
            ),
        }
    lines = []
    for text, kind in SESSION:
        if kind == "cmd":
            lines.append((text, "cmd"))
        else:
            out = outputs[kind]
            for i, line in enumerate(out.splitlines()):
                if i >= 12:
                    lines.append(("… (truncated)", "dim"))
                    break
                lines.append((line, "out"))
            lines.append(("", "out"))
    return lines


def wrap_lines(lines, width=96):
    wrapped = []
    for text, kind in lines:
        if kind == "cmd" or len(text) <= width:
            wrapped.append((text, kind))
            continue
        while len(text) > width:
            cut = text.rfind(" ", 0, width)
            cut = cut if cut > 0 else width
            wrapped.append((text[:cut], kind))
            text = text[cut:].lstrip()
        wrapped.append((text, kind))
    return wrapped


def main():
    lines = wrap_lines(collect_lines())[:44]
    font = ImageFont.truetype(FONT_PATH, 15)
    bold = ImageFont.truetype(FONT_PATH.replace("Mono.ttf", "Mono-Bold.ttf"), 15)
    ascent, descent = font.getmetrics()
    lh = ascent + descent + 4
    char_w = int(font.getlength("M"))

    width = char_w * 100 + 40
    height = lh * (len(lines) + 3) + 70
    img = Image.new("RGB", (width, height), "#161a23")
    draw = ImageDraw.Draw(img)

    # Title bar
    draw.rectangle([0, 0, width, 44], fill="#232936")
    for i, color in enumerate(["#ff5f57", "#febc2e", "#28c840"]):
        draw.ellipse([18 + i * 22, 15, 30 + i * 22, 27], fill=color)
    draw.text((width // 2 - 90, 12), "parth — python -m documind", font=font, fill="#9aa4b8")

    y = 60
    x0 = 20
    colors = {"cmd": "#7ee787", "out": "#d5dbe7", "dim": "#6b7280"}
    for text, kind in lines:
        draw.text((x0, y), text, font=bold if kind == "cmd" else font,
                  fill=colors.get(kind, "#d5dbe7"))
        y += lh

    out = ROOT / "docs" / "cli-demo.png"
    img.save(out)
    print(f"Wrote {out} ({width}x{height})")


if __name__ == "__main__":
    main()
