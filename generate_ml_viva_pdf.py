from __future__ import annotations

import os
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

SOURCE = ROOT / "ml_viva_questions_genome_x.md"
OUTPUT = ROOT / "Genome-X_ML_Viva_Questions.pdf"


PAGE_SIZE = (8.27, 11.69)  # A4 in inches
LEFT = 0.07
RIGHT = 0.95
TOP = 0.96
BOTTOM = 0.05
LINE_H = 0.0215
FONT = "DejaVu Sans"


def wrap_line(line: str) -> list[tuple[str, str]]:
    stripped = line.rstrip()
    if not stripped:
        return [("blank", "")]
    if stripped.startswith("# "):
        return [("h1", stripped[2:].strip())]
    if stripped.startswith("## "):
        return [("h2", stripped[3:].strip())]
    if stripped.startswith("### "):
        return [("h3", stripped[4:].strip())]
    if stripped.startswith("- "):
        wrapped = textwrap.wrap(
            stripped[2:].strip(),
            width=88,
            initial_indent="- ",
            subsequent_indent="  ",
            break_long_words=False,
            break_on_hyphens=False,
        )
        return [("body", item) for item in wrapped] or [("body", "-")]

    wrapped = textwrap.wrap(
        stripped,
        width=92,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return [("body", item) for item in wrapped] or [("body", "")]


def load_blocks() -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    for raw in SOURCE.read_text(encoding="utf-8").splitlines():
        blocks.extend(wrap_line(raw))
    return blocks


def draw_page(fig, lines: list[tuple[str, str]], page_num: int) -> None:
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    ax.text(
        LEFT,
        TOP + 0.015,
        "Genome-X Viva Preparation",
        fontsize=9,
        color="#4a5568",
        fontname=FONT,
        va="top",
    )
    ax.text(
        RIGHT,
        TOP + 0.015,
        f"Page {page_num}",
        fontsize=9,
        color="#4a5568",
        fontname=FONT,
        va="top",
        ha="right",
    )

    y = TOP
    for kind, text in lines:
        if kind == "blank":
            y -= LINE_H * 0.65
            continue
        if kind == "h1":
            ax.text(LEFT, y, text, fontsize=18, fontweight="bold", fontname=FONT, va="top")
            y -= LINE_H * 1.7
            continue
        if kind == "h2":
            ax.text(LEFT, y, text, fontsize=13, fontweight="bold", fontname=FONT, va="top")
            y -= LINE_H * 1.35
            continue
        if kind == "h3":
            ax.text(LEFT, y, text, fontsize=11, fontweight="bold", fontname=FONT, va="top")
            y -= LINE_H * 1.15
            continue

        ax.text(LEFT, y, text, fontsize=9.6, fontname=FONT, va="top")
        y -= LINE_H


def paginate(blocks: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    max_lines = int((TOP - BOTTOM) / LINE_H)
    pages: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    used = 0.0

    weights = {"blank": 0.65, "h1": 1.7, "h2": 1.35, "h3": 1.15, "body": 1.0}

    for block in blocks:
        need = weights[block[0]]
        if current and used + need > max_lines:
            pages.append(current)
            current = []
            used = 0.0
        current.append(block)
        used += need

    if current:
        pages.append(current)
    return pages


def main() -> None:
    blocks = load_blocks()
    pages = paginate(blocks)

    with PdfPages(OUTPUT) as pdf:
        for index, lines in enumerate(pages, start=1):
            fig = plt.figure(figsize=PAGE_SIZE)
            draw_page(fig, lines, index)
            pdf.savefig(fig)
            plt.close(fig)

    print(f"Created PDF: {OUTPUT}")


if __name__ == "__main__":
    main()
