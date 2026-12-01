"""Finds the legend(s) on a drawing and builds a register: one entry per legend row, with its name and its symbol.

A legend is found by its layout, not its title (LEGEND, SYMBOLS or none at all): a column of short names whose left
edges line up, evenly spaced, each with a symbol (non-text ink) just to its left. That rules out notes (long lines),
title-block labels (nothing to their left), room stamps and dimensions (no column, or no letters).

Names come from the PDF's text layer. If it has none, or no legend is found in it (picture-only sheets, text drawn as
outlines), the page is read with the Mac's built-in OCR instead: local, about half a second, no model cost.

    legend = extract_legend(pdf_bytes)
    legend.names            # ['socket', 'switch', 'light']
    legend.entries[0].glyph # grayscale crop of the socket symbol (numpy array), for matching on the plan
    legend.regions          # where the legends are, so the counting step can ignore them
"""

import itertools
import re
from dataclasses import dataclass, field
from statistics import median
from typing import Any

import cv2
import numpy as np
import pymupdf

RENDER_ZOOM = 2.0  # 144 dpi: enough for OCR and for finding symbols
GLYPH_ZOOM = 6.0  # 432 dpi crops of each legend symbol, for matching
INK = 200  # gray value below which a pixel counts as ink (keeps colored symbols, drops white)
MIN_ROWS = 3  # a room label with a tag under it (Office / WP) is two rows; real legends have more
NAME = re.compile(r"^[A-Za-z][A-Za-z0-9 _/-]{1,40}$")

type Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points


@dataclass
class TextLine:
    text: str
    box: Box

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass
class LegendEntry:
    name: str  # as the legend writes it; answer keys are compared case-insensitively
    name_box: Box
    glyph_box: Box  # tight box around the symbol, in PDF points
    glyph: np.ndarray  # grayscale crop of the symbol at GLYPH_ZOOM, white background
    tags: list[str] = field(default_factory=list)  # text drawn with the symbol, e.g. ["WP"] for socket-wp
    paths: list[dict[str, Any]] = field(default_factory=list)  # vector drawings of the symbol, when the PDF has them


@dataclass
class Legend:
    entries: list[LegendEntry]
    regions: list[Box]  # one box per legend found, around symbols and names
    source: str  # "text" (PDF text layer) or "ocr"
    lines: list[TextLine] = field(default_factory=list, repr=False)  # the sheet's text, reused to find rooms

    @property
    def names(self) -> list[str]:
        return [e.name for e in self.entries]


def extract_legend(pdf: bytes) -> Legend:
    """Blocking (rendering, OCR, OpenCV): call it with `await asyncio.to_thread(extract_legend, pdf)`."""
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    page = doc[0]
    ink = _ink_mask(page)
    lines = _text_layer_lines(page)
    legend = _find(page, ink, lines, "text")
    if not legend.entries:
        lines = _ocr_lines(page)
        legend = _find(page, ink, lines, "ocr")
    legend.lines = lines
    return legend


# ── words ────────────────────────────────────────────────────────────────────────────────────────────────────────────


def _text_layer_lines(page: pymupdf.Page) -> list[TextLine]:
    lines: dict[tuple[int, int], list] = {}
    for x0, y0, x1, y1, word, block, line, _ in page.get_text("words"):
        lines.setdefault((block, line), []).append((x0, y0, x1, y1, word))
    out = []
    for words in lines.values():
        words.sort()
        text = " ".join(w[4] for w in words)
        box = (min(w[0] for w in words), min(w[1] for w in words), max(w[2] for w in words), max(w[3] for w in words))
        out.append(TextLine(text, box))
    return out


def _ocr_lines(page: pymupdf.Page, clip: Box | None = None, zoom: float = RENDER_ZOOM) -> list[TextLine]:
    from ocrmac import ocrmac  # macOS Vision; imported here so other platforms can still use the text-layer path
    from PIL import Image

    rect = pymupdf.Rect(clip) & page.rect if clip else page.rect
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=rect)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    found = ocrmac.OCR(image, recognition_level="accurate", language_preference=["en-US"]).recognize()
    x0, y0, w, h = rect.x0, rect.y0, rect.width, rect.height
    # Vision boxes are normalized with the origin at the bottom left
    return [
        TextLine(text.strip(), (x0 + x * w, y0 + (1 - y - bh) * h, x0 + (x + bw) * w, y0 + (1 - y) * h))
        for text, _, (x, y, bw, bh) in found
    ]


# ── layout ───────────────────────────────────────────────────────────────────────────────────────────────────────────


def _ink_mask(page: pymupdf.Page) -> np.ndarray:
    """Visible ink only: rendering honours switched-off layers, as a person opening the file would see it."""
    pix = page.get_pixmap(matrix=pymupdf.Matrix(RENDER_ZOOM, RENDER_ZOOM), colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    return (gray < INK).astype(np.uint8)


def _columns(lines: list[TextLine]) -> list[list[TextLine]]:
    """Runs of name-like lines with aligned left edges and even spacing."""
    names = [
        t for t in lines if NAME.match(t.text) and len(t.text.split()) <= 3 and sum(c.isalpha() for c in t.text) >= 2
    ]
    names.sort(key=lambda t: t.box[0])
    clusters: list[list[TextLine]] = []
    for t in names:
        for c in clusters:
            if abs(c[0].box[0] - t.box[0]) <= max(4.0, 0.5 * t.height):
                c.append(t)
                break
        else:
            clusters.append([t])

    runs = []
    for cluster in clusters:
        cluster.sort(key=lambda t: t.box[1])
        run = [cluster[0]]
        for prev, t in itertools.pairwise(cluster):
            gap = t.box[1] - prev.box[1]
            if 1.2 * prev.height <= gap <= 6 * max(prev.height, t.height):
                run.append(t)
            else:
                runs.append(run)
                run = [t]
        runs.append(run)

    even = []
    for run in runs:
        if len(run) < 2:
            continue
        gaps = [b.box[1] - a.box[1] for a, b in itertools.pairwise(run)]
        if max(gaps) <= 1.8 * min(gaps):
            even.append(run)
    return even


def _glyph_box(ink: np.ndarray, line: TextLine, pitch: float, others: list[TextLine]) -> Box | None:
    """The symbol left of a name: ink in that row's band, minus table rules and dashes."""
    z = RENDER_ZOOM
    cy = (line.box[1] + line.box[3]) / 2
    x0, x1 = max(0.0, line.box[0] - 3.5 * pitch), line.box[0] - 1.0
    y0, y1 = max(0.0, cy - pitch / 2), cy + pitch / 2
    px0, px1, py0, py1 = int(x0 * z), int(x1 * z), int(y0 * z), int(y1 * z)
    cell = ink[py0:py1, px0:px1]
    if cell.size == 0:
        return None
    _count, _, stats, _ = cv2.connectedComponentsWithStats(cell, connectivity=8)
    bw, bh = cell.shape[1], cell.shape[0]
    keep = []
    for x, y, w, h, area in stats[1:]:
        thin = min(w, h) <= 3 and max(w, h) >= 3 * min(w, h)  # rules, dashes, borders
        spans = w >= 0.9 * bw or h >= 0.95 * bh
        if area < 4 or thin or spans:
            continue
        keep.append((x, y, x + w, y + h))
    if not keep:
        return None
    # the symbol is the ink closest to the name: drop anything separated from it by a wide empty gap
    keep.sort(key=lambda b: -b[2])
    group = [keep[0]]
    for b in keep[1:]:
        if min(g[0] for g in group) - b[2] <= 0.4 * pitch * z:
            group.append(b)
    gx0, gy0 = min(b[0] for b in group), min(b[1] for b in group)
    gx1, gy1 = max(b[2] for b in group), max(b[3] for b in group)
    box = ((px0 + gx0) / z, (py0 + gy0) / z, (px0 + gx1) / z, (py0 + gy1) / z)
    # a "symbol" that is really another text line (title-block labels, notes) does not count
    if any(_overlap(box, o.box) > 0.6 * _area(box) for o in others if o is not line and not _short_tag(o)):
        return None
    return box


def _find(page: pymupdf.Page, ink: np.ndarray, lines: list[TextLine], source: str) -> Legend:
    entries: list[LegendEntry] = []
    regions: list[Box] = []
    for run in _columns(lines):
        pitch = median(b.box[1] - a.box[1] for a, b in itertools.pairwise(run))
        # title blocks look like legends (labels in a column, ink to their left) but have values to the right
        boxes = [None if _text_right(t, lines, pitch) else _glyph_box(ink, t, pitch, lines) for t in run]
        if sum(b is not None for b in boxes) < max(MIN_ROWS, 0.75 * len(run)):
            continue
        found = [(t, b) for t, b in zip(run, boxes, strict=True) if b is not None]
        regions.append(_union([b for _, b in found] + [t.box for t, _ in found]))
        for t, b in found:
            tags = [o.text for o in lines if _short_tag(o) and _overlap(_pad(b, 2), o.box) > 0.5 * _area(o.box)]
            entries.append(LegendEntry(t.text, t.box, b, _crop(page, b), tags, _paths(page, b)))
    return Legend(entries, regions, source)


def _text_right(line: TextLine, lines: list[TextLine], pitch: float) -> bool:
    cy = (line.box[1] + line.box[3]) / 2
    reach = line.box[2] + 4 * pitch
    return any(o is not line and line.box[2] < o.box[0] < reach and o.box[1] < cy < o.box[3] for o in lines)


# ── helpers ──────────────────────────────────────────────────────────────────────────────────────────────────────────


def _short_tag(t: TextLine) -> bool:
    return len(t.text) <= 3 and t.text.isalnum()


def _crop(page: pymupdf.Page, box: Box) -> np.ndarray:
    clip = pymupdf.Rect(_pad(box, 1.5))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(GLYPH_ZOOM, GLYPH_ZOOM), clip=clip, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


def _paths(page: pymupdf.Page, box: Box) -> list[dict[str, Any]]:
    area = pymupdf.Rect(_pad(box, 1.0))
    return [d for d in page.get_drawings() if area.contains(d["rect"])]


def _pad(b: Box, d: float) -> Box:
    return (b[0] - d, b[1] - d, b[2] + d, b[3] + d)


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _overlap(a: Box, b: Box) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _union(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
