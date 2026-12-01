"""Cuts a floor plan into rooms, and finds the scope boundary when the sheet has one.

Rooms are the closed spaces between walls. Walls are the thick strokes on the sheet. Doors and windows are gaps in
them, so the gaps are bridged along the wall's own direction before the spaces are filled in. Each room gets the
label printed inside it ("0.03 Office", "1.02 Office 2"), from the text layer or OCR.

    plan = find_rooms(pdf, lines)              # lines: client.legend text lines (text layer or OCR)
    plan.room_at(x, y)                         # Room or None, x/y in PDF points; symbols on walls get the nearest room
    plan.in_scope(x, y)                        # False outside a "SCOPE" boundary; True when the sheet has none
    room.box, room.crop(page)                  # for chunked model checks

`room_at` also answers for points on a wall or just outside a room (a socket on the wall, a light by the door):
they belong to the nearest room, as long as it is within a wall's thickness or two.
"""

import re
from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf

from client.legend import Box, TextLine

ZOOM = 2.0  # same render scale as legend.py
WALL_GRAY = 200  # darker than paper and pale room tints (> 225); wall fills and hatch lines are darker
ROOM_NUMBER = re.compile(r"^\d{1,2}\.\d{2}$")


@dataclass
class Room:
    id: int
    number: str  # "0.03", or "" when no label was found inside
    name: str  # "Office"
    box: Box  # PDF points
    area_pt2: float

    def crop(self, page: pymupdf.Page, zoom: float = 3.0, pad: float = 6.0) -> pymupdf.Pixmap:
        x0, y0, x1, y1 = self.box
        return page.get_pixmap(
            matrix=pymupdf.Matrix(zoom, zoom), clip=pymupdf.Rect(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        )


@dataclass
class FloorPlan:
    rooms: list[Room]
    labels: np.ndarray  # int32 image at ZOOM: 0 = no room, i = rooms[i - 1]; grown over walls into nearby space
    scope: np.ndarray | None  # uint8 image at ZOOM, 1 inside the scope boundary; None when the sheet has none
    walls: np.ndarray  # uint8 wall mask at ZOOM, for debugging and overlays

    def _px(self, x: float, y: float) -> tuple[int, int] | None:
        px, py = int(x * ZOOM), int(y * ZOOM)
        h, w = self.labels.shape
        return (px, py) if 0 <= px < w and 0 <= py < h else None

    def room_at(self, x: float, y: float) -> Room | None:
        p = self._px(x, y)
        if p is None:
            return None
        i = int(self.labels[p[1], p[0]])
        return self.rooms[i - 1] if i else None

    def in_scope(self, x: float, y: float) -> bool:
        if self.scope is None:
            return True
        p = self._px(x, y)
        return p is not None and bool(self.scope[p[1], p[0]])


def find_rooms(pdf: bytes, lines: list[TextLine], exclude: list[Box] | None = None, ocr: bool = False) -> FloorPlan:
    """`exclude`: boxes to ignore (legend regions); the title block and notes are dropped by size and shape.
    `ocr`: the lines came from OCR of the whole sheet (legend.source == "ocr"); room stamps are small, so the building
    is read again at a higher zoom."""
    page = pymupdf.open(stream=pdf, filetype="pdf")[0]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM), colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    ink = (gray < WALL_GRAY).astype(np.uint8)
    # text is the main source of fake walls (title block, notes, room stamps): erase it before looking for walls
    for x0, y0, x1, y1 in [*(exclude or []), *(t.box for t in lines)]:
        x0, y0, x1, y1 = x0 - 1, y0 - 1, x1 + 1, y1 + 1
        ink[int(y0 * ZOOM) : int(y1 * ZOOM) + 1, int(x0 * ZOOM) : int(x1 * ZOOM) + 1] = 0

    horiz, vert = _walls(ink)
    if ocr:
        lines = lines + _ocr_building(page, horiz | vert)
    labels, rooms, walls = _spaces(horiz, vert, lines)
    scope = _scope(gray, lines)
    return FloorPlan(rooms, labels, scope, walls)


# ── walls ────────────────────────────────────────────────────────────────────────────────────────────────────────────


def _walls(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Thick, long strokes. Thin lines (furniture, dimensions, symbols) and small solid blobs (columns) drop out."""
    h, w = ink.shape
    # hatched walls (outline + diagonal hatch) become solid; then a wall survives a 7px opening, a single line does not
    solid = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    thick = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((6, 6), np.uint8))
    # areas much thicker than any wall (decking, solid title bars, dense hatching of a terrace) are not walls
    big = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((40, 40), np.uint8))
    thick = np.minimum(thick, 1 - cv2.dilate(big, np.ones((5, 5), np.uint8)))
    # length: keep straight runs of at least ~25 pt, horizontally or vertically
    run = int(25 * ZOOM)
    horiz = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((1, run), np.uint8))
    vert = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((run, 1), np.uint8))
    # drop page frames and title-block rules: components spanning most of the sheet in one direction while thin
    for mask in (horiz, vert):
        n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            _x, _y, cw, ch, area = stats[i]
            filled = area / max(1, cw * ch)
            if (cw > 0.9 * w or ch > 0.9 * h) or (filled > 0.6 and min(cw, ch) > 40):  # frames / solid title bars
                mask[cc == i] = 0
    return horiz, vert


def _bridge(horiz: np.ndarray, vert: np.ndarray, gap_pt: float) -> np.ndarray:
    """Close doors and windows: join wall pieces along their own direction only. Closing the whole mask in both
    directions would also fill the space between two parallel walls closer than the gap (corridors, WCs)."""
    gap = int(gap_pt * ZOOM)
    return np.maximum(
        cv2.morphologyEx(horiz, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8)),
        cv2.morphologyEx(vert, cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8)),
    )


def _ocr_building(page: pymupdf.Page, walls: np.ndarray) -> list[TextLine]:
    """Vision downsamples big images, so stamps a few points high are lost in a whole-sheet OCR. Read just the
    building (the biggest cluster of walls) at 3x instead: about half a second."""
    from client.legend import _ocr_lines

    n, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(walls, np.ones((60, 60), np.uint8)), connectivity=8)
    if n < 2:
        return []
    x, y, w, h, _ = stats[1 + int(np.argmax(stats[1:, 4]))]
    return _ocr_lines(page, clip=(x / ZOOM, y / ZOOM, (x + w) / ZOOM, (y + h) / ZOOM), zoom=3.0)


# ── rooms ────────────────────────────────────────────────────────────────────────────────────────────────────────────


GAPS_PT = (40, 70, 110)  # door/window widths to bridge, smallest first: wide gaps only where a room needs them


def _spaces(horiz: np.ndarray, vert: np.ndarray, lines: list[TextLine]) -> tuple[np.ndarray, list[Room], np.ndarray]:
    """A room is an enclosed space holding exactly one room stamp. Each stamp takes the smallest bridging gap that
    closes its room, so a wide window in one room does not merge or swallow narrow rooms elsewhere."""
    h, w = horiz.shape
    min_area = (30 * ZOOM) ** 2  # smaller than ~1 m² at 1:100 is a wall pocket, not a room
    tags = _room_tags(lines)
    labels = np.zeros((h, w), np.int32)
    rooms: list[Room] = []
    walls = horiz | vert

    def claim(walls: np.ndarray) -> None:
        _n, cc, stats, _ = cv2.connectedComponentsWithStats((1 - walls).astype(np.uint8), connectivity=4)
        at = [int(cc[min(h - 1, int(t[2] * ZOOM)), min(w - 1, int(t[1] * ZOOM))]) for t in tags]
        for t, i in zip(tags, at, strict=True):
            if i == 0 or any(r.number == t[0][0] for r in rooms):
                continue
            x, y, cw, ch, area = stats[i]
            touches_edge = x == 0 or y == 0 or x + cw >= w or y + ch >= h
            if touches_edge or area < min_area or at.count(i) > 1:
                continue
            region = (cc == i) & (labels == 0)
            if not region.any():
                continue
            box = (x / ZOOM, y / ZOOM, (x + cw) / ZOOM, (y + ch) / ZOOM)
            rooms.append(Room(len(rooms) + 1, t[0][0], t[0][1], box, area / ZOOM**2))
            labels[region] = len(rooms)

    walls = horiz | vert
    for gap in GAPS_PT:
        walls = _bridge(horiz, vert, gap)
        claim(walls)
    # rooms open to the outside (an entrance hall without a drawn door, a corridor ending in a glass front): close
    # the building off along its outline, the convex hull of the walls around the rooms found so far
    if rooms and len(rooms) < len(tags):
        near = cv2.dilate((labels > 0).astype(np.uint8), np.ones((16, 16), np.uint8)) & walls
        pts = cv2.findNonZero(near)
        if pts is not None:
            outline = np.zeros_like(walls)
            cv2.fillConvexPoly(outline, cv2.convexHull(pts), 1)
            claim(walls | (1 - outline))

    # grow rooms over their walls and a little beyond, so wall-mounted symbols land in the room they serve
    if rooms:
        seeds = (labels == 0).astype(np.uint8)
        dist, nearest = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(labels)
        owner = np.zeros(int(nearest.max()) + 1, np.int32)
        owner[nearest[ys, xs]] = labels[ys, xs]
        reach = 14 * ZOOM  # ~ a wall's thickness plus a symbol's size
        grown = owner[nearest]
        labels = np.where((labels == 0) & (dist <= reach), grown, labels).astype(np.int32)
    return labels, rooms, walls


def _room_tags(lines: list[TextLine]) -> list[tuple[tuple[str, str], float, float]]:
    """Room stamps: a number like 0.03 with the room name right after it (same line, or the next text to its right)."""
    tags = []
    for t in lines:
        words = t.text.replace("|", " ").split()  # OCR reads the stamp's divider rule as "|"
        if not words or not ROOM_NUMBER.match(words[0]) or not words[0].startswith(("0", "1", "2", "-")):
            continue
        name = " ".join(words[1:])
        if not name:
            cy = (t.box[1] + t.box[3]) / 2
            right = [
                o for o in lines if o.box[0] >= t.box[2] - 1 and o.box[0] < t.box[2] + 40 and o.box[1] < cy < o.box[3]
            ]
            name = min(right, key=lambda o: o.box[0]).text.replace("|", " ").strip() if right else ""
        if not re.search(r"[A-Za-z]", name):  # a dimension like 5.00, not a room stamp
            continue
        cx, cy = (t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2
        tags.append(((words[0], name), cx, cy))
    best: dict[str, tuple[tuple[str, str], float, float]] = {}
    for t in tags:  # OCR passes can read the same stamp twice
        if t[0][0] not in best or len(t[0][1]) > len(best[t[0][0]][0][1]):
            best[t[0][0]] = t
    return list(best.values())


def _component_near(mask: np.ndarray, x: int, y: int, reach: int) -> tuple[int, int, int, int] | None:
    """Bounding box of the biggest component of `mask` that passes within `reach` px of (x, y)."""
    h, w = mask.shape
    window = np.zeros_like(mask)
    window[max(0, y - reach) : min(h, y + reach), max(0, x - reach) : min(w, x + reach)] = 1
    _n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    hits = set(np.unique(cc[(window > 0) & (mask > 0)]).tolist()) - {0}
    if not hits:
        return None
    best = max(hits, key=lambda i: stats[i][4])
    bx, by, bw, bh, _ = stats[best]
    return int(bx), int(by), int(bw), int(bh)


# ── scope ────────────────────────────────────────────────────────────────────────────────────────────────────────────


def _scope(gray: np.ndarray, lines: list[TextLine]) -> np.ndarray | None:
    """A heavy dashed frame labelled "SCOPE: ...": everything inside it counts, everything outside does not."""
    marks = [t for t in lines if re.match(r"^\s*scope\b", t.text, re.IGNORECASE)]
    if not marks:
        return None
    dark = (gray < 90).astype(np.uint8)  # the frame is drawn in near-black; walls on these sheets are lighter fills
    # join the dashes along each direction, then keep only long straight runs
    gap = int(12 * ZOOM)
    joined = np.maximum(
        cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8)),
        cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8)),
    )

    run = int(80 * ZOOM)
    horiz = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, run), np.uint8))
    vert = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((run, 1), np.uint8))
    # the label sits on or just above the frame's top-left corner: the top edge runs right from there, the left edge
    # down. Measured separately, so walls touching the frame can't cut the box short (or stretch it).
    mark = marks[0]
    mx, my = int(mark.box[0] * ZOOM), int(mark.box[3] * ZOOM)
    near = int(40 * ZOOM)
    top = _component_near(horiz, mx, my, near)
    left = _component_near(vert, mx, my, near)
    if top is None or left is None:
        return None
    x, y = min(top[0], left[0]), min(top[1], left[1])
    w, h = top[0] + top[2] - x, left[1] + left[3] - y
    scope = np.zeros(gray.shape, np.uint8)
    scope[y : y + h, x : x + w] = 1
    return scope
