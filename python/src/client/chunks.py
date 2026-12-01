"""Room-sized pictures of a drawing, for counting symbols with a vision model.

Each room is rendered on its own, with everything outside it faded to a light ghost: the model still sees the wall
and the door it is looking at, but only counts what is inside. Rooms outside a "SCOPE" frame are left out. The legend
is cropped once per sheet, so the model can compare against the real symbols.

    sheet = chunk(pdf, legend)
    sheet.legend_png                    # bytes
    for room, png in sheet.rooms: ...   # Room (number, name, box) and its PNG bytes

Black and white PNG, not JPEG: line drawings are mostly white with thin strokes, which PNG keeps sharp and small and JPEG smears. The
long side stays under ~1500 px, about where vision models start downscaling anyway, so bigger costs tokens for nothing.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf

from client.legend import Legend, _ocr_lines, _text_layer_lines
from client.rooms import ZOOM, FloorPlan, Room, find_rooms

MAX_SIDE_PX = 1500
MAX_ZOOM = 5.0
PAD_PT = 8.0
GHOST = 0.18  # how much of the ink outside the room stays visible


@dataclass
class Sheet:
    plan: FloorPlan
    legend_png: bytes
    rooms: list[tuple[Room, bytes]]


def chunk(pdf: bytes, legend: Legend) -> Sheet:
    page = pymupdf.open(stream=pdf, filetype="pdf")[0]
    lines = legend.lines or (_text_layer_lines(page) if legend.source == "text" else _ocr_lines(page))
    plan = find_rooms(pdf, lines, legend.regions, ocr=legend.source == "ocr")
    plan.scope = None  # team decision 2026-12-01: the SCOPE frame is a trap, count every room
    rooms = []
    for room in plan.rooms:
        cx, cy = (room.box[0] + room.box[2]) / 2, (room.box[1] + room.box[3]) / 2
        if plan.in_scope(cx, cy):
            rooms.append((room, _room_png(page, plan, room)))
    return Sheet(plan, _legend_png(page, legend), rooms)


def _zoom_for(w_pt: float, h_pt: float) -> float:
    return min(MAX_ZOOM, MAX_SIDE_PX / max(w_pt, h_pt, 1.0))


def _room_png(page: pymupdf.Page, plan: FloorPlan, room: Room, scope: bool = True) -> bytes:
    x0, y0, x1, y1 = room.box
    clip = pymupdf.Rect(x0 - PAD_PT, y0 - PAD_PT, x1 + PAD_PT, y1 + PAD_PT) & page.rect
    zoom = _zoom_for(clip.width, clip.height)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
    # the room's own area (grown over its walls) at this crop's resolution
    lx0, ly0 = int(clip.x0 * ZOOM), int(clip.y0 * ZOOM)
    lx1, ly1 = int(clip.x1 * ZOOM), int(clip.y1 * ZOOM)
    mine = plan.labels[ly0:ly1, lx0:lx1] == room.id
    if scope and plan.scope is not None:  # part of a room outside the scope frame doesn't count either
        mine &= plan.scope[ly0:ly1, lx0:lx1] > 0
    mine = mine.astype(np.uint8)
    mine = cv2.resize(mine, (pix.width, pix.height), interpolation=cv2.INTER_NEAREST).astype(bool)
    faded = (255 - (255 - img.astype(np.float32)) * GHOST).astype(np.uint8)
    img[~mine] = faded[~mine]
    # black and white: half the bytes of colour, same tokens, same accuracy on the training sheets
    ok, png = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    assert ok
    return png.tobytes()


def _legend_png(page: pymupdf.Page, legend: Legend) -> bytes:
    if not legend.regions:
        return b""
    x0 = min(r[0] for r in legend.regions) - 4
    y0 = min(r[1] for r in legend.regions) - 4
    x1 = max(r[2] for r in legend.regions) + 4
    y1 = max(r[3] for r in legend.regions) + 4
    clip = pymupdf.Rect(x0, y0, x1, y1) & page.rect
    zoom = _zoom_for(clip.width, clip.height)
    return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, colorspace=pymupdf.csGRAY).tobytes("png")
