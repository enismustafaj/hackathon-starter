"""Live view: the last drawings the client answered, with rooms, scope, found symbols and a knowledge graph on top.

solve() calls `record(...)` after it has its counts; everything here runs in a background thread, after the answer,
so the live view never slows an answer down. main.py serves the page at /live and the data at /live/state.

Graph: drawing -> rooms -> symbol types, edges weighted by count. Confidence:
- vector matches: the shape-match score (0.89 is the acceptance threshold, 1.0 a perfect overlay)
- vision counts: the model's own 0..1 estimate per room and symbol type
"""

import base64
import threading
import time
from collections import deque
from typing import Any

import pymupdf

from client.legend import Legend

VIEW_ZOOM = 1.3
_history: deque[dict[str, Any]] = deque(maxlen=12)
_lock = threading.Lock()
_crops: dict[tuple[str, str], tuple[bytes, tuple[float, float, float, float], bytes, list[str]]] = {}

BOX_PROMPT = """Image 1 is a construction drawing's legend, image 2 one room of the plan (anything outside the room is
faded). Find every symbol in the room that matches a legend row (a symbol on the room's own wall counts; dashed or
struck-through symbols do not; "3x" beside a symbol is still one box).
Legend names: {names}
Answer with only a JSON array: [{{"name": legend name, "box": [x0, y0, x1, y1]}}], box as fractions 0..1 of image 2's
width and height, tight around the symbol."""


def record(
    request_id: str | None, pdf: bytes, legend: Legend, counts: dict[str, int], seconds: float, **detail
) -> None:
    threading.Thread(
        target=_build,
        args=(request_id or f"local-{time.strftime('%H%M%S')}", pdf, legend, counts, seconds, detail),
        daemon=True,
    ).start()


def state() -> dict[str, Any]:
    with _lock:
        return {"drawings": list(_history)}


def _build(request_id: str, pdf: bytes, legend: Legend, counts: dict[str, int], seconds: float, detail: dict) -> None:
    try:
        snapshot = _snapshot(request_id, pdf, legend, counts, seconds, detail)
    except Exception as error:  # noqa: BLE001 — the live view must never take the client down
        snapshot = {"id": request_id, "error": f"{type(error).__name__}: {error}", "counts": counts, "at": time.time()}
    with _lock:
        _history.appendleft(snapshot)


def _snapshot(
    request_id: str, pdf: bytes, legend: Legend, counts: dict[str, int], seconds: float, detail: dict
) -> dict:
    page = pymupdf.open(stream=pdf, filetype="pdf")[0]
    png = page.get_pixmap(matrix=pymupdf.Matrix(VIEW_ZOOM, VIEW_ZOOM), colorspace=pymupdf.csGRAY).tobytes("png")

    sheet = detail.get("sheet")
    if sheet is None:  # vector path: rooms weren't needed to count, find them now for the view
        from client.chunks import chunk

        sheet = chunk(pdf, legend)
    plan = sheet.plan
    if detail.get("source") == "vision":
        from client.chunks import PAD_PT

        for r, crop in sheet.rooms:
            x0, y0, x1, y1 = r.box
            c = pymupdf.Rect(x0 - PAD_PT, y0 - PAD_PT, x1 + PAD_PT, y1 + PAD_PT) & page.rect
            _crops[(request_id, r.number)] = (crop, (c.x0, c.y0, c.x1, c.y1), sheet.legend_png, legend.names)
        from client.chunks import _room_png

        inside = {r.number for r, _ in sheet.rooms}
        for r in plan.rooms:  # rooms outside the scope frame: rendered too, counted only for the view
            if r.number not in inside:
                x0, y0, x1, y1 = r.box
                c = pymupdf.Rect(x0 - PAD_PT, y0 - PAD_PT, x1 + PAD_PT, y1 + PAD_PT) & page.rect
                crop = _room_png(page, plan, r, scope=False)
                _crops[(request_id, r.number)] = (crop, (c.x0, c.y0, c.x1, c.y1), sheet.legend_png, legend.names)
    rooms = [
        {
            "number": r.number,
            "name": r.name,
            "box": r.box,
            "in_scope": plan.in_scope((r.box[0] + r.box[2]) / 2, (r.box[1] + r.box[3]) / 2),
        }
        for r in plan.rooms
    ]
    scope = None
    if plan.scope is not None:
        import numpy as np

        ys, xs = np.nonzero(plan.scope)
        z = 2.0
        scope = (float(xs.min()) / z, float(ys.min()) / z, float(xs.max()) / z, float(ys.max()) / z)

    symbols = []
    edges: dict[tuple[str, str], dict[str, Any]] = {}
    for m in detail.get("matches") or []:
        name = m.entry.name if m.entry else m.template.entry.name
        cx, cy = (m.box[0] + m.box[2]) / 2, (m.box[1] + m.box[3]) / 2
        room = plan.room_at(cx, cy)
        rn = room.number if room else "outside"
        symbols.append({"name": name, "box": m.box, "score": round(float(m.score), 3), "room": rn, "n": m.multiplier})
        e = edges.setdefault((rn, name), {"room": rn, "name": name, "count": 0, "scores": []})
        e["count"] += m.multiplier
        e["scores"].append(float(m.score))
    for rn, per in (detail.get("per_room") or {}).items():
        conf = (detail.get("confidence") or {}).get(rn, {})
        for name, n in per.items():
            if n:
                edges[(rn, name)] = {"room": rn, "name": name, "count": n, "scores": [float(conf.get(name, 0.5))]}

    graph_edges = []
    for e in edges.values():
        s = e.pop("scores")
        e["confidence"] = round(min(s), 3) if s else None
        e["mean_confidence"] = round(sum(s) / len(s), 3) if s else None
        graph_edges.append(e)
    type_conf: dict[str, float] = {}
    for e in graph_edges:
        if e["confidence"] is not None:
            type_conf[e["name"]] = min(type_conf.get(e["name"], 1.0), e["confidence"])

    return {
        "id": request_id,
        "at": time.time(),
        "seconds": round(seconds, 2),
        "source": detail.get("source", "?"),
        "model": detail.get("model"),
        "page": {"w": page.rect.width, "h": page.rect.height, "png": base64.b64encode(png).decode()},
        "legend": legend.names,
        "counts": counts,
        "timings": {k: round(v, 2) for k, v in (detail.get("timings") or {}).items()},
        "calls": [
            {"room": rn, "seconds": round(sec, 2), "tokens": (detail.get("call_tokens") or {}).get(rn)}
            for rn, sec in sorted((detail.get("call_seconds") or {}).items(), key=lambda x: -x[1])
        ],
        "type_confidence": type_conf,
        "rooms": rooms,
        "scope": scope,
        "symbols": symbols,
        "edges": graph_edges,
    }


async def boxes(request_id: str, room: str) -> list[dict[str, Any]]:
    """Where the symbols of one room are, on a vision sheet: one extra model call, only when someone asks in the view."""
    import json
    import re

    from client.counters.vision import _image
    from client.llm import anthropic

    with _lock:
        snap = next((d for d in _history if d.get("id") == request_id), None)
    if snap is None or (request_id, room) not in _crops:
        return []
    known = [s for s in snap["symbols"] if s["room"] == room]
    if known:
        return known
    crop, (cx0, cy0, cx1, cy1), legend_png, names = _crops[(request_id, room)]
    msg = await anthropic.messages.create(
        model=snap.get("model") or "claude-sonnet-5-5",
        max_tokens=3000,
        messages=[
            {
                "role": "user",
                "content": [
                    _image(legend_png),
                    _image(crop),
                    {"type": "text", "text": BOX_PROMPT.format(names=", ".join(names))},
                ],
            }
        ],
    )
    text = "".join(b.text for b in msg.content if b.type == "text")
    m = re.search(r"\[.*\]", text, re.DOTALL)
    try:
        raw = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        raw = []
    lower = {n.lower(): n for n in names}
    out = []
    for item in raw:
        try:
            name = lower[str(item["name"]).lower()]
            fx0, fy0, fx1, fy1 = (float(v) for v in item["box"])
        except (KeyError, TypeError, ValueError):
            continue
        w, h = cx1 - cx0, cy1 - cy0
        box = (cx0 + fx0 * w, cy0 + fy0 * h, cx0 + fx1 * w, cy0 + fy1 * h)
        out.append({"name": name, "box": box, "score": None, "room": room, "n": 1, "approx": True})
    with _lock:
        snap["symbols"] = [s for s in snap["symbols"] if s["room"] != room] + out
    return out


async def outside(request_id: str) -> dict[str, dict[str, Any]]:
    """Counts for the rooms outside the scope frame, for the view only: the answer keeps to the frame, as the rules say."""
    import asyncio

    from client.counters.vision import PROMPT, _image, _parse
    from client.llm import anthropic

    with _lock:
        snap = next((d for d in _history if d.get("id") == request_id), None)
    if snap is None:
        return {}
    if "outside" in snap:
        return snap["outside"]
    todo = [r["number"] for r in snap["rooms"] if r.get("in_scope") is False and (request_id, r["number"]) in _crops]

    async def one(rn: str) -> tuple[str, dict[str, Any]]:
        crop, _, legend_png, names = _crops[(request_id, rn)]
        msg = await anthropic.messages.create(
            model=snap.get("model") or "claude-sonnet-5-5",
            max_tokens=2000,
            messages=[
                {
                    "role": "user",
                    "content": [
                        _image(legend_png),
                        _image(crop),
                        {"type": "text", "text": PROMPT.format(names=", ".join(names))},
                    ],
                }
            ],
        )
        counts, conf = _parse("".join(b.text for b in msg.content if b.type == "text"), names)
        return rn, {"counts": counts, "confidence": conf}

    result = dict(await asyncio.gather(*(one(rn) for rn in todo)))
    with _lock:
        snap["outside"] = result
    return result
