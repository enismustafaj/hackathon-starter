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
    png = page.get_pixmap(matrix=pymupdf.Matrix(VIEW_ZOOM, VIEW_ZOOM)).tobytes("png")

    sheet = detail.get("sheet")
    if sheet is None:  # vector path: rooms weren't needed to count, find them now for the view
        from client.chunks import chunk

        sheet = chunk(pdf, legend)
    plan = sheet.plan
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
        "type_confidence": type_conf,
        "rooms": rooms,
        "scope": scope,
        "symbols": symbols,
        "edges": graph_edges,
    }
