"""Counts legend symbols on a vector drawing by comparing the page's line work with each legend symbol's line work.

    counts = count_vector(pdf_bytes, extract_legend(pdf_bytes))   # None when the page has no usable vector drawings

How it works, without any model:

1. Templates: each legend entry's vector paths, sampled into points. A piece that sits on its own and touches the
   symbol of the row above (the stem of `socket-wp`, cut off by the row box) is moved to that row.
2. Candidates: the page's drawings outside the legend, in drawing order. CAD exports write one symbol after another,
   so a run of consecutive, touching, symbol-sized drawings is one candidate. Dashed line work (demolished) is
   dropped first, and so is anything on a switched-off layer (MuPDF leaves hidden optional content out).
3. Matching: candidate and template are centred on their centroid and scaled to unit RMS radius, then compared at 72
   rotations (5° apart, coarse then fine), mirrored and not, and the best two refined by ICP: the share of template points with a candidate point nearby (recall) and the share of
   candidate points with a template point nearby (precision). Filled and stroked points only match their own kind,
   so a solid column does not pass for an outlined call-point. The best F-score wins; a symbol that contains another
   one (double socket around a socket) wins because the smaller one loses precision.
4. Text beside a match: a tag such as `WP` turns a socket into `socket-wp`, a multiplier such as `3x` counts three.
"""

import itertools
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pymupdf

from client.legend import Box, Legend, LegendEntry

MIN_DRAWINGS = 20  # fewer vector drawings than this: a scanned or picture-only sheet
N_POINTS = 64  # points per shape after resampling
ANGLES = 72  # rotations tried (5° apart), each also mirrored
FINE = 3  # the coarse pass tries every FINE-th rotation
COARSE_TOL = 0.25
TOL = 0.16  # match radius, in units of the shape's RMS radius
ACCEPT = 0.89  # minimum F-score for a match
TWIN = 0.92  # two templates this alike are the same shape (socket and socket-wp): text tells them apart
SCALE_BAND = (3.0, 4.0)  # a match may be this much smaller / larger than the sheet's median symbol scale
MULTIPLIER = re.compile(r"^(\d{1,2})\s*[x×]$", re.IGNORECASE)

type Shape = tuple[np.ndarray, np.ndarray]  # points (n, 2), filled flags (n,)


@dataclass
class Template:
    entry: LegendEntry
    points: np.ndarray  # normalized (centroid 0, RMS radius 1)
    filled: np.ndarray
    size: float  # largest side of its box, PDF points
    stack: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 2)))  # rotated and mirrored copies of points


@dataclass
class Candidate:
    drawings: list[dict[str, Any]]
    box: Box


@dataclass
class Match:
    template: Template
    box: Box
    score: float
    entry: LegendEntry | None = None  # final entry after tags
    layer: str | None = None  # optional-content layer most of its drawings are on
    multiplier: int = 1


def count_vector(pdf: bytes, legend: Legend, matches_out: list[Match] | None = None) -> dict[str, int] | None:
    """`matches_out`: if given, gets every accepted match (symbol, box, score), e.g. for the live view."""
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    page = doc[0]
    drawings = page.get_drawings()
    if len(drawings) < MIN_DRAWINGS or not legend.entries:
        return None
    templates = _templates(legend)
    if not templates:
        return None
    max_size = max(t.size for t in templates)
    regions = [_pad(r, 2.0) for r in legend.regions]
    plan = [d for d in drawings if _usable(d, regions, 4 * max_size)]
    candidates = _candidates(plan, 2.5 * max_size)
    twins = _twins(templates)

    matches = []
    for c in candidates:
        # white-filled paths mask a wall for a door or window: try the candidate with and without them
        variants = [c.drawings]
        if any(_white(d.get("fill")) for d in c.drawings):
            variants.append([d for d in c.drawings if not _white(d.get("fill"))])
        found = [b for ds in variants if (shape := _shape(ds)) is not None and (b := _best(shape, templates))]
        if found:
            t, f = max(found, key=lambda b: b[1])
            matches.append(Match(t, c.box, f, layer=_layer(c.drawings)))

    if not matches and page.get_images():
        return None  # line work for the frame and legend only, the plan itself is a picture
    matches = _consistent_scale(matches)
    _apply_text(page, matches, twins, regions)
    counts = {e.name: 0 for e in legend.entries}
    for m in matches:
        assert m.entry is not None
        counts[m.entry.name] += m.multiplier
    if matches_out is not None:
        matches_out.extend(matches)
    return counts


# ── templates ────────────────────────────────────────────────────────────────────────────────────────────────────────


def _templates(legend: Legend) -> list[Template]:
    """One template per entry, after moving stray pieces to the row whose symbol they touch."""
    parts: dict[int, list[dict[str, Any]]] = {}
    for i, e in enumerate(legend.entries):
        parts[i] = [d for d in e.paths if not _dashed(d)]
    # split each entry's paths into touching clusters; a minor cluster that touches another entry's main body moves
    clusters = {i: _clusters(ps) for i, ps in parts.items()}
    mains = {i: max(cs, key=_ink_length) for i, cs in clusters.items() if cs}
    final: dict[int, list[dict[str, Any]]] = {i: list(m) for i, m in mains.items()}
    for i, cs in clusters.items():
        for c in cs:
            if i in mains and c is mains[i]:
                continue
            box = _union([_rect(d) for d in c])
            home = i
            own_gap = _gap(box, _union([_rect(d) for d in mains[i]])) if i in mains else math.inf
            if own_gap > 1.5:
                for j, m in mains.items():
                    if j != i and _gap(box, _union([_rect(d) for d in m])) <= 1.0:
                        home = j
                        break
            final.setdefault(home, []).extend(c)

    out = []
    for i, ds in final.items():
        shape = _shape(ds)
        if shape is None:
            continue
        pts, filled = shape
        box = _union([_rect(d) for d in ds])
        t = Template(legend.entries[i], pts, filled, max(box[2] - box[0], box[3] - box[1]))
        t.stack = np.stack(_variants(pts))
        out.append(t)
    return out


def _twins(templates: list[Template]) -> dict[int, list[Template]]:
    """Templates of (almost) the same shape, keyed by id(template); a tag in the text decides between them."""
    out: dict[int, list[Template]] = {}
    for t in templates:
        out[id(t)] = [u for u in templates if u is t or _score((u.points, u.filled), t)[0] >= TWIN]
    return out


# ── candidates on the plan ───────────────────────────────────────────────────────────────────────────────────────────


def _usable(d: dict[str, Any], regions: list[Box], max_side: float) -> bool:
    r = _rect(d)
    if max(r[2] - r[0], r[3] - r[1]) > max_side:
        return False
    if _dashed(d):  # demolished, hidden lines, boundaries: never a counted symbol
        return False
    if d.get("type") == "f" and _white(d.get("fill")):
        return False
    cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
    return not any(g[0] <= cx <= g[2] and g[1] <= cy <= g[3] for g in regions)


def _candidates(drawings: list[dict[str, Any]], max_side: float) -> list[Candidate]:
    """Runs of consecutive drawings that touch each other and stay symbol-sized."""
    out: list[Candidate] = []
    cur: list[dict[str, Any]] = []
    box: Box | None = None
    last_seq = -10
    for d in sorted(drawings, key=lambda d: d.get("seqno", 0)):
        r = _rect(d)
        seq = d.get("seqno", 0)
        if box is not None and cur:
            side = max(box[2] - box[0], box[3] - box[1])
            u = _union([box, r])
            joins = (
                seq - last_seq <= 3
                and _gap(box, r) <= max(1.5, 0.35 * side)
                and max(u[2] - u[0], u[3] - u[1]) <= max_side
            )
            if joins:
                cur.append(d)
                box = u
                last_seq = seq
                continue
            out.append(Candidate(cur, box))
        cur, box, last_seq = [d], r, seq
    if cur and box is not None:
        out.append(Candidate(cur, box))
    return out


# ── shapes and matching ──────────────────────────────────────────────────────────────────────────────────────────────


def _shape(drawings: list[dict[str, Any]]) -> Shape | None:
    """Points along all line work, resampled to N_POINTS, centred and scaled to unit RMS radius."""
    segs: list[tuple[np.ndarray, bool]] = []
    for d in drawings:
        filled = "f" in d.get("type", "") and d.get("fill") is not None and not _white(d.get("fill"))
        for poly in _polylines(d):
            segs.append((poly, filled))
    if not segs:
        return None
    pts_list, flags = [], []
    total = sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p, _ in segs)
    if total <= 1e-6:
        return None
    step = total / (N_POINTS * 2)
    for poly, filled in segs:
        for a, b in itertools.pairwise(poly):
            n = max(1, math.ceil(float(np.linalg.norm(b - a)) / step))
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            pts_list.append(a + (b - a) * t)
            flags.extend([filled] * n)
    pts = np.concatenate(pts_list)
    fl = np.array(flags, dtype=bool)
    if len(pts) > N_POINTS:
        idx = np.linspace(0, len(pts) - 1, N_POINTS).astype(int)
        pts, fl = pts[idx], fl[idx]
    pts = pts - pts.mean(axis=0)
    rms = float(np.sqrt((pts**2).sum(axis=1).mean()))
    if rms <= 1e-6:
        return None
    return pts / rms, fl


def _polylines(d: dict[str, Any]) -> list[np.ndarray]:
    out = []
    for item in d["items"]:
        kind = item[0]
        if kind == "l":
            out.append(np.array([[item[1].x, item[1].y], [item[2].x, item[2].y]]))
        elif kind == "c":
            p = np.array([[q.x, q.y] for q in item[1:5]])
            t = np.linspace(0, 1, 9)[:, None]
            out.append((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3])
        elif kind == "re":
            r = item[1]
            out.append(np.array([[r.x0, r.y0], [r.x1, r.y0], [r.x1, r.y1], [r.x0, r.y1], [r.x0, r.y0]]))
        elif kind == "qu":
            q = item[1]
            out.append(np.array([[p.x, p.y] for p in (q.ul, q.ur, q.lr, q.ll, q.ul)]))
    return out


def _variants(pts: np.ndarray) -> list[np.ndarray]:
    out = []
    for mirror in (False, True):
        base = pts * np.array([-1.0, 1.0]) if mirror else pts
        for k in range(ANGLES):
            a = 2 * math.pi * k / ANGLES
            rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            out.append(base @ rot.T)
    return out


def _coarse(shape: Shape, t: Template) -> tuple[float, np.ndarray]:
    """Best F-score over every FINE-th rotation at a loose radius, and the rotations worth refining."""
    coarse = np.arange(0, len(t.stack), FINE)
    f, _, _ = _fscores(shape, t, coarse, COARSE_TOL)
    return float(f.max()), coarse[np.argsort(f)[-2:]]


def _score(shape: Shape, t: Template, starts: np.ndarray | None = None) -> tuple[float, float, float]:
    """Best (F-score, recall, precision): the best coarse rotations, each refined by ICP."""
    if starts is None:
        top, starts = _coarse(shape, t)
        if top < 0.4:
            return 0.0, 0.0, 0.0
    half = ANGLES
    near = sorted({(k // half) * half + (k % half + o) % half for k in starts for o in range(1 - FINE, FINE)})
    idx = np.array(near)
    f, r, p = _fscores(shape, t, idx, TOL)
    best = (float(f.max()), float(r[f.argmax()]), float(p[f.argmax()]))
    if best[0] < 0.55 or best[0] >= 0.99:  # hopeless, or nothing left to gain
        return best
    for k in idx[np.argsort(f)[-2:]]:
        v = _icp(shape, t.stack[k], t.filled)
        fk, rk, pk = _fscores(shape, Template(t.entry, v, t.filled, t.size, v[None]), np.array([0]), TOL)
        if fk[0] > best[0]:
            best = (float(fk[0]), float(rk[0]), float(pk[0]))
    return best


def _icp(shape: Shape, v: np.ndarray, vfilled: np.ndarray, steps: int = 4) -> np.ndarray:
    """Moves template points v onto the candidate by a similarity transform, matching nearest points both ways."""
    pts, filled = shape
    same = filled[:, None] == vfilled[None, :]
    for _ in range(steps):
        d2 = ((pts[:, None, :] - v[None, :, :]) ** 2).sum(axis=2)
        d2 = np.where(same, d2, np.inf)
        cut = (3 * TOL) ** 2
        j = d2.argmin(axis=0)  # template -> candidate
        ok_t = d2[j, np.arange(len(v))] <= cut
        i = d2.argmin(axis=1)  # candidate -> template
        ok_c = d2[np.arange(len(pts)), i] <= cut
        src = np.concatenate([v[ok_t], v[i[ok_c]]])
        dst = np.concatenate([pts[j[ok_t]], pts[ok_c]])
        if len(src) < 6:
            break
        v = _similarity(src, dst, v)
    return v


def _similarity(src: np.ndarray, dst: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Umeyama: the rotation, uniform scale and shift that best map src onto dst, applied to v (no reflection)."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - md
    cov = b.T @ a / len(src)
    u, sig, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    sfix = np.diag([1.0, d])
    rot = u @ sfix @ vt
    var = (a**2).sum() / len(src)
    scale = float((sig * np.diag(sfix)).sum() / var) if var > 1e-9 else 1.0
    scale = min(max(scale, 0.7), 1.4)
    return (v - ms) @ rot.T * scale + md


def _fscores(shape: Shape, t: Template, idx: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts, filled = shape
    v = t.stack[idx]  # (variants, m, 2)
    nv, m = v.shape[0], v.shape[1]
    flat = v.reshape(-1, 2)
    d2 = (pts**2).sum(axis=1)[:, None] + (flat**2).sum(axis=1)[None, :] - 2 * pts @ flat.T
    near = (d2 <= tol * tol).reshape(len(pts), nv, m) & (filled[:, None, None] == t.filled[None, None, :])
    precision = near.any(axis=2).mean(axis=0)
    recall = near.any(axis=0).mean(axis=1)
    f = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return f, recall, precision


def _best(shape: Shape, templates: list[Template]) -> tuple[Template, float] | None:
    coarse = [(t, *_coarse(shape, t)) for t in templates]
    coarse = sorted((c for c in coarse if c[1] >= 0.75), key=lambda c: -c[1])[:3]
    scored = [(t, _score(shape, t, starts)[0]) for t, _, starts in coarse]
    if not scored:
        return None
    t, f = max(scored, key=lambda s: s[1])
    return (t, f) if f >= ACCEPT else None


def _consistent_scale(matches: list[Match]) -> list[Match]:
    """Drops matches far larger or smaller than the rest: a whole room outline that happens to look like a symbol.

    Symbols on one sheet share roughly one scale against their legend; doors and windows vary with the opening,
    so the band is wide.
    """
    scales = [_side(m.box) / m.template.size for m in matches if m.score >= 0.95]
    if len(scales) < 3:
        return matches
    mid = float(np.median(scales))
    lo, hi = mid / SCALE_BAND[0], mid * SCALE_BAND[1]
    return [m for m in matches if lo <= _side(m.box) / m.template.size <= hi]


def _side(b: Box) -> float:
    return max(b[2] - b[0], b[3] - b[1])


# ── text beside a match ──────────────────────────────────────────────────────────────────────────────────────────────


def _apply_text(page: pymupdf.Page, matches: list[Match], twins: dict[int, list[Template]], regions: list[Box]):
    spans = [(tuple(s["bbox"]), s.get("layer")) for s in page.get_texttrace()]
    words = [(text, box, _text_layer(spans, box)) for text, box in _words(page) if not _in_any(box, regions)]
    tags = {tag.lower() for m in matches for u in twins[id(m.template)] for tag in u.entry.tags}

    def nearest(box: Box, layer: str | None) -> Match | None:
        """The closest match within reach; one on the label's own layer goes first (labels sit with their symbol)."""
        best, key = None, (True, math.inf)
        for m in matches:
            side = max(m.box[2] - m.box[0], m.box[3] - m.box[1])
            g = _gap(m.box, box)
            if g > 3.0 * side:
                continue
            k = (layer is None or m.layer != layer, g if g <= 1.2 * side else math.inf)
            if k[1] == math.inf and k[0]:
                continue
            if k < key:
                best, key = m, k
        return best

    tagged: dict[int, str] = {}
    for text, box, layer in words:
        if text.lower() in tags:
            m = nearest(box, layer)
            if m is not None:
                tagged[id(m)] = text.lower()
        elif (mm := MULTIPLIER.match(text)) and (m := nearest(box, layer)) is not None:
            m.multiplier = max(1, int(mm.group(1)))

    for m in matches:
        group = twins[id(m.template)]
        tag = tagged.get(id(m))
        with_tag = [u for u in group if tag and tag in (x.lower() for x in u.entry.tags)]
        plain = [u for u in group if not u.entry.tags]
        if with_tag:
            m.entry = with_tag[0].entry
        elif plain and m.template.entry.tags:
            m.entry = plain[0].entry
        else:
            m.entry = m.template.entry


def _words(page: pymupdf.Page) -> list[tuple[str, Box]]:
    return [(w[4].strip(), (w[0], w[1], w[2], w[3])) for w in page.get_text("words")]


def _text_layer(spans: list[tuple[Any, Any]], box: Box) -> str | None:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for b, layer in spans:
        if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
            return layer or None
    return None


def _layer(drawings: list[dict[str, Any]]) -> str | None:
    layers = [d.get("layer") for d in drawings if d.get("layer")]
    return max(set(layers), key=layers.count) if layers else None


def _in_any(box: Box, regions: list[Box]) -> bool:
    return any(_overlap(box, g) > 0 for g in regions)


# ── geometry helpers ─────────────────────────────────────────────────────────────────────────────────────────────────


def _clusters(drawings: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    for d in drawings:
        r = _rect(d)
        hit = [g for g in groups if any(_gap(_rect(o), r) <= 1.0 for o in g)]
        merged = [d]
        for g in hit:
            merged.extend(g)
            groups.remove(g)
        groups.append(merged)
    return groups


def _ink_length(drawings: list[dict[str, Any]]) -> float:
    return sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for d in drawings for p in _polylines(d))


def _dashed(d: dict[str, Any]) -> bool:
    dashes = d.get("dashes")
    if not dashes:
        return False
    inner = dashes.strip().split("]")[0].strip("[ ")
    return bool(inner)


def _white(color: Any) -> bool:
    return color is not None and all(c >= 0.95 for c in color)


def _rect(d: dict[str, Any]) -> Box:
    r = d["rect"]
    return (r.x0, r.y0, r.x1, r.y1)


def _gap(a: Box, b: Box) -> float:
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def _pad(b: Box, d: float) -> Box:
    return (b[0] - d, b[1] - d, b[2] + d, b[3] + d)


def _overlap(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def _union(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
