"""Counts legend symbols with a vision model through the Langfuse gateway, one room at a time, all rooms at once.

The backup for when the local counters can't be trusted (picture-only sheets, odd symbols). Each call gets the sheet's
legend crop and one room crop (client.chunks), and answers with a count per legend name. Room calls run concurrently,
so a sheet takes about as long as its slowest room.

    counts, usage = await count_vision(pdf, legend, model="claude-haiku-5-5")
"""

import asyncio
import base64
import json
import re
import time
from dataclasses import dataclass, field

from anthropic.types import ImageBlockParam, MessageParam

from client.chunks import Sheet, chunk
from client.legend import Legend

PROMPT = """You count symbols on a construction drawing, one room at a time.
Image 1 is the sheet's legend: each row is a symbol and its name. Image 2 is one room. The room is drawn normally;
anything outside it is faded to a light ghost. Count only symbols in the room itself (one on its own wall counts).

Rules:
- Count only symbols that match a legend row. Furniture, plants, stars, column marks and text are not symbols.
- Similar symbols are different items (socket / double-socket / socket with a "WP" tag; switch / two-way-switch;
  light / emergency-light). Look closely.
- "3x" or "4x" beside a symbol means that many identical items there.
- Dashed or struck-through symbols are to be demolished: do not count them.

Legend names: {names}
Answer with only a compact JSON object: the legend names you found in the room with their counts (leave out any name
with count 0), plus "sure": how sure you are, 0.0-1.0, that every count is exactly right.
Example: {{"Socket": 2, "Light": 1, "sure": 0.9}}"""  # short answers: output tokens are most of a call's time


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    rooms: list[str] = field(default_factory=list)
    per_room: dict[str, dict[str, int]] = field(default_factory=dict)  # room number -> counts
    confidence: dict[str, dict[str, float]] = field(default_factory=dict)  # room number -> the model's own 0..1
    sheet: Sheet | None = None  # the rooms and crops, for the live view
    chunk_seconds: float = 0.0  # finding rooms and rendering their crops
    call_seconds: dict[str, float] = field(default_factory=dict)  # room number -> how long its model call took
    call_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)  # room number -> (input, output) tokens


def _image(png: bytes) -> ImageBlockParam:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png).decode()},
    }


def _parse(text: str, names: list[str]) -> tuple[dict[str, int], dict[str, float]]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        raw = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        raw = {}
    sure = raw.pop("sure", None) if isinstance(raw, dict) else None
    counts_raw = raw.get("counts", raw) if isinstance(raw.get("counts"), dict) else raw
    conf_raw = raw.get("confidence") if isinstance(raw.get("confidence"), dict) else {}
    if sure is not None and not conf_raw:  # one number for the whole room
        conf_raw = dict.fromkeys(names, sure)
    lower = {k.lower(): v for k, v in counts_raw.items()}
    conf_lower = {k.lower(): v for k, v in (conf_raw or {}).items()}
    counts, conf = {}, {}
    for n in names:
        try:
            counts[n] = max(0, int(lower.get(n.lower(), 0)))
        except (TypeError, ValueError):
            counts[n] = 0
        try:
            conf[n] = min(1.0, max(0.0, float(conf_lower.get(n.lower(), 0.5))))
        except (TypeError, ValueError):
            conf[n] = 0.5
    return counts, conf


async def count_vision(pdf: bytes, legend: Legend, model: str = "claude-haiku-5-5") -> tuple[dict[str, int], Usage]:
    from client.llm import anthropic  # imported here: importing it starts the gateway client

    started = time.perf_counter()
    sheet = await asyncio.to_thread(chunk, pdf, legend)
    names = legend.names
    prompt = PROMPT.format(names=", ".join(names))
    usage = Usage(chunk_seconds=time.perf_counter() - started)

    async def one(number: str, png: bytes) -> tuple[dict[str, int], dict[str, float]]:
        t0 = time.perf_counter()
        message: MessageParam = {
            "role": "user",
            "content": [_image(sheet.legend_png), _image(png), {"type": "text", "text": prompt}],
        }
        msg = await anthropic.messages.create(
            model=model,
            max_tokens=2000,
            messages=[message],
        )
        usage.calls += 1
        usage.input_tokens += msg.usage.input_tokens
        usage.output_tokens += msg.usage.output_tokens
        usage.call_seconds[number] = time.perf_counter() - t0
        usage.call_tokens[number] = (msg.usage.input_tokens, msg.usage.output_tokens)
        text = "".join(b.text for b in msg.content if b.type == "text")
        return _parse(text, names)

    per_room = await asyncio.gather(*(one(r.number, png) for r, png in sheet.rooms))
    usage.rooms = [r.number for r, _ in sheet.rooms]
    usage.per_room = {r.number: c for (r, _), (c, _) in zip(sheet.rooms, per_room, strict=True)}
    usage.confidence = {r.number: k for (r, _), (_, k) in zip(sheet.rooms, per_room, strict=True)}
    usage.sheet = sheet
    total = dict.fromkeys(names, 0)
    for counts, _ in per_room:
        for n, v in counts.items():
            total[n] += v
    return total, usage
