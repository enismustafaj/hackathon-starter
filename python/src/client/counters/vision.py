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
from dataclasses import dataclass, field

from anthropic.types import ImageBlockParam, MessageParam

from client.chunks import chunk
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
Answer with only a JSON object mapping every legend name to a count (0 if absent)."""


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    rooms: list[str] = field(default_factory=list)


def _image(png: bytes) -> ImageBlockParam:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png).decode()},
    }


def _parse(text: str, names: list[str]) -> dict[str, int]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    raw = json.loads(match.group(0)) if match else {}
    lower = {k.lower(): v for k, v in raw.items()}
    out = {}
    for n in names:
        try:
            out[n] = max(0, int(lower.get(n.lower(), 0)))
        except (TypeError, ValueError):
            out[n] = 0
    return out


async def count_vision(pdf: bytes, legend: Legend, model: str = "claude-haiku-5-5") -> tuple[dict[str, int], Usage]:
    from client.llm import anthropic  # imported here: importing it starts the gateway client

    sheet = await asyncio.to_thread(chunk, pdf, legend)
    names = legend.names
    prompt = PROMPT.format(names=", ".join(names))
    usage = Usage()

    async def one(png: bytes) -> dict[str, int]:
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
        text = "".join(b.text for b in msg.content if b.type == "text")
        return _parse(text, names)

    per_room = await asyncio.gather(*(one(png) for _, png in sheet.rooms))
    usage.rooms = [r.number for r, _ in sheet.rooms]
    total = dict.fromkeys(names, 0)
    for counts in per_room:
        for n, v in counts.items():
            total[n] += v
    return total, usage
