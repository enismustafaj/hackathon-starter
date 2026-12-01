# Count every symbol in the drawing's legend: return {legend word: count}, e.g. {"socket": 14, "switch": 6}.
# Drawings can arrive at the same time, so slow blocking work (PDF rendering, OCR, OpenCV) runs in a thread.
#
# 1. legend: names and symbols, from the text layer or OCR (local, free)
# 2. vector counter: matches the legend's own line work on the plan (local, free, exact on vector sheets)
# 3. picture-only sheets: room-by-room crops counted by a vision model through the Langfuse gateway
import asyncio

from client.counters.vector import count_vector
from client.counters.vision import count_vision
from client.legend import extract_legend
from client.tracing import stage

VISION_MODEL = "claude-sonnet-5-5"  # 95% on the training sheets by itself; Haiku 73% and not much cheaper (2x output)


async def solve(pdf: bytes) -> dict[str, int]:
    with stage("legend") as span:
        legend = await asyncio.to_thread(extract_legend, pdf)
        span.update(output={"names": legend.names, "source": legend.source})
    if not legend.entries:
        return {}
    with stage("count-vector") as span:
        counts = await asyncio.to_thread(count_vector, pdf, legend)
        span.update(output=counts)
    if counts is None:  # no usable vector drawings: a scan or a flattened sheet
        with stage("count-vision") as span:
            counts, usage = await count_vision(pdf, legend, model=VISION_MODEL)
            span.update(output=counts, metadata={"model": VISION_MODEL, "rooms": usage.rooms, "calls": usage.calls})
    # every legend symbol gets an answer; 0 is right when none were found
    return {e.name: max(0, int(counts.get(e.name, 0))) for e in legend.entries}
