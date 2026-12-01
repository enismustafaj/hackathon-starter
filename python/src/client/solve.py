# Count every symbol in the drawing's legend: return {legend word: count}, e.g. {"socket": 14, "switch": 6}.
# Drawings can arrive at the same time, so run slow blocking work (PDF rendering, OpenCV, ...) with
# `await asyncio.to_thread(fn, ...)` instead of calling it directly, or it holds up every other request.
async def solve(pdf: bytes) -> dict[str, int]:

    
    return {}
