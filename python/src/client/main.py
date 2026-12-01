import asyncio
import socket
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import Field, TypeAdapter

from client import live
from client.heartbeat import CLIENT_DIR, CONFIG, require_team_name, run_heartbeat
from client.llm import with_request_id
from client.poll import run_polling
from client.solve import solve
from client.tracing import drawing_trace, flush

# The hub scores a drawing as 0 unless the answer has exactly this shape, so catch mistakes here, where you see them.
Counts = TypeAdapter(dict[str, Annotated[int, Field(strict=True, ge=0)]])


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=run_heartbeat, args=(CONFIG,), daemon=True).start()
    threading.Thread(target=run_polling, args=(CONFIG, answer, asyncio.get_running_loop()), daemon=True).start()
    yield
    flush()  # send the last traces before the process exits (or reloads)


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


# Live view: the last drawings answered, with rooms, found symbols and a room -> symbol graph with confidence.
@app.get("/live")
def live_page():
    return HTMLResponse((Path(__file__).parent / "live.html").read_text())


@app.get("/live/state")
def live_state():
    return live.state()


@app.get("/live/outside")
async def live_outside(id: str):
    return await live.outside(id)


@app.get("/live/boxes")
async def live_boxes(id: str, room: str):
    return await live.boxes(id, room)


async def answer(pdf: bytes, request_id: str) -> dict:
    """Answers one drawing: the counts from solve(), or why it failed."""
    print(f"📥 {request_id}: received drawing ({len(pdf) / 1024:.0f} KB)")
    started = time.perf_counter()
    with drawing_trace(request_id, pdf_kb=round(len(pdf) / 1024)) as span:
        try:
            counts = Counts.validate_python(await with_request_id(request_id, solve(pdf)))
        except Exception as error:  # noqa: BLE001
            print(f"❌ {request_id}: failed after {time.perf_counter() - started:.1f}s → {error}")
            span.update(level="ERROR", status_message=str(error))
            return {"error": str(error)}
        span.update(output=counts)
    summary = ", ".join(f"{name}: {n}" for name, n in counts.items()) or "nothing counted"
    print(f"✅ {request_id}: done in {time.perf_counter() - started:.1f}s → {summary}")
    return {"counts": counts}


# Only for testing on your own machine: send a drawing (a PDF) with curl to get the counts back.
# In the evaluation, your client fetches the drawings itself (poll.py).
@app.post("/upload")
async def upload(file: UploadFile, request_id: Annotated[str, Form(min_length=1)]):
    result = await answer(await file.read(), request_id)
    return JSONResponse(result, status_code=500 if "error" in result else 200)


def main() -> None:
    require_team_name(CONFIG)
    # The port is free when picked but could be taken before uvicorn binds it; just restart if that happens.
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    env_file = CLIENT_DIR / ".env"
    uvicorn.run(
        "client.main:app",
        host="0.0.0.0",
        port=port,
        reload=True,  # restarts on every save in src/, like `bun --hot`
        reload_dirs=[str(CLIENT_DIR / "src")],
        env_file=env_file if env_file.exists() else None,
    )
