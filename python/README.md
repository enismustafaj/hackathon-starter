# 📐 Python starter

A working client in Python (FastAPI + uvicorn, managed with [uv](https://docs.astral.sh/uv/)). Plug in your logic and you're in the game.
The challenge, how the client talks to the server, and the scoring are in the **[team guide](../README.md)**.

## 🚀 Quick start

No uv yet? `curl -LsSf https://astral.sh/uv/install.sh | sh` (it installs the right Python for you too).

```bash
uv sync
```

Set your team name and icon in **[`../team/config.toml`](../team/config.toml)** (see the [team guide](../README.md#-set-up-your-team)). Then start the client:

```bash
uv run start
```

The first time (or whenever `.env` has no key) you should see `🔑 Got your team key`: it's now in `.env` (see [your key](../README.md#-how-your-client-talks-to-the-server)). Then `✅ Registered with the hackathon server`, and your team should appear on the big screen. 🎉
The client restarts by itself whenever you save a file in `src/`.

## 🧠 Where your code goes

Write **`solve()`** in **[`src/client/solve.py`](src/client/solve.py)**:

```python
async def solve(pdf: bytes) -> dict[str, int]:
    # 1. find the legend and read which symbols it lists
    # 2. count each of them on the plan
    return {"socket": 14, "switch": 6, "light": 9}
```

The starter checks the shape of your answer and wraps it in `{"counts": …}` for you.
How you get there is up to you: render the PDF, ask a vision model, match templates, build an agent. Whatever works.
Add libraries with `uv add <package>` (e.g. `uv add pymupdf opencv-python`).

> 🐢 Drawings can arrive at the same time. Run slow blocking work (rendering, OpenCV, …) with `await asyncio.to_thread(fn, ...)`, so one drawing doesn't hold up the others.

## 🤖 Calling models

Import the clients from **[`src/client/llm.py`](src/client/llm.py)**. They're already pointed at the Langfuse gateway and tag each call with the drawing it belongs to.

```python
from client.llm import anthropic, openai

response = await openai.responses.create(model="<model id>", input="Hello")
message = await anthropic.messages.create(
    model="<model id>", max_tokens=1024, messages=[{"role": "user", "content": "Hello"}]
)
```

## 🗺️ The code

| file | what it does |
| --- | --- |
| [`src/client/solve.py`](src/client/solve.py) | **your code** |
| [`src/client/main.py`](src/client/main.py) | runs `solve()` for each drawing; `/upload` for testing on your machine |
| [`src/client/llm.py`](src/client/llm.py) | OpenAI and Anthropic clients via the Langfuse gateway |
| [`src/client/heartbeat.py`](src/client/heartbeat.py) | keeps your team online |
| [`src/client/poll.py`](src/client/poll.py) | fetches drawings from the server and sends back your answers |

`uv run pytest` checks the upload contract, `uv run ruff check` lints, `uv run ty check` type-checks.

## 📊 Scoring locally, tracing in Langfuse

```bash
uv run eval                          # score solve() on every drawing in ../dataset, like the server does
uv run eval plan-3 --run "thr 0.8"   # one drawing, named run
```

Optional, in **your own** Langfuse project (not the gateway key): create a free project at
[cloud.langfuse.com](https://cloud.langfuse.com), go to *Settings → API Keys → Create new API keys*, and add to `.env`:

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com   # or https://us.cloud.langfuse.com for a US project
```

Then `uv run eval` also records each run as a Langfuse experiment on the dataset `training-drawings`
(scores: accuracy, exact, seconds), and the client sends one trace per drawing. Time the steps of `solve()` with
`client.tracing.stage`:

```python
from client.tracing import stage

with stage("legend") as span:
    legend = read_legend(pdf)
    span.update(output=legend)
```
