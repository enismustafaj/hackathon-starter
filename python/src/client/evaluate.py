"""Runs solve() on the training drawings and scores it like the server does.

    uv run eval                       # all drawings in ../dataset
    uv run eval plan-3                # just one
    uv run eval --run "threshold 0.8" # name the run (shows up in Langfuse)
    uv run eval --dir testgen/out     # another folder of <name>.pdf + <name>.json (its own Langfuse dataset)

With LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env, it also syncs the drawings into a Langfuse dataset
("training-drawings") and records the run as an experiment, so runs can be compared side by side in Langfuse.
Without them it only prints the local table.

Accuracy is the average over every symbol on every drawing, as on the leaderboard. Time is wall clock for solve().
Model cost is not visible here: the gateway records it in the organisers' Langfuse, per request id.
"""

import argparse
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path

CLIENT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = CLIENT_DIR.parent / "dataset"
DATASET_NAME = "training-drawings"
TRICKS: dict[str, list[str]] = {}  # drawing -> the tricks its answer file lists (generated test sets)


def _load_env() -> None:
    """uvicorn loads .env for the client; this script runs on its own, so it reads .env itself (without overriding)."""
    env = CLIENT_DIR / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env()

# Imported after .env is loaded: both read their keys at import time.
if os.environ.get("LANGFUSE_GATEWAY_KEY"):
    from client.llm import with_request_id
else:  # no team key yet: importing client.llm would ask the server for one, so skip tagging (no model calls work anyway)

    async def with_request_id(request_id, work):
        return await work


from client.scoring import accuracy, exact, score_drawing
from client.solve import solve
from client.tracing import ENABLED, drawing_trace, flush, langfuse


def drawings(only: list[str]) -> list[dict]:
    items = []
    for truth_file in sorted(DATASET_DIR.glob("*.json")):
        name = truth_file.stem
        if only and name not in only:
            continue
        items.append(
            {
                "input": {"drawing": name},
                "expected_output": json.loads(truth_file.read_text())["counts"],
                "metadata": {"pdf": str(DATASET_DIR / f"{name}.pdf")},
            }
        )
        TRICKS[name] = json.loads(truth_file.read_text()).get("tricks") or []
    if not items:
        raise SystemExit(f"No drawings matched {only} in {DATASET_DIR}")
    return items


async def run_one(drawing: str, run: str) -> dict:
    pdf = (DATASET_DIR / f"{drawing}.pdf").read_bytes()
    request_id = f"eval-{run}-{drawing}"
    started = time.perf_counter()
    with drawing_trace(request_id, drawing=drawing, run=run) as span:
        try:
            counts = await with_request_id(request_id, solve(pdf))
            error = None
        except Exception as exc:  # noqa: BLE001
            counts, error = {}, f"{type(exc).__name__}: {exc}"
        span.update(output=counts)
    return {"counts": counts, "seconds": time.perf_counter() - started, "error": error}


def print_report(results: list[tuple[dict, dict]]) -> None:
    every = []
    for item, out in results:
        scores = score_drawing(out["counts"], item["expected_output"])
        every += scores
        name = item["input"]["drawing"]
        status = f"  ❌ {out['error']}" if out["error"] else ""
        print(
            f"\n{name}: accuracy {accuracy(scores):.1%}, exact {exact(scores)}/{len(item['expected_output'])}, "
            f"{out['seconds']:.2f}s{status}"
        )
        for s in scores:
            true = "not in legend" if s.true is None else s.true
            mark = "✓" if s.score == 1 else " "
            print(f"  {mark} {s.name:<18} {s.guess:>4} / {true:<4}  {s.score:6.1%}")
    total_time = sum(out["seconds"] for _, out in results)
    per_trick: dict[str, list] = {}
    for item, out in results:
        for trick in TRICKS.get(item["input"]["drawing"], []):
            per_trick.setdefault(trick, []).extend(score_drawing(out["counts"], item["expected_output"]))
    if per_trick:
        print("\nAccuracy per trick:")
        for trick, scores in sorted(per_trick.items(), key=lambda kv: accuracy(kv[1])):
            print(f"  {accuracy(scores):6.1%}  {trick}  ({len(scores)} symbols)")
    print(
        f"\nOverall accuracy {accuracy(every):.1%} over {len(every)} symbols, "
        f"avg {total_time / len(results):.2f}s per drawing"
    )


async def run_local(items: list[dict], run: str) -> None:
    results = [(item, await run_one(item["input"]["drawing"], run)) for item in items]
    print_report(results)


def run_langfuse(items: list[dict], run: str) -> None:
    from langfuse import Evaluation

    assert langfuse is not None
    langfuse.create_dataset(name=DATASET_NAME, description="Langfuse × Kuro training drawings with true counts")
    for item in items:  # the id makes this an upsert, so re-running doesn't duplicate items
        langfuse.create_dataset_item(dataset_name=DATASET_NAME, id=f"{DATASET_NAME}-{item['input']['drawing']}", **item)
    dataset = langfuse.get_dataset(DATASET_NAME)
    wanted = {item["input"]["drawing"] for item in items}
    data = [d for d in dataset.items if d.input.get("drawing") in wanted]

    collected: list[tuple[dict, dict]] = []

    async def task(*, item, **_):
        out = await run_one(item.input["drawing"], run)
        collected.append(({"input": item.input, "expected_output": item.expected_output}, out))
        return out

    def score(*, output, expected_output, **_):
        scores = score_drawing(output["counts"], expected_output)
        wrong = ", ".join(f"{s.name} {s.guess}/{s.true}" for s in scores if s.score < 1) or "all exact"
        return [
            Evaluation(name="accuracy", value=accuracy(scores), comment=wrong),
            Evaluation(name="exact", value=exact(scores)),
            Evaluation(name="seconds", value=round(output["seconds"], 3)),
            Evaluation(name="failed", value=output["error"] is not None, comment=output["error"]),
        ]

    def overall(*, item_results, **_):
        every = [s for r in item_results for s in score_drawing(r.output["counts"], r.item.expected_output)]
        seconds = [r.output["seconds"] for r in item_results]
        return [
            Evaluation(name="overall_accuracy", value=accuracy(every)),
            Evaluation(name="avg_seconds", value=sum(seconds) / len(seconds)),
        ]

    result = langfuse.run_experiment(
        name="solve",
        run_name=run,
        data=data,
        task=task,
        evaluators=[score],
        run_evaluators=[overall],
        max_concurrency=1,  # one drawing at a time, like the live test, so timings are comparable
    )
    print_report(sorted(collected, key=lambda r: r[0]["input"]["drawing"]))
    if result.dataset_run_url:
        print(f"\n📊 Langfuse run: {result.dataset_run_url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score solve() on the training drawings.")
    parser.add_argument("drawings", nargs="*", help="e.g. plan-1 plan-3 (default: all)")
    parser.add_argument("--run", default=datetime.now().strftime("%H:%M:%S"), help="name for this run")
    parser.add_argument("--dir", help="folder of <name>.pdf + <name>.json (default: ../dataset)")
    args = parser.parse_args()
    if args.dir:
        global DATASET_DIR, DATASET_NAME
        DATASET_DIR = Path(args.dir).resolve()
        DATASET_NAME = f"drawings-{DATASET_DIR.parent.name}-{DATASET_DIR.name}"
    items = drawings(args.drawings)
    if ENABLED:
        run_langfuse(items, args.run)
        flush()
    else:
        print("ℹ️  No LANGFUSE_PUBLIC_KEY/SECRET_KEY in .env: scoring locally only.")
        asyncio.run(run_local(items, args.run))
