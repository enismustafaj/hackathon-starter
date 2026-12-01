"""Optional Langfuse tracing of solve(), in your OWN Langfuse project (not the hackathon gateway).

Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env (and LANGFUSE_BASE_URL if your project is not on
https://cloud.langfuse.com) to see one trace per drawing, with a span per stage. Without them, everything here
does nothing, so the client behaves exactly as before.

    from client.tracing import stage

    with stage("legend") as span:
        names = read_legend(pdf)
        span.update(output=names)

Tracing costs nothing against the gateway budget: spans go to your project, model calls still go through the gateway.
"""

import os
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from langfuse import Langfuse, propagate_attributes

ENABLED = bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))
langfuse: Langfuse | None = Langfuse() if ENABLED else None


class _NoSpan:
    """Stands in for a Langfuse span when tracing is off, so code can call span.update(...) either way."""

    def update(self, **_: Any) -> "_NoSpan":
        return self


@contextmanager
def drawing_trace(request_id: str, **metadata: Any) -> Generator[Any]:
    """One trace per drawing, grouped in Langfuse under the session `request_id` (the same id the gateway gets)."""
    if langfuse is None:
        yield _NoSpan()
        return
    with (
        langfuse.start_as_current_observation(name="solve", as_type="chain", metadata=metadata or None) as span,
        propagate_attributes(session_id=request_id, trace_name="drawing"),
    ):
        yield span


@contextmanager
def stage(name: str, **metadata: Any) -> Generator[Any]:
    """A span for one step of solve() (route, legend, chunk, propose, classify, decide, ...), timed automatically."""
    if langfuse is None:
        yield _NoSpan()
        return
    with langfuse.start_as_current_observation(name=name, as_type="span", metadata=metadata or None) as span:
        yield span


def flush() -> None:
    if langfuse is not None:
        langfuse.flush()
