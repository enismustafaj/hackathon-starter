import json
import time
from pathlib import Path

import pytest

from client.counters.vector import count_vector
from client.legend import Legend, extract_legend
from client.scoring import accuracy, score_drawing

DATASET = Path(__file__).resolve().parents[2] / "dataset"


@pytest.mark.parametrize("drawing", ["plan-1", "plan-3"])
def test_vector_counts_match_answer_key(drawing):
    pdf = (DATASET / f"{drawing}.pdf").read_bytes()
    legend = extract_legend(pdf)
    start = time.perf_counter()
    counts = count_vector(pdf, legend)
    seconds = time.perf_counter() - start
    assert counts is not None
    truth = json.loads((DATASET / f"{drawing}.json").read_text())["counts"]
    scores = score_drawing(counts, truth)
    misses = [(s.name, s.guess, s.true) for s in scores if s.guess != s.true]
    print(f"{drawing}: accuracy {accuracy(scores):.3f} in {seconds:.2f}s, misses {misses}")
    assert not misses
    assert seconds < 5


def test_picture_only_sheet_is_left_to_raster():
    pdf = (DATASET / "plan-2.pdf").read_bytes()
    legend = Legend([], [], "ocr")  # the legend does not matter: the page has no line work at all
    assert count_vector(pdf, legend) is None
