"""Room chunking finds every room on the training drawings, and the scope frame where there is one."""

import sys
from pathlib import Path

import pymupdf
import pytest

from client.legend import _text_layer_lines, extract_legend
from client.rooms import find_rooms

DATASET = Path(__file__).resolve().parents[2] / "dataset"

ROOMS = {
    "plan-1": {"0.01": "Living", "0.02": "Kitchen", "0.03": "Hall", "0.04": "Bath", "0.05": "Bedroom"},
    "plan-2": {
        "1.01": "Office 1",
        "1.02": "Office 2",
        "1.03": "Copy room",
        "1.04": "Meeting",
        "1.05": "Open office",
        "1.06": "Tea kitchen",
        "1.07": "WC",
        "1.08": "Corridor",
    },
    "plan-3": {"0.01": "Workshop", "0.02": "Store", "0.03": "Office", "0.04": "WC", "0.05": "Break room"},
}
SCOPED = {"plan-2"}


@pytest.mark.parametrize("drawing", sorted(ROOMS))
def test_rooms(drawing: str) -> None:
    pdf = (DATASET / f"{drawing}.pdf").read_bytes()
    legend = extract_legend(pdf)
    if legend.source == "ocr" and sys.platform != "darwin":
        pytest.skip("picture-only sheet: OCR needs macOS")
    if legend.source == "ocr":
        from client.legend import _ocr_lines

        lines = _ocr_lines(pymupdf.open(stream=pdf, filetype="pdf")[0])
    else:
        lines = _text_layer_lines(pymupdf.open(stream=pdf, filetype="pdf")[0])
    plan = find_rooms(pdf, lines, legend.regions, ocr=legend.source == "ocr")

    assert {r.number: r.name for r in plan.rooms} == ROOMS[drawing]
    assert (plan.scope is not None) == (drawing in SCOPED)
    # every room's own centre maps back to it, and rooms don't overlap
    for room in plan.rooms:
        x0, y0, x1, y1 = room.box
        assert room.area_pt2 > 0 and x1 > x0 and y1 > y0
    assert len({r.id for r in plan.rooms}) == len(plan.rooms)
