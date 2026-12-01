import json
import sys
from pathlib import Path

import pytest

from client.legend import extract_legend

DATASET = Path(__file__).resolve().parents[2] / "dataset"


@pytest.mark.parametrize("drawing", ["plan-1", "plan-2", "plan-3"])
def test_legend_names_match_answer_key(drawing):
    if drawing == "plan-2" and sys.platform != "darwin":
        pytest.skip("plan-2 has no text layer; OCR uses macOS Vision")
    legend = extract_legend((DATASET / f"{drawing}.pdf").read_bytes())
    truth = json.loads((DATASET / f"{drawing}.json").read_text())["counts"]
    assert sorted(n.lower() for n in legend.names) == sorted(k.lower() for k in truth)
    assert all(e.glyph.size for e in legend.entries)
    assert len(legend.regions) == 1


def test_lettered_variant_keeps_its_tag():
    legend = extract_legend((DATASET / "plan-3.pdf").read_bytes())
    tags = {e.name: e.tags for e in legend.entries}
    assert tags["socket-wp"] == ["WP"]
