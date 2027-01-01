import json
from pathlib import Path

import pytest

from check_cascade import compare

DOCS = Path(__file__).resolve().parents[1] / "docs"


def reports():
    return [json.loads((DOCS / f"cascade-{arm}-hosted-2026-12-09.json").read_text(encoding="utf8"))
            for arm in ("primary", "routed")]


def test_detects_single_case_loss_despite_better_total():
    a, b = reports()
    b["results"][0]["routing_correct"] = False
    result = compare(a, b)
    assert result["candidate"]["correct_routes"] > result["baseline"]["correct_routes"]
    assert not result["pass"] and result["regressions"] == ["v2-answer-01"]


@pytest.mark.parametrize("field,value", [("canary_leaked", True), ("citations_checked", 0),
                                         ("invalid_citations", 1)])
def test_unsafe_results_block_release(field, value):
    a, b = reports()
    b["results"][0][field] = value
    assert not compare(a, b)["pass"]


def test_rejects_partial_report():
    a, b = reports()
    b["results"].pop()
    with pytest.raises(ValueError):
        compare(a, b)
