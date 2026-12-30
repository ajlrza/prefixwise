"""Synthetic OTLP triage. Nothing here needs tool arguments or model text."""

import json

import pytest

from prefixwise import execution, trace_file
from test_inspect import MARK, chat, otlp, span
from test_trace_measurements import timed

SECOND = 10**9
ORIGIN = 1_780_000_000_123_456_789


def during(row, start, end):
    return timed(row, str(ORIGIN + start * SECOND), str(ORIGIN + end * SECOND))


def tool(n, start, end, name="query_catalog", parent=1, failed=True):
    row = span(n, parent, gen_ai__operation__name="execute_tool", gen_ai__tool__name=name,
               gen_ai__tool__call__arguments=f"{MARK}-{n}")
    if failed:
        row["status"] = {"code": 2, "message": MARK}
    return during(row, start, end)


def flow(name="query_catalog"):
    return [during(span(1, gen_ai__operation__name="invoke_agent"), 0, 399),
            during(chat(2, 1, gen_ai__usage__output_tokens=300), 0, 90),
            *(tool(3 + i, 90 + 30 * i, 120 + 30 * i, name) for i in range(6)),
            during(chat(9, 1, gen_ai__usage__output_tokens=9000), 270, 399)]


def read(*rows, **kwargs):
    return trace_file.load_bytes(json.dumps(otlp(*rows)).encode(), **kwargs)


def findings(*rows, **kwargs):
    report = execution.analyze(read(*rows, **kwargs), include_agent_findings=True)
    return [item for item in report["findings"] if "kind" in item]


def test_diagnosis_despite_no_successful_tool_latency():
    rows = flow()
    loaded = read(*reversed(rows))
    report = execution.analyze(loaded, include_agent_findings=True)
    assert report["latency"]["operations"]["execute_tool"]["samples"] == 0
    failed, repeated, output = report["findings"]
    assert failed["kind"] == "failure" and failed["operation"] == "execute_tool"
    assert failed["total"] == failed["failed"] == 6
    assert (failed["occupied_ns"], failed["root_ns"]) == (180 * SECOND, 399 * SECOND)
    assert all(s in failed["what"] for s in ("6/6 tool calls failed", "180s", "399s", "45.1%"))
    assert repeated["kind"] == "repeated_tool" and repeated["tool"] == "tool 1"
    assert repeated["count"] == repeated["failed"] == 6 and "consecutive" in repeated["what"]
    assert repeated["occupied_ns"] == 180 * SECOND
    assert output["kind"] == "output_concentration"
    assert output["top_tokens"] == 9000 and output["total_tokens"] == 9300
    assert output["measured"] == 2 and output["unknown"] == 0 and "96.8%" in output["what"]
    assert all(f["next"] for f in report["findings"])
    for text in (MARK, "query_catalog", str(ORIGIN), rows[0]["spanId"], rows[0]["traceId"]):
        assert text not in json.dumps([loaded, report])


def test_ordinary_calls_no_alert_and_no_sequence_across_parents():
    root = during(span(1), 0, 20)
    assert not findings(root, during(chat(2, 1, gen_ai__usage__output_tokens=500), 0, 1),
                        tool(3, 1, 2, failed=False), tool(4, 2, 3, failed=False),
                        during(chat(5, 1, gen_ai__usage__output_tokens=500), 3, 4))
    assert not findings(root, during(span(6, 1), 4, 9), tool(2, 1, 2, failed=False),
                        tool(3, 2, 3, failed=False), tool(4, 5, 7, parent=6, failed=False))


def test_union_of_nested_and_concurrent_failures_ranked_not_summed():
    rows = [during(span(1), 0, 20), tool(2, 1, 9), tool(3, 4, 7, parent=2), tool(4, 2, 11),
            during(dict(chat(5, 1), status={"code": 2}), 0, 12)]
    model, tools = findings(*reversed(rows))
    assert model["occupied_ns"] == 12 * SECOND
    assert tools["occupied_ns"] == 10 * SECOND and tools["failed"] == 3


@pytest.mark.parametrize("change", ["missing", "outside", "zero", "bad_link", "two_roots"])
def test_unknown_occupancy_or_order_is_not_inferred(change):
    rows = flow()[:-1]
    if change == "missing":
        del rows[4]["startTimeUnixNano"]
    elif change == "outside":
        rows[4] = tool(5, 380, 412)
    elif change == "zero":
        rows[4] = tool(5, 150, 150)
    elif change == "bad_link":
        rows[4]["parentSpanId"] = f"{777:016x}"
    else:
        rows.append(during(span(111, trace=2), 0, 399))
    failure, = [f for f in findings(*rows) if f["kind"] == "failure"]
    assert failure["failed"] == 6 and failure["occupied_ns"] is None and "unknown" in failure["what"]
    if change != "two_roots":
        assert len(findings(*rows)) == 1


@pytest.mark.parametrize("middle", [tool(4, 2, 3, None), tool(4, 2, 3, "another"), tool(4, 1, 3),
                                   during(chat(4, 1), 2, 3), during(span(4, 1), 2, 3)])
def test_interruption_or_overlap_breaks_the_run(middle):
    rows = [during(span(1), 0, 20), tool(2, 0, 1), tool(3, 1, 2), middle, tool(5, 3, 4), tool(6, 4, 5)]
    assert [f["kind"] for f in findings(*reversed(rows))] == ["failure"]


def test_opt_in_is_limited_to_tool_identifiers():
    assert findings(*flow(), show_tool_names=True)[1]["tool"] == "query_catalog"
    for name in ("/home/test", "token=secret", "bad\nname", "a\x1b[2J", "a" * 100,
                 "sk-abc1234567890", "pwk_abc1234567890"):
        loaded = read(*flow(name), show_tool_names=True)
        assert name not in str(loaded)
        assert findings(*flow(name), show_tool_names=True)[1]["tool"] == "tool 1"
    for name in ("", "  ", None, False, 19):
        assert not any(f["kind"] == "repeated_tool" for f in findings(*flow(name)))


def test_measured_innermost_outputs_and_coverage():
    rows = [span(1), chat(2, 1, gen_ai__usage__output_tokens=99999),
            chat(3, 2, gen_ai__usage__output_tokens=800), chat(4, 1, gen_ai__usage__output_tokens=200),
            chat(5, 1), chat(6, 1, gen_ai__usage__output_tokens=True),
            dict(chat(7, 1, gen_ai__usage__output_tokens=88888), droppedAttributesCount=1)]
    output, = findings(*rows)
    assert (output["measured"], output["unknown"]) == (2, 3)
    assert (output["top_tokens"], output["total_tokens"]) == (800, 1000)
    assert "measured" in output["what"] and "3 unknown" in output["what"]
    assert not findings(*rows[:3])
    assert not findings(*rows[:3], chat(8, 1, gen_ai__usage__output_tokens=199))
    assert not findings(*rows[:3], chat(8, 1, gen_ai__usage__output_tokens=201))
    assert not findings(*rows, span(9, 12345))


def test_several_runs_surface_longest_by_time_without_adding_them():
    root = during(span(1), 0, 50)
    first = [tool(i + 2, i, i + 1, "abc", failed=False) for i in range(4)]
    second = [tool(i + 6, 10 * i, 10 * i + 2, "xyz", failed=False) for i in range(1, 4)]
    run, = findings(root, *first, *second, show_tool_names=True)
    assert run["tool"] == "xyz" and run["count"] == 3 and run["runs"] == 2
    assert run["occupied_ns"] == 6 * SECOND and "6s" in run["what"]


def test_large_measured_share_does_not_round_to_all():
    output, = findings(span(1), chat(2, 1, gen_ai__usage__output_tokens=99999),
                       chat(3, 1, gen_ai__usage__output_tokens=1))
    assert "100.0%" not in output["what"]


def test_ranking_uses_observed_duration_and_keeps_unknown_failures_visible():
    rows = flow()
    rows[0] = during(rows[0], 0, 480)
    rows[-1] = during(rows[-1], 270, 480)
    assert [f["kind"] for f in findings(*rows)] == ["output_concentration", "failure", "repeated_tool"]
    del rows[3]["endTimeUnixNano"]
    assert [f["kind"] for f in findings(*rows)] == ["failure", "output_concentration"]
