"""`import gateway` on a usage log: lines with tokens, timings and a model, and no request body.

Such a line cannot be replayed: nothing of its prompt is there to fingerprint. It is recorded with what the log
gives (tokens, cache reads, cost from the price table, latency, labels) as a row that was not judged: cause
`unknown`, detail `usage_only`, nothing avoidable, and evidence that says no request body was logged. The report
counts those rows apart, names no cause for them and does not call them misses. A line with a request body is read
as before. Every line here is invented.
"""

import json
import random

import pytest

from prefixwise.classifier import NO_CACHED_COUNT, NO_REQUEST_BODY
from prefixwise.cli import main
from prefixwise.findings import findings, unexplained_share
from prefixwise.gateway_import import read_log, read_log_counts, record_usage_only, usage_entry_of
from prefixwise.ledger import Ledger
from test_gateway_import import _response, _traffic
from test_invariants import _body

T0 = 1_767_000_000.0  # 2025-12-29T09:20:00Z


def _line(**over):
    """One usage-only line: 5,600 prompt tokens, 5,120 of them read from the cache, 90 out, one second long."""
    line = {"start_time": T0, "end_time": T0 + 1, "model": "gpt-6-sol", "session_id": "chat-17",
            "prompt_tokens": 5600, "completion_tokens": 90, "prompt_tokens_details": {"cached_tokens": 5120}}
    line.update(over)
    return {k: v for k, v in line.items() if v is not ...}  # (`...` takes a field out)


def _write(tmp_path, lines, name="usage.jsonl"):
    log = tmp_path / name
    log.write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines))
    return log


def _import(tmp_path, monkeypatch, capsys, lines, *args):
    """The counts `import gateway --json` prints for these lines, and what it wrote to stderr."""
    monkeypatch.chdir(tmp_path)
    code = main(["import", "gateway", "--path", str(_write(tmp_path, lines)), "--json", *args])
    out = capsys.readouterr()
    return (json.loads(out.out) if code == 0 else None), out.err


def _rows(tmp_path, columns, name="prefixwise-gateway.db"):
    with Ledger(str(tmp_path / name)).reader() as conn:
        return [tuple(r) for r in conn.execute(f"SELECT {columns} FROM entries ORDER BY recorded_at, id")]


def _one(line):
    """The line as the reader takes it (usage_entry_of), through a file."""
    return usage_entry_of(json.loads(json.dumps(line)), "t:1")


def test_a_usage_only_line_is_a_row_with_its_tokens_and_no_verdict(tmp_path, monkeypatch, capsys):
    stats, err = _import(tmp_path, monkeypatch, capsys, [_line()])
    assert stats["imported"] == stats["usage_only"] == stats["in_window"] == 1 and not stats["failed"] and not err
    assert (stats["first"], stats["last"]) == (T0, T0 + 1)
    (row,) = _rows(tmp_path, "session_id, agent_id, provider, model, cause, legit, detail, prompt_tokens, "
                             "cached_tokens, uncached_tokens, completion_tokens, avoidable_tokens, avoidable_cost, "
                             "status, error, latency_ms, edge, recorded_at, evidence")
    assert row[:-1] == ("chat-17", "proxy", "openai", "gpt-6-sol", "unknown", None, "usage_only", 5600, 5120, 480,
                        90, 0, None, 200, None, 1000.0, "import-gateway", T0 + 1)
    assert row[-1] == f"{NO_REQUEST_BODY}: 5120 of 5600 prompt tokens were read from the cache"
    # Priced from the table, as every row: 480 uncached at $2, 5,120 read at $0.20, 90 out at $10 per million.
    cost, read, uncached, out, as_of = _rows(tmp_path, "cost, cost_cache_read, cost_input, cost_output, "
                                                       "price_as_of")[0]
    assert cost == pytest.approx((480 * 2 + 5120 * 0.2 + 90 * 10) / 1e6) and as_of
    assert (read, uncached, out) == pytest.approx((5120 * 0.2 / 1e6, 480 * 2 / 1e6, 90 * 10 / 1e6))


# The fields of a StandardLoggingPayload as LiteLLM 1.115.1 builds one for a completed call with message logging
# turned off (generated locally with a mock response, 2026-12-29); the values are invented. Its `messages` is not
# the request body, its usage is in the response and again in metadata.usage_object, `session_id` is empty and
# `trace_id` is new for each call.
_LITELLM_USAGE = {
    "completion_tokens": 50, "prompt_tokens": 9000, "total_tokens": 9050, "completion_tokens_details": None,
    "prompt_tokens_details": {"audio_tokens": None, "cache_write_tokens": 1500, "cached_tokens": 7000,
                              "image_tokens": None, "text_tokens": None, "video_tokens": None,
                              "initial_prompt_tokens": None, "cache_creation_tokens": 1500},
    "cache_read_input_tokens": 7000, "cache_creation_input_tokens": 1500}
LITELLM = {
    "id": "chatcmpl-inv-1", "trace_id": "0b9f6c3e-4a51-4c1d-9f0a-6d2f3a7b8c90", "session_id": "",
    "call_type": "completion", "cache_hit": None, "stream": None, "status": "success",
    "custom_llm_provider": "anthropic", "startTime": T0 + 0.5, "endTime": T0 + 2.0,
    "completionStartTime": T0 + 0.9, "response_time": 1.5, "model": "claude-sonnet-4-5", "model_group": "",
    "api_base": "", "response_cost": 0.0099, "total_tokens": 9050, "prompt_tokens": 9000, "completion_tokens": 50,
    "metadata": {"applied_guardrails": [], "usage_object": _LITELLM_USAGE},
    "messages": [{"role": "user", "content": "redacted-by-litellm"}],
    "response": {"id": "chatcmpl-inv-1", "created": 1767000002, "model": "claude-sonnet-4-5",
                 "object": "chat.completion", "usage": _LITELLM_USAGE,
                 "choices": [{"finish_reason": "stop", "index": 0,
                              "message": {"content": "redacted-by-litellm", "role": "assistant"}}]},
}


@pytest.mark.parametrize("line, expected", [
    # (provider, prompt, cached, written, completion)
    (_line(), ("openai", 5600, 5120, 0, 90)),
    # a usage object on the line, as an object and as a JSON string
    (_line(prompt_tokens=..., completion_tokens=..., prompt_tokens_details=...,
           usage={"prompt_tokens": 800, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 0}}),
     ("openai", 800, 0, 0, 7)),
    (_line(prompt_tokens=..., completion_tokens=..., prompt_tokens_details=...,
           usage=json.dumps({"prompt_tokens": 800, "completion_tokens": 7, "cached_tokens": 512})),
     ("openai", 800, 512, 0, 7)),
    # a response with usage and no request
    (_line(prompt_tokens=..., completion_tokens=..., prompt_tokens_details=...,
           response={"id": "r-1", "usage": {"input_tokens": 4000, "output_tokens": 30,
                                            "input_tokens_details": {"cached_tokens": 3072}}}),
     ("openai", 4000, 3072, 0, 30)),
    # Anthropic's own counts on the line: input_tokens leaves the cache reads and writes out
    (_line(model="claude-sonnet-4-5", prompt_tokens=..., completion_tokens=..., prompt_tokens_details=...,
           input_tokens=40, output_tokens=12, cache_read_input_tokens=9000, cache_creation_input_tokens=300),
     ("anthropic", 9340, 9000, 300, 12)),
    # a gateway's merged counts with no details object: the cache fields beside prompt_tokens are read
    (_line(model="claude-sonnet-4-5", prompt_tokens=9000, completion_tokens=50, prompt_tokens_details=...,
           cache_read_input_tokens=7000, cache_creation_input_tokens=1500),
     ("openai", 9000, 7000, 1500, 50)),
    (LITELLM, ("openai", 9000, 7000, 1500, 50)),
    ({**LITELLM, "response": {}}, ("openai", 9000, 7000, 1500, 50)),  # the usage in metadata.usage_object alone
    # ... and without either, the payload's own counts: the tokens, and nothing about the cache
    ({**LITELLM, "response": {}, "metadata": {}}, ("openai", 9000, 0, 0, 50)),
    # a `usage` that is no object is passed over for the next place the usage can be
    (_line(usage="not json"), ("openai", 5600, 5120, 0, 90)),
    (_line(usage=[1, 2], response="redacted", metadata={"usage_object": None}), ("openai", 5600, 5120, 0, 90)),
    # field names in another letter case, a duration for the end, a flat cached count
    ({"StartTime": "2025-12-29T09:20:00Z", "Latency_MS": 250, "Model": "gpt-6-sol", "Prompt_Tokens": 1200,
      "Completion_Tokens": 3, "Cached_Tokens": 1024}, ("openai", 1200, 1024, 0, 3)),
])
def test_the_usage_is_read_from_the_shapes_logs_keep_it_in(tmp_path, line, expected):
    usage: list = []
    entries, bad, _ = read_log_counts(_write(tmp_path, [line]), usage_only=usage)
    assert (entries, bad, len(usage)) == ([], 0, 1)
    assert record_usage_only(usage, str(tmp_path / "l.db"))["imported"] == 1
    assert _rows(tmp_path, "provider, prompt_tokens, cached_tokens, cache_write_tokens, completion_tokens",
                 "l.db") == [expected]


def test_a_litellm_payload_keeps_its_times_and_names_no_session(tmp_path):
    """LiteLLM's camel-case times are read; its trace id is a new id for each call that names no session, so it is
    no session, and the row is the default session's. Its `response_cost` is not read: the cost is the table's."""
    e = _one(LITELLM)
    assert (e["start"], e["end"], e["timed"]) == (T0 + 0.5, T0 + 2.0, True)
    assert (e["session"], e["id"]) == (None, "chatcmpl-inv-1")
    record_usage_only([e], str(tmp_path / "l.db"))
    (session, latency, cost) = _rows(tmp_path, "session_id, latency_ms, cost", "l.db")[0]
    assert (session, latency) == ("default", 1500.0)
    # 500 uncached at $3, 7,000 read at $0.30, 1,500 written at $3.75, 50 out at $15 per million: not 0.0099.
    assert cost == pytest.approx((500 * 3 + 7000 * 0.3 + 1500 * 3.75 + 50 * 15) / 1e6)


def test_a_line_without_a_cached_count_says_so_and_claims_no_read(tmp_path, monkeypatch, capsys):
    """prompt_tokens alone says nothing about the cache: its 0 cached tokens is not a measured 0."""
    _import(tmp_path, monkeypatch, capsys, [_line(prompt_tokens_details=...), _line(prompt_tokens_details=None)])
    rows = _rows(tmp_path, "cached_tokens, evidence")
    assert rows == [(0, f"{NO_REQUEST_BODY}; {NO_CACHED_COUNT}")] * 2
    f = findings(Ledger(str(tmp_path / "prefixwise-gateway.db")))
    assert f["cached_count_missing"] == 2 and f["summary"]["cache_hit_rate"] is None
    main(["report", "--ledger", "prefixwise-gateway.db", "--share"])
    out = capsys.readouterr().out
    assert "cache hit rate unknown" in out and "estimate" in out and "100% new input" not in out
    report = ["report", "--ledger", "prefixwise-gateway.db"]
    main(report + ["--json"])
    assert json.loads(capsys.readouterr().out)["summary"]["cache_hit_rate"] is None
    main(report + ["--session", "latest"])
    assert "cache hit rate unknown" in capsys.readouterr().out
    main(report + ["--by", "model"])
    assert "cache hit rate 0%" not in capsys.readouterr().out
    main(report + ["--html", "log.html"])
    assert "cache reads unknown" in (tmp_path / "log.html").read_text()


def test_more_cached_tokens_than_prompt_tokens_is_recorded_and_flagged(tmp_path, monkeypatch, capsys):
    """A log whose prompt_tokens leaves the cached tokens out reads as more cached than sent: the row is kept as
    logged, and the report says such a count cannot be relied on (as for any row)."""
    _import(tmp_path, monkeypatch, capsys, [_line(prompt_tokens=600, prompt_tokens_details={"cached_tokens": 5120})])
    assert _rows(tmp_path, "prompt_tokens, cached_tokens, uncached_tokens") == [(600, 5120, 0)]
    f = findings(Ledger(str(tmp_path / "prefixwise-gateway.db")))
    assert f["impossible_counts"] == 1 and "more cached tokens than the prompt had" in " ".join(f["first"]["gaps"])


@pytest.mark.parametrize("line", [
    _line(model=...), _line(model=""), _line(model="   "), _line(model=7), _line(model=["gpt-6-sol"]),
    _line(start_time=...), _line(start_time="yesterday"), _line(start_time=True), _line(start_time=10 ** 400),
    _line(model="z" * 100000), _line(start_time=1e90), _line(end_time="yesterday"),
    _line(end_time=..., latency_ms=True), _line(prompt_tokens=True), _line(completion_tokens=1.2),
    _line(prompt_tokens_details={"cached_tokens": True}),
    _line(end_time=float("nan")), _line(end_time=float("inf")),
    _line(prompt_tokens=...), _line(prompt_tokens=0), _line(prompt_tokens=None), _line(prompt_tokens="many"),
    _line(prompt_tokens=[5600]), _line(prompt_tokens={"n": 5600}), _line(prompt_tokens=-5600),
    _line(prompt_tokens=10 ** 13), _line(prompt_tokens=10 ** 400), _line(prompt_tokens=float("nan")),
    _line(completion_tokens=-1), _line(completion_tokens="nine"), _line(prompt_tokens_details={"cached_tokens": -3}),
    _line(prompt_tokens_details={"cached_tokens": "lots"}), _line(prompt_tokens_details={"cache_write_tokens": [9]}),
    _line(usage={"input_tokens": 40, "output_tokens": 3, "cache_read_input_tokens": 9000, "cache_creation": "most"}),
    _line(prompt_tokens_details={"cached_tokens": float("inf")}), _line(prompt_tokens_details="most"),
    _line(usage={"prompt_tokens": 0}), _line(usage={"prompt_tokens": 5600, "completion_tokens": "-9"}),
    _line(usage={"completion_tokens": 9}),  # a usage object is read alone: the line's own counts do not fill it in
    _line(cache_hit=True),                  # answered from the gateway's own response cache: it reached no provider
    _line(status="started"), _line(status="pending"), _line(status=7000), _line(status=float("nan")),
    ["start_time", T0], 5600, "usage", None,
    {"timestamp": 1000, "input_length": 300, "output_length": 40, "hash_ids": [0, 1, 2]},  # no model, no counts
])
def test_a_line_that_is_no_usage_line_is_skipped_and_counted(tmp_path, line):
    usage: list = []
    entries, bad, repeated = read_log_counts(_write(tmp_path, [line]), usage_only=usage)
    assert (entries, bad, repeated, usage) == ([], 1, [], [])


def test_a_line_with_a_request_body_is_never_read_as_a_usage_line(tmp_path):
    """A request body makes the line a logged request: read by the replay's rules, or refused by them. One the
    replay refuses (no response, a count that is no count) is not let in as a usage line instead."""
    body = _body(random.Random(1), "openai", 2, 2, None)
    for extra in ({}, {"response": "gone"}, {"response": {"usage": {"prompt_tokens": -1}}}):
        line = _line(request=body, **extra)
        assert _one(line) is None
        usage: list = []
        assert read_log_counts(_write(tmp_path, [line]), usage_only=usage)[:2] == ([], 1) and usage == []
    # A body logged as a JSON string is one too; a placeholder that is no object is not.
    assert _one(_line(request_body=json.dumps(body))) is None
    assert _one(_line(request="redacted")) is not None and _one(_line(body=None)) is not None


def test_read_log_alone_still_counts_a_usage_line_as_unusable(tmp_path):
    """The replay's readers return what they did: only a caller that asks for usage lines gets them."""
    log = _write(tmp_path, [_line(), _line()])
    assert read_log(log) == ([], 2) and read_log_counts(log) == ([], 2, [])


@pytest.mark.parametrize("status, recorded", [(500, 500), ("failure", 500), ("error", 500), (429, 429), ("503", 503),
                                               (False, 500)])
def test_a_line_that_says_its_call_failed_is_a_failed_requests_row(tmp_path, monkeypatch, capsys, status, recorded):
    """As for a logged request: no usage is needed, and the row has no tokens, no cost and no verdict."""
    stats, _ = _import(tmp_path, monkeypatch, capsys, [
        _line(), _line(status=status, prompt_tokens=..., completion_tokens=..., prompt_tokens_details=...,
                       start_time=T0 + 5, end_time=T0 + 6)])
    assert (stats["imported"], stats["usage_only"], stats["failed"], stats["in_window"]) == (1, 1, 1, 2)
    assert _rows(tmp_path, "cause, detail, status, error, prompt_tokens, cost, session_id")[1] == \
        (None, None, recorded, f"http_{recorded}", 0, None, "chat-17")


def test_a_line_logged_twice_is_counted_once(tmp_path, monkeypatch, capsys):
    """The same id, start time and usage: one request. An id alone is not enough, and a line without an id cannot
    be told from another, so it is always kept (the replay's rule for a logged request)."""
    twice = _line(id="req-1")
    stats, _ = _import(tmp_path, monkeypatch, capsys, [
        twice, twice, twice,
        _line(id="req-1", start_time=T0 + 30, end_time=T0 + 31),  # the id again, at another time
        _line(id="req-1", completion_tokens=91),                  # ... and with other usage
        _line(), _line()])                                        # no id
    assert (stats["imported"], stats["duplicates"], stats["in_window"]) == (5, 2, 5)
    assert len(_rows(tmp_path, "id")) == 5


def test_backwards_clock_does_not_imply_zero_latency():
    e = _one(_line(end_time=T0 - 1))
    assert not e["timed"] and e["end"] == e["start"] == T0


def test_a_folder_of_logs_counts_a_line_two_files_share_once(tmp_path):
    folder = tmp_path / "logs"
    folder.mkdir()
    _write(folder, [_line(request_id="req-1"), _line(request_id="req-2", start_time=T0 + 9)], "a.jsonl")
    _write(folder, [_line(request_id="req-2", start_time=T0 + 9), _line(request_id="req-3", start_time=T0 + 20)],
           "b.jsonl")
    usage: list = []
    read_log_counts(folder, usage_only=usage)
    assert [(u["id"], u["repeats"], u["line"]) for u in usage] == [
        ("req-1", 0, "a.jsonl:1"), ("req-2", 1, "a.jsonl:2"), ("req-3", 0, "b.jsonl:2")]


@pytest.mark.parametrize("seed", range(3))
def test_a_mixed_log_gives_its_logged_requests_the_rows_they_had(seed, tmp_path, monkeypatch, capsys):
    """Usage-only lines between a log's full lines change nothing about the full lines' rows."""
    full = [{"start_time": e["start"], "end_time": e["end"], "request": e["body"], "response": e["response"],
             "request_headers": e["headers"]} for e in _traffic(seed)]
    mixed = []
    for i, line in enumerate(full):
        mixed += [line, _line(start_time=line["start_time"] + 0.5, end_time=line["end_time"] + 0.5,
                              session_id=line["request_headers"]["x-prefixwise-session-id"], id=f"u-{i}")]
    columns = ("session_id, agent_id, provider, model, cause, legit, detail, evidence, secondary_causes, "
               "prompt_tokens, cached_tokens, uncached_tokens, cache_write_tokens, completion_tokens, "
               "avoidable_tokens, avoidable_cost, cost, status, api, stream, gap_seconds, cache_age_seconds, "
               "divergence_role, divergence_index, missed_tokens, unread_write_tokens, classifier_version, edge, "
               "recorded_at")
    monkeypatch.chdir(tmp_path)
    counts = {}
    for name, lines in (("full", full), ("mixed", mixed)):
        log = _write(tmp_path, lines, f"{name}.jsonl")
        assert main(["import", "gateway", "--path", str(log), "--ledger", f"{name}.db", "--json"]) == 0
        counts[name] = json.loads(capsys.readouterr().out)
    alone, both = counts["full"], counts["mixed"]
    assert "usage_only" not in alone and both["usage_only"] == len(full)
    assert both["imported"] == alone["imported"] + len(full) and both["failed"] == alone["failed"]
    replayed = [r for r in _rows(tmp_path, columns + ", detail", "mixed.db") if r[-1] != "usage_only"]
    assert replayed == _rows(tmp_path, columns + ", detail", "full.db") and len(replayed) == len(full)


def test_since_keeps_the_usage_lines_that_ended_in_the_window(tmp_path, monkeypatch, capsys):
    """A line is in the window when its request ended at or after --since, as a logged request is; one logged
    without an end or a duration, when it started."""
    since = T0 + 100
    stats, _ = _import(tmp_path, monkeypatch, capsys, [
        _line(id="early", start_time=T0, end_time=T0 + 1), _line(id="early", start_time=T0, end_time=T0 + 1),
        _line(id="across", start_time=since - 5, end_time=since + 5),
        _line(id="untimed-before", start_time=since - 1, end_time=...),
        _line(id="untimed-in", start_time=since + 1, end_time=...),
        _line(id="late", start_time=since + 60, end_time=since + 61),
        _line(id="late", start_time=since + 60, end_time=since + 61)], "--since", str(int(since)))
    assert (stats["imported"], stats["in_window"], stats["duplicates"]) == (3, 3, 1)
    assert (stats["first"], stats["last"]) == (since, since + 61)  # the window, not before it
    assert _rows(tmp_path, "recorded_at, latency_ms") == [(since + 1, None), (since + 5, 10_000.0),
                                                          (since + 61, 1000.0)]


def test_labels_come_from_the_logged_headers_or_the_lines_own_fields(tmp_path):
    """The session and the agent, and the owner as a logged request's: headers first, then the line's fields. An
    id the proxy would refuse (over 256 characters, a control character) and an owner that is no plain label are
    left out, and the row is still recorded."""
    lines = [
        _line(session_id="from-field", agent_id="planner", team="payments", org="acme", project="checkout"),
        _line(session_id="from-field", team="payments",
              headers={"X-Prefixwise-Session-Id": "from-header", "X-Prefixwise-Agent-Id": "coder",
                       "X-Prefixwise-Team": "ml-platform"}),
        _line(session_id="s" * 257, agent_id="tab\there", team="Payments Team", org=7),
        _line(session_id=17, agent_id=None),
    ]
    usage: list = []
    read_log_counts(_write(tmp_path, lines), usage_only=usage)
    record_usage_only(usage, str(tmp_path / "l.db"))
    assert _rows(tmp_path, "session_id, agent_id, team, org, project", "l.db") == [
                    ("from-field", "planner", "payments", "acme", "checkout"),
                    ("from-header", "coder", "ml-platform", None, None),
                    ("default", "proxy", None, None, None), ("default", "proxy", None, None, None)]


def test_the_report_says_the_requests_were_not_judged_and_names_no_cause(tmp_path, monkeypatch, capsys):
    """Three requests, one of which read nothing from the cache: no miss is counted, no cause and no avoidable
    amount is named, and "no change needed" is not said."""
    lines = [_line(), _line(start_time=T0 + 10, end_time=T0 + 11, prompt_tokens_details={"cached_tokens": 0}),
             _line(start_time=T0 + 20, end_time=T0 + 21, model="claude-sonnet-4-5", session_id="chat-18")]
    monkeypatch.chdir(tmp_path)
    assert main(["import", "gateway", "--path", str(_write(tmp_path, lines))]) == 0
    out = capsys.readouterr().out
    assert "Imported 3 requests from a gateway log" in out and "3 requests, 16,800 prompt tokens, 61% from cache" in out
    assert "Not judged: 3 requests logged without a request body (a usage log)" in out
    assert "No request was judged, so avoidable waste was neither found nor ruled out." in out
    assert "3 requests were not judged: logged without a request body." in out and "Not determined." in out
    assert "About these numbers: 3 requests were logged without a request body" in out
    assert "replayed" not in out and "--by model" in out
    for claim in ("Cause not determined", "No change needed", "every miss had a legitimate cause", "Avoidable:",
                  "in the prompts", "Expected misses"):
        assert claim not in out
    led = Ledger(str(tmp_path / "prefixwise-gateway.db"))
    f = findings(led)
    assert f["usage_only"] == 3 and f["first"]["status"] == "not_determined" and not f["waste"] and not f["expected"]
    assert unexplained_share(led) is None  # not judged at all: none is a miss of unknown cause
    assert (f["summary"]["avoidable_tokens"], f["summary"]["cached_tokens"]) == (0, 10_240)
    main(["report", "--ledger", "prefixwise-gateway.db", "--share"])
    share = capsys.readouterr().out
    assert "no request was judged: avoidable waste neither found nor ruled out" in share
    assert "not judged: 3 requests logged without a request body" in share
    main(["report", "--ledger", "prefixwise-gateway.db", "--by", "model"])
    by_model = capsys.readouterr().out
    assert "gpt-6-sol" in by_model and "claude-sonnet-4-5" in by_model


def test_beside_judged_requests_the_report_covers_only_those(tmp_path, monkeypatch, capsys):
    """A log with one full line and one usage-only line: the full line is judged as ever, and nothing found among
    the judged says nothing about the other."""
    body = _body(random.Random(2), "openai", 2, 2, None)
    lines = [{"start_time": T0, "end_time": T0 + 1, "request": body, "response": _response("openai", 1, 20_000, 0)},
             _line(start_time=T0 + 10, end_time=T0 + 11)]
    monkeypatch.chdir(tmp_path)
    assert main(["import", "gateway", "--path", str(_write(tmp_path, lines))]) == 0
    out = capsys.readouterr().out
    assert "No avoidable waste found among the requests that were judged." in out
    assert "Not judged: 1 request logged without a request body" in out
    assert "every logged request that has its body was replayed" in out and "1 request was logged without" in out
    assert "No change needed" not in out and "Cause not determined" not in out
    assert _rows(tmp_path, "cause, detail") == [("first_write", None), ("unknown", "usage_only")]


def test_a_log_of_logged_requests_alone_reads_as_it_did(tmp_path, monkeypatch, capsys):
    body = _body(random.Random(3), "openai", 2, 2, None)
    monkeypatch.chdir(tmp_path)
    assert main(["import", "gateway", "--path", str(_write(tmp_path, [
        {"start_time": T0, "request": body, "response": _response("openai", 1, 20_000, 0)}]))]) == 0
    out = capsys.readouterr().out
    assert "About these numbers: every logged request was replayed through the proxy's own pipeline" in out
    assert "Not judged" not in out and "request body" not in out and "--by model" not in out
    assert "usage_only" not in findings(Ledger(str(tmp_path / "prefixwise-gateway.db")))


def test_a_log_with_no_usable_line_says_what_a_line_needs(tmp_path, monkeypatch, capsys):
    stats, err = _import(tmp_path, monkeypatch, capsys, [_line(model=...), "not json", _line(cache_hit=True)])
    assert stats is None and "no usable requests" in err and "(3 lines that are neither a request" in err
    assert "nor a usage log's line (a model, token counts and a start time)" in err
    assert not (tmp_path / "prefixwise-gateway.db").exists()
    stats, err = _import(tmp_path, monkeypatch, capsys, [_line(), _line(start_time=...)])
    assert stats["imported"] == 1 and "skipped 1 line(s) that are neither a request" in err


def test_usage_lines_are_not_imported_twice_into_one_ledger(tmp_path, monkeypatch, capsys):
    """The rule for a gateway log holds for a usage log: an existing ledger is refused without --append."""
    assert _import(tmp_path, monkeypatch, capsys, [_line()])[0]["imported"] == 1
    stats, err = _import(tmp_path, monkeypatch, capsys, [_line()])
    assert stats is None and "would count its requests twice" in err
    later = _line(start_time=T0 + 50, end_time=T0 + 51)
    assert _import(tmp_path, monkeypatch, capsys, [later], "--append")[0]["imported"] == 1
    assert len(_rows(tmp_path, "id")) == 2


def test_a_saved_report_from_before_the_count_still_compares(tmp_path, monkeypatch, capsys):
    """`report --before` reads a report saved by an earlier version, which has no `usage_only`; one whose count is
    malformed is refused."""
    from prefixwise.next_step import ReportError, load_report
    _import(tmp_path, monkeypatch, capsys, [_line()])
    main(["report", "--ledger", "prefixwise-gateway.db", "--json"])
    saved = json.loads(capsys.readouterr().out)
    assert saved["findings"]["usage_only"] == 1
    del saved["findings"]["usage_only"]
    (tmp_path / "before.json").write_text(json.dumps(saved))
    assert "usage_only" not in load_report(str(tmp_path / "before.json"))
    saved["findings"]["usage_only"] = "1"
    (tmp_path / "before.json").write_text(json.dumps(saved))
    with pytest.raises(ReportError):
        load_report(str(tmp_path / "before.json"))
