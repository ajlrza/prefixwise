"""Print a synthetic OTLP export: two chats around six failed tool calls."""

import json


def span(number, op, start, end, *, output=None):
    origin = 1_700_000_000
    attrs = [{"key": "gen_ai.operation.name", "value": {"stringValue": op}}]
    record = {
        "traceId": f"{1:032x}", "spanId": f"{number:016x}", "name": op,
        "startTimeUnixNano": str((origin + start) * 10**9),
        "endTimeUnixNano": str((origin + end) * 10**9), "attributes": attrs,
    }
    if number != 1:
        record["parentSpanId"] = f"{1:016x}"
    if op == "execute_tool":
        attrs.append({"key": "gen_ai.tool.name", "value": {"stringValue": "lookup"}})
        record["status"] = {"code": 2}
    if output is not None:
        attrs.append({"key": "gen_ai.usage.output_tokens", "value": {"intValue": str(output)}})
    return record


if __name__ == "__main__":
    spans = [span(1, "invoke_agent", 0, 399), span(2, "chat", 0, 90, output=300)]
    for i in range(6):
        spans.append(span(i + 3, "execute_tool", 90 + i * 30, 120 + i * 30))
    spans.append(span(9, "chat", 270, 399, output=9000))
    print(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}))
