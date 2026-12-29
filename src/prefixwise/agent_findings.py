"""Evidence for OTLP diagnosis, separate from cache verdicts and success latency.

Three consecutive calls and 80% of at least 1,000 measured output tokens are
triage heuristics, not learned limits. Findings can describe the same spans;
never add their times or interpret them as critical-path or removable time.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import groupby

from . import trace_file
from .durations import duration
from .execution import _ordered_children, _union_ns
from .findings import share_pct


def _clock(records: list[dict], links: dict) -> tuple[int | None, dict]:
    """Project contained child offsets onto a single root, even for deep, unordered trees."""
    roots = [i for i, r in enumerate(records) if r["parent"] is None]
    if len(roots) != 1 or any(r.get("timing_invalid") or (r["duration_ns"] or 0) <= 0 for r in records):
        return None, {}
    root, = roots
    starts = {root: 0}
    pending = [root]
    while pending:
        parent = pending.pop()
        for i in links.get(parent, ()):
            offset = records[i]["siblings_start_ns"]
            if offset is None:  # missing clock or not contained in parent
                return None, {}
            starts[i] = starts[parent] + offset
            pending.append(i)
    return records[root]["duration_ns"], starts


def _failures(records, operations, root_ns, starts):
    totals = Counter(operations)
    failed = defaultdict(list)
    for i, row in enumerate(records):
        if row["failed"]:
            failed[operations[i]].append(i)
    for op, indices in sorted(failed.items()):
        count, total = len(indices), totals[op]
        label = {"execute_tool": "tool call", "invoke_agent": "agent span", "unknown": "unclassified span"}.get(
            op, f"{op} span")
        what = f"{count:,}/{total:,} {label}{'s' if total != 1 else ''} failed"
        occupied = None
        if root_ns is not None:
            occupied = _union_ns(sorted((starts[i], records[i]["duration_ns"]) for i in indices))
            what += (f"; failed spans occupied {duration(occupied)} of {duration(root_ns)} "
                     f"({share_pct(occupied / root_ns, 1)}) of root time. "
                     "Findings can overlap; this is not time saved.")
        else:
            what += "; time occupied unknown (requires one linked trace with complete, contained timings)."
        step = ("Check tool errors and timeout settings before retrying." if op == "execute_tool" else
                "Inspect the first error and check whether other failures propagated from it.")
        yield dict(kind="failure", operation=op, failed=count, total=total, occupied_ns=occupied,
                   root_ns=root_ns, what=what, next=step)


def _runs(records, links):
    # All observed siblings, not just tools. An intervening model call breaks a run.
    for parent, indices in links.items():
        if len(indices) < 3 or not any("tool" in records[i] for i in indices):
            continue
        rows = _ordered_children(records[parent], [records[i] for i in indices])
        if any(a["siblings_start_ns"] + a["duration_ns"] > b["siblings_start_ns"] for a, b in zip(rows, rows[1:])):
            continue
        for tool, group in groupby(rows, key=lambda r: r.get("tool")):
            run = list(group)
            if tool is None or len(run) < 3:
                continue
            occupied = sum(r["duration_ns"] for r in run)  # proven disjoint above
            failed = sum(r["failed"] for r in run)
            yield dict(kind="repeated_tool", tool=tool, count=len(run), failed=failed, occupied_ns=occupied,
                       what=(f"{len(run):,} consecutive calls to {tool} under one parent "
                             f"({failed:,} failed, {duration(occupied)})."),
                       next="Compare arguments and results; check the stop condition before changing retry limits.")


def _output(calls):
    calls = [r for r in calls if r["operation"] in trace_file._MODEL_CALLS]
    measured = [r for r in calls if not r["dropped"] and "output_tokens" in r]
    total = sum(r["output_tokens"] for r in measured)
    if len(measured) < 2 or total < 1000:
        return
    top = max(measured, key=lambda r: r["output_tokens"])
    tokens = top["output_tokens"]
    if 5 * tokens < 4 * total:
        return
    unknown = len(calls) - len(measured)
    timing = f" ({duration(top['duration_ns'])})" if top["duration_ns"] else ""
    yield dict(kind="output_concentration", top_tokens=tokens, total_tokens=total, measured=len(measured),
               unknown=unknown, duration_ns=top["duration_ns"],
               what=(f"One model call{timing} accounted for {tokens:,}/{total:,} measured output tokens "
                     f"({share_pct(tokens / total, 1)}). "
                     f"Coverage: {len(measured):,}/{len(calls):,} model calls, {unknown:,} unknown."),
               next="Check what the task required from this response. A large share alone does not imply waste.")


def findings(loaded: dict, links: dict, operations: list[str], calls: list[dict]) -> list[dict]:
    records = loaded["records"]
    reliable = not any(loaded["gaps"].get(key) for key in trace_file._LINK_GAPS)
    root_ns, starts = _clock(records, links) if reliable else (None, {})
    result = list(_failures(records, operations, root_ns, starts))
    if reliable:
        runs = list(_runs(records, links))
        if runs:
            longest = max(runs, key=lambda run: run["occupied_ns"])
            longest["runs"] = len(runs)
            if len(runs) > 1:
                longest["what"] += f" Longest by occupied time of {len(runs):,} such runs."
            result.append(longest)
        result.extend(_output(calls))
    # Keep untimed failures visible without assigning them a duration. Stable ties
    # put failures before runs, which may describe exactly the same spans.
    def rank(f):
        ns = f.get("occupied_ns", f.get("duration_ns"))
        if ns is None:
            return (0,) if f["kind"] == "failure" else (2,)
        return (1, -ns)

    return sorted(result, key=rank)
