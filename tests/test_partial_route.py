"""An offline fleet can show matching blocks beyond a hit, not what changing routing would save."""

import pytest

from prefixwise.engines import NOTHING, EngineFleet, SGLangEvents


def report(source, blocks, size=16, **kw):
    source.handle([1., [dict(type="BlockStored", medium="GPU", session_id="s", block_size=size,
                             block_hashes=list(blocks), **kw)]])


def pair(**kw):
    f = EngineFleet([("A", "offline-a"), ("B", "offline-b")], **kw)
    first = f.request_sent("s")
    report(f.sources[0], range(10, 16))
    assert f.request_done(first, 0, 96) == NOTHING
    return f, f.request_sent("s")


def observe(f, token, read=64, prompt=128):
    return f.partial_route(token, read, prompt, complete_ordered_replay=True)


def test_longer_prefix_does_not_change_or_consume_the_hit():
    f, token = pair()
    report(f.sources[1], range(10, 18))
    assert f.partial_route(token, 64, 128) is None  # no assurance about the replay
    result = observe(f, token)
    assert (result.previous, result.served, result.read_tokens, result.extra_prefix_tokens) == ("A", "B", 64, 32)
    assert observe(f, token) == result
    assert f.request_done(token, 64, 128) == NOTHING
    assert observe(f, token) is None


def test_stop_at_the_first_difference_and_leave_the_last_input_token():
    f, token = pair()
    report(f.sources[1], [10, 11, 12, 13, 14, 90, 91, 92])
    assert observe(f, token).extra_prefix_tokens == 16
    f, token = pair()
    report(f.sources[1], range(10, 16))
    assert observe(f, token, 64, 96).extra_prefix_tokens == 16
    assert observe(f, token, 80, 96) is None


@pytest.mark.parametrize("fault", ["same", "absent", "both", "gap", "overflow", "hybrid", "tier", "removed",
                                   "concurrent", "dynamic", "wrong size", "restart", "live", "duplicate report",
                                   "duplicate labels", "changed", "missing tail", "unknown parent", "other group"])
def test_no_claim_on_uncertain_reports(fault):
    f, token = pair(dynamic=fault == "dynamic", max_chain=7 if fault == "overflow" else 4096)
    a, b = f.sources
    if fault in ("same", "both"):
        report(a, range(10, 18))
    if fault not in ("absent", "same"):
        hashes = range(10, 17 if fault == "missing tail" else 18)
        report(b, range(40, 48) if fault == "changed" else hashes, 32 if fault == "wrong size" else 16,
               parent_block_hash=99 if fault == "unknown parent" else None, group_idx=int(fault == "other group"))
    if fault in ("gap", "restart"):
        a.handle([2., []], seq=2)
        a.handle([3., []], seq=4 if fault == "gap" else 1)
    elif fault == "hybrid":
        a.hybrid = True
    elif fault == "tier":
        b.handle([2., [dict(type="BlockStored", medium="CPU")]])
    elif fault == "removed":
        a.handle([2., [dict(type="BlockRemoved", medium="GPU", block_hashes=[11])]])
    elif fault == "concurrent":
        f.request_sent("s")
    elif fault == "live":
        b._thread = object()
    elif fault == "duplicate report":
        report(b, range(10, 18))
    elif fault == "duplicate labels":
        f.labels[1] = f.labels[0]
    assert observe(f, token) is None


@pytest.mark.parametrize("read,prompt", [(None, 128), (True, 128), (0, 128), (-1, 128), (48, 128), (65, 128),
                                         (128, 128), (129, 128), (64, "128"), (64, None), (64, 10**100)])
def test_not_a_block_aligned_partial_hit(read, prompt):
    f, token = pair()
    report(f.sources[1], range(10, 18))
    assert observe(f, token, read, prompt) is None


def test_only_offline_vllm_and_an_open_request():
    f = EngineFleet([("A", "a"), ("B", "b")], make=SGLangEvents)
    assert observe(f, f.request_sent("s")) is None
    f, token = pair()
    report(f.sources[1], range(10, 18))
    assert observe(f, [token]) is None
    assert f.partial_route(token, 64, 128, complete_ordered_replay=1) is None
    f.discard(token)
    assert observe(f, token) is None


def test_duplicate_blocks_in_either_report_are_not_a_complete_path():
    f = EngineFleet([("A", "a"), ("B", "b")])
    first = f.request_sent("s")
    report(f.sources[0], range(10, 16))
    report(f.sources[0], range(10, 16))
    f.request_done(first, 0, 96)
    token = f.request_sent("s")
    report(f.sources[1], range(10, 18))
    assert observe(f, token) is None
    f, token = pair()
    report(f.sources[1], [10, 11, 12, 13, 14, 15, 16, 16])
    assert observe(f, token) is None
