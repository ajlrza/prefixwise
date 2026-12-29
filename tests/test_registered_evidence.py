"""The evidence in a named export and a separate device snapshot stays separate."""

import pytest

from prefixwise import registry, trace_file
from prefixwise.cli import main
from test_accelerator import HEADER
from test_inspect import MARK, row, waste
from test_registry import register


def gpu_capture(tmp_path):
    path = tmp_path / f"{MARK}.csv"
    path.write_text(HEADER + "\n2026/01/01 12:00:00.000, 8745, 100 %, 800 MiB, 800 MiB\n")
    return path


@pytest.mark.parametrize("evidence", ["inferred: ", "confirmed: ", ""])
def test_device_samples_never_confirm_a_placement_verdict(tmp_path, evidence):
    path = register(tmp_path, *(waste(i, cause, 50, evidence=evidence + MARK)
                               for i, cause in enumerate(("evicted", "routing_miss"))))
    review = trace_file.inspect_file(str(path))["review"]
    assert {f["what"] for f in review["findings"]} == {"the verdict reports an eviction",
                                                      "the verdict reports a routing miss"}
    for gpu in (None, gpu_capture(tmp_path)):
        report = registry.app_report(tmp_path, "sample", "diagnose", gpu_csv=gpu)
        assert report["review"] == review and not report["findings"]
        text = registry.render("diagnose", report, True)
        assert "may be inferred" in text and "ledger report" in text
        assert "memory full" not in text and MARK not in text


def test_gpu_input_is_explicit_and_bad_header_never_prints_partial_json(tmp_path, capsys):
    register(tmp_path, row())
    bad = tmp_path / "gpu.csv"
    bad.write_text(MARK)
    assert "accelerator" not in registry.app_report(tmp_path, "sample")
    with pytest.raises(trace_file.TraceFileError):
        registry.app_report(tmp_path, "sample", "doctor", gpu_csv=bad)
    assert main(["observe", "--registry", str(tmp_path), "--app", "sample", "--gpu-csv", str(bad), "--json"]) == 2
    out = capsys.readouterr()
    assert not out.out and "header" in out.err and MARK not in out.err
