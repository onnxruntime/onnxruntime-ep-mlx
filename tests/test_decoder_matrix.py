"""Correctness gates and noise handling of bench/decoder_matrix.py comparisons."""

import pytest

from bench.decoder_matrix import (
    CorrectnessError,
    compare,
    merge,
    parse_footprint,
)

FOOTPRINT = """\
  Dirty      Clean  Reclaimable    Regions    Category
    ---        ---          ---        ---    ---
  95 MB    3312 KB          0 B        408    mapped file
 308 MB      35 MB       184 MB       3814    TOTAL
"""


def test_parse_footprint_separates_dirty_and_clean_rows():
    assert parse_footprint(FOOTPRINT) == {
        "mapped_file_dirty": 95 * 2**20,
        "mapped_file_clean": 3312 * 2**10,
        "total_dirty": 308 * 2**20,
        "total_clean": 35 * 2**20,
    }


def _report(tokens, decode, prompt="p"):
    return {
        "metadata": {"model_files_sha256": {"model.onnx.data": "w"}},
        "cases": [
            {
                "case": "short",
                "prompt_sha256": prompt,
                "tokens": tokens,
                "samples": {"decode_ms_per_token": decode},
            }
        ],
    }


def test_token_or_prompt_mismatch_is_a_correctness_failure():
    base = _report([1, 2, 3], [10.0, 10.0])
    rows, failures, _ = compare(base, _report([1, 9, 3], [10.0, 10.0]), 10)
    assert failures == 1 and any("differ at step 1" in row for row in rows)
    rows, failures, _ = compare(base, _report([1, 2, 3], [10.0, 10.0], prompt="q"), 10)
    assert failures == 1 and any("prompt differs" in row for row in rows)


def test_timing_flags_require_threshold_and_disjoint_samples():
    base = _report([1], [10.0, 10.2, 10.4])
    _, failures, regressions = compare(base, _report([1], [11.5, 11.6, 11.7]), 10)
    assert (failures, regressions) == (0, 1)
    rows, _, regressions = compare(base, _report([1], [10.3, 11.6, 11.7]), 10)
    assert regressions == 0 and "overlapping samples" in rows[-1]
    _, _, regressions = compare(base, _report([1], [10.8, 10.9, 11.0]), 10)
    assert regressions == 0


def test_merging_processes_requires_identical_prompt_and_tokens():
    case = {
        "case": "short",
        "prompt_sha256": "p",
        "tokens": [1, 2],
        "runs": [{}],
        "samples": {"ttft_ms": [1.0]},
    }
    merge(
        case,
        {
            "prompt_sha256": "p",
            "tokens": [1, 2],
            "runs": [{}],
            "samples": {"ttft_ms": [2.0]},
        },
    )
    assert case["samples"]["ttft_ms"] == [1.0, 2.0] and len(case["runs"]) == 2
    with pytest.raises(CorrectnessError, match="differ between processes"):
        merge(case, {"prompt_sha256": "p", "tokens": [1, 3], "runs": [], "samples": {}})
    with pytest.raises(CorrectnessError, match="prompt differs"):
        merge(case, {"prompt_sha256": "q", "tokens": [1, 2], "runs": [], "samples": {}})


def test_missing_or_empty_cases_fail_the_comparison():
    base = _report([1], [10.0, 10.0])
    empty = {"metadata": base["metadata"], "cases": []}
    _, failures, _ = compare(base, empty, 10)
    assert failures == 1
    _, failures, _ = compare(empty, empty, 10)
    assert failures == 1


def test_different_model_files_fail_the_comparison():
    new = _report([1], [10.0, 10.0])
    new["metadata"]["model_files_sha256"] = {"model.onnx.data": "other"}
    rows, failures, _ = compare(_report([1], [10.0, 10.0]), new, 10)
    assert failures == 1 and "model files differ" in rows[2]
