"""Real-model decoder regression matrix: short/long decode, prefill and memory.

Each case runs greedy GenAI generation in a fresh process. The MLX run forbids ORT CPU fallback.
Results keep model/runtime/hardware metadata, plugin hash, prompt hash, tokens and raw samples:

    python bench/decoder_matrix.py ab --model DIR --base main.dylib --new new.dylib --output-dir D
    python bench/decoder_matrix.py run --model DIR [--library DYLIB] --output run.json
    python bench/decoder_matrix.py compare --base a.json --new b.json

`ab` and `compare` exit 2 when prompts or greedy tokens differ (correctness gate). Timing and memory
changes are flagged only when the median moves beyond --threshold and the base/new sample ranges
do not overlap; they fail the command only with --fail-on-regression.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

CORRECTNESS_EXIT = 2
MIN_WARMUPS = 3


class CorrectnessError(RuntimeError):
    """Prompt or greedy-token mismatch; exits with CORRECTNESS_EXIT, unlike other failures."""


# name: (prompt tokens, generated tokens, KV capacity or None for prompt+generated, prefill chunk)
CASES = {
    "short": (128, 256, None, None),
    "4k": (4096, 128, 32768, 2048),
    "8k": (8192, 128, 32768, 2048),
    "16k": (16384, 128, 32768, 2048),
    "32k": (32000, 128, 32768, 2048),
}
DEFAULT_CASES = "short,4k"
# (metric, display unit divisor)
METRICS = (
    ("ttft_ms", 1),
    ("decode_ms_per_token", 1),
    ("max_phys_footprint", 2**20),
    ("phys_footprint_after_decode", 2**20),
    ("mlx_peak", 2**20),
)
STEADY_SKIP = 4


def rusage() -> dict:
    """phys_footprint (dirty + compressed; what Activity Monitor and jetsam charge), lifetime
    maximum and resident set size (which also counts clean, reclaimable file-backed pages)."""
    buffer = (ctypes.c_uint64 * 80)()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buffer)) != 0:
        raise OSError("proc_pid_rusage(RUSAGE_INFO_V4) failed")
    fields = buffer[2:]
    return {
        "phys_footprint": fields[7],
        "lifetime_max_phys_footprint": fields[28],
        "resident": fields[6],
    }


_SIZE = r"([\d.]+) (B|KB|MB|GB)"
_ROW = re.compile(
    rf"^\s*{_SIZE}\s+{_SIZE}\s+{_SIZE}\s+\d+\s+(TOTAL|mapped file)\s*$", re.MULTILINE
)
_UNITS = {"B": 1, "KB": 2**10, "MB": 2**20, "GB": 2**30}


def parse_footprint(text: str) -> dict:
    """Dirty/clean bytes of the `footprint` TOTAL and `mapped file` rows. Clean mapped-file pages
    (e.g. no-copy external weights) are resident but reclaimable, so they are not footprint."""
    result = {}
    for match in _ROW.finditer(text):
        key = "total" if match[7] == "TOTAL" else "mapped_file"
        result[f"{key}_dirty"] = int(float(match[1]) * _UNITS[match[2]])
        result[f"{key}_clean"] = int(float(match[3]) * _UNITS[match[4]])
    return result


def build_prompt(tokenizer, length: int):
    from pydoc_data import topics

    import numpy as np

    question = "\n\nIn two sentences, what is the main subject of the text above?"
    corpus = "\n\n".join(topics.topics[key] for key in sorted(topics.topics))
    tail = list(tokenizer.encode(question))
    body = list(tokenizer.encode(corpus))
    if length <= len(tail) or len(body) < length - len(tail):
        raise ValueError(
            f"Cannot build a {length}-token prompt: the question needs {len(tail)} tokens and "
            f"the deterministic corpus has {len(body)}; choose a length in "
            f"({len(tail)}, {len(body) + len(tail)}]"
        )
    return np.asarray(body[: length - len(tail)] + tail, dtype=np.int32)


def run_case(args) -> dict:
    import numpy as np
    import onnxruntime_genai as og

    context, generated, capacity, chunk = CASES[args.case]
    capacity = capacity or context + generated
    mlx = None
    if args.library:
        mlx = ctypes.CDLL(str(args.library))
        for name in (
            "mlx_get_active_memory",
            "mlx_get_cache_memory",
            "mlx_get_peak_memory",
        ):
            getattr(mlx, name).argtypes = [ctypes.POINTER(ctypes.c_size_t)]
        og.register_execution_provider_library(
            "MLXExecutionProvider", str(args.library)
        )

    def snapshot() -> dict:
        result = rusage()
        for key in ("active", "cache", "peak") if mlx else ():
            value = ctypes.c_size_t()
            getattr(mlx, f"mlx_get_{key}_memory")(ctypes.byref(value))
            result[f"mlx_{key}"] = value.value
        return result

    config = og.Config(str(args.model))
    config.clear_providers()
    if mlx:
        config.append_provider("MLXExecutionProvider")
        config.overlay(
            json.dumps(
                {
                    "model": {
                        "decoder": {
                            "session_options": {"session.disable_cpu_ep_fallback": "1"}
                        }
                    }
                }
            )
        )
    start = time.perf_counter()
    model = og.Model(config)
    construction_s = time.perf_counter() - start
    prompt = build_prompt(og.Tokenizer(model), context)
    params = og.GeneratorParams(model)
    params.set_search_options(
        do_sample=False,
        batch_size=1,
        max_length=capacity,
        min_length=context + generated,
        repetition_penalty=1.0,
    )
    chunks = (
        [prompt[i : i + chunk] for i in range(0, len(prompt), chunk)]
        if chunk
        else [prompt]
    )
    runs = []
    for index in range(args.warmups + args.repetitions):
        if mlx:
            mlx.mlx_reset_peak_memory()
        generator = og.Generator(model, params)
        start = time.perf_counter()
        for part in chunks:
            generator.append_tokens(part)
        tokens, stamps = [], []
        for _ in range(generated):
            generator.generate_next_token()
            tokens.append(int(generator.get_next_tokens()[0]))
            stamps.append(time.perf_counter())
        memory = snapshot()
        footprint = None
        if index == args.warmups + args.repetitions - 1:
            footprint = parse_footprint(
                subprocess.run(
                    ["footprint", "-p", str(os.getpid())],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )
        del generator
        intervals = [(b - a) * 1000 for a, b in pairwise(stamps)]
        if index >= args.warmups:
            runs.append(
                {
                    "tokens": tokens,
                    "ttft_ms": (stamps[0] - start) * 1000,
                    "intervals_ms": intervals,
                    "after_decode": memory,
                    "footprint": footprint,
                }
            )
    if any(run["tokens"] != runs[0]["tokens"] for run in runs):
        raise CorrectnessError(f"{args.case}: greedy tokens differ between repetitions")
    return {
        "case": args.case,
        "context": context,
        "generated": generated,
        "capacity": capacity,
        "chunk": chunk,
        "construction_s": construction_s,
        "prompt_sha256": hashlib.sha256(
            np.ascontiguousarray(prompt).tobytes()
        ).hexdigest(),
        "tokens": runs[0]["tokens"],
        "runs": runs,
        "samples": {
            "ttft_ms": [run["ttft_ms"] for run in runs],
            "decode_ms_per_token": [
                statistics.median(run["intervals_ms"][STEADY_SKIP:]) for run in runs
            ],
            "max_phys_footprint": [
                run["after_decode"]["lifetime_max_phys_footprint"] for run in runs
            ],
            "phys_footprint_after_decode": [
                run["after_decode"]["phys_footprint"] for run in runs
            ],
            **(
                {"mlx_peak": [run["after_decode"]["mlx_peak"] for run in runs]}
                if mlx
                else {}
            ),
        },
    }


def metadata(model: Path, library: Path | None, warmups: int, repetitions: int) -> dict:
    def sysctl(name):
        return subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, check=True
        ).stdout.strip()

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    return {
        "model": str(model),
        "model_files_sha256": {
            str(path.relative_to(model)): sha256(path)
            for path in sorted(model.rglob("*"))
            if path.is_file()
        },
        "provider": "mlx" if library else "cpu",
        "plugin": str(library) if library else None,
        "plugin_sha256": sha256(library) if library else None,
        "hardware": sysctl("machdep.cpu.brand_string"),
        "memory_bytes": int(sysctl("hw.memsize")),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            name: version(name) for name in ("onnxruntime", "onnxruntime-genai")
        },
        "environment": {
            k: v for k, v in os.environ.items() if k.startswith("ONNXRUNTIME_EP_MLX_")
        },
        "warmups": warmups,
        "repetitions": repetitions,
    }


def check_cases(args) -> list[str]:
    names = args.cases.split(",")
    if unknown := sorted(set(names) - set(CASES)):
        raise SystemExit(f"Unknown case(s) {unknown}; choose from {', '.join(CASES)}")
    return names


def run_case_process(args, name: str, library: Path | None, repetitions: int) -> dict:
    """Run one case in a fresh process so plans, caches and allocator state start clean."""
    with tempfile.TemporaryDirectory() as scratch:
        output = Path(scratch) / "case.json"
        command = [
            sys.executable,
            __file__,
            "case",
            "--case",
            name,
            "--model",
            str(args.model),
            "--warmups",
            str(args.warmups),
            "--repetitions",
            str(repetitions),
            "--output",
            str(output),
        ]
        if library:
            command += ["--library", str(library)]
        status = subprocess.run(command, check=False).returncode
        if status == CORRECTNESS_EXIT:
            raise CorrectnessError(f"{name}: correctness check failed in {library}")
        if status:
            raise subprocess.CalledProcessError(status, command)
        return json.loads(output.read_text())


def merge(case: dict, more: dict) -> None:
    if more["prompt_sha256"] != case["prompt_sha256"]:
        raise CorrectnessError(f"{case['case']}: prompt differs between processes")
    if more["tokens"] != case["tokens"]:
        raise CorrectnessError(
            f"{case['case']}: greedy tokens differ between processes of one build"
        )
    case["runs"] += more["runs"]
    for metric, values in more["samples"].items():
        case["samples"][metric] += values


def print_case(label: str, case: dict) -> None:
    medians = {k: round(statistics.median(v), 2) for k, v in case["samples"].items()}
    print(json.dumps({"build": label, "case": case["case"], **medians}), flush=True)


def run_matrix(args) -> None:
    names = check_cases(args)
    if args.repetitions < 2:
        raise SystemExit(
            "--repetitions must be at least 2 so comparisons can estimate noise"
        )
    report = {
        "metadata": metadata(args.model, args.library, args.warmups, args.repetitions),
        "cases": [],
    }
    for name in names:
        report["cases"].append(
            run_case_process(args, name, args.library, args.repetitions)
        )
        print_case(str(args.output), report["cases"][-1])
        args.output.write_text(json.dumps(report, indent=1) + "\n")


def run_ab(args) -> tuple[dict, dict]:
    """Interleave base and new per case and round (alternating which goes first), so slow drift
    on a shared machine lands on both builds instead of looking like a regression."""
    names = check_cases(args)
    if args.rounds < 2:
        raise SystemExit(
            "--rounds must be at least 2 so comparisons can estimate noise"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    builds = {"base": args.base, "new": args.new}
    reports = {
        label: {
            "metadata": metadata(args.model, library, args.warmups, args.repetitions)
            | {"rounds": args.rounds},
            "cases": [],
        }
        for label, library in builds.items()
    }
    for name in names:
        cases = {}
        for index in range(args.rounds):
            for label in ("base", "new") if index % 2 == 0 else ("new", "base"):
                case = run_case_process(args, name, builds[label], args.repetitions)
                if label in cases:
                    merge(cases[label], case)
                else:
                    cases[label] = case
        for label, report in reports.items():
            report["cases"].append(cases[label])
            print_case(label, cases[label])
            (args.output_dir / f"{label}.json").write_text(
                json.dumps(report, indent=1) + "\n"
            )
    return reports["base"], reports["new"]


def compare(base: dict, new: dict, threshold: float) -> tuple[list[str], int, int]:
    """Markdown rows plus counts of correctness failures and flagged regressions."""
    rows = [
        "| case | metric | base | new | Δ% | base range | new range | note |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    failures = regressions = 0
    if base["metadata"].get("model_files_sha256") != new["metadata"].get(
        "model_files_sha256"
    ):
        failures += 1
        rows.append("| - | model | | | | | | ⛔ model files differ; not comparable |")
    base_cases = {case["case"]: case for case in base["cases"]}
    new_cases = {case["case"]: case for case in new["cases"]}
    if not new_cases or base_cases.keys() != new_cases.keys():
        failures += 1
        rows.append(
            f"| {','.join(base_cases) or '-'} vs {','.join(new_cases) or '-'} | cases "
            "| | | | | | ⛔ case sets differ or are empty; rerun the missing cases |"
        )
    for case in new["cases"]:
        ref = base_cases.get(case["case"])
        if ref is None:
            continue
        if ref["prompt_sha256"] != case["prompt_sha256"]:
            failures += 1
            rows.append(
                f"| {case['case']} | prompt | | | | | | ⛔ prompt differs; not comparable |"
            )
            continue
        if ref["tokens"] != case["tokens"]:
            failures += 1
            step = next(
                (
                    i
                    for i, (a, b) in enumerate(zip(ref["tokens"], case["tokens"]))
                    if a != b
                ),
                min(len(ref["tokens"]), len(case["tokens"])),
            )
            rows.append(
                f"| {case['case']} | tokens | | | | | | ⛔ greedy tokens differ at step "
                f"{step} |"
            )
        for metric, scale in METRICS:
            a, b = ref["samples"].get(metric), case["samples"].get(metric)
            if not a or not b:
                continue
            ma, mb = statistics.median(a), statistics.median(b)
            delta = (mb - ma) / ma * 100 if ma else 0.0
            note = ""
            if delta > threshold and min(b) > max(a):
                note, regressions = "🔴 regression", regressions + 1
            elif delta < -threshold and max(b) < min(a):
                note = "🟢 improvement"
            elif abs(delta) > threshold:
                note = "overlapping samples"
            unit = " MiB" if scale > 1 else ""
            rows.append(
                f"| {case['case']} | {metric}{unit} | {ma / scale:.1f} | {mb / scale:.1f} | "
                f"{delta:+.1f} | {min(a) / scale:.1f}–{max(a) / scale:.1f} | "
                f"{min(b) / scale:.1f}–{max(b) / scale:.1f} | {note} |"
            )
    return rows, failures, regressions


def report_comparison(
    base: dict, new: dict, threshold: float, fail_on_regression: bool
):
    rows, failures, regressions = compare(base, new, threshold)
    print("\n".join(rows))
    for label, report in (("base", base), ("new", new)):
        meta = report["metadata"]
        print(
            f"\n{label}: {meta['hardware']} · {meta['platform']} · plugin "
            f"{str(meta['plugin_sha256'])[:12]}",
            end="",
        )
    print()
    if failures:
        raise SystemExit(CORRECTNESS_EXIT)
    if regressions and fail_on_regression:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run, case, ab = (commands.add_parser(name) for name in ("run", "case", "ab"))
    for command in (run, case, ab):
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--warmups", type=int, default=MIN_WARMUPS)
    for command in (run, case):
        command.add_argument(
            "--library", type=Path, help="MLX EP dylib; omit to measure ORT CPU"
        )
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--repetitions", type=int, default=3)
    for command in (run, ab):
        command.add_argument(
            "--cases",
            default=DEFAULT_CASES,
            help=f"comma-separated subset of {', '.join(CASES)}",
        )
    case.add_argument("--case", choices=CASES, required=True)
    ab.add_argument("--base", type=Path, required=True, help="baseline MLX EP dylib")
    ab.add_argument("--new", type=Path, required=True, help="candidate MLX EP dylib")
    ab.add_argument("--output-dir", type=Path, required=True)
    ab.add_argument(
        "--rounds", type=int, default=3, help="alternating processes per build"
    )
    ab.add_argument(
        "--repetitions", type=int, default=2, help="measured runs per process"
    )
    diff = commands.add_parser("compare")
    diff.add_argument("--base", type=Path, required=True)
    diff.add_argument("--new", type=Path, required=True)
    for command in (ab, diff):
        command.add_argument(
            "--threshold",
            type=float,
            default=10.0,
            help="minimum median |Δ%%| to flag; sample ranges must not overlap",
        )
        command.add_argument("--fail-on-regression", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    if args.command == "compare":
        base, new = json.loads(args.base.read_text()), json.loads(args.new.read_text())
        report_comparison(base, new, args.threshold, args.fail_on_regression)
        return
    for name in ("ONNXRUNTIME_EP_MLX_TRACE", "ONNXRUNTIME_EP_MLX_GPU_CAPTURE"):
        if os.environ.get(name):
            parser.error(
                f"unset {name}; tracing and capture distort latency and memory"
            )
    if args.warmups < MIN_WARMUPS:
        parser.error(
            f"--warmups must be at least {MIN_WARMUPS} so compilation is excluded"
        )
    args.model = args.model.resolve()
    if args.command != "case":
        output = args.output_dir if args.command == "ab" else args.output
        if output.resolve().is_relative_to(args.model):
            parser.error(
                f"write results outside {args.model}; files there change its fingerprint"
            )
    libraries = ("base", "new") if args.command == "ab" else ("library",)
    for name in libraries:
        library = getattr(args, name)
        if library and not library.is_file():
            parser.error(f"--{name} {library} does not exist; build rust/ first")
        setattr(args, name, library.resolve() if library else None)
    try:
        if args.command == "case":
            args.output.write_text(json.dumps(run_case(args)) + "\n")
        elif args.command == "run":
            run_matrix(args)
        else:
            base, new = run_ab(args)
            report_comparison(base, new, args.threshold, args.fail_on_regression)
    except CorrectnessError as error:
        print(f"decoder_matrix.py: correctness failure: {error}", file=sys.stderr)
        raise SystemExit(CORRECTNESS_EXIT) from None


if __name__ == "__main__":
    main()
