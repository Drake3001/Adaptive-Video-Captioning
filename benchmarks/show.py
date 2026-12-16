"""Print a benchmark report: per-mode summary, optionally one task's records.

    uv run python -m benchmarks.show output/benchmarks/bench_preprocess_config_both_<stamp>.json
    uv run python -m benchmarks.show <report> --task v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _stat(stat: dict[str, Any] | None) -> str:
    if not stat:
        return "n=0"
    return f"n={stat['n']} median={stat['median']} p95={stat['p95']} max={stat['max']}"


def format_summary(report: dict[str, Any]) -> str:
    lines = [
        f"stage={report['stage']} tasks={report['task_count']} runs/mode={report['runs_per_mode']}"
    ]
    for mode, data in report["modes"].items():
        overall = data["overall"]
        sampling = data["settings"]["preprocessing"]["sampling"]
        allocation = (sampling.get("allocation") or {}).get("method")
        method = sampling["method"] if sampling["method"] == "uniform" else f"adaptive/{allocation}"
        lines.append(
            f"[{mode}] sampling={method} wall_s={overall['wall_s']} "
            f"tasks/s={overall['throughput']['tasks_per_s']} status={overall['status']} "
            f"failed_stage={overall['failed_stage']} measured={overall['with_metrics']}/{overall['tasks']}"
        )
        for name, stat in overall["timings_s"].items():
            lines.append(f"  {name:<13} {_stat(stat)}")
    return "\n".join(lines)


def task_records(report: dict[str, Any], task_id: str) -> list[dict[str, Any]]:
    """The records of ``task_id`` in every mode and run, labelled with both."""
    found = []
    for mode, data in report["modes"].items():
        for run in data["runs"]:
            found.extend(
                {"mode": mode, "run": run["run"], **record}
                for record in run["tasks"]
                if record["task_id"] == task_id
            )
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.show", description=__doc__.split("\n\n")[0])
    parser.add_argument("report", type=Path)
    parser.add_argument("--task", help="print this task's records")
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    print(format_summary(report))
    if args.task:
        records = task_records(report, args.task)
        if not records:
            ids = sorted({r["task_id"] for d in report["modes"].values() for run in d["runs"] for r in run["tasks"]})
            print(f"task {args.task!r} not found; available: {', '.join(ids)}", file=sys.stderr)
            return 1
        print(json.dumps(records, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
