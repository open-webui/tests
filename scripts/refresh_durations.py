"""Refresh a pytest-split durations file from the JUnit reports of a CI run.

python scripts/refresh_durations.py durations/e2e.json reports/e2e-junit-*/junit.xml

Each shard's passing times are normalized against the run's median runner speed before updating the
recorded durations with an exponential moving average (0.7 previous + 0.3 normalized), so faster or
slower CI hosts do not distort packing on the next run. Failed and errored tests keep their old
entries. Skipped tests without a recorded timing are written as 0.0 so always-skipped modules stop
receiving untimed average weight, while already-timed tests keep their entries if they skip once.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent.parent
MIN_REFERENCE_TESTS = 10
MIN_REFERENCE_SECONDS = 1.0
PREVIOUS_WEIGHT = 0.7


def node_id(classname: str, name: str) -> str | None:
    """`integration.x.test_y` and `test_z[a]` as `integration/x/test_y.py::test_z[a]`."""
    parts = classname.split(".")
    for end in range(len(parts), 0, -1):
        module = Path(*parts[:end]).with_suffix(".py")
        if (ROOT / module).is_file():
            return "::".join([module.as_posix(), *parts[end:], name])
    return None


def parse_report(report: Path) -> tuple[dict[str, float], set[str]]:
    """Return passing test durations and skipped test nodeids from one shard JUnit XML."""
    passed: dict[str, float] = {}
    skipped: set[str] = set()
    if not report.is_file() or report.stat().st_size == 0:
        return passed, skipped
    for case in ElementTree.parse(report).getroot().iter("testcase"):
        test = node_id(case.get("classname", ""), case.get("name", ""))
        if not test:
            continue
        if case.find("failure") is not None or case.find("error") is not None:
            continue
        if case.find("skipped") is not None:
            skipped.add(test)
            continue
        passed[test] = round(float(case.get("time", 0)), 3)
    return passed, skipped


def refresh(durations: dict[str, float], reports: list[Path]) -> tuple[dict[str, float], int, int]:
    """Return updated durations, count of measured passing tests, and count of new zero entries."""
    shard_results = [parse_report(report) for report in reports]
    shard_factors: list[float | None] = []
    for passed, _ in shard_results:
        ratios = [
            seconds / durations[test]
            for test, seconds in passed.items()
            if durations.get(test, 0.0) >= MIN_REFERENCE_SECONDS and seconds > 0.0
        ]
        shard_factors.append(
            statistics.median(ratios) if len(ratios) >= MIN_REFERENCE_TESTS else None
        )

    known_factors = [factor for factor in shard_factors if factor is not None and factor > 0.0]
    run_median_factor = statistics.median(known_factors) if known_factors else None

    updated = dict(durations)
    seen_passed: set[str] = set()
    for (passed, _), factor in zip(shard_results, shard_factors):
        scale = (
            run_median_factor / factor
            if run_median_factor is not None and factor is not None and factor > 0.0
            else 1.0
        )
        for test, seconds in passed.items():
            normalized = seconds * scale
            previous = durations.get(test)
            if previous and previous > 0.0:
                updated[test] = round(
                    PREVIOUS_WEIGHT * previous + (1.0 - PREVIOUS_WEIGHT) * normalized, 3
                )
            else:
                updated[test] = round(normalized, 3)
            seen_passed.add(test)

    added_skipped = 0
    for _, skipped in shard_results:
        for test in skipped:
            if test not in updated and test not in seen_passed:
                updated[test] = 0.0
                added_skipped += 1

    return updated, len(seen_passed), added_skipped


def main() -> None:
    target, *reports = (Path(argument) for argument in sys.argv[1:])
    durations = json.loads(target.read_text()) if target.is_file() else {}
    updated, measured_count, skipped_count = refresh(durations, reports)
    target.write_text(json.dumps(updated, indent=4, sort_keys=True) + "\n")
    print(
        f"{measured_count} measured times and {skipped_count} skipped zeros "
        f"from {len(reports)} reports written to {target}"
    )


if __name__ == "__main__":
    main()
