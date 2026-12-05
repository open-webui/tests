"""Runs one part of a test module that scripts/shard.py cut up for the CI shards.

`--chunk=<module>:<part>/<parts>` keeps that part of the module's collected tests, and the module's
other tests are deselected. The parts are runs of the test order of about equal time, timed by
`--chunk-durations` (a test with no timing counts at the module's average), so every shard holding a
part of the module cuts it the same way and every test runs exactly once.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("sharding")
    group.addoption(
        "--chunk",
        action="append",
        default=[],
        metavar="MODULE:PART/PARTS",
        help="run only this part of the module's tests, cut along --chunk-durations",
    )
    group.addoption(
        "--chunk-durations", metavar="FILE", help="test timings the parts are cut along"
    )


def _wanted(specs: list[str]) -> dict[str, tuple[set[int], int]]:
    wanted: dict[str, tuple[set[int], int]] = {}
    for spec in specs:
        module, _, fraction = spec.rpartition(":")
        part, _, count = fraction.partition("/")
        if not module or not part.isdigit() or not count.isdigit():
            raise pytest.UsageError(f"--chunk takes <module>:<part>/<parts>, not {spec!r}")
        wanted.setdefault(module, (set(), int(count)))[0].add(int(part))
    return wanted


def _part_of_each(tests: list[pytest.Item], count: int, durations: dict[str, float]) -> list[int]:
    known = [durations[test.nodeid] for test in tests if test.nodeid in durations]
    average = sum(known) / len(known) if known else 1.0
    weights = [durations.get(test.nodeid, average) for test in tests]
    total = sum(weights) or 1.0
    parts, elapsed = [], 0.0
    for weight in weights:
        # a test belongs to the part its midpoint falls in
        parts.append(min(count, int((elapsed + weight / 2) / total * count) + 1))
        elapsed += weight
    return parts


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    wanted = _wanted(config.getoption("chunk"))
    if not wanted:
        return
    path = config.getoption("chunk_durations")
    durations = json.loads(Path(path).read_text()) if path else {}
    dropped: set[str] = set()
    for module, (chosen, count) in wanted.items():
        tests = [test for test in items if test.nodeid.split("::")[0] == module]
        for test, part in zip(tests, _part_of_each(tests, count, durations)):
            if part not in chosen:
                dropped.add(test.nodeid)
    if dropped:
        config.hook.pytest_deselected(items=[test for test in items if test.nodeid in dropped])
        items[:] = [test for test in items if test.nodeid not in dropped]
