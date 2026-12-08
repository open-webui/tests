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


SHARED_SCOPES = frozenset({"module", "package", "session"})


def _shared_fixture_entries(test: pytest.Item) -> tuple[tuple[str, int], ...]:
    """Parametrized module/package/session fixture instances a test depends on."""
    callspec = getattr(test, "callspec", None)
    if callspec is None:
        return ()
    arg2scope = getattr(callspec, "_arg2scope", {})
    fixtureinfo = getattr(test, "_fixtureinfo", None)
    name2defs = getattr(fixtureinfo, "name2fixturedefs", {}) if fixtureinfo else {}
    shared: list[tuple[str, int]] = []
    for name in sorted(callspec.indices):
        scope = arg2scope.get(name)
        scope_name = getattr(scope, "value", scope)
        if scope_name is None and name in name2defs and name2defs[name]:
            scope_name = name2defs[name][-1].scope
        if scope_name in SHARED_SCOPES:
            shared.append((name, callspec.indices[name]))
    return tuple(shared)


def _part_of_each(tests: list[pytest.Item], count: int, durations: dict[str, float]) -> list[int]:
    known = [durations[test.nodeid] for test in tests if test.nodeid in durations]
    average = sum(known) / len(known) if known else 1.0
    weights = [durations.get(test.nodeid, average) for test in tests]
    total = sum(weights) or 1.0

    # keep tests that share a varying parametrized module/package/session fixture in one block;
    # a single-value session fixture (such as Playwright's browser_name="chromium") is identical
    # on every test and would otherwise collapse the whole module into one unbreakable chunk
    entries_by_test = [_shared_fixture_entries(test) for test in tests]
    values_by_fixture: dict[str, set[int]] = {}
    for entries in entries_by_test:
        for name, value in entries:
            values_by_fixture.setdefault(name, set()).add(value)
    varying = {name for name, values in values_by_fixture.items() if len(values) > 1}

    blocks: list[list[int]] = []
    block_by_key: dict[tuple[tuple[str, int], ...], int] = {}
    for index, entries in enumerate(entries_by_test):
        key = tuple(pair for pair in entries if pair[0] in varying) or None
        if key is not None and key in block_by_key:
            blocks[block_by_key[key]].append(index)
        else:
            if key is not None:
                block_by_key[key] = len(blocks)
            blocks.append([index])

    parts = [1] * len(tests)
    elapsed = 0.0
    for indices in blocks:
        block_weight = sum(weights[index] for index in indices)
        # a block belongs to the part its midpoint falls in
        part = min(count, int((elapsed + block_weight / 2) / total * count) + 1)
        for index in indices:
            parts[index] = part
        elapsed += block_weight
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
