"""Runs one part of a test module that scripts/shard.py cut up for the CI shards, and provides
duration-aware pytest-xdist worker scheduling when `--xdist-durations` is given.

`--chunk=<module>:<part>/<parts>` keeps that part of the module's collected tests, and the module's
other tests are deselected. The parts are runs of the test order of about equal time, timed by
`--chunk-durations` (a test with no timing counts at the module's average), so every shard holding a
part of the module cuts it the same way and every test runs exactly once.

`--xdist-durations=<file>` activates a duration-aware xdist scheduler that keeps modules with
module-, package- or class-scoped fixtures atomic while dispatching pure session/function modules
at test granularity, slowest first, with bounded per-worker lookahead.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

SHARED_SCOPES = frozenset({"module", "package", "session"})
MODULE_LIKE_SCOPES = frozenset({"module", "package", "class"})
SHARED_INSTANCE_FIXTURES = frozenset({"instance_with", "package_instance_with", "resolver"})
LOOKAHEAD_SECONDS = 15.0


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
    group.addoption(
        "--xdist-durations",
        metavar="FILE",
        help="test timings for duration-aware xdist worker scheduling",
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


def _fixture_decorator_scope(decorator: ast.expr) -> str | None:
    if not isinstance(decorator, ast.Call):
        return None
    func = decorator.func
    is_fixture = (isinstance(func, ast.Attribute) and func.attr == "fixture") or (
        isinstance(func, ast.Name) and func.id == "fixture"
    )
    if not is_fixture:
        return None
    for keyword in decorator.keywords:
        if keyword.arg == "scope" and isinstance(keyword.value, ast.Constant):
            if isinstance(keyword.value.value, str):
                return keyword.value.value
    return None


def _referenced_fixtures(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names = {arg.arg for arg in node.args.args + node.args.kwonlyargs}
    for decorator in node.decorator_list:
        if (
            isinstance(decorator, ast.Call)
            and isinstance(decorator.func, ast.Attribute)
            and decorator.func.attr == "usefixtures"
        ):
            for arg in decorator.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    names.add(arg.value)
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "getfixturevalue"
            and child.args
            and isinstance(child.args[0], ast.Constant)
            and isinstance(child.args[0].value, str)
        ):
            names.add(child.args[0].value)
    return names


def _conftest_instance_fixtures(
    root: Path, directory: Path, cache: dict[Path, frozenset[str]]
) -> frozenset[str]:
    cached = cache.get(directory)
    if cached is not None:
        return cached
    parent_names = (
        SHARED_INSTANCE_FIXTURES
        if directory == root or directory.parent == directory
        else _conftest_instance_fixtures(root, directory.parent, cache)
    )
    conftest = directory / "conftest.py"
    if not conftest.is_file():
        cache[directory] = parent_names
        return parent_names
    tree = ast.parse(conftest.read_text(encoding="utf-8"))
    deps: dict[str, set[str]] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            deps[stmt.name] = _referenced_fixtures(stmt)
    scoped = set(parent_names)
    changed = True
    while changed:
        changed = False
        for name, refs in deps.items():
            if name not in scoped and (refs & scoped):
                scoped.add(name)
                changed = True
    result = frozenset(scoped)
    cache[directory] = result
    return result


def _module_needs_scope(
    root: Path,
    module: str,
    conftest_cache: dict[Path, frozenset[str]],
    module_cache: dict[str, bool],
) -> bool:
    cached = module_cache.get(module)
    if cached is not None:
        return cached
    path = root / module
    if not path.is_file():
        module_cache[module] = True
        return True
    tree = ast.parse(path.read_text(encoding="utf-8"))
    shared = _conftest_instance_fixtures(root, path.parent, conftest_cache)
    needs_scope = False
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            needs_scope = True
            break
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(
                _fixture_decorator_scope(dec) in MODULE_LIKE_SCOPES for dec in stmt.decorator_list
            ):
                needs_scope = True
                break
            if _referenced_fixtures(stmt) & shared:
                needs_scope = True
                break
    module_cache[module] = needs_scope
    return needs_scope


def _make_duration_scheduler(config: pytest.Config, log, durations_path: Path):
    from xdist.scheduler.loadscope import LoadScopeScheduling

    class DurationLoadScheduling(LoadScopeScheduling):
        """Dispatches work units slowest-first by recorded duration with bounded lookahead."""

        def __init__(self, cfg: pytest.Config, logger) -> None:
            super().__init__(cfg, logger)
            self._root = Path(cfg.rootpath)
            resolved = durations_path if durations_path.is_file() else self._root / durations_path
            self._durations: dict[str, float] = (
                json.loads(resolved.read_text(encoding="utf-8")) if resolved.is_file() else {}
            )
            self._conftest_cache: dict[Path, frozenset[str]] = {}
            self._module_cache: dict[str, bool] = {}
            self._item_seconds: dict[str, float] = {}

        def _split_scope(self, nodeid: str) -> str:
            module = nodeid.split("::", 1)[0]
            if _module_needs_scope(self._root, module, self._conftest_cache, self._module_cache):
                return super()._split_scope(nodeid)
            return nodeid

        def _pending_seconds(self, node) -> float:
            return sum(
                self._item_seconds.get(nodeid, 1.0)
                for work_unit in self.assigned_work[node].values()
                for nodeid, completed in work_unit.items()
                if not completed
            )

        def _assign_work_unit(self, node, *, last: bool = False) -> None:
            assert self.workqueue
            scope, work_unit = self.workqueue.popitem(last=last)
            assigned_to_node = self.assigned_work.setdefault(node, {})
            assigned_to_node[scope] = work_unit
            worker_collection = self.registered_collections[node]
            nodeids_indexes = [
                worker_collection.index(nodeid)
                for nodeid, completed in work_unit.items()
                if not completed
            ]
            if not nodeids_indexes:
                raise RuntimeError("Trying to assign a work unit with no pending items to a node")
            node.send_runtest_some(nodeids_indexes)

        def _reschedule(self, node) -> None:
            if node.shutting_down or node not in self.registered_collections:
                return
            if not self.workqueue:
                node.shutdown()
                return
            pending = self._pending_of(self.assigned_work[node])
            if pending >= 2:
                return
            # Avoid stacking a second slow unit behind a slow pending test just for xdist lookahead.
            pick_shortest = pending == 1 and self._pending_seconds(node) > LOOKAHEAD_SECONDS
            self._assign_work_unit(node, last=pick_shortest)

        def schedule(self) -> None:
            assert self.collection_is_completed
            if self.collection is not None:
                for node in self.nodes:
                    self._reschedule(node)
                for node in self.nodes:
                    self._reschedule(node)
                return

            if not self._check_nodes_have_same_collection():
                self.log("**Different tests collected, aborting run**")
                return

            self.collection = list(next(iter(self.registered_collections.values())))
            if not self.collection:
                return

            known = [
                self._durations[nodeid]
                for nodeid in self.collection
                if self._durations.get(nodeid, 0.0) > 0.0
            ]
            default_seconds = sum(known) / len(known) if known else 1.0
            self._item_seconds = {
                nodeid: self._durations.get(nodeid, default_seconds) for nodeid in self.collection
            }

            unsorted_workqueue: dict[str, dict[str, bool]] = {}
            for nodeid in self.collection:
                scope = self._split_scope(nodeid)
                unsorted_workqueue.setdefault(scope, {})[nodeid] = False

            for scope, nodeids in sorted(
                unsorted_workqueue.items(),
                key=lambda item: (
                    -sum(self._item_seconds[nodeid] for nodeid in item[1]),
                    item[0],
                ),
            ):
                self.workqueue[scope] = nodeids

            nodes = [node for node in self.nodes if node in self.registered_collections]
            extra_nodes = len(nodes) - len(self.workqueue)
            if extra_nodes > 0:
                self.log(f"Shutting down {extra_nodes} nodes")
                for unused_node in nodes[-extra_nodes:]:
                    del self.assigned_work[unused_node]
                    self.log(f"Shutting down unused node {unused_node}")
                    unused_node.shutdown()
                nodes = nodes[:-extra_nodes]

            for node in nodes:
                self._assign_work_unit(node)

            # Workers block on nextitem when only 1 test is queued; fill with the shortest units.
            need_lookahead = sorted(
                (node for node in nodes if self._pending_of(self.assigned_work[node]) < 2),
                key=self._pending_seconds,
            )
            for node in need_lookahead:
                if not self.workqueue:
                    break
                self._assign_work_unit(node, last=True)

            if not self.workqueue:
                for node in self.nodes:
                    node.shutdown()

    return DurationLoadScheduling(config, log)


@pytest.hookimpl(optionalhook=True, tryfirst=True)
def pytest_xdist_make_scheduler(config: pytest.Config, log):
    path = config.getoption("xdist_durations", default=None)
    if not path:
        return None
    return _make_duration_scheduler(config, log, Path(path))
