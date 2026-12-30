"""Print the pytest arguments of one CI shard of a suite, or the setup needs of selected tests.

python scripts/shard.py integration 11 1 durations/integration.json
python scripts/shard.py integration 10 1 durations/integration-postgres-redis.json \
    --exclude-marker backend_invariant
python scripts/shard.py --needs integration/apps/test_app_embeds.py ...

Whole modules are dealt to the shards, so a module's instance boots once per run. Modules that
share a package-scoped instance or a heavy optional setup (integration/apps/, integration/resolver/,
e2e/apps/, Playwright integration modules, Open Terminal integration modules) are dealt together as
one atomic group so each setup runs on a single shard. A standalone module with no timings yet is
dealt first, one per shard, each counted at the average module time; the rest follow from the
slowest down, each to the shard with the least time so far.

A standalone module that would take more than half a shard is cut into parts of at most that size,
which go to the shards like modules: a single module as long as a shard otherwise sets the length
of the whole run. Each part is the module's path plus `--chunk=<module>:<part>/<parts>`, and
harness/sharding.py keeps that part of the module's collected tests, cut along the same timings.
"""

from __future__ import annotations

import argparse
import ast
import heapq
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# a part is one module, or one of the parts of a module cut up: (module, part, parts, seconds)
Part = tuple[str, int, int, float]
# a unit dealt atomically to one shard: (parts, total_seconds, sort_key)
Unit = tuple[list[Part], float, str]

OPEN_TERMINAL_NAMES = frozenset(
    {
        "open_terminal",
        "agent_terminal",
        "native_agent_terminal",
        "grok_and_added_agent_terminal",
        "serving_open_terminal",
        "serving_agent_terminal",
        "open_terminal_binary",
    }
)
PLAYWRIGHT_NAMES = frozenset(
    {
        "serving_playwright",
        "chromium_installed",
        "sync_playwright",
        "async_playwright",
    }
)
REDIS_NAMES = frozenset({"redis_server", "RedisProcess"})
# only module calling /api/v1/memories/add on prepared_data.serving without a mock embedder
EMBEDDING_MODEL_MODULES = frozenset({"integration/migrations/test_lifecycle.py"})
# modules with tight sub-second wall-clock latency floors; run serially after -n workers finish
SERIAL_MODULES = frozenset(
    {
        "integration/footprint/test_chat_export_memory.py",
        "integration/models/test_chat_store_latency.py",
        "integration/security/test_nonblocking_search.py",
        "integration/resilience/test_slow_redis_does_not_stall_requests.py",
    }
)
# extra wall-clock seconds for the second pytest and Open WebUI boot on the serial shard
SERIAL_BOOT_SECONDS = 15.0
# extra wall-clock setup seconds for optional per-shard CI dependencies (scaled by workers)
GROUP_SETUP_SECONDS = {
    "integration/playwright": 20.0,
    "integration/apps": 5.0,
    "integration/open-terminal": 5.0,
    "e2e/apps": 5.0,
}

_TEXT_CACHE: dict[Path, str] = {}
_AST_CACHE: dict[Path, ast.Module] = {}


def _read_module(path: Path) -> str:
    text = _TEXT_CACHE.get(path)
    if text is None:
        text = path.read_text(encoding="utf-8")
        _TEXT_CACHE[path] = text
    return text


def _parse_module(path: Path) -> ast.Module:
    tree = _AST_CACHE.get(path)
    if tree is None:
        tree = ast.parse(_read_module(path))
        _AST_CACHE[path] = tree
    return tree


def _has_module_marker(path: Path, marker: str) -> bool:
    """True when top-level `pytestmark` attaches `marker` to the whole module."""
    text = _read_module(path)
    if "pytestmark" not in text or marker not in text:
        return False
    tree = _parse_module(path)
    for stmt in tree.body:
        value = None
        if isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets):
                value = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == "pytestmark":
                value = stmt.value
        elif isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == "pytestmark":
                value = stmt.value
        if value is None:
            continue
        for node in ast.walk(value):
            if isinstance(node, ast.Attribute) and node.attr == marker:
                owner = node.value
                if isinstance(owner, ast.Attribute) and owner.attr == "mark":
                    return True
                if isinstance(owner, ast.Name) and owner.id == "mark":
                    return True
    return False


def _uses_playwright(path: Path) -> bool:
    text = _read_module(path)
    if "playwright" not in text and not any(name in text for name in PLAYWRIGHT_NAMES):
        return False
    tree = _parse_module(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "harness.playwright_server" or node.module.startswith("playwright"):
                return True
        elif isinstance(node, ast.Import):
            if any(alias.name.startswith("playwright") for alias in node.names):
                return True
        elif isinstance(node, ast.Name) and node.id in PLAYWRIGHT_NAMES:
            return True
    return False


def _uses_open_terminal(path: Path) -> bool:
    text = _read_module(path)
    if not any(name in text for name in OPEN_TERMINAL_NAMES):
        return False
    tree = _parse_module(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.arg in OPEN_TERMINAL_NAMES:
            return True
        if isinstance(node, ast.Name) and node.id in OPEN_TERMINAL_NAMES:
            return True
        if isinstance(node, ast.alias) and node.name in OPEN_TERMINAL_NAMES:
            return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "getfixturevalue"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value in OPEN_TERMINAL_NAMES
        ):
            return True
    return False


def _uses_oix(module: str, path: Path) -> bool:
    if module.startswith(("integration/apps/", "e2e/apps/")):
        return True
    text = _read_module(path)
    if "harness.apps" not in text and "serving_reference_app" not in text:
        return False
    tree = _parse_module(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "harness.apps":
            return True
        if isinstance(node, ast.Name) and node.id == "serving_reference_app":
            return True
    return False


def _uses_redis(path: Path) -> bool:
    text = _read_module(path)
    if not any(name in text for name in REDIS_NAMES):
        return False
    tree = _parse_module(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in REDIS_NAMES:
            return True
        if isinstance(node, ast.Name) and node.id in REDIS_NAMES:
            return True
        if isinstance(node, ast.alias) and node.name in REDIS_NAMES:
            return True
    return False


def _uses_pgvector(path: Path) -> bool:
    return "pgvector" in _read_module(path)


def _group_key(module: str) -> str | None:
    if module in SERIAL_MODULES:
        return "integration/serial"
    if module.startswith("integration/apps/"):
        return "integration/apps"
    if module.startswith("integration/resolver/"):
        return "integration/resolver"
    if module.startswith("e2e/apps/"):
        return "e2e/apps"
    if module.startswith("e2e/") and _uses_redis(ROOT / module):
        return "e2e/redis"
    if module.startswith("integration/"):
        path = ROOT / module
        if _uses_playwright(path):
            return "integration/playwright"
        if _uses_open_terminal(path):
            return "integration/open-terminal"
    return None


def module_times(
    suite: str,
    durations: dict[str, float],
    exclude_markers: tuple[str, ...] = (),
) -> dict[str, float | None]:
    paths = sorted((ROOT / suite).rglob("test_*.py"))
    modules = [
        path.relative_to(ROOT).as_posix()
        for path in paths
        if not any(_has_module_marker(path, marker) for marker in exclude_markers)
    ]
    times: dict[str, float | None] = dict.fromkeys(modules)
    for test, seconds in durations.items():
        module = test.split("::")[0]
        if module in times:
            times[module] = (times[module] or 0.0) + seconds
    return times


def module_max_tests(durations: dict[str, float]) -> dict[str, float]:
    """Longest single test duration recorded in each module."""
    longest: dict[str, float] = {}
    for test, seconds in durations.items():
        module = test.split("::", 1)[0]
        if seconds > longest.get(module, 0.0):
            longest[module] = seconds
    return longest


def units(
    times: dict[str, float | None],
    splits: int,
    workers: int = 1,
    max_tests: dict[str, float] | None = None,
    setup_seconds: dict[str, float] | None = None,
) -> tuple[list[Unit], list[Unit]]:
    """Standalone untimed modules, and timed units (atomic groups plus split standalone modules)."""
    # Exclude 0.0 (always-skipped) modules from the average used for genuinely new untimed modules.
    known = [seconds for seconds in times.values() if seconds]
    average = sum(known) / len(known) if known else 1.0
    total = sum(average if seconds is None else seconds for seconds in times.values())
    divisor = max(2.0, workers * 1.5)
    largest = total / splits / divisor if total > 0 else 1.0
    setup_map = {**GROUP_SETUP_SECONDS, **(setup_seconds or {})}

    grouped: dict[str, list[tuple[str, float]]] = {}
    new: list[Unit] = []
    timed: list[Unit] = []

    for module, seconds in times.items():
        key = _group_key(module)
        if key is not None:
            grouped.setdefault(key, []).append((module, average if seconds is None else seconds))
        elif seconds is None:
            new.append(([(module, 1, 1, average)], average, module))
        else:
            max_test = (max_tests or {}).get(module, 0.0)
            # Never split finer than the module's longest single test, which cannot be cut.
            ceiling = max(largest, max_test)
            count = 1 if seconds <= max(largest, max_test * 1.25) else math.ceil(seconds / ceiling)
            if count == 1:
                timed.append(([(module, 1, 1, seconds)], seconds, f"{module}:1"))
            else:
                first_seconds = max(seconds / count, max_test)
                rest_seconds = (seconds - first_seconds) / (count - 1)
                for part in range(1, count + 1):
                    part_seconds = first_seconds if part == 1 else rest_seconds
                    timed.append(
                        ([(module, part, count, part_seconds)], part_seconds, f"{module}:{part}")
                    )

    for key, members in sorted(grouped.items()):
        if key == "integration/serial":
            # Serial modules run alone after parallel workers finish and pay one extra boot.
            raw = sum(seconds for _, seconds in members)
            weight = (raw + SERIAL_BOOT_SECONDS) * max(1, workers)
            timed.append(
                (
                    [(module, 1, 1, seconds * max(1, workers)) for module, seconds in members],
                    weight,
                    key,
                )
            )
            continue
        setup_penalty = setup_map.get(key, 0.0) * max(1, workers)
        weight = sum(seconds for _, seconds in members) + setup_penalty
        timed.append(([(module, 1, 1, seconds) for module, seconds in members], weight, key))

    return new, timed


def shards(
    times: dict[str, float | None],
    splits: int,
    workers: int = 1,
    max_tests: dict[str, float] | None = None,
    setup_seconds: dict[str, float] | None = None,
) -> list[list[Part]]:
    new, timed = units(
        times, splits, workers=workers, max_tests=max_tests, setup_seconds=setup_seconds
    )
    timed.sort(key=lambda unit: (-unit[1], unit[2]))
    groups: list[list[Part]] = [[] for _ in range(splits)]
    heap = [(0.0, group) for group in range(splits)]
    for unit_parts, weight, _ in new + timed:
        total, group = heapq.heappop(heap)
        groups[group].extend(unit_parts)
        heapq.heappush(heap, (total + weight, group))
    return [sorted(group) for group in groups]


def arguments(group: list[Part], durations: str) -> list[str]:
    weights: dict[str, float] = {}
    for module, _, _, seconds in group:
        weights[module] = weights.get(module, 0.0) + seconds
    # Slowest modules first so xdist schedules long scopes at the start of a shard.
    modules = sorted(weights, key=lambda module: (-weights[module], module))
    held = {module: [part for name, part, _, _ in group if name == module] for module in modules}
    chunks = [
        f"--chunk={module}:{part}/{count}"
        for module, part, count, _ in group
        if len(held[module]) < count
    ]
    return modules + (chunks + [f"--chunk-durations={durations}"] if chunks else [])


def _expand_selected(items: list[str]) -> list[tuple[str, Path]]:
    found: dict[str, Path] = {}
    for item in items:
        if item.startswith("-"):
            continue
        target = ROOT / item.split("::", 1)[0]
        if target.is_dir():
            for path in sorted(target.rglob("test_*.py")):
                found[path.relative_to(ROOT).as_posix()] = path
        elif target.is_file() and target.suffix == ".py":
            found[target.relative_to(ROOT).as_posix()] = target
    return sorted(found.items())


def needs(items: list[str]) -> dict[str, bool]:
    """Which optional CI setup steps the selected test paths require."""
    modules = _expand_selected(items)
    return {
        "needs_browser": any(
            module.startswith("e2e/") or _uses_playwright(path) for module, path in modules
        ),
        "needs_oix": any(_uses_oix(module, path) for module, path in modules),
        "needs_open_terminal": any(_uses_open_terminal(path) for _, path in modules),
        "needs_redis": any(_uses_redis(path) for _, path in modules),
        "needs_embedding_model": any(module in EMBEDDING_MODEL_MODULES for module, _ in modules),
        "needs_pgvector": any(_uses_pgvector(path) for _, path in modules),
    }


def split_serial(items: list[str]) -> tuple[list[str], list[str]]:
    """Split pytest arguments into parallel-safe args and serial-only latency-floor targets."""
    parallel: list[str] = []
    serial: list[str] = []
    for item in items:
        if not item.startswith("-") and item.split("::", 1)[0] in SERIAL_MODULES:
            serial.append(item)
        else:
            parallel.append(item)
    return parallel, serial


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--needs":
        for key, value in needs(sys.argv[2:]).items():
            print(f"{key}={'true' if value else 'false'}")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--split-serial":
        parallel, serial = split_serial(sys.argv[2:])
        print(f"parallel_tests={' '.join(parallel)}")
        print(f"serial_tests={' '.join(serial)}")
        return

    parser = argparse.ArgumentParser(description="Compute CI test shard arguments or setup needs.")
    parser.add_argument(
        "--exclude-marker",
        action="append",
        default=[],
        metavar="MARKER",
        help="exclude modules whose module-level pytestmark includes MARKER",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel xdist workers per shard (cuts modules smaller to avoid stragglers)",
    )
    parser.add_argument("suite")
    parser.add_argument("splits", type=int)
    parser.add_argument("group", type=int)
    parser.add_argument("durations")
    parsed = parser.parse_args()

    durations_map = json.loads((ROOT / parsed.durations).read_text())
    times = module_times(
        parsed.suite,
        durations_map,
        exclude_markers=tuple(parsed.exclude_marker),
    )
    # Postgres+Redis shards already overlap apt mirror setup with Python installs.
    setup_overrides = (
        {"integration/playwright": 8.0} if "backend_invariant" in parsed.exclude_marker else None
    )
    print(
        " ".join(
            arguments(
                shards(
                    times,
                    parsed.splits,
                    workers=parsed.workers,
                    max_tests=module_max_tests(durations_map),
                    setup_seconds=setup_overrides,
                )[parsed.group - 1],
                parsed.durations,
            )
        )
    )


if __name__ == "__main__":
    main()
