"""Print the pytest arguments of one CI shard of a suite.

python scripts/shard.py integration 10 1 durations/integration.json

Whole modules are dealt to the shards, so a module's instance boots once per run. A module with no
timings yet is dealt first, one per shard, each counted at the average module time; the rest follow
from the slowest down, each to the shard with the least time so far. Contiguous chunks of the test
order put a whole folder of new slow tests, all counted at the average test time, into one shard.

A module that would take more than half a shard is cut into parts of at most that size, which go to
the shards like modules: a single module as long as a shard otherwise sets the length of the whole
run. Each part is the module's path plus `--chunk <module>:<part>/<parts>`, and harness/sharding.py
keeps that part of the module's collected tests, cut along the same timings.
"""

from __future__ import annotations

import heapq
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# a part is one module, or one of the parts of a module cut up: (module, part, parts, seconds)
Part = tuple[str, int, int, float]


def module_times(suite: str, durations: dict[str, float]) -> dict[str, float | None]:
    paths = (ROOT / suite).rglob("test_*.py")
    modules = sorted(path.relative_to(ROOT).as_posix() for path in paths)
    times: dict[str, float | None] = dict.fromkeys(modules)
    for test, seconds in durations.items():
        module = test.split("::")[0]
        if module in times:
            times[module] = (times[module] or 0.0) + seconds
    return times


def parts(times: dict[str, float | None], splits: int) -> tuple[list[Part], list[Part]]:
    """The untimed modules, and the timed ones cut into parts of at most half a shard."""
    known = [seconds for seconds in times.values() if seconds is not None]
    average = sum(known) / len(known) if known else 1.0
    largest = (
        sum(average if seconds is None else seconds for seconds in times.values()) / splits / 2
    )
    new = [(module, 1, 1, average) for module, seconds in times.items() if seconds is None]
    timed = []
    for module, seconds in times.items():
        if seconds is None:
            continue
        count = max(1, math.ceil(seconds / largest))
        timed += [(module, part, count, seconds / count) for part in range(1, count + 1)]
    return new, timed


def shards(times: dict[str, float | None], splits: int) -> list[list[Part]]:
    new, timed = parts(times, splits)
    timed.sort(key=lambda part: (-part[3], part[0], part[1]))
    groups: list[list[Part]] = [[] for _ in range(splits)]
    heap = [(0.0, group) for group in range(splits)]
    for part in new + timed:
        total, group = heapq.heappop(heap)
        groups[group].append(part)
        heapq.heappush(heap, (total + part[3], group))
    return [sorted(group) for group in groups]


def arguments(group: list[Part], durations: str) -> list[str]:
    modules = sorted({module for module, _, _, _ in group})
    held = {module: [part for name, part, _, _ in group if name == module] for module in modules}
    chunks = [
        f"--chunk={module}:{part}/{count}"
        for module, part, count, _ in group
        if len(held[module]) < count
    ]
    return modules + (chunks + [f"--chunk-durations={durations}"] if chunks else [])


def main() -> None:
    suite, splits, group, durations = sys.argv[1:]
    times = module_times(suite, json.loads((ROOT / durations).read_text()))
    print(" ".join(arguments(shards(times, int(splits))[int(group) - 1], durations)))


if __name__ == "__main__":
    main()
