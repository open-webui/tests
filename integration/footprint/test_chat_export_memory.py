"""Regression: Export Chats took gigabytes of server memory and stalled every other request.

open-webui/open-webui#35451, fix PR #35456. Export Chats (Settings, Data Controls) streams the
account's chats, but it loaded and decoded them 100 at a time, whatever their size. A few dozen
long agent chats then raised server memory by gigabytes for each export and held up every other
request on the instance while a batch was decoded. An admin expects the export to finish with
every chat in it, the server to hold about one large chat at a time instead of the whole export,
and other requests to keep being answered meanwhile.

One account holds copies of the stored 10 MB fat chat and one small chat, another a single copy,
on an instance of its own. The process size keeps memory the server already let go of, so the
memory check reads the peak of the server's Python heap (`harness.process_probe.heap_probing`)
during each export and compares the many-chat export with the one-chat export. The stall check
asks the server for its health over and over while each export runs and compares the median of
three interleaved rounds of slowest answers, with the single chat exported as many times as the
large export holds chats in each round. Comparing the median across rounds keeps a single busy
runner spike from failing the fixed export, while a real batch stall shows up in every round. A
full garbage collection pauses the server for a few hundred ms whenever it falls, during either
export or none, so the server reports its collections and the time they took is not counted as a
held-up answer.

Discriminates: passes on the fix as merged into dev (209ffacbf2) and on dev 6bfbbfa225, fails on
880f9aaab3 just before it and on dev 6bfbbfa225 with the export fix undone (the export of 32
large chats peaks at thirteen times the heap of exporting one chat, and a health check waits well
over three times as long besides garbage collection in every round).
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from harness.actors import Actor, admin_of, create_user
from harness.fat_chats import import_fat_chat, stored_manifest
from harness.instance import LaunchedInstance
from harness.plugins import installed_function
from harness.process_probe import HeapProbe, Probe, heap_probing

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

FAT_CHAT = "fat-10mb"
LARGE_CHATS = 32
# the fix still holds one large chat at a time, and its export shares the heap with the request
MAX_PEAK_IN_LARGE_CHATS = 3
MAX_STALL_IN_LARGE_CHATS = 3
# below this a slowest answer is noise on a busy runner, not a held-up request
STALL_FLOOR = 0.15
# one-chat exports as many as the large export's chats, so both slowest answers draw on as many
ONE_CHAT_EXPORTS = LARGE_CHATS
# median across interleaved rounds absorbs a single busy-runner spike without loosening the floor
STALL_ROUNDS = 3

COLLECTION_PROBE = """
import gc
import json
import time

collections = []
started = []


def _timed(phase, info):
    if info["generation"] != 2:
        return
    if phase == "start":
        started[:] = [time.monotonic()]
    elif started:
        collections.append((started.pop(), time.monotonic()))


class Pipe:
    async def pipe(self, body: dict) -> str:
        if body["messages"][-1]["content"] == "start":
            collections.clear()
            if _timed not in gc.callbacks:
                gc.callbacks.append(_timed)
            return json.dumps({"collecting": True})
        if _timed in gc.callbacks:
            gc.callbacks.remove(_timed)
        return json.dumps({"collections": collections})
"""


class CollectionProbe(Probe):
    @contextmanager
    def collections(self) -> Iterator[list[tuple[float, float]]]:
        """When the server ran each full garbage collection while the block ran, by its clock."""
        ran: list[tuple[float, float]] = []
        self._ask("start")
        try:
            yield ran
        finally:
            ran.extend(tuple(collection) for collection in self._ask("stop")["collections"])


class ExportingAccount:
    def __init__(self, instance: LaunchedInstance, large_chats: int):
        self.actor: Actor = create_user(instance)
        self.large_chat_ids = [
            import_fat_chat(instance, self.actor, FAT_CHAT).chat_id for _ in range(large_chats)
        ]
        with self.actor.client() as client:
            created = client.post("/api/v1/chats/new", json={"chat": {"title": "A small chat"}})
        assert created.status_code == 200, created.text
        self.small_chat_id = created.json()["id"]

    def export(self, into: Path | None = None) -> None:
        """Download Export Chats, writing it to `into` when given or discarding the stream."""
        with self.actor.client() as client:
            with client.stream("GET", "/api/v1/chats/all", timeout=120) as exported:
                assert exported.status_code == 200, exported.read().decode()
                if into is None:
                    for _ in exported.iter_raw():
                        pass
                else:
                    with into.open("wb") as file:
                        for chunk in exported.iter_raw():
                            file.write(chunk)


class HealthChecks:
    """Asks the server for its health in a loop until stopped; keeps when each answer took."""

    def __init__(self, instance: LaunchedInstance):
        self.instance = instance
        self.stopped = threading.Event()
        self.started = threading.Event()
        self.answers: list[tuple[float, float]] = []
        self.answered = 0
        self.failures: list[str] = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        with self.instance.client() as client:
            # warm up the client connection before the export begins so setup does not skew timings
            first = client.get("/health", timeout=30)
            if first.status_code != 200:
                self.failures.append(f"HTTP {first.status_code}")
            self.started.set()
            while not self.stopped.is_set():
                started = time.monotonic()
                answer = client.get("/health", timeout=30)
                self.answers.append((started, time.monotonic()))
                if answer.status_code == 200:
                    self.answered += 1
                else:
                    self.failures.append(f"HTTP {answer.status_code}")
                time.sleep(0.005)

    def __enter__(self) -> "HealthChecks":
        self.thread.start()
        assert self.started.wait(timeout=30), "the health check loop did not start"
        return self

    def __exit__(self, *_) -> None:
        self.stopped.set()
        self.thread.join(timeout=60)

    def slowest_besides(self, collections: list[tuple[float, float]]) -> float:
        """The longest wait for an answer, less the full garbage collections that fell into it."""
        slowest = 0.0
        for started, finished in self.answers:
            collecting = sum(
                max(0.0, min(finished, collection_finished) - max(started, collection_started))
                for collection_started, collection_finished in collections
            )
            slowest = max(slowest, finished - started - collecting)
        return slowest


@pytest.fixture(scope="module")
def export_instance(instance_with) -> LaunchedInstance:
    return instance_with({"WEBUI_NAME": "Export footprint"})


@pytest.fixture(scope="module")
def one_large_chat(export_instance) -> ExportingAccount:
    account = ExportingAccount(export_instance, 1)
    # the first export loads what any export needs, which is no part of an export's own cost
    account.export()
    return account


@pytest.fixture(scope="module")
def many_large_chats(export_instance) -> ExportingAccount:
    return ExportingAccount(export_instance, LARGE_CHATS)


@pytest.fixture(scope="module")
def heap(export_instance) -> Iterator[HeapProbe]:
    with heap_probing(admin_of(export_instance)) as probe:
        yield probe


@pytest.fixture(scope="module")
def garbage_collections(export_instance) -> Iterator[CollectionProbe]:
    admin = admin_of(export_instance)
    with installed_function(admin, COLLECTION_PROBE) as function_id:
        with admin.client() as client:
            client.get("/api/models").raise_for_status()  # registers the pipe as a model
        yield CollectionProbe(admin, function_id)


def _exported_chats(path: Path) -> list[dict]:
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def test_an_export_of_many_large_chats_holds_every_chat_and_about_one_at_a_time(
    one_large_chat, many_large_chats, heap, tmp_path
):
    exported_file = tmp_path / "many.ndjson"
    with heap.peak() as one_chat_peak:
        one_large_chat.export()
    with heap.peak() as many_chats_peak:
        many_large_chats.export(exported_file)

    exported = _exported_chats(exported_file)
    exported_ids = [chat["id"] for chat in exported]
    assert len(exported_ids) == len(set(exported_ids)), "the export holds a chat twice"
    expected = {*many_large_chats.large_chat_ids, many_large_chats.small_chat_id}
    assert expected <= set(exported_ids), (
        f"the export is missing {len(expected - set(exported_ids))} of the account's chats"
    )
    messages = stored_manifest(FAT_CHAT)["messages"]
    for chat in exported:
        if chat["id"] in many_large_chats.large_chat_ids:
            kept = len(chat["chat"]["history"]["messages"])
            assert kept == messages, f"an exported large chat holds {kept} of {messages} messages"

    assert one_chat_peak.bytes, "the heap probe saw no memory taken by the one-chat export"
    assert many_chats_peak.bytes <= MAX_PEAK_IN_LARGE_CHATS * one_chat_peak.bytes, (
        f"exporting {LARGE_CHATS} large chats took {many_chats_peak.bytes / 1e6:.0f} MB of "
        f"server memory at once, {many_chats_peak.bytes / one_chat_peak.bytes:.1f} times the "
        f"{one_chat_peak.bytes / 1e6:.0f} MB of exporting one"
    )


def _slowest_health_during(
    export_instance: LaunchedInstance,
    garbage_collections: CollectionProbe,
    work: Callable[[], object],
) -> float:
    with garbage_collections.collections() as collections:
        with HealthChecks(export_instance) as checks:
            work()
    assert checks.answered, "no health check was answered during the export"
    assert not checks.failures, f"health checks failed during the export: {checks.failures}"
    return checks.slowest_besides(collections)


def test_other_requests_keep_being_answered_while_large_chats_export(
    export_instance, one_large_chat, many_large_chats, garbage_collections
):
    def export_one_chat_many_times() -> None:
        for _ in range(ONE_CHAT_EXPORTS):
            one_large_chat.export()

    one_runs = []
    many_runs = []
    for _ in range(STALL_ROUNDS):
        one_runs.append(
            _slowest_health_during(export_instance, garbage_collections, export_one_chat_many_times)
        )
        many_runs.append(
            _slowest_health_during(export_instance, garbage_collections, many_large_chats.export)
        )

    one_slowest = statistics.median(one_runs)
    many_slowest = statistics.median(many_runs)
    allowed = max(MAX_STALL_IN_LARGE_CHATS * one_slowest, STALL_FLOOR)
    assert many_slowest <= allowed, (
        f"while {LARGE_CHATS} large chats exported, a health check waited "
        f"{many_slowest * 1000:.0f} ms median ({[round(s * 1000) for s in many_runs]} ms) besides "
        f"garbage collection, against {one_slowest * 1000:.0f} ms median "
        f"({[round(s * 1000) for s in one_runs]} ms) while one exported"
    )
