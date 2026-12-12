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
asks the server for its health over and over while each export runs and compares the slowest
answers the same way.

Discriminates: passes on PR #35456 (cc157e518), fails on dev f28453104 (the export of sixteen
large chats peaks at about eleven times the heap of exporting one chat, and a health check
waits about fifteen times as long as while one chat exports).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Iterator

import pytest

from harness.actors import Actor, admin_of, create_user
from harness.fat_chats import import_fat_chat, stored_manifest
from harness.instance import LaunchedInstance
from harness.process_probe import HeapProbe, heap_probing

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

FAT_CHAT = "fat-10mb"
LARGE_CHATS = 16
# the fix still holds one large chat at a time, and its export shares the heap with the request
MAX_PEAK_IN_LARGE_CHATS = 3
MAX_STALL_IN_LARGE_CHATS = 3
# below this a slowest answer is noise on a busy runner, not a held-up request
STALL_FLOOR = 0.35
ONE_CHAT_EXPORTS = 5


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

    def export(self, into: Path) -> Path:
        """Download Export Chats to a file, so reading it holds no lock in this process."""
        with self.actor.client() as client:
            with client.stream("GET", "/api/v1/chats/all", timeout=120) as exported:
                assert exported.status_code == 200, exported.read().decode()
                with into.open("wb") as file:
                    for chunk in exported.iter_raw():
                        file.write(chunk)
        return into


class HealthChecks:
    """Asks the server for its health in a loop until stopped; keeps the slowest answer."""

    def __init__(self, instance: LaunchedInstance):
        self.instance = instance
        self.stopped = threading.Event()
        self.started = threading.Event()
        self.slowest = 0.0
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
                self.slowest = max(self.slowest, time.monotonic() - started)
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


@pytest.fixture(scope="module")
def export_instance(instance_with) -> LaunchedInstance:
    return instance_with({"WEBUI_NAME": "Export footprint"})


@pytest.fixture(scope="module")
def one_large_chat(export_instance, tmp_path_factory) -> ExportingAccount:
    account = ExportingAccount(export_instance, 1)
    # the first export loads what any export needs, which is no part of an export's own cost
    account.export(tmp_path_factory.mktemp("export") / "warm-up.ndjson")
    return account


@pytest.fixture(scope="module")
def many_large_chats(export_instance) -> ExportingAccount:
    return ExportingAccount(export_instance, LARGE_CHATS)


@pytest.fixture(scope="module")
def heap(export_instance) -> Iterator[HeapProbe]:
    with heap_probing(admin_of(export_instance)) as probe:
        yield probe


def _exported_chats(path: Path) -> list[dict]:
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def test_an_export_of_many_large_chats_holds_every_chat_and_about_one_at_a_time(
    one_large_chat, many_large_chats, heap, tmp_path
):
    with heap.peak() as one_chat_peak:
        one_large_chat.export(tmp_path / "one.ndjson")
    with heap.peak() as many_chats_peak:
        exported_file = many_large_chats.export(tmp_path / "many.ndjson")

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


def test_other_requests_keep_being_answered_while_large_chats_export(
    export_instance, one_large_chat, many_large_chats, tmp_path
):
    with HealthChecks(export_instance) as during_one:
        for _ in range(ONE_CHAT_EXPORTS):
            one_large_chat.export(tmp_path / "one.ndjson")
    with HealthChecks(export_instance) as during_many:
        many_large_chats.export(tmp_path / "many.ndjson")

    for checks in (during_one, during_many):
        assert checks.answered, "no health check was answered during the export"
        assert not checks.failures, f"health checks failed during the export: {checks.failures}"
    allowed = max(MAX_STALL_IN_LARGE_CHATS * during_one.slowest, STALL_FLOOR)
    assert during_many.slowest <= allowed, (
        f"while {LARGE_CHATS} large chats exported, a health check waited "
        f"{during_many.slowest * 1000:.0f} ms, against {during_one.slowest * 1000:.0f} ms "
        "while one exported"
    )
