"""Journey: memories added to a chat's context stay whole when they do not all fit the limit.

`MEMORIES_USER_CHAR_LIMIT` caps how many characters of a user's memories are added to a request
(docs: features/memory, the env reference). Memories that do not all fit are never cut in half: the
most recently changed ones are sent whole, a memory longer than the limit on its own is left out
while shorter ones are still sent, and the memories that are sent are listed alphabetically.

Discriminates: passes on dev 8e93e3dfd (#36194); on its parent the context is cut at the limit, so
a memory ends mid-sentence, a memory over the limit is sent as a fragment, and the cut keeps the
oldest memories ahead of the newest (the old order sorted by path, then oldest first).
"""

from __future__ import annotations

import time
import uuid

import pytest

from harness.actors import create_user
from harness.chat import ask

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source, pytest.mark.slow]

LIMIT = 300  # Open WebUI accepts nothing below 250
LIMIT_ENV = {"MEMORIES_USER_CHAR_LIMIT": str(LIMIT)}


def _memory(word: str, size: int) -> str:
    """A memory of exactly `size` characters that starts with `word` and ends with `END`."""
    body = f"{word} is what this person likes and keeps asking about, "
    filler = "more words " * 100
    return (body + filler)[: size - 3] + "END"


def _add(account, content: str) -> None:
    with account.client() as client:
        added = client.post("/api/v1/memories/add", json={"content": content, "type": "user"})
    assert added.status_code == 200, added.text
    time.sleep(1.1)  # a memory's age is kept in whole seconds


def _sent_context(instance, account) -> str:
    """The memory text the provider received for one memory-enabled turn."""
    marker = f"tell me what you know ({uuid.uuid4().hex[:8]})"
    instance.upstream.reset()
    with account.client() as client:
        ask(client, marker, features={"memory": True})
    requests = [
        body for body in instance.upstream.chat_requests() if marker in str(body.get("messages"))
    ]
    assert requests, "the provider never saw the question"
    prompt = "\n".join(str(msg.get("content") or "") for msg in requests[0]["messages"])
    assert "<memory_context>" in prompt, f"no memories were added to the request: {prompt[-500:]}"
    return prompt.split("<memory_context>", 1)[1].split("</memory_context>", 1)[0]


def _order(context: str, words: list[str]) -> list[str]:
    present = [w for w in words if w in context]
    return sorted(present, key=context.index)


def test_memories_over_the_limit_are_sent_whole_newest_first_and_alphabetically(instance_with):
    instance = instance_with(LIMIT_ENV)
    account = create_user(instance)
    # saved oldest to newest, so the alphabetical order differs from the order of age
    words = ["quince", "apricot", "walnut", "banana", "mango"]
    for word in words:
        _add(account, _memory(word, 80))

    context = _sent_context(instance, account)

    kept = _order(context, words)
    assert kept == ["banana", "mango", "walnut"], (
        f"expected the three newest memories (walnut, banana, mango), got {kept}: {context}"
    )
    assert kept == sorted(kept), f"the kept memories are not in alphabetical order: {kept}"
    for word in ("quince", "apricot"):
        assert word not in context, f"the older memory {word} was sent while newer ones were cut"
    assert context.count("END") == 3, f"a memory was cut in half: {context}"
    for word in kept:
        line = next(line for line in context.splitlines() if word in line)
        assert line.endswith("END"), f"the memory {word} was cut short: {line!r}"
    assert len(context.strip()) <= LIMIT + 50, "more than the limit was sent"


def test_a_memory_longer_than_the_limit_is_skipped_and_shorter_ones_still_sent(instance_with):
    instance = instance_with(LIMIT_ENV)
    account = create_user(instance)
    _add(account, _memory("cherry", 70))
    _add(account, _memory("lychee", 70))
    _add(account, _memory("oversized", LIMIT + 200))  # the newest one is far over the limit

    context = _sent_context(instance, account)

    assert "oversized" not in context, f"a memory over the limit was sent as a fragment: {context}"
    assert "cherry" in context and "lychee" in context, (
        f"the shorter memories were dropped: {context}"
    )
    assert context.count("END") == 2, f"a memory was cut in half: {context}"


def test_memories_under_the_limit_are_all_sent_alphabetically(instance_with):
    instance = instance_with(LIMIT_ENV)
    account = create_user(instance)
    words = ["tangerine", "damson", "fig"]
    for word in words:
        _add(account, _memory(word, 50))

    context = _sent_context(instance, account)

    assert _order(context, words) == ["damson", "fig", "tangerine"], (
        f"not every memory was sent, or not in alphabetical order: {context}"
    )
    assert context.count("END") == 3, f"a memory was cut: {context}"
