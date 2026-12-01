"""Regression: a model reply in a channel resent the whole message to every member at every update.

open-webui/open-webui#35447, fix PR #35477. While a model answered in a channel, every update sent
the whole message so far to every channel member who was online, on whatever page they were. A
long reply therefore reached each member many times over: a 133 KB message sent 44.5 MB to one
member, and with large tool results each member received gigabytes. A member expects to receive
what is new as the reply grows, so the traffic stays in proportion to the message.

A member of a group channel listens on a socket the way an open tab does, while the scripted model
streams a long answer in many pieces, mentioned by the channel's owner. The bytes of every channel
event the member receives about the answer are compared with the size of the finished answer, and
the last of them must carry the whole answer as it was saved.

Discriminates: passes on PR #35477 (c02d528cb, about three times the answer's size), fails on dev
f28453104 (about twenty times, one whole copy per update).
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from harness import upstream as reply
from harness.channel_chat import model_reply
from harness.channel_quotes import enable_channels, group_channel, post_message
from harness.socket_client import connected
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

PIECES = 60
PIECE_SIZE = 1000
# the pieces arrive over about three seconds, so a member got about twenty whole copies
PIECE_DELAY = 0.05
# each new piece in an event wrapper, then the finished message (its text and its output) once
MAX_BYTES_PER_ANSWER_BYTE = 5


@pytest.fixture
def channels_on(admin, preserve):
    preserve("admin_config")
    enable_channels(admin)


class ChannelTraffic:
    """Every `events:channel` event one tab receives for a channel, with its size."""

    def __init__(self, session, channel_id: str):
        self.channel_id = channel_id
        self.events: list[dict] = []
        self.lock = threading.Lock()
        session.client.on("events:channel", self._record)

    def _record(self, event: dict) -> None:
        if event.get("channel_id") == self.channel_id:
            with self.lock:
                self.events.append(event)

    def about(self, message_id: str) -> list[dict]:
        with self.lock:
            return [event for event in self.events if event.get("message_id") == message_id]

    def finished_update(self, message_id: str, timeout: float = 30.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for event in reversed(self.about(message_id)):
                update = event["data"]
                if update.get("type") == "message:update" and update["data"]["meta"].get("done"):
                    return update["data"]
            time.sleep(0.05)
        raise AssertionError(f"the member never received the finished answer {message_id}")


def _pieces(tag: str) -> list[str]:
    line = f"{tag} the river rises in spring and the ferry waits on the far bank. "
    filler = (line * (PIECE_SIZE // len(line) + 1))[: PIECE_SIZE - 12]
    return [f"[piece {index:03}] {filler}" for index in range(PIECES)]


def test_a_member_receives_a_long_model_answer_about_once(channels_on, make_user, upstream):
    owner, member = make_user(), make_user()
    channel_id = group_channel(owner, member)
    question = f"tell the river story {time.monotonic_ns()}"
    pieces = _pieces(question[-6:])
    upstream.queue(reply.text(pieces, chunk_delay=PIECE_DELAY, match=reply.answering(question)))

    with connected(member) as tab:
        tab.call("user-join", {"auth": {"token": member.token}})
        traffic = ChannelTraffic(tab, channel_id)
        post_message(owner, channel_id, f"<@M:{MOCK_MODEL_ID}|{MOCK_MODEL_ID}> {question}")
        with owner.client() as client:
            answer = model_reply(client, channel_id, timeout=60)
        finished = traffic.finished_update(answer["id"])
        received = traffic.about(answer["id"])

    assert answer["content"] == "".join(pieces), "the saved answer is not the model's whole answer"
    assert finished["content"] == answer["content"], (
        "the member's last update of the answer is not the answer as saved"
    )
    answer_size = len(answer["content"])
    received_bytes = sum(len(json.dumps(event)) for event in received)
    assert received_bytes <= MAX_BYTES_PER_ANSWER_BYTE * answer_size, (
        f"a channel member received {received_bytes / 1e6:.2f} MB in {len(received)} events "
        f"for a {answer_size / 1e3:.0f} KB answer, {received_bytes / answer_size:.0f} times "
        "the answer"
    )
