"""Journey: a model talking in a channel's threads, as the members reading along see it.

A model mentioned from inside a thread answers in that thread, also when the admin set models to
answer in the channel, and it is sent what was said in the thread before. A member with the thread
open sees the answer arrive, and the channel itself only shows the parent's reply count. Replying to
the model's answer with "Reply" asks it again without mentioning it. An answer the provider streams
slowly shows its first words to another member before it is finished. An answer that finishes
while its thread is still loading shows in full once the thread opens; that test is red on dev
until open-webui/open-webui#33347 merges (#33346). A member watching a long answer in the channel
sees all of it and receives about one copy of it, not the whole message again at every update;
that test is red on dev until open-webui/open-webui#35477 merges (#35447).

Discriminates: passes on dev ebc6add67 except the streaming test, which is red there (see its
docstring); in a backend copy, answering a thread mention outside the thread turns the thread
mention test red and ignoring the model behind a quoted message turns the reply test red, while a
channel emitter that starts the message item a streamed piece belongs to turns the streaming test
green.
"""

from __future__ import annotations

import json
import threading
import time
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.channel_chat import enable_channels as enable_channels_with_reply_mode
from harness.channel_chat import model_reply
from harness.channel_quotes import group_channel, post_message
from harness.upstream import MOCK_MODEL_ID
from utils.channel_messages import message_action
from utils.chat_ui import chat_input

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


@pytest.fixture
def people(admin, preserve, make_user):
    """The asker and another member of one group channel, with its id."""
    preserve("admin_config")
    _reply_mode(admin, "thread")
    asker, member = make_user(), make_user()
    return asker, member, group_channel(asker, member)


def _reply_mode(admin, mode: str) -> None:
    with admin.client() as client:
        enable_channels_with_reply_mode(client, reply_mode=mode)


def _open_channel(page_for, account, channel_id: str) -> Page:
    page = page_for(account, path=f"/channels/{channel_id}")
    expect(chat_input(page)).to_be_visible()
    return page


def _in_channel(page: Page, message_id: str) -> Locator:
    return page.locator(f"[id='message-{message_id}']").first


def _in_thread(page: Page, parent_id: str, text: str) -> Locator:
    return page.locator(f"[id^='message-{parent_id}-']").filter(has_text=text).first


def _thread_input(page: Page) -> Locator:
    return page.get_by_label("Reply to thread...")


def _open_thread(page: Page, parent_id: str) -> None:
    parent = _in_channel(page, parent_id)
    message_action(parent, "Reply in Thread").click()
    expect(_thread_input(page)).to_be_visible()


def _ask_model(page: Page, box: Locator, question: str) -> None:
    box.click()
    page.keyboard.type(f"@{MOCK_MODEL_ID}")
    page.locator("#suggestions-container").get_by_role("button", name=MOCK_MODEL_ID).click()
    # the input takes focus back a frame after the pick; keys sent before that are lost
    expect(box).to_be_focused()
    page.keyboard.type(f" {question}")
    page.keyboard.press("Enter")


def _request_asking(upstream, question: str) -> dict:
    [sent] = [request for request in upstream.chat_requests() if question in str(request)]
    return sent


def _message_ids_with(account, channel_id: str, text: str) -> list[str]:
    with account.client() as client:
        listed = client.get(f"/api/v1/channels/{channel_id}/messages")
    listed.raise_for_status()
    return [message["id"] for message in listed.json() if text in message["content"]]


def _thread_replies(account, channel_id: str, parent_id: str) -> list[str]:
    with account.client() as client:
        listed = client.get(f"/api/v1/channels/{channel_id}/messages/{parent_id}/thread")
    listed.raise_for_status()
    return [message["content"] for message in listed.json() if message["id"] != parent_id]


def test_a_model_mentioned_in_a_thread_answers_there_knowing_the_thread(
    admin, people, page_for, upstream
):
    asker, member, channel_id = people
    _reply_mode(admin, "channel")
    parent_id = post_message(member, channel_id, "planning the drive to the coast")
    post_message(member, channel_id, "the coast road is closed on monday", parent_id=parent_id)
    question = f"which day should we leave? {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("Leave on tuesday", match=reply.answering(question)))
    asker_page = _open_channel(page_for, asker, channel_id)
    member_page = _open_channel(page_for, member, channel_id)
    _open_thread(member_page, parent_id)
    _open_thread(asker_page, parent_id)

    _ask_model(asker_page, _thread_input(asker_page), question)

    answer = _in_thread(member_page, parent_id, "Leave on tuesday")
    expect(answer).to_contain_text(MOCK_MODEL_ID)
    replies = _in_channel(asker_page, parent_id).get_by_role("button", name="3 Replies")
    expect(replies).to_be_visible()
    channel_rows = asker_page.locator(f"[id^='message-']:not([id^='message-{parent_id}-'])")
    expect(channel_rows.filter(has_text="Leave on tuesday")).to_have_count(0)
    system = _request_asking(upstream, question)["messages"][0]
    assert system["role"] == "system"
    assert "the coast road is closed on monday" in system["content"]


def test_replying_to_the_models_answer_asks_it_again(people, page_for, upstream):
    asker, _, channel_id = people
    question = f"how long is the hike? {uuid.uuid4().hex[:6]}"
    follow_up = f"and with a break for lunch? {uuid.uuid4().hex[:6]}"
    upstream.queue(
        reply.text("About four hours", match=reply.answering(question)),
        reply.text("Then plan for five", match=reply.answering(follow_up)),
    )
    page = _open_channel(page_for, asker, channel_id)
    _ask_model(page, chat_input(page), question)
    replies = page.get_by_role("button", name="1 Replies")
    expect(replies).to_be_visible()
    replies.click()
    [asked] = _message_ids_with(asker, channel_id, question)
    first_answer = _in_thread(page, asked, "About four hours")
    expect(first_answer).to_be_visible()

    message_action(first_answer, "Reply").click()
    expect(page.get_by_text(f"Replying to {MOCK_MODEL_ID}")).to_be_visible()
    _thread_input(page).click()
    page.keyboard.type(follow_up)
    page.keyboard.press("Enter")

    second_answer = _in_thread(page, asked, "Then plan for five")
    expect(second_answer).to_contain_text(MOCK_MODEL_ID)
    assert f"<@M:{MOCK_MODEL_ID}" not in str(_request_asking(upstream, follow_up)["messages"][-1])


def test_a_slowly_streamed_answer_shows_its_first_words_to_another_member(
    admin, people, page_for, upstream
):
    """Red on dev ebc6add67: a channel answer only shows once the model is done, issue
    open-webui/open-webui#31998, fixed by de73bb830.

    The docs say a channel reply streams as the model writes it. The pipeline now sends each
    piece as a delta of an output item it never announced, and the channel's emitter, which
    starts from an empty output, drops every delta, so the message stays empty until the end.
    """
    asker, member, channel_id = people
    _reply_mode(admin, "channel")
    question = f"what is the forecast? {uuid.uuid4().hex[:6]}"
    pieces = ["The forecast says ", "sun on saturday ", "and rain on sunday"]
    upstream.queue(reply.text(pieces, chunk_delay=1.5, match=reply.answering(question)))
    asker_page = _open_channel(page_for, asker, channel_id)
    member_page = _open_channel(page_for, member, channel_id)

    _ask_model(asker_page, chat_input(asker_page), question)

    answer = member_page.locator("[id^='message-']").filter(has_text="The forecast says").first
    expect(answer).to_be_visible(timeout=30_000)
    assert "rain on sunday" not in answer.inner_text(), (
        "the answer stayed empty until the model was done: the channel never streams it "
        "(open-webui/open-webui#31998)"
    )
    expect(answer).to_contain_text("and rain on sunday")


def test_an_answer_finished_while_its_thread_loads_shows_in_full(people, page_for, upstream):
    """Red on dev 3b8205505: the thread panel drops every update that arrives while it loads, so an
    answer that finishes in that moment stays an empty row with the model's name until the thread
    is opened again, though the full answer is stored (open-webui/open-webui#33346, fix PR #33347
    open).

    The test holds the thread request after the server read it, lets the model finish, then hands
    the page the thread as it was read.
    """
    asker, _, channel_id = people
    question = f"what is the tide at noon? {uuid.uuid4().hex[:6]}"
    finish = threading.Event()
    upstream.queue(
        reply.text("High tide, 2.4 metres", hold=finish, match=reply.answering(question))
    )
    page = _open_channel(page_for, asker, channel_id)
    _ask_model(page, chat_input(page), question)
    replies = page.get_by_role("button", name="1 Replies")
    expect(replies).to_be_visible()
    [asked] = _message_ids_with(asker, channel_id, question)

    held = []
    page.route("**/thread?*", lambda route: held.append(route))
    replies.click()
    deadline = time.monotonic() + 10
    while not held:
        assert time.monotonic() < deadline, "the thread was never requested"
        page.wait_for_timeout(100)
    read_before_the_answer = held[0].fetch()
    finish.set()
    deadline = time.monotonic() + 15
    while "High tide, 2.4 metres" not in _thread_replies(asker, channel_id, asked):
        assert time.monotonic() < deadline, "the answer was never stored"
        time.sleep(0.2)
    page.wait_for_timeout(1000)  # the finished answer reaches the page while the thread loads
    held[0].fulfill(response=read_before_the_answer)

    expect(_thread_input(page)).to_be_visible()
    expect(_in_thread(page, asked, "High tide, 2.4 metres")).to_contain_text(MOCK_MODEL_ID)


def _frames_until_done(page: Page, frames: list, message_id: str) -> list[str]:
    """The frames about the message once the one marking it done has arrived."""
    deadline = time.monotonic() + 15
    while True:
        about = [str(frame) for frame in frames if json.dumps(message_id) in str(frame)]
        if any('"done":true' in frame.replace(" ", "") for frame in about):
            return about
        assert time.monotonic() < deadline, (
            "the member's page never got the finished answer; it had received "
            f"{sum(len(frame.encode()) for frame in about) / 1e6:.2f} MB in {len(about)} frames"
        )
        page.wait_for_timeout(100)


@pytest.mark.regression
def test_a_member_watching_a_long_answer_sees_it_all_and_receives_it_about_once(
    admin, people, page_for, upstream
):
    """Red on dev f28453104: every update of a model's answer in a channel sent each member the
    whole message so far, about seven times a second (open-webui/open-webui#35447, fix PR #35477
    open, which sends what is new). The member's page reads every frame its socket receives.
    """
    asker, member, channel_id = people
    _reply_mode(admin, "channel")
    question = f"tell the river story {uuid.uuid4().hex[:6]}"
    filler = "the river rises in spring and the ferry waits on the far bank. " * 15
    pieces = [f"[piece {index:02}] {filler}" for index in range(60)]
    # about three seconds of pieces, so a whole copy per update adds up to many copies
    upstream.queue(reply.text(pieces, chunk_delay=0.05, match=reply.answering(question)))
    member_page = _open_channel(page_for, member, channel_id)
    frames: list[str] = []
    member_page.on(
        "websocket", lambda socket: socket.on("framereceived", lambda frame: frames.append(frame))
    )
    # the page opened its socket while loading; a reload opens one the listener sees
    member_page.reload()
    expect(chat_input(member_page)).to_be_visible()
    connected_deadline = time.monotonic() + 15
    while not any(str(frame).startswith("40") for frame in frames):
        assert time.monotonic() < connected_deadline, "the member's page never connected its socket"
        member_page.wait_for_timeout(100)

    post_message(asker, channel_id, f"<@M:{MOCK_MODEL_ID}|{MOCK_MODEL_ID}> {question}")

    with asker.client() as client:
        answer = model_reply(client, channel_id, timeout=60)
    about_answer = _frames_until_done(member_page, frames, answer["id"])
    shown = _in_channel(member_page, answer["id"])
    expect(shown).to_contain_text("[piece 00]")
    expect(shown).to_contain_text("[piece 59]")
    received = sum(len(frame.encode()) for frame in about_answer)
    answer_size = len(answer["content"].encode())
    assert received <= 5 * answer_size, (
        f"the member's page received {received / 1e6:.2f} MB in {len(about_answer)} frames for a "
        f"{answer_size / 1e3:.0f} KB answer, {received / answer_size:.0f} times the answer "
        "(open-webui/open-webui#35447)"
    )
