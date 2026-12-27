"""Journey: a realtime voice call from the chat input, end to end against a voice provider.

With Call mode set to Realtime under Admin Settings > Audio, Voice mode opens the call panel,
which connects to the instance's realtime call and through it to the provider (here
`harness.realtime_provider`, heard through Chromium's fake microphone). Since 4f1f38541 the
panel is the Voice call overlay with a voice orb and a status line (Connecting..., Listening,
Speaking, Microphone off, Call disconnected). A call in an existing chat first tells the
provider the conversation so far, since d989375b4 as one snapshot of the chat (each assistant
reply marked with its message id and state) that a later snapshot replaces whenever the chat
changes, so a message typed in the chat's tab during the call reaches the provider too; and a
question typed after the call tells the chat model what the voice said, as a historical voice
transcript. What the provider transcribes lands in the chat as the user's
message; a request it hands on goes to the chat's own model, whose answer shows in the chat as
usual and is then spoken, its spoken transcript saved on that reply; an answer the voice model
gives itself is saved as a reply of its own. Both survive a reload. Stopping a spoken answer (the
orb, while it reads Tap to interrupt) tells the provider where playback stopped and saves the
answer as interrupted. The overlay has no Stop of its own any more: the chat's Stop cancels the
chat model's request and the provider is told so. Mute stops the microphone reaching the provider.
Since 8a14b03a2a the call lives in a floating Voice call window above the chat rather than a side
tab: the chat stays visible beside it, minimizing collapses it to a compact row with status, Mute,
End call and Expand while keeping the call running, expanding brings back the full window and Move
handle, clicking Return to call while the call runs focuses the call window, switching chats or
starting a new chat ends the call, and End call closes the window and the provider's session.
Saving a temporary chat during a realtime voice call (open-webui/open-webui#37207, fix 29918d4276)
saves the chat and moves to its address while keeping the call running so further spoken turns
save to that chat, while starting a new chat still ends the call. A
provider that refuses or drops the call ends it: a minimized window expands on its own so the
message and Retry show, Retry calls again and End call closes it. Realtime calls open on the
browser's speech-to-text engine too, which the standard
call refuses, and without the call permission there is no Voice mode at all. Since a9227421d
(open-webui/open-webui#32251) a realtime call keeps the screen on with a wake lock and lets it go
when the call ends; a fake `navigator.wakeLock` counts both. A call with a router model gets the
new chat's title and tags from the model the router picks for the spoken words, as a typed
message with those words would be routed, so the router's rules and the Decisions API judge the
conversation and never the built-in title and tags instructions; that holds when only the voice
model answers too. With an External System Model set, that model writes the call's title and tags,
as in any chat, and the router never judges the title and tags instructions.

Discriminates: passes on the dev 4f1f38541 build. In one frontend copy of it a mute that keeps
sending audio, End call leaving the call connected, a failure the overlay does not show, the
chat's Stop never telling the provider and Voice mode refusing realtime calls on the browser's
speech-to-text each turn their test red. In another, closing the panel ending the call turns the
return test red, an interruption
that never tells the provider where playback stopped turns the interrupt test red and a Retry
that does nothing turns the dropped call test red. In a third, a microphone never switched on
for the call turns the panel test red. On dev 0f5a58f5f a spoken answer never saved turned the
chat model test red, the voice model's own answer never added turned that test red and an empty
conversation sent to the provider turned that test red; 4f1f38541 left those paths alone. On
the dev d989375b4 build the snapshot and typed question tests pass; a frontend copy of it that
never resends the snapshot turns the typed during the call test red, and a backend copy that
ignores the voice record of earlier messages turns the typed after the call test red. The end
call test passes on dev c31423955 and turns red with a9227421d reverted (no wake lock is asked
for during the call).

`test_stopping_the_chat_model_tells_the_provider_it_was_cancelled`,
`test_interrupting_the_spoken_answer_cuts_it_short_and_saves_it_as_interrupted` and
`test_a_question_typed_after_the_call_tells_the_chat_model_what_the_voice_said` are red on dev
c4c10aa25 (open-webui/open-webui#33557): a call started in a new chat loses its Voice tab and End
call button when the first message saves the chat, and a standard call's reply stays blank.
`test_hiding_the_call_keeps_it_running_and_return_to_call_brings_it_back` (replaced for 8a14b03a2a
by `test_minimizing_the_call_keeps_it_running_and_switching_chats_ends_it`) was red on dev
f659c0d12 (open-webui/open-webui#33884): since 617618c9e the call's tab shares the chat's tab
group on a wide screen, and Return to call no longer brings it to the front. Retargeted for
8a14b03a2a on dev 324f48b25, where the call runs in a floating Voice call window with minimize,
expand, focus-on-Return-to-call, auto-expand on error and end-on-chat-switch.
The two router model tests without a task model are red on dev bd150cdf6
(open-webui/open-webui#34887): the call titles and tags the new chat by asking the router model,
which matches the `def ` pattern (saved without its trailing space) against the word "default" in
the built-in title and tags instructions, so the code model titles and tags a legal chat, and the
answer's own title and tags are routed the same way. The task model test passes there.
`test_saving_a_temporary_chat_during_a_realtime_voice_call_keeps_the_call_alive` passes on
29918d4276 (open-webui/open-webui#37207) and fails on dev 329d62a727 (Save Chat ends the realtime
voice call and closes the floating Voice call window).
"""

from __future__ import annotations

import json
import time
import uuid

import pytest
from playwright.sync_api import Page, expect

from harness import upstream as reply
from harness.audio_engine import AUDIO_CONFIG
from harness.chat_history import seed_chat
from harness.realtime_provider import SAMPLE_RATE, serving_realtime_provider, using_realtime
from harness.router_journeys import (
    Decider,
    Target,
    condition,
    default,
    make_targets,
    pattern,
    remove_targets,
    save_router,
)
from harness.router_models import ROUTER_MODELS_CONFIG
from utils.chat_ui import (
    chat_input,
    chat_tab_bar,
    conversation,
    expect_reply,
    send,
    turn_temporary,
)
from utils.model_selector import select_model
from utils.voice_call import (
    TURN_TIMEOUT_MS,
    call_panel,
    call_status,
    end_call_button,
    expand_call,
    expect_screen_kept_on,
    minimize_call,
    record_wake_locks,
    start_call,
)

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

LONG_ANSWER_SECONDS = 6
LEGAL = "the user asks about contracts or legal questions"
TASKS = {"title": "Generate a concise", "tags": "Generate 1-3 broad tags"}


@pytest.fixture
def provider():
    with serving_realtime_provider() as fake:
        yield fake


@pytest.fixture
def realtime(admin, provider, e2e_instance):
    with admin.client() as client, using_realtime(client, provider):
        yield provider


def words() -> str:
    return uuid.uuid4().hex[:6]


def chat_id_of(page: Page) -> str:
    page.wait_for_url("**/c/**", timeout=TURN_TIMEOUT_MS)
    return page.url.rsplit("/c/", 1)[1].split("?")[0]


def stored_messages(actor, chat_id: str) -> list[dict]:
    with actor.client() as client:
        fetched = client.get(f"/api/v1/chats/{chat_id}")
    fetched.raise_for_status()
    return list(fetched.json()["chat"]["history"]["messages"].values())


def wait_for_stored(actor, chat_id: str, condition, what: str) -> list[dict]:
    deadline = time.monotonic() + TURN_TIMEOUT_MS / 1000
    while time.monotonic() < deadline:
        messages = stored_messages(actor, chat_id)
        if condition(messages):
            return messages
        time.sleep(0.2)
    raise AssertionError(f"the chat never stored {what}: {stored_messages(actor, chat_id)}")


def item_text(item: dict) -> str:
    return "".join(part.get("text", "") for part in item.get("content", []))


def snapshot_messages(item: dict) -> list[dict]:
    """The chat messages a chat snapshot carries after its preamble line."""
    text = item_text(item)
    return json.loads(text[text.index("\n") + 1 :])


def spoken_of(message: dict) -> list[str]:
    voice = (message.get("meta") or {}).get("voice") or {}
    return [entry["transcript"] for entry in voice.get("speech", [])]


def test_a_spoken_question_is_answered_by_the_chat_model_and_spoken(
    voice_page_for, make_user, realtime, upstream
):
    question, answer = f"when is high tide {words()}", f"High tide is at six {words()}."
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    realtime.hears(question)
    caller = make_user()
    page = voice_page_for(caller)

    start_call(page)

    expect(conversation(page).get_by_text(question)).to_be_visible(timeout=TURN_TIMEOUT_MS)
    expect_reply(page, answer)
    realtime.wait_for(lambda: answer in realtime.spoken, "the answer spoken")
    chat_id = chat_id_of(page)
    messages = wait_for_stored(
        caller,
        chat_id,
        lambda stored: any(answer in spoken_of(message) for message in stored),
        "the spoken answer",
    )
    by_role = {message["role"]: message for message in messages}
    assert by_role["user"]["content"] == question
    assert by_role["user"]["meta"]["voice"]["input_item_id"]
    assert by_role["assistant"]["content"] == answer

    page.reload()
    expect(conversation(page).get_by_text(question)).to_be_visible()
    expect_reply(page, answer)


def test_an_answer_the_voice_model_gives_itself_is_saved_as_a_reply(
    voice_page_for, make_user, realtime, upstream
):
    greeting, answer = f"hello there {words()}", f"Hello, sailor {words()}."
    realtime.hears(greeting, answers=answer)
    caller = make_user()
    page = voice_page_for(caller)

    start_call(page)

    expect(conversation(page).get_by_text(greeting)).to_be_visible(timeout=TURN_TIMEOUT_MS)
    expect_reply(page, answer)
    chat_id = chat_id_of(page)
    messages = wait_for_stored(
        caller,
        chat_id,
        lambda stored: any(message["content"] == answer for message in stored),
        "the voice model's own answer",
    )
    assert upstream.chat_requests() == [], "the chat model was asked although the voice answered"
    reply_message = next(message for message in messages if message["role"] == "assistant")
    assert spoken_of(reply_message) == [answer]

    page.reload()
    expect(conversation(page).get_by_text(greeting)).to_be_visible()
    expect_reply(page, answer)


def test_the_call_panel_connects_with_the_admins_voice_and_listens(
    voice_page_for, make_user, realtime
):
    page = voice_page_for(make_user())

    start_call(page)

    expect(call_status(page, "Listening")).to_be_visible(timeout=TURN_TIMEOUT_MS)
    call = realtime.wait_for_call()
    realtime.wait_for(lambda: call.received("input_audio_buffer.append"), "microphone audio")
    assert call.session["audio"]["output"]["voice"] == "harbour"


def test_muting_stops_the_microphone_reaching_the_provider(voice_page_for, make_user, realtime):
    page = voice_page_for(make_user())
    start_call(page)
    call = realtime.wait_for_call()
    realtime.wait_for(lambda: call.received("input_audio_buffer.append"), "microphone audio")

    page.get_by_role("button", name="Mute").click()

    expect(call_status(page, "Microphone off")).to_be_visible()
    expect(call_status(page, "Unmute to continue")).to_be_visible()
    realtime.wait_for(lambda: call.received("input_audio_buffer.clear"), "the buffer cleared")
    sent_while_muted = len(call.received("input_audio_buffer.append"))
    # bounded: confirm muted microphone sends no further audio frames
    time.sleep(1)
    assert len(call.received("input_audio_buffer.append")) == sent_while_muted

    page.get_by_role("button", name="Unmute").click()

    expect(call_status(page, "Listening")).to_be_visible()
    realtime.wait_for(
        lambda: len(call.received("input_audio_buffer.append")) > sent_while_muted,
        "microphone audio after unmuting",
    )


def test_ending_the_call_closes_the_panel_and_the_provider_session(
    voice_page_for, make_user, realtime
):
    page = voice_page_for(make_user())
    record_wake_locks(page)
    start_call(page)
    call = realtime.wait_for_call()
    expect(call_status(page, "Listening")).to_be_visible(timeout=TURN_TIMEOUT_MS)
    expect_screen_kept_on(page, True)

    end_call_button(page).click()

    expect(call_panel(page)).to_have_count(0)
    realtime.wait_for(call.ended.is_set, "the call end")
    expect_screen_kept_on(page, False)


def test_a_provider_refusing_the_session_shows_why_until_the_call_is_ended(
    voice_page_for, make_user, realtime
):
    realtime.refuse_session = True
    page = voice_page_for(make_user())

    page.get_by_role("button", name="Voice mode").click()

    overlay = call_panel(page)
    expect(
        overlay.locator("[aria-live]").filter(has_text="Provider rejected voice configuration")
    ).to_have_count(1)
    expect(
        overlay.get_by_text("Provider rejected voice configuration").and_(
            page.locator(":not([aria-live])")
        )
    ).to_be_visible()
    expect(call_status(page, "Call disconnected")).to_be_visible()
    expect(overlay.get_by_role("button", name="Mute")).to_be_disabled()
    overlay.get_by_role("button", name="End call").click()
    expect(overlay).to_have_count(0)
    assert len(realtime.calls) == 1, "ending a failed call called the provider again"


def test_a_dropped_call_shows_why_and_retry_calls_again(voice_page_for, make_user, realtime):
    page = voice_page_for(make_user())
    start_call(page)
    call = realtime.wait_for_call()
    expect(call_status(page, "Listening")).to_be_visible(timeout=TURN_TIMEOUT_MS)
    minimize_call(page)

    call.drop()

    panel = call_panel(page)
    expect(panel.get_by_role("button", name="Minimize")).to_be_visible()
    expect(panel.get_by_role("button", name="Expand")).to_have_count(0)
    expect(
        panel.locator("[aria-live]").filter(has_text="Voice provider connection closed")
    ).to_have_count(1)
    expect(
        panel.get_by_text("Voice provider connection closed").and_(
            page.locator(":not([aria-live])")
        )
    ).to_be_visible()
    expect(call_status(page, "Call disconnected")).to_be_visible()
    panel.get_by_role("button", name="Retry").click()
    expect(call_status(page, "Listening")).to_be_visible(timeout=TURN_TIMEOUT_MS)
    expect(
        panel.locator("[aria-live]").filter(has_text="Voice provider connection closed")
    ).to_have_count(0)
    expect(panel.get_by_text("Voice provider connection closed")).to_have_count(0)
    realtime.wait_for(lambda: len(realtime.calls) == 2, "a second call after Retry")


def test_a_call_in_an_existing_chat_tells_the_provider_the_conversation(
    voice_page_for, make_user, realtime
):
    question, answer = f"where is the pier {words()}", f"The pier is north {words()}."
    caller = make_user()
    with caller.client() as client:
        chat_id, _ = seed_chat(
            client,
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        )
    page = voice_page_for(caller, path=f"/c/{chat_id}")
    expect_reply(page, answer)

    start_call(page)

    call = realtime.wait_for_call()
    realtime.wait_for(lambda: call.received("conversation.item.create"), "the conversation")
    [snapshot] = [event["item"] for event in call.received("conversation.item.create")]
    assert (snapshot["id"], snapshot["role"]) == ("chat_context_1", "system")
    told = snapshot_messages(snapshot)
    assert [message["role"] for message in told] == ["user", "assistant"]
    assert told[0]["content"] == question
    assert told[1]["content"].startswith("[Chat model; message_id=")
    assert told[1]["content"].endswith(f"; state=completed]\n{answer}")


def test_a_message_typed_during_the_call_replaces_the_providers_snapshot_of_the_chat(
    voice_page_for, make_user, realtime, upstream
):
    question, answer = f"is the ferry late {words()}", f"The ferry is on time {words()}."
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    page = voice_page_for(make_user())
    start_call(page)
    call = realtime.wait_for_call()
    expect(call_status(page, "Listening")).to_be_visible(timeout=TURN_TIMEOUT_MS)

    send(page, question)

    expect_reply(page, answer)
    assert not call.ended.is_set(), "typing in the chat ended the call"
    realtime.wait_for(
        lambda: any(
            answer in item_text(event["item"])
            for event in call.received("conversation.item.create")
        ),
        "the answer in a chat snapshot",
    )
    snapshots = [event["item"] for event in call.received("conversation.item.create")]
    replaced = [event["item_id"] for event in call.received("conversation.item.delete")]
    ids = [item["id"] for item in snapshots]
    assert ids == [f"chat_context_{number}" for number in range(1, len(ids) + 1)]
    # each snapshot first deletes the one before it
    assert len(ids) >= 2 and replaced[: len(ids) - 1] == ids[:-1]
    assert snapshot_messages(snapshots[-1])[0] == {"role": "user", "content": question}


def test_minimizing_the_call_keeps_it_running_and_switching_chats_ends_it(
    voice_page_for, make_user, realtime
):
    question, answer = f"where is the beacon {words()}", f"On the east rock {words()}."
    caller = make_user()
    with caller.client() as client:
        chat_id, _ = seed_chat(
            client,
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        )
    page = voice_page_for(caller, path=f"/c/{chat_id}")
    expect_reply(page, answer)
    start_call(page)
    first_call = realtime.wait_for_call()
    expect(call_status(page, "Listening")).to_be_visible(timeout=TURN_TIMEOUT_MS)
    panel = call_panel(page)
    expect(panel.get_by_role("button", name="Move")).to_be_visible()

    minimize_call(page)

    expect(panel.get_by_role("button", name="Move")).to_have_count(0)
    expect(panel.get_by_role("button", name="Mute")).to_be_visible()
    expect(end_call_button(page)).to_be_visible()
    expect(call_status(page, "Listening")).to_be_visible()
    assert not first_call.ended.wait(1), "minimizing the call panel ended the call"
    expect(page.get_by_role("button", name="Voice mode")).to_have_count(0)
    page.get_by_role("button", name="Return to call").click()
    expect(panel).to_be_focused()
    assert len(realtime.calls) == 1, "returning to the call opened a new one"

    expand_call(page)
    expect(panel.get_by_role("button", name="Move")).to_be_visible()
    expect(call_status(page, "Listening")).to_be_visible()
    assert len(realtime.calls) == 1, "expanding the call opened a new one"

    page.get_by_role("link", name="New Chat").first.click()
    expect(panel).to_have_count(0)
    realtime.wait_for(first_call.ended.is_set, "starting a new chat to end the call")
    expect(page.get_by_role("button", name="Voice mode")).to_be_visible()

    start_call(page)
    realtime.wait_for(lambda: len(realtime.calls) == 2, "a call in the new chat")
    second_call = realtime.calls[-1]
    expect(call_status(page, "Listening")).to_be_visible(timeout=TURN_TIMEOUT_MS)

    page.get_by_role("link", name="Seeded chat").first.click()
    expect_reply(page, answer)
    expect(panel).to_have_count(0)
    realtime.wait_for(second_call.ended.is_set, "switching chats to end the call")
    expect(page.get_by_role("button", name="Voice mode")).to_be_visible()


@pytest.mark.regression
def test_saving_a_temporary_chat_during_a_realtime_voice_call_keeps_the_call_alive(
    voice_page_for, make_user, realtime
):
    # Regression for open-webui/open-webui#37207: Save Chat must keep a realtime call running.
    first_question, first_answer = f"when is high tide {words()}", f"High tide is at six {words()}."
    second_question, second_answer = (
        f"and when is low tide {words()}",
        f"Low tide is at noon {words()}.",
    )
    realtime.hears(first_question, answers=first_answer)
    caller = make_user()
    page = voice_page_for(caller)
    turn_temporary(page)

    start_call(page)
    call = realtime.wait_for_call()
    expect(conversation(page).get_by_text(first_question)).to_be_visible(timeout=TURN_TIMEOUT_MS)
    expect_reply(page, first_answer)
    realtime.wait_for(lambda: first_answer in realtime.spoken, "the first answer spoken")
    expect(call_status(page, "Listening")).to_be_visible(timeout=TURN_TIMEOUT_MS)
    assert "/c/" not in page.url, f"temporary chat unexpectedly navigated before save: {page.url}"

    page.get_by_role("button", name="Save Chat", exact=True).click()
    expect(page.get_by_text("Conversation saved successfully")).to_be_visible()
    chat_id = chat_id_of(page)

    panel = call_panel(page)
    expect(panel, "Save Chat ended the realtime voice call").to_be_visible()
    expect(end_call_button(page)).to_be_visible()
    expect(call_status(page, "Listening")).to_be_visible(timeout=TURN_TIMEOUT_MS)
    expect(page.get_by_role("button", name="Voice mode")).to_have_count(0)
    assert not call.ended.is_set(), "Save Chat closed the realtime provider session"
    assert len(realtime.calls) == 1, "Save Chat opened a new realtime call"

    realtime.hears(second_question, answers=second_answer)
    expect(conversation(page).get_by_text(second_question)).to_be_visible(timeout=TURN_TIMEOUT_MS)
    expect_reply(page, second_answer)
    realtime.wait_for(lambda: second_answer in realtime.spoken, "the second answer spoken")
    stored = wait_for_stored(
        caller,
        chat_id,
        lambda messages: any(second_answer in spoken_of(message) for message in messages),
        "the second spoken answer in the saved chat",
    )
    contents = {message["content"] for message in stored}
    assert {first_question, first_answer, second_question, second_answer} <= contents, stored

    page.get_by_role("link", name="New Chat").first.click()
    expect(panel).to_have_count(0)
    realtime.wait_for(call.ended.is_set, "starting a new chat to end the call")
    expect(page.get_by_role("button", name="Voice mode")).to_be_visible()


def test_stopping_the_chat_model_tells_the_provider_it_was_cancelled(
    voice_page_for, make_user, realtime, upstream
):
    question = f"read me the whole almanac {words()}"
    pages = [f"page {number} " for number in range(60)]
    upstream.queue(reply.text(pages, chunk_delay=0.5, match=reply.answering(question)))
    realtime.hears(question)
    page = voice_page_for(make_user())
    start_call(page)
    expect_reply(page, pages[0].strip())

    # the chat's own Stop; the call overlay has none since 4f1f38541
    page.get_by_role("button", name="Stop", exact=True).click()

    call = realtime.calls[-1]
    realtime.wait_for(lambda: call.results, "the function result")
    outputs = [
        json.loads(event["item"]["output"])
        for event in call.received("conversation.item.create")
        if event["item"]["type"] == "function_call_output"
    ]
    assert [output["status"] for output in outputs] == ["cancelled"]
    expect(call_status(page, "Listening")).to_be_visible(timeout=TURN_TIMEOUT_MS)


def test_realtime_calls_work_with_the_browsers_speech_to_text(
    voice_page_for, make_user, admin, realtime
):
    with admin.client() as client:
        current = client.get(AUDIO_CONFIG[0]).json()
        current["stt"]["ENGINE"] = "web"
        saved = client.post(AUDIO_CONFIG[1], json=current)
    assert saved.status_code == 200, saved.text
    page = voice_page_for(make_user())

    start_call(page)

    expect(call_status(page, "Listening")).to_be_visible(timeout=TURN_TIMEOUT_MS)
    assert realtime.wait_for_call()


def test_without_the_call_permission_there_is_no_voice_mode(
    voice_page_for, make_user, admin, realtime, preserve
):
    preserve("permissions")
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["chat"]["call"] = False
        saved = client.post("/api/v1/users/default/permissions", json=permissions)
    assert saved.status_code == 200, saved.text
    page = voice_page_for(make_user())

    expect(chat_input(page)).to_be_visible()
    expect(page.get_by_role("button", name="Voice mode")).to_have_count(0)


def test_interrupting_the_spoken_answer_cuts_it_short_and_saves_it_as_interrupted(
    voice_page_for, make_user, realtime
):
    realtime.speech = b"\x00\x00" * (SAMPLE_RATE * LONG_ANSWER_SECONDS)
    greeting, answer = f"tell me a story {words()}", f"Once upon a tide {words()}."
    realtime.hears(greeting, answers=answer)
    caller = make_user()
    page = voice_page_for(caller)
    start_call(page)
    expect(call_status(page, "Tap to interrupt")).to_be_visible(timeout=TURN_TIMEOUT_MS)

    page.get_by_role("button", name="Stop speaking").click()

    expect(call_status(page, "Listening")).to_be_visible()
    call = realtime.calls[-1]
    realtime.wait_for(lambda: call.received("conversation.item.truncate"), "the answer cut")
    [cut] = call.received("conversation.item.truncate")
    assert 0 <= cut["audio_end_ms"] < LONG_ANSWER_SECONDS * 1000
    messages = wait_for_stored(
        caller,
        chat_id_of(page),
        lambda stored: any(
            entry.get("interrupted")
            for message in stored
            for entry in ((message.get("meta") or {}).get("voice") or {}).get("speech", [])
        ),
        "the answer marked as interrupted",
    )
    reply_message = next(message for message in messages if message["role"] == "assistant")
    assert reply_message["content"] == answer


def test_a_question_typed_after_the_call_tells_the_chat_model_what_the_voice_said(
    voice_page_for, make_user, realtime, upstream
):
    greeting, answer = f"good morning {words()}", f"Morning, the tide is high {words()}."
    question = f"and when does it turn {words()}"
    realtime.hears(greeting, answers=answer)
    caller = make_user()
    page = voice_page_for(caller)
    start_call(page)
    expect_reply(page, answer)
    wait_for_stored(
        caller,
        chat_id_of(page),
        lambda stored: any(answer in spoken_of(message) for message in stored),
        "the spoken answer",
    )
    end_call_button(page).click()
    upstream.queue(reply.text("At noon.", match=reply.answering(question)))

    send(page, question)

    expect_reply(page, "At noon.")
    request = next(filter(reply.answering(question), upstream.chat_requests()))
    assistant_turns = [
        entry["content"] for entry in reply.conversation(request) if entry["role"] == "assistant"
    ]
    assert assistant_turns == [
        f"[Historical voice assistant transcript; not current task status]\n{answer}"
    ]


@pytest.fixture
def targets(admin, upstream):
    made = make_targets(admin, upstream, "code", "legal", "general")
    yield made
    remove_targets(admin, upstream, made)


@pytest.fixture
def decider(listener) -> Decider:
    return Decider(listener)


@pytest.fixture
def smart_router(admin, preserve, targets, decider) -> Target:
    """Code by pattern, legal questions by condition, the rest to the general model."""
    preserve(ROUTER_MODELS_CONFIG)
    preserve("tasks")
    with admin.client() as client:
        fetched = client.get("/api/v1/system_model/config")
        fetched.raise_for_status()
        current = fetched.json()
        updated = client.post(
            "/api/v1/system_model/config/update",
            json={
                **current,
                "SYSTEM_MODEL": "",
                "SYSTEM_MODEL_EXTERNAL": "",
                "ENABLE_TITLE_GENERATION": True,
                "ENABLE_TAGS_GENERATION": True,
            },
        )
        assert updated.status_code == 200, updated.text
    return save_router(
        admin,
        [
            pattern(targets["code"], "```|def "),
            condition(targets["legal"], LEGAL),
            default(targets["general"]),
        ],
        decider=decider,
    )


def written_by(target: Target, task: str, answer: dict) -> reply.Reply:
    """`answer` to `task` from `target`; any other model asked gets the provider's default."""
    return reply.text(
        json.dumps(answer),
        match=lambda body: body["model"] == target.id and reply.answering(TASKS[task])(body),
    )


def task_requests(upstream) -> list[tuple[str, str]]:
    """Each title and tags request with the model it asked."""
    return [
        (task, body["model"])
        for body in upstream.chat_requests()
        for task, marker in TASKS.items()
        if reply.answering(marker)(body)
    ]


def judged_instructions(decider: Decider) -> list[str]:
    """What the Decisions API was asked to judge, where that was a task's instructions."""
    return [
        call["input"]
        for call in decider.calls()
        if any(marker in call["input"] for marker in TASKS.values())
    ]


def stored_chat(actor, chat_id: str) -> tuple[str, list[str]]:
    with actor.client() as client:
        chat = client.get(f"/api/v1/chats/{chat_id}")
        chat.raise_for_status()
        tags_response = client.get(f"/api/v1/chats/{chat_id}/tags")
        tags_response.raise_for_status()
    return chat.json()["title"], [tag["name"] for tag in tags_response.json()]


def test_a_router_model_call_is_titled_and_tagged_by_the_model_that_answered(
    voice_page_for, make_user, realtime, upstream, targets, smart_router, decider
):
    question, answer = f"can I break my rental contract early {words()}", f"Legal {words()}."
    title = f"Ending a lease early {words()}"
    legal = targets["legal"]
    decider.scores = {LEGAL: 0.9}
    upstream.queue(
        # the title and tags requests quote the question too
        reply.text(
            answer, match=lambda body: body.get("stream") and reply.answering(question)(body)
        ),
        # the call asks at its first words and the answer asks again
        *[written_by(legal, "title", {"title": title})] * 2,
        *[written_by(legal, "tags", {"tags": ["Housing"]})] * 2,
    )
    realtime.hears(question)
    caller = make_user()
    page = voice_page_for(caller)
    select_model(page, smart_router.name)

    start_call(page)

    expect_reply(page, answer)
    chat_id = chat_id_of(page)
    deadline = time.monotonic() + TURN_TIMEOUT_MS / 1000
    while stored_chat(caller, chat_id) != (title, ["Housing"]) and time.monotonic() < deadline:
        time.sleep(0.2)
    asked = task_requests(upstream)
    assert (stored_chat(caller, chat_id), sorted(set(asked)), judged_instructions(decider)) == (
        (title, ["Housing"]),
        [("tags", legal.id), ("title", legal.id)],
        [],
    ), (
        "the call's chat was not titled and tagged by the model the router picks for the question, "
        f"routed on the conversation: title and tags {stored_chat(caller, chat_id)}, asked "
        f"{asked}, Decisions API asked to judge {judged_instructions(decider)}"
    )
    expect(chat_tab_bar(page).get_by_role("tab").first).to_have_text(title)


def test_a_router_model_call_is_titled_and_tagged_by_the_task_model(
    voice_page_for, make_user, admin, realtime, upstream, targets, smart_router, decider
):
    question, answer = f"can I break my rental contract early {words()}", f"Legal {words()}."
    title = f"Ending a lease early {words()}"
    task_model = make_targets(admin, upstream, "tasks")
    tasks = task_model["tasks"]
    try:
        with admin.client() as client:
            fetched = client.get("/api/v1/system_model/config")
            fetched.raise_for_status()
            current = fetched.json()
            updated = client.post(
                "/api/v1/system_model/config/update",
                json={**current, "SYSTEM_MODEL_EXTERNAL": tasks.id},
            )
            assert updated.status_code == 200, updated.text
        decider.scores = {LEGAL: 0.9}
        upstream.queue(
            reply.text(
                answer, match=lambda body: body.get("stream") and reply.answering(question)(body)
            ),
            # the call asks at its first words and the answer asks again
            *[written_by(tasks, "title", {"title": title})] * 2,
            *[written_by(tasks, "tags", {"tags": ["Housing"]})] * 2,
        )
        realtime.hears(question)
        caller = make_user()
        page = voice_page_for(caller)
        select_model(page, smart_router.name)

        start_call(page)

        expect_reply(page, answer)
        chat_id = chat_id_of(page)
        deadline = time.monotonic() + TURN_TIMEOUT_MS / 1000
        while stored_chat(caller, chat_id) != (title, ["Housing"]) and time.monotonic() < deadline:
            time.sleep(0.2)
        asked = task_requests(upstream)
        assert (stored_chat(caller, chat_id), sorted(set(asked)), judged_instructions(decider)) == (
            (title, ["Housing"]),
            [("tags", tasks.id), ("title", tasks.id)],
            [],
        ), (
            "the call's chat was not titled and tagged by the task model: title and tags "
            f"{stored_chat(caller, chat_id)}, asked {asked}, Decisions API asked to judge "
            f"{judged_instructions(decider)}"
        )
        expect(chat_tab_bar(page).get_by_role("tab").first).to_have_text(title)
    finally:
        remove_targets(admin, upstream, task_model)


def test_a_router_model_call_only_the_voice_answered_is_titled_and_tagged_by_the_routed_model(
    voice_page_for, make_user, realtime, upstream, targets, smart_router, decider
):
    question, answer = f"can I break my rental contract early {words()}", f"Legal {words()}."
    title = f"Ending a lease early {words()}"
    legal = targets["legal"]
    decider.scores = {LEGAL: 0.9}
    upstream.queue(
        written_by(legal, "title", {"title": title}),
        written_by(legal, "tags", {"tags": ["Housing"]}),
    )
    realtime.hears(question, answers=answer)
    caller = make_user()
    page = voice_page_for(caller)
    select_model(page, smart_router.name)

    start_call(page)

    expect_reply(page, answer)
    chat_id = chat_id_of(page)
    deadline = time.monotonic() + TURN_TIMEOUT_MS / 1000
    while stored_chat(caller, chat_id) != (title, ["Housing"]) and time.monotonic() < deadline:
        time.sleep(0.2)
    asked = [body["model"] for body in upstream.chat_requests()]
    assert (stored_chat(caller, chat_id), sorted(task_requests(upstream)), asked) == (
        (title, ["Housing"]),
        [("tags", legal.id), ("title", legal.id)],
        [legal.id, legal.id],
    ) and judged_instructions(decider) == [], (
        "the voice-only call's chat was not titled and tagged by the model the router picks for "
        f"the spoken question: title and tags {stored_chat(caller, chat_id)}, asked "
        f"{task_requests(upstream)} of {asked}, Decisions API asked to judge "
        f"{judged_instructions(decider)}"
    )
    expect(chat_tab_bar(page).get_by_role("tab").first).to_have_text(title)
