"""Automatic context compaction cut the conversation in the wrong place or fired at the wrong time.

Six 0.11.0 fixes and two later ones in `utils/context_compaction.py` and `utils/response.py`.
When a saved chat grows past the token threshold, the next turn asks a model for a summary of the
older turns and sends the provider the system prompt (with the summary appended) plus the recent
turns.

1. Turn boundaries (#27035, commits 959558f, 17e6496): the split was walked forward and then
   clamped back, so the kept part could start with an assistant reply. It now starts at the last
   user message the retention percentage allows.
2. Summary model (#26806): the configured compaction model was ignored.
3. System prompt (commits 70549c5, 1568868, 44f4f9d, #26713, #26710): the system message was
   folded into the summary and dropped from the request.
4. Continuity (#27037, commits 0c23466, f730733): the summary checkpoint was stored on the
   current message, so the next turn sliced away the whole kept window.
5. Context size (commits df94268, e8f2c12, #27031, #26752, #24410): a tool loop summed
   `prompt_tokens` over every provider call, and a chat's own threshold is now capped by the
   global one. The same commits taught the threshold to read Ollama, llama.cpp and OpenAI usage.
   A reply stored today has its usage normalized on the way into the message table, but the
   migration that built that table copied each older reply's usage verbatim, so an upgraded
   chat still holds the provider's own keys. That chat is made here by rewriting the usage in the
   message table directly.
6. Context usage (commit 7a9928ef1, #27362): `GET /api/v1/chats/{id}` reports the tokens the next
   turn will be judged by.
7. One long exchange (#32781, PR #32794): a chat over the threshold with a single earlier user turn
   was never compacted (three messages or fewer were skipped, and no later user message sat far
   enough back to keep the retention share), so the follow-up went out whole and failed against
   the model's context window. It is now cut at the follow-up, so tool output stored on the
   earlier reply stays out of it. A provider that refuses the replayed summary request (item 10)
   as too long still gets the plain prompt, which renders only each message's visible text.
8. Model threshold for the usage gauge (#32821, commit c9415a688): a model's own threshold, set
   on the workspace model or in the admin model defaults, decided when a turn compacted, but the
   model list left it out, so the chat's usage gauge measured against the global threshold and
   read a few percent right before compaction fired. The model list now carries the threshold,
   the admin default filling in where the model sets none.
9. Temporary chats (commit d5cd7f490): a temporary chat (`temporary:` or the older `local:` id)
   is never stored, so it was never compacted. It now compacts like a saved chat; the summary is
   not stored on the server but sent to the page with the compaction event, naming the message
   it belongs on, and the page sends it back on that message with the next turn.
10. Cached summary (dev a8b478ed7, on purpose): when the summary goes to the chat's own model, the
   summary request replays the chat request with the summary instructions appended, so the
   provider reads the history from its prompt cache. A refused or empty replay falls back to the
   plain summary prompt, and an empty answer to that to the older turns' own text.
11. Saved tool calls (open-webui/open-webui#34139): the plain summary prompt, used with a filter on
   the model or when the provider refuses the replay, named the tool calls only of messages that
   carried them in provider form. A saved reply keeps its calls as output items, so the summary
   never learned which tools ran with which arguments. It now names them; their results stay out.
12. Opening a chat with compaction off (open-webui/open-webui#34670): `GET /api/v1/chats/{id}`
   read every stored message of the chat again for the usage estimate and then dropped it, so a
   130 MB chat opened no faster with compaction off than with it on. It now skips that read
   while compaction is off.
13. Reply after a compaction (open-webui/open-webui#35704): when a turn compacted the chat before
   its reply and that reply failed or reported no usage, the context usage fell back to the count
   of an earlier kept reply, which still counted the history the summary replaced. The chat read
   102% where about 40% was left, and the next message compacted it again. Regenerating the
   refused reply, editing and resending its question, or a Continue that compacted did the same,
   also when the continued reply already had its own count and the Continue then failed.
14. Context usage breakdown (dev 164992796): each saved or temporary chat turn estimates the
   non-conversation parts of the request (`system`, `summary`, `tools`), emits `context_breakdown`
   on `chat:completion` and stores `contextBreakdown` on the saved assistant message (even while
   compaction is off). The summary block inside the system message is counted under `summary`
   without inflating `system`, and another user cannot read a private chat's breakdown over HTTP
   or Socket.IO. Two cases stay red on dev c4588285f, exposing real bugs: a workspace model's
   `params.system` prompt is applied in the provider router after `estimate_context_breakdown`
   runs (so `system` reads 0), and `POST /api/v1/chats/{id}/compact` saves `contextSummary`
   without updating `contextBreakdown["summary"]` (so `summary` stays 0 until the next turn).

Twin of unit/chat/test_context_compaction.py.

Discriminates, each fix reverted in its own copy: the old boundary walk fails the user-boundary,
checkpoint, next-turn, one-exchange, retention and summary-text tests; ignoring the compaction
model fails the configured-model case; folding the system message in fails the system-prompt
test and the empty-summary fallback; the checkpoint on the current message fails the checkpoint,
next-turn and summary-text tests; summing `prompt_tokens` fails the tool-loop test; dropping the
cap fails the capped case; ignoring the retention setting fails the keep-half case; reading only
`input_tokens` (dev ef67cc3fa) fails the upgraded-chat test for all three dialects. The usage
dialect, under-threshold, compaction-off, clamp and normalization tests pass on all. Both
one-exchange cases pass with the #32781 fix (0adecf863) and fail on dev 2d9852c60 before it (no
summary is made and the whole chat is sent, the tool output included); the refused-replay case
passes on dev d22c4449c and on 8e61cc021 before the replay. The model-threshold
cases pass on dev f844f6e89 and fail on c9415a688^ (the model list carries no threshold while
the turn still compacts at the model's). The temporary-chat cases pass on dev 226dca18c and fail
with the temporary id dropped from the compaction check (no summary is made) or with the summary
and its message dropped from the compaction event (the page has nothing to send back).

Dev e8c0ad85e copied every message before compaction dropped the summarized ones, so the
compacting turn sent the whole chat plus the summary (open-webui/open-webui#33915): the
user-boundary, one-exchange, retention and temporary-chat cases fail on dev 97ca2144b and pass
with the fix.

The saved-tool-call cases fail on dev 262a8c6f7 (the plain prompt has no read_log) and pass with
the #34139 fix.

The compaction-off open case fails on dev d74882eee (the 130 MB chat opens as fast with compaction
on as off, on SQLite and Postgres) and passes with the fix of open-webui/open-webui#34670 (about
1.4 times faster with it off).

The reply-after-a-compaction cases fail on dev 22fbeabe5 for a refused and an uncounted reply
(101,507 tokens after the compaction and a second summary on the next short message) and pass with
the fix of open-webui/open-webui#35704; a reply that answers with its own count passes on both.
The try-again cases (Regenerate, edit and resend, Continue) fail on dev 22fbeabe5 (a second summary
and about 101,500 tokens) and pass with the same fix. The Continue of a counted reply that fails
also failed on the first version of that fix, which cleared the counts only up to the question
(101,500 tokens and a second summary).

The context-breakdown cases pass on dev c4588285f except the workspace-model system-prompt and
manual-compaction cases, which stay red on real dev bugs. In a scratch copy of backend/, skipping
the `estimate_context_breakdown` emit/persist block in `utils/middleware.py` fails the temporary
chat, system/tools/tool-call, multi-turn/compaction and private-chat isolation tests; returning
`tools: 0` fails the system/tools and multi-turn/compaction tests; leaving `summary_tokens` inside
`system` fails the multi-turn/compaction test (system jumps from 198 to 328).
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import ExitStack

import httpx
import pytest

from harness import backends
from harness import upstream as reply
from harness.chat import ChatTurn, ask, send_message
from harness.chat_history import seed_chat
from harness.plugins import installed_function
from harness.python_tools import python_tool
from harness.socket_client import connected
from harness.upstream import MOCK_MODEL_ID, conversation

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
MODELS_CONFIG = ("/api/v1/configs/models", "/api/v1/configs/models")
SYSTEM_PROMPT = "You are a careful travel agent."
SUMMARY = "SUMMARY OF THE EARLIER TURNS"
COMPACTION_MODEL = "compaction-model"
FOLLOW_UP = "question 2"
TOOL_RESULT_ROW = "tide table row "
TOOL_ANSWER = "The harbour log is clean."
OPENS_TIMED = 7
# the 130 MB chat opens about 1.4 times slower with compaction on than off, 1.0 times before the fix
ON_TO_OFF_RATIO_FLOOR = 1.15


def is_summary_request(body: dict) -> bool:
    return not body.get("stream")


def is_chat_request(body: dict) -> bool:
    return bool(body.get("stream"))


def is_replayed_summary_request(body: dict) -> bool:
    """The chat request replayed with the summary instructions; the plain prompt is one message."""
    return is_summary_request(body) and len(body["messages"]) > 1


def summary_requests(upstream) -> list[dict]:
    return [body for body in upstream.chat_requests() if is_summary_request(body)]


def main_call(upstream) -> list[dict]:
    return conversation([body for body in upstream.chat_requests() if body.get("stream")][-1])


def turns(count: int, filler: int = 400) -> list[dict]:
    """`count` question and answer pairs; with the default filler each counts ~100 tokens."""
    messages = []
    for number in range(1, count + 1):
        messages.append({"role": "user", "content": f"question {number} " + "q" * filler})
        messages.append({"role": "assistant", "content": f"answer {number} " + "a" * filler})
    return [{**message, "id": str(uuid.uuid4())} for message in messages]


@pytest.fixture
def compaction(admin, preserve):
    """`compaction(**settings)` switches compaction on with those chat settings."""
    preserve(CHAT_CONFIG)

    def configure(threshold: int = 50, **settings) -> dict:
        with admin.client() as client:
            current_resp = client.get(CHAT_CONFIG[0])
            current_resp.raise_for_status()
            updated = client.post(
                CHAT_CONFIG[1],
                json={
                    **current_resp.json(),
                    "ENABLE_CONTEXT_COMPACTION": True,
                    "CONTEXT_COMPACTION_TOKEN_THRESHOLD": threshold,
                    "CONTEXT_COMPACTION_TOKEN_CAP": threshold,
                    **settings,
                },
            )
        assert updated.status_code == 200, updated.text
        return updated.json()

    return configure


def next_turn(client: httpx.Client, chat_id: str, parent_id: str, text: str, **options) -> ChatTurn:
    turn, _ = ask(
        client,
        text,
        chat_id=chat_id,
        parent_id=parent_id,
        history=[{"role": "system", "content": SYSTEM_PROMPT}],
        **options,
    )
    return turn


def stored_messages(client: httpx.Client, chat_id: str) -> dict:
    response = client.get(f"/api/v1/chats/{chat_id}")
    response.raise_for_status()
    return response.json()["chat"]["history"]["messages"]


def compact_three_turns(client: httpx.Client, upstream) -> tuple[list[dict], ChatTurn]:
    """Three long turns, then a fourth question that pushes the chat over the threshold."""
    upstream.queue(reply.text(SUMMARY, match=is_summary_request), reply.text("answer 4"))
    history = turns(3)
    chat_id, last_id = seed_chat(client, history)
    return history, next_turn(client, chat_id, last_id, "question 4")


def test_the_kept_turns_start_at_a_user_message(make_user, upstream, compaction):
    compaction()
    with make_user().client() as client:
        history, _ = compact_three_turns(client, upstream)

    sent = main_call(upstream)
    assert len(summary_requests(upstream)) == 1
    assert [message["role"] for message in sent] == ["system", "user", "assistant", "user"]
    assert sent[1]["content"] == history[4]["content"]


def test_the_system_prompt_stays_first_with_the_summary(make_user, upstream, compaction):
    compaction()
    with make_user().client() as client:
        compact_three_turns(client, upstream)

    system = main_call(upstream)[0]
    assert system["role"] == "system"
    assert system["content"].startswith(SYSTEM_PROMPT)
    assert f"[CONVERSATION SUMMARY]\n{SUMMARY}" in system["content"]


def test_the_summary_is_stored_on_the_first_kept_message(make_user, upstream, compaction):
    compaction()
    with make_user().client() as client:
        history, turn = compact_three_turns(client, upstream)
        stored = stored_messages(client, turn.chat_id)

    assert stored[history[4]["id"]].get("contextSummary") == SUMMARY
    assert not stored[turn.user_message_id].get("contextSummary")


def test_the_next_turn_replays_the_summary_and_the_kept_turns(make_user, upstream, compaction):
    compaction()
    with make_user().client() as client:
        _, turn = compact_three_turns(client, upstream)
        compaction(threshold=1_000_000)
        upstream.queue(reply.text("answer 5"))
        next_turn(client, turn.chat_id, turn.assistant_message_id, "question 5")

    sent = main_call(upstream)
    assert f"[CONVERSATION SUMMARY]\n{SUMMARY}" in sent[0]["content"]
    assert [message["content"][:10] for message in sent[1:]] == [
        "question 3",
        "answer 3 a",
        "question 4",
        "answer 4",
        "question 5",
    ]


@pytest.fixture
def compaction_model(upstream, admin):
    """A second provider model the summary can be sent to."""
    upstream.models.append(COMPACTION_MODEL)
    try:
        with admin.client() as client:
            client.get("/api/models").raise_for_status()
        yield COMPACTION_MODEL
    finally:
        if COMPACTION_MODEL in upstream.models:
            upstream.models.remove(COMPACTION_MODEL)
        with admin.client() as client:
            client.get("/api/models").raise_for_status()


@pytest.mark.parametrize(
    "configured,expected",
    [
        pytest.param(COMPACTION_MODEL, COMPACTION_MODEL, id="configured-model"),
        pytest.param("not-a-model", MOCK_MODEL_ID, id="unknown-model-falls-back"),
    ],
)
def test_the_summary_goes_to_the_compaction_model(
    make_user, upstream, compaction, compaction_model, configured, expected
):
    compaction(CONTEXT_COMPACTION_MODEL=configured)
    # an admin account, so the extra model needs no access grant
    with make_user("admin").client() as client:
        compact_three_turns(client, upstream)

    [summary_request] = summary_requests(upstream)
    assert summary_request["model"] == expected


USAGE_DIALECTS = [
    pytest.param({"prompt_eval_count": 90_000, "eval_count": 500}, id="ollama"),
    pytest.param({"prompt_n": 90_000, "predicted_n": 500}, id="llama.cpp"),
    pytest.param({"prompt_tokens": 90_000, "completion_tokens": 500}, id="openai"),
    pytest.param({"input_tokens": 90_000, "output_tokens": 500}, id="normalized"),
]


def short_chat_with_usage(client: httpx.Client, usage: dict) -> tuple[str, str]:
    history = turns(2, filler=0)
    history[-1]["usage"] = usage
    return seed_chat(client, history)


@pytest.mark.parametrize("usage", USAGE_DIALECTS)
def test_reported_usage_counts_toward_the_threshold(make_user, upstream, compaction, usage):
    compaction(threshold=80_000)
    upstream.queue(reply.text(SUMMARY, match=is_summary_request), reply.text("answer 3"))
    with make_user().client() as client:
        chat_id, last_id = short_chat_with_usage(client, usage)
        chat_resp = client.get(f"/api/v1/chats/{chat_id}")
        chat_resp.raise_for_status()
        context_usage = chat_resp.json()["context_usage"]
        next_turn(client, chat_id, last_id, "question 3")

    assert (context_usage["tokens"], context_usage["threshold"]) == (90_500, 80_000)
    assert len(summary_requests(upstream)) == 1, "the reported usage did not trigger compaction"


def test_usage_under_the_threshold_does_not_compact(make_user, upstream, compaction):
    compaction(threshold=80_000)
    with make_user().client() as client:
        chat_id, last_id = short_chat_with_usage(
            client, {"prompt_eval_count": 100, "eval_count": 10}
        )
        chat_resp = client.get(f"/api/v1/chats/{chat_id}")
        chat_resp.raise_for_status()
        context_usage = chat_resp.json()["context_usage"]
        next_turn(client, chat_id, last_id, "question 3")

    assert context_usage["tokens"] == 110
    assert summary_requests(upstream) == []


def test_nothing_is_compacted_or_reported_while_compaction_is_off(make_user, upstream):
    with make_user().client() as client:
        chat_id, last_id = seed_chat(client, turns(3))
        chat_resp = client.get(f"/api/v1/chats/{chat_id}")
        chat_resp.raise_for_status()
        context_usage = chat_resp.json()["context_usage"]
        next_turn(client, chat_id, last_id, "question 4")

    assert context_usage is None
    assert summary_requests(upstream) == []
    assert len(main_call(upstream)) == 8


def fastest_opens(
    client: httpx.Client, chat_id: str, compaction
) -> dict[bool, tuple[float, dict | None]]:
    """The quickest uncompressed open of the chat with compaction on and off, alternating."""
    opens = {True: [], False: []}
    for _ in range(OPENS_TIMED):
        for enabled in (True, False):
            compaction(ENABLE_CONTEXT_COMPACTION=enabled)
            started = time.perf_counter()
            opened = client.get(f"/api/v1/chats/{chat_id}", headers={"Accept-Encoding": "identity"})
            seconds = time.perf_counter() - started
            assert opened.status_code == 200, opened.text[:300]
            opens[enabled].append((seconds, opened.json()["context_usage"]))
    return {enabled: min(timed, key=lambda pair: pair[0]) for enabled, timed in opens.items()}


def test_with_compaction_off_opening_a_130_mb_chat_skips_the_usage_estimate(
    make_user, fat_chat, compaction
):
    """open-webui/open-webui#34670."""
    owner = make_user()
    large = fat_chat(owner, "fat-130mb")
    with owner.client() as client:
        fastest = fastest_opens(client, large.chat_id, compaction)
    (on_seconds, usage_when_on), (off_seconds, usage_when_off) = fastest[True], fastest[False]

    assert usage_when_on and usage_when_on["tokens"] > 0, (
        f"with compaction on the chat reported no context usage: {usage_when_on}"
    )
    assert usage_when_off is None, f"with compaction off the chat reported {usage_when_off}"
    assert on_seconds / off_seconds > ON_TO_OFF_RATIO_FLOOR, (
        f"the 130 MB chat opened in {off_seconds:.3f} s with compaction off and {on_seconds:.3f} s "
        f"with it on; with it off the open should skip reading the chat again for the estimate"
    )


def one_question_in_three_long_parts() -> list[dict]:
    replies = [
        {"role": "assistant", "content": f"part {number} " + "a" * 400} for number in (1, 2, 3)
    ]
    return [turns(1)[0], *replies]


def one_question_and_a_large_tool_result() -> list[dict]:
    """A short reply whose stored output holds the 150 KB a tool returned."""
    output = [
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "read_log",
            "arguments": "{}",
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [{"type": "input_text", "text": TOOL_RESULT_ROW * 10_000}],
            "status": "completed",
        },
        {"type": "message", "content": [{"type": "output_text", "text": TOOL_ANSWER}]},
    ]
    return [
        {"role": "user", "content": "read me the harbour log"},
        {"role": "assistant", "content": TOOL_ANSWER, "output": output},
    ]


@pytest.mark.parametrize(
    "first_exchange,replay_refused",
    [
        pytest.param(one_question_in_three_long_parts, False, id="long-replies"),
        pytest.param(one_question_and_a_large_tool_result, False, id="large-tool-result"),
        pytest.param(
            one_question_and_a_large_tool_result, True, id="large-tool-result-replay-refused"
        ),
    ],
)
def test_one_long_exchange_is_summarized_before_the_follow_up(
    make_user, upstream, compaction, first_exchange, replay_refused
):
    compaction()
    if replay_refused:
        # as a provider answers a request over the model's context window
        upstream.queue(
            reply.error(400, "context length exceeded", match=is_replayed_summary_request)
        )
    upstream.queue(reply.text(SUMMARY, match=is_summary_request), reply.text("answer 2"))
    history = first_exchange()
    with make_user().client() as client:
        chat_id, last_id = seed_chat(client, history)
        next_turn(client, chat_id, last_id, FOLLOW_UP)

    summaries = summary_requests(upstream)
    sent = main_call(upstream)
    roles = [message["role"] for message in sent]
    assert summaries, f"no summary was made and the whole chat was sent: {roles}"
    assert roles == ["system", "user"], f"more than the follow-up was kept: {roles}"
    assert f"[CONVERSATION SUMMARY]\n{SUMMARY}" in sent[0]["content"]
    assert sent[1]["content"] == FOLLOW_UP
    answered = json.dumps(summaries[-1])
    assert history[-1]["content"] in answered, "the summary left out the earlier reply"
    instructions = str(summaries[-1]["messages"][-1]["content"])
    assert TOOL_RESULT_ROW not in instructions, (
        f"the summary prompt quotes the tool output ({len(instructions)} characters)"
    )
    if replay_refused:
        assert not is_replayed_summary_request(summaries[-1])
        assert TOOL_RESULT_ROW not in answered, (
            f"the plain summary prompt carries the tool output ({len(answered)} characters)"
        )
    assert TOOL_RESULT_ROW not in json.dumps(sent), "the follow-up was sent with the tool output"


PASS_THROUGH_FILTER = """
class Filter:
    async def inlet(self, body: dict) -> dict:
        return body
"""
SAVED_CALL_PAGE = "harbour-page-7"


def one_question_and_a_saved_tool_call() -> list[dict]:
    """A reply that read one log page, its call stored only in the output items."""
    output = [
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "read_log",
            "arguments": json.dumps({"page": SAVED_CALL_PAGE}),
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [{"type": "input_text", "text": TOOL_RESULT_ROW * 20}],
            "status": "completed",
        },
        {"type": "message", "content": [{"type": "output_text", "text": TOOL_ANSWER}]},
    ]
    return [
        {"role": "user", "content": "read me page 7 of the harbour log"},
        {"role": "assistant", "content": TOOL_ANSWER, "output": output},
    ]


@pytest.mark.parametrize("route", ["filter", "replay-refused"])
def test_the_plain_summary_prompt_names_saved_tool_calls(
    admin, make_user, upstream, compaction, route
):
    """open-webui/open-webui#34139: the plain prompt left out the calls of a saved reply."""
    compaction()
    if route == "replay-refused":
        upstream.queue(
            reply.error(400, "context length exceeded", match=is_replayed_summary_request)
        )
    upstream.queue(reply.text(SUMMARY, match=is_summary_request), reply.text("answer 2"))
    with ExitStack() as stack:
        if route == "filter":
            stack.enter_context(installed_function(admin, PASS_THROUGH_FILTER, is_global=True))
        with make_user().client() as client:
            chat_id, last_id = seed_chat(client, one_question_and_a_saved_tool_call())
            next_turn(client, chat_id, last_id, FOLLOW_UP)

    answered = [
        body for body in summary_requests(upstream) if not is_replayed_summary_request(body)
    ]
    assert len(answered) == 1, f"{len(answered)} plain summary requests"
    instructions = str(answered[0]["messages"][-1]["content"])
    assert "read_log" in instructions, "the summary prompt left out the saved tool call"
    assert SAVED_CALL_PAGE in instructions, "the summary prompt left out the call's arguments"
    assert TOOL_ANSWER in instructions
    assert TOOL_RESULT_ROW not in instructions, "the plain summary prompt quotes the tool output"


@pytest.mark.parametrize(
    "global_threshold,chat_threshold",
    [
        pytest.param(50, 500_000, id="chat-threshold-capped"),
        pytest.param(80_000, 50, id="lower-chat-threshold-wins"),
    ],
)
def test_a_chat_threshold_is_capped_by_the_global_one(
    make_user, upstream, compaction, global_threshold, chat_threshold
):
    compaction(threshold=global_threshold)
    upstream.queue(reply.text(SUMMARY, match=is_summary_request), reply.text("answer 4"))
    with make_user().client() as client:
        chat_id, last_id = seed_chat(client, turns(3))
        next_turn(
            client,
            chat_id,
            last_id,
            "question 4",
            params={"compact_token_threshold": chat_threshold},
        )

    assert len(summary_requests(upstream)) == 1


@pytest.fixture
def default_model_params(admin, preserve):
    """`default_model_params(params)` sets the parameters every model starts from."""
    preserve(MODELS_CONFIG)

    def configure(params: dict) -> None:
        with admin.client() as client:
            current_resp = client.get(MODELS_CONFIG[0])
            current_resp.raise_for_status()
            updated = client.post(
                MODELS_CONFIG[1], json={**current_resp.json(), "DEFAULT_MODEL_PARAMS": params}
            )
        assert updated.status_code == 200, updated.text

    return configure


@pytest.mark.parametrize(
    "model_threshold,default_threshold",
    [
        pytest.param(500, None, id="workspace-model"),
        pytest.param(None, 500, id="admin-model-defaults"),
        pytest.param(500, 900, id="workspace-model-over-admin-defaults"),
    ],
)
def test_a_users_model_list_carries_the_models_own_threshold(
    admin, make_user, upstream, compaction, default_model_params, model_threshold, default_threshold
):
    compaction(threshold=1_000_000)
    if default_threshold is not None:
        default_model_params({"compact_token_threshold": default_threshold})
    model_params = {} if model_threshold is None else {"compact_token_threshold": model_threshold}
    model_id = f"small-window-{uuid.uuid4().hex[:8]}"
    account = make_user()
    with admin.client() as client:
        created = client.post(
            "/api/v1/models/create",
            json={
                "id": model_id,
                "base_model_id": MOCK_MODEL_ID,
                "name": "Small window",
                "meta": {},
                "params": model_params,
                "access_grants": [
                    {"principal_type": "user", "principal_id": account.id, "permission": "read"}
                ],
            },
        )
        assert created.status_code == 200, created.text
    upstream.queue(reply.text(SUMMARY, match=is_summary_request), reply.text("answer 4"))
    try:
        with account.client() as client:
            listed = client.get("/api/models", params={"refresh": True})
            assert listed.status_code == 200, listed.text
            [model] = [entry for entry in listed.json()["data"] if entry["id"] == model_id]
            chat_id, last_id = seed_chat(client, turns(3), model=model_id)
            next_turn(client, chat_id, last_id, "question 4", model=model_id)
    finally:
        with admin.client() as client:
            client.post("/api/v1/models/model/delete", json={"id": model_id})

    assert len(summary_requests(upstream)) == 1, "the model's own threshold did not compact"
    listed_params = (model.get("info") or {}).get("params") or {}
    assert listed_params.get("compact_token_threshold") == 500, (
        f"the model list gives the chat page {listed_params} for the model, "
        "so its usage gauge cannot measure against the 500 tokens the model compacts at"
    )


@pytest.mark.parametrize(
    "retention,first_kept",
    [
        pytest.param(50, "question 3", id="keep-half"),
        pytest.param(10, "question 4", id="keep-little"),
    ],
)
def test_the_retention_percentage_moves_the_boundary(
    make_user, upstream, compaction, retention, first_kept
):
    compaction(CONTEXT_COMPACTION_RETENTION_PERCENTAGE=retention)
    upstream.queue(reply.text(SUMMARY, match=is_summary_request), reply.text("answer 5"))
    with make_user().client() as client:
        chat_id, last_id = seed_chat(client, turns(4))
        next_turn(client, chat_id, last_id, "question 5")

    assert main_call(upstream)[1]["content"].startswith(first_kept)


@pytest.mark.parametrize("requested,stored", [(5, 10), (95, 50), (25, 25)])
def test_the_retention_percentage_is_clamped(compaction, requested, stored):
    saved = compaction(CONTEXT_COMPACTION_RETENTION_PERCENTAGE=requested)
    assert saved["CONTEXT_COMPACTION_RETENTION_PERCENTAGE"] == stored


@pytest.mark.parametrize(
    "reasoning,stored_prefix",
    [
        pytest.param("SUMMARY FROM REASONING", "SUMMARY FROM REASONING", id="reasoning-only"),
        pytest.param(None, "- user: question 1", id="empty-reply-falls-back"),
    ],
)
def test_a_summary_without_text_still_leaves_a_checkpoint(
    make_user, upstream, compaction, reasoning, stored_prefix
):
    compaction()
    # every summary request gets it: the replayed chat request, then the plain prompt
    upstream.queue(
        *(reply.text("", reasoning=reasoning, match=is_summary_request) for _ in range(2)),
        reply.text("answer 4", match=is_chat_request),
    )
    history = turns(3)
    with make_user().client() as client:
        chat_id, last_id = seed_chat(client, history)
        next_turn(client, chat_id, last_id, "question 4")
        stored = stored_messages(client, chat_id)

    checkpoint = stored[history[4]["id"]].get("contextSummary")
    assert summary_requests(upstream), "no summary was asked for"
    assert str(checkpoint).startswith(stored_prefix), (
        f"the kept turns start without a usable summary: {str(checkpoint)[:80]!r}"
    )


def test_prompt_tokens_are_not_summed_across_a_tool_loop(make_user, upstream):
    first = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110, "cost": 1.5}
    second = {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220, "cost": 2.5}
    upstream.queue(
        reply.tool_call("get_current_timestamp", {}, usage=first),
        reply.text("It is late.", usage=second),
    )
    with make_user().client() as client:
        _, message = ask(client, "what time is it?")

    usage = message["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (200, 20)
    assert (usage["total_tokens"], usage["cost"]) == (330, 4.0)


@pytest.mark.parametrize(
    "provider_usage",
    [
        pytest.param({"prompt_eval_count": 7, "eval_count": 3}, id="ollama"),
        pytest.param({"prompt_n": 7, "predicted_n": 3}, id="llama.cpp"),
        pytest.param({"prompt_tokens": 7, "completion_tokens": 3}, id="openai"),
    ],
)
def test_stored_usage_is_normalized(make_user, upstream, provider_usage):
    upstream.queue(reply.text("hi", usage=provider_usage))
    with make_user().client() as client:
        _, message = ask(client, "hello")

    usage = message["usage"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (7, 3, 10)


UPGRADED_USAGE = {
    "ollama": {"prompt_eval_count": 90_000, "eval_count": 500},
    "llama.cpp": {"prompt_n": 90_000, "predicted_n": 500},
    "openai": {"prompt_tokens": 90_000, "completion_tokens": 500},
}


def store_usage_as_an_upgrade_left_it(instance, chat_ids: dict[str, str]) -> None:
    """The message table migration copied each reply's usage verbatim, provider keys and all."""
    usage_expr = "CAST(:usage AS JSON)" if backends.on_postgres(instance) else ":usage"
    rows = [
        {"usage": json.dumps(UPGRADED_USAGE[dialect]), "chat_id": chat_id}
        for dialect, chat_id in chat_ids.items()
    ]
    backends.write_rows(
        instance,
        f"UPDATE chat_message SET usage = {usage_expr} "
        "WHERE chat_id = :chat_id AND role = 'assistant'",
        rows,
    )


def test_usage_an_upgrade_stored_in_the_provider_dialect_counts(instance, make_user, compaction):
    compaction(threshold=80_000)
    owner = make_user()
    with owner.client() as client:
        chat_ids = {
            dialect: short_chat_with_usage(client, {"input_tokens": 1})[0]
            for dialect in UPGRADED_USAGE
        }
        store_usage_as_an_upgrade_left_it(instance, chat_ids)
        counted = {
            dialect: context_tokens(client, chat_id) for dialect, chat_id in chat_ids.items()
        }

    assert counted == dict.fromkeys(UPGRADED_USAGE, 90_500), (
        "usage an upgrade left in a provider's own keys no longer counts toward compaction: "
        f"{counted}"
    )


def wait_for_replies(socket, chat_id: str, count: int, timeout: float = 30.0) -> None:
    """Until the tab has seen `count` finished replies in the chat."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        finished = [
            event
            for event in socket.events_of(chat_id)
            if event.get("type") == "chat:completion" and (event.get("data") or {}).get("done")
        ]
        if len(finished) >= count:
            return
        time.sleep(0.05)
    raise AssertionError(f"reply {count} of temporary chat {chat_id} never finished")


@pytest.mark.parametrize("prefix", ["temporary:", "local:"])
def test_a_temporary_chat_compacts_and_hands_the_summary_to_the_page(
    make_user, upstream, compaction, prefix
):
    compaction()
    person = make_user()
    history = turns(3)
    system = {"role": "system", "content": SYSTEM_PROMPT}
    upstream.queue(reply.text(SUMMARY, match=is_summary_request), reply.text("answer 4"))
    with connected(person) as socket, person.client() as client:
        chat_id = socket.temporary_chat_id(prefix)
        send_message(
            client,
            "question 4",
            chat_id=chat_id,
            session_id=socket.sid,
            history=[system, *history],
        )
        compacted = socket.wait_for(chat_id, "context_compaction", context_summary=SUMMARY)
        wait_for_replies(socket, chat_id, 1)
        sent = main_call(upstream)

        # the page keeps the summary on the checkpoint message and sends it with the next turn
        history[4]["contextSummary"] = compacted["data"].get("context_summary")
        compaction(threshold=1_000_000)
        upstream.queue(reply.text("answer 5"))
        turn_4 = [
            {"role": "user", "content": "question 4"},
            {"role": "assistant", "content": "answer 4"},
        ]
        send_message(
            client,
            "question 5",
            chat_id=chat_id,
            session_id=socket.sid,
            history=[system, *history, *turn_4],
        )
        wait_for_replies(socket, chat_id, 2)
        stored = client.get(f"/api/v1/chats/{chat_id}")

    assert len(summary_requests(upstream)) == 1
    assert [message["role"] for message in sent] == ["system", "user", "assistant", "user"]
    assert sent[1]["content"] == history[4]["content"]
    assert f"[CONVERSATION SUMMARY]\n{SUMMARY}" in sent[0]["content"]
    assert compacted["data"].get("context_summary") == SUMMARY, (
        f"the page was not given the summary of a temporary chat: {compacted['data']}"
    )
    assert compacted["data"].get("checkpoint_message_id") == history[4]["id"]
    breakdowns = breakdown_events(socket, chat_id)
    assert len(breakdowns) >= 2, (
        f"a temporary chat did not emit context_breakdown on both turns: {breakdowns}"
    )
    for turn_breakdown in breakdowns[:2]:
        assert turn_breakdown["system"] > 0 and turn_breakdown["summary"] > 0, (
            f"temporary chat breakdown missed system prompt or summary: {turn_breakdown}"
        )
    follow_up = main_call(upstream)
    assert f"[CONVERSATION SUMMARY]\n{SUMMARY}" in follow_up[0]["content"]
    assert [message["content"][:10] for message in follow_up[1:]] == [
        "question 3",
        "answer 3 a",
        "question 4",
        "answer 4",
        "question 5",
    ]
    assert stored.status_code != 200, "a temporary chat was stored when it compacted"


DOCUMENT = "lorem ipsum dolor sit amet " * 4_444  # ~30,000 tokens by the estimate
NOTE = "lorem ipsum dolor sit amet " * 1_481  # ~10,000 tokens
LONG_DOCUMENT = "lorem ipsum dolor sit amet " * 9_630  # ~65,000 tokens


def counted(prompt_tokens: int) -> dict:
    return {"prompt_tokens": prompt_tokens, "completion_tokens": 500}


def context_tokens(client: httpx.Client, chat_id: str) -> int:
    response = client.get(f"/api/v1/chats/{chat_id}")
    response.raise_for_status()
    return response.json()["context_usage"]["tokens"]


@pytest.mark.parametrize("reply_after", ["refused", "uncounted", "counted"])
def test_the_reply_after_a_compaction_is_measured_without_the_replaced_history(
    make_user, upstream, compaction, reply_after
):
    """open-webui/open-webui#35704: a reply after a compaction that failed or reported no usage
    left the chat counted at its size from before the compaction, so the next message compacted
    it again. A reply that reports its own count is measured by it."""
    compaction(threshold=100_000)
    tag = uuid.uuid4().hex[:6]
    questions = [f"question {number} [{tag}] " for number in range(1, 7)]
    fourth_reply = {
        "refused": reply.error(429, "Rate limit reached for requests."),
        "uncounted": reply.text("answer 4"),
        "counted": reply.text("answer 4", usage=counted(41_000)),
    }[reply_after]
    fourth_reply.match = reply.answering(questions[3])
    upstream.queue(
        reply.text("answer 1", usage=counted(30_000), match=reply.answering(questions[0])),
        reply.text("answer 2", usage=counted(60_000), match=reply.answering(questions[1])),
        reply.text("answer 3", usage=counted(91_000), match=reply.answering(questions[2])),
        reply.text(SUMMARY, match=is_summary_request),
        fourth_reply,
        reply.text("answer 5", match=reply.answering(questions[4])),
        reply.text("answer 6", match=reply.answering(questions[5])),
    )
    with make_user().client() as client:
        turn, _ = ask(client, questions[0] + DOCUMENT)
        for question in (questions[1] + DOCUMENT, questions[2] + DOCUMENT, questions[3] + NOTE):
            before = context_tokens(client, turn.chat_id)
            turn, answered = ask(
                client, question, chat_id=turn.chat_id, parent_id=turn.assistant_message_id
            )
        assert before == 91_500, f"control: the third reply's count was not used: {before}"
        assert len(summary_requests(upstream)) == 1, "control: the fourth message did not compact"
        assert bool(answered.get("error")) == (reply_after == "refused"), (
            f"control: the reply after the compaction did not go as scripted: {answered}"
        )
        after = context_tokens(client, turn.chat_id)
        turn, _ = ask(
            client, questions[4], chat_id=turn.chat_id, parent_id=turn.assistant_message_id
        )
        compactions_after_short_message = len(summary_requests(upstream))
        ask(
            client,
            questions[5] + LONG_DOCUMENT,
            chat_id=turn.chat_id,
            parent_id=turn.assistant_message_id,
        )

    if reply_after == "counted":
        assert after == 41_500, f"the reply's own count was not used: {after} tokens"
    else:
        # the summary, the third document and the note are left, about 40,000 tokens
        assert 30_000 < after < 50_000, (
            f"after the compaction the chat counts {after} tokens, not what is left of it"
        )
    assert compactions_after_short_message == 1, "a short message compacted the chat again"
    assert len(summary_requests(upstream)) == 2, (
        "a message that really took the chat past the threshold was not compacted"
    )


LONG_SYSTEM_PROMPT = (
    (
        "You are a harbour traffic coordinator tracking berth assignments, pilot schedules, "
        "weather advisories and vessel clearances across every terminal in the port. "
    )
    * 5
).strip()
LONG_SUMMARY = (
    (
        "The user asked for a full berth inspection across the northern and southern piers, "
        "confirmed tidal windows for three cargo vessels and recorded pilot handoff times. "
    )
    * 3
).strip()
BREAKDOWN_TOOL_SOURCE = '''
class Tools:
    def inspect_harbour_berth(
        self,
        berth_code: str,
        include_tidal_schedule: bool = True,
        include_pilot_notes: bool = False,
    ) -> str:
        """Inspect a harbour berth and return its clearance, depth and mooring status.

        Use this tool whenever a dispatcher asks about berth availability, vessel draft
        limits, pilot boarding windows, shore power hookups or weather restrictions for a
        named terminal berth in the port ledger.
        :param berth_code: Short terminal and berth identifier such as north-4 or south-2.
        :param include_tidal_schedule: Whether to append the next four high and low tide windows.
        :param include_pilot_notes: Whether to include recent tug and harbour pilot advisories.
        """
        return f"Berth {berth_code} is clear with 14m depth."
'''


def breakdown_events(socket, chat_id: str) -> list[dict]:
    """Every `context_breakdown` payload emitted on `chat:completion` for this chat."""
    return [
        event["data"]["context_breakdown"]
        for event in socket.events_of(chat_id)
        if event.get("type") == "chat:completion"
        and isinstance((event.get("data") or {}).get("context_breakdown"), dict)
    ]


def stored_breakdown(client: httpx.Client, chat_id: str, message_id: str) -> dict:
    """The `contextBreakdown` stored on an assistant message, failing plainly if absent."""
    message = stored_messages(client, chat_id)[message_id]
    breakdown = message.get("contextBreakdown")
    assert isinstance(breakdown, dict), (
        f"assistant message {message_id} stored no contextBreakdown: {breakdown!r}"
    )
    return breakdown


def upload_text_file(client: httpx.Client, name: str, text: str) -> dict:
    """Upload a plain-text file as the chat input does and return the attachment entry."""
    uploaded = client.post(
        "/api/v1/files/",
        params={"process": "true", "process_in_background": "false"},
        files={"file": (name, text.encode(), "text/plain")},
    )
    assert uploaded.status_code == 200, f"file upload failed: {uploaded.text}"
    stored = uploaded.json()
    return {
        "type": "file",
        "id": stored["id"],
        "url": f"/api/v1/files/{stored['id']}",
        "name": name,
        "content_type": "text/plain",
        "size": len(text),
        "status": "uploaded",
    }


def last_chat_request_matching(upstream, marker: str) -> dict:
    matches = [
        body
        for body in upstream.chat_requests()
        if is_chat_request(body) and marker in json.dumps(body)
    ]
    assert matches, f"no provider chat request carried {marker!r}"
    return matches[-1]


def test_context_breakdown_reflects_system_prompt_tools_and_survives_a_tool_call(
    admin, make_user, upstream
):
    """Breakdown works with compaction off, reflects system prompt and tools and persists."""
    tag = uuid.uuid4().hex[:6]
    bare_prompt = f"plain status check [{tag}]"
    rich_prompt = f"check berth north-4 and the attached manifest [{tag}]"
    tool_answer = f"Berth north-4 is clear [{tag}]."
    upstream.queue(
        reply.text("plain ok", match=reply.answering(bare_prompt)),
        reply.tool_call(
            "inspect_harbour_berth",
            {"berth_code": "north-4"},
            match=reply.answering(rich_prompt),
        ),
        reply.text(tool_answer, match=reply.answering(rich_prompt)),
    )
    owner = make_user()
    with (
        python_tool(admin, BREAKDOWN_TOOL_SOURCE, name=f"Harbour {tag}") as tool_id,
        connected(owner) as socket,
        owner.client() as client,
    ):
        bare_turn, _ = ask(client, bare_prompt, session_id=socket.sid)
        bare_stored = stored_messages(client, bare_turn.chat_id)[bare_turn.assistant_message_id]
        bare_live = breakdown_events(socket, bare_turn.chat_id)

        manifest = upload_text_file(
            client, f"manifest-{tag}.txt", "Vessel MV Northstar draft 11.2m.\n" * 10
        )
        rich_turn, _ = ask(
            client,
            rich_prompt,
            history=[{"role": "system", "content": LONG_SYSTEM_PROMPT}],
            tool_ids=[tool_id],
            chat_files=[manifest],
            session_id=socket.sid,
        )
        rich_stored = stored_messages(client, rich_turn.chat_id)[rich_turn.assistant_message_id]
        rich_live = breakdown_events(socket, rich_turn.chat_id)

    assert bare_live, "bare chat emitted no live context_breakdown event"
    bare_breakdown = bare_stored.get("contextBreakdown")
    assert bare_breakdown == bare_live[-1], (
        f"stored breakdown {bare_breakdown} differed from live socket event {bare_live[-1]}"
    )
    assert bare_breakdown["system"] == 0, (
        f"chat without a system prompt reported non-zero system tokens: {bare_breakdown}"
    )
    assert bare_breakdown["summary"] == 0, (
        f"uncompacted chat reported non-zero summary tokens: {bare_breakdown}"
    )

    assert rich_live, "rich chat emitted no live context_breakdown event"
    rich_breakdown = rich_stored.get("contextBreakdown")
    assert rich_breakdown == rich_live[-1], (
        f"stored breakdown {rich_breakdown} differed from live socket event {rich_live[-1]}"
    )
    assert any(
        item.get("type") == "function_call_output" for item in rich_stored.get("output") or []
    ), f"control: the tool call did not finish and store its output: {rich_stored.get('output')}"
    assert tool_answer in str(rich_stored.get("content") or "")

    sent = last_chat_request_matching(upstream, rich_prompt)
    assert any(
        (tool.get("function") or {}).get("name") == "inspect_harbour_berth"
        for tool in sent.get("tools") or []
    ), "control: the provider request did not carry the custom tool definition"
    assert manifest["id"] in json.dumps(sent["messages"]), (
        "control: the provider request did not carry the attached file reference"
    )
    assert rich_breakdown["system"] > 100, (
        f"~800-char system prompt reported too few system tokens: {rich_breakdown}"
    )
    assert rich_breakdown["tools"] > bare_breakdown["tools"] + 100, (
        f"attaching a documented tool did not raise tools tokens enough: "
        f"bare={bare_breakdown}, rich={rich_breakdown}"
    )
    assert rich_breakdown["summary"] == 0, (
        f"uncompacted rich chat reported non-zero summary tokens: {rich_breakdown}"
    )


def test_context_breakdown_tracks_multi_turn_growth_and_automatic_compaction(
    admin, make_user, upstream, compaction
):
    """Multi-turn growth stays out of system/tools, and compaction populates summary cleanly."""
    compaction(threshold=1_400)
    tag = uuid.uuid4().hex[:6]
    filler = "harbour dispatch ledger entry " * 30  # ~900 chars (~225 tokens) per message
    q1 = f"turn 1 [{tag}] {filler}"
    q2 = f"turn 2 [{tag}] {filler}"
    q3 = f"turn 3 [{tag}] {filler}"
    q4 = f"turn 4 [{tag}] short follow-up"
    upstream.queue(
        reply.text(f"reply 1 [{tag}] {filler}", match=reply.answering(q1)),
        reply.text(f"reply 2 [{tag}] {filler}", match=reply.answering(q2)),
        reply.text(LONG_SUMMARY, match=is_summary_request),
        reply.text(f"reply 3 [{tag}] concise.", match=reply.answering(q3)),
        reply.text(f"reply 4 [{tag}] done.", match=reply.answering(q4)),
    )
    owner = make_user()
    with (
        python_tool(admin, BREAKDOWN_TOOL_SOURCE, name=f"Compaction {tag}") as tool_id,
        connected(owner) as socket,
        owner.client() as client,
    ):
        system_history = [{"role": "system", "content": LONG_SYSTEM_PROMPT}]
        turn1, _ = ask(
            client, q1, history=system_history, tool_ids=[tool_id], session_id=socket.sid
        )
        usage1 = context_tokens(client, turn1.chat_id)
        bd1 = stored_breakdown(client, turn1.chat_id, turn1.assistant_message_id)

        turn2, _ = ask(
            client,
            q2,
            chat_id=turn1.chat_id,
            parent_id=turn1.assistant_message_id,
            history=system_history,
            tool_ids=[tool_id],
            session_id=socket.sid,
        )
        usage2 = context_tokens(client, turn1.chat_id)
        bd2 = stored_breakdown(client, turn1.chat_id, turn2.assistant_message_id)

        turn3, _ = ask(
            client,
            q3,
            chat_id=turn1.chat_id,
            parent_id=turn2.assistant_message_id,
            history=system_history,
            tool_ids=[tool_id],
            session_id=socket.sid,
        )
        usage3 = context_tokens(client, turn1.chat_id)
        bd3 = stored_breakdown(client, turn1.chat_id, turn3.assistant_message_id)
        live_events = breakdown_events(socket, turn1.chat_id)

        compaction(threshold=1_000_000)
        turn4, _ = ask(
            client,
            q4,
            chat_id=turn1.chat_id,
            parent_id=turn3.assistant_message_id,
            history=system_history,
            session_id=socket.sid,
        )
        bd4 = stored_breakdown(client, turn1.chat_id, turn4.assistant_message_id)

        # Without a base system prompt, a compacted chat still keeps system at 0 and counts summary.
        compaction(threshold=50)
        no_sys_q = f"no-system compact [{tag}]"
        upstream.queue(
            reply.text(LONG_SUMMARY, match=is_summary_request),
            reply.text("no-system answer", match=reply.answering(no_sys_q)),
        )
        no_sys_chat_id, no_sys_last_id = seed_chat(client, turns(3))
        no_sys_turn, _ = ask(
            client, no_sys_q, chat_id=no_sys_chat_id, parent_id=no_sys_last_id, history=[]
        )
        no_sys_bd = stored_breakdown(client, no_sys_chat_id, no_sys_turn.assistant_message_id)

    assert usage2 > usage1, (
        f"second turn did not grow context usage: turn1={usage1}, turn2={usage2}"
    )
    assert bd1["system"] > 100 and bd1["tools"] > 100 and bd1["summary"] == 0, bd1
    assert bd2 == bd1, (
        f"multi-turn growth changed non-conversation breakdown: turn1={bd1}, turn2={bd2}"
    )

    assert len(summary_requests(upstream)) == 2, (
        f"expected two compactions (main + no-system), got {len(summary_requests(upstream))}"
    )
    assert bd3 in live_events, (
        f"compacting turn breakdown {bd3} was not emitted on the socket: {live_events}"
    )
    assert bd3["summary"] > 50, (
        f"compacting turn did not report the summary tokens in breakdown: {bd3}"
    )
    assert abs(bd3["system"] - bd1["system"]) <= 1, (
        f"compaction summary inflated the system prompt count: before={bd1}, after={bd3}"
    )
    assert bd3["tools"] == bd1["tools"], (
        f"compaction changed the tools count unexpectedly: before={bd1}, after={bd3}"
    )
    assert usage3 < usage2, (
        f"compaction did not reduce chat context usage: before={usage2}, after={usage3}"
    )

    assert bd4["summary"] == bd3["summary"] > 50, (
        f"follow-up turn lost the summary breakdown: compact={bd3}, follow_up={bd4}"
    )
    assert abs(bd4["system"] - bd1["system"]) <= 1, (
        f"follow-up turn changed system prompt count: turn1={bd1}, follow_up={bd4}"
    )
    assert bd4["tools"] < bd3["tools"] - 100, (
        f"detaching the custom tool did not lower tools tokens: with={bd3}, without={bd4}"
    )

    assert no_sys_bd["system"] == 0 and no_sys_bd["summary"] > 50, (
        f"compacting without a base system prompt misattributed summary tokens to system: "
        f"{no_sys_bd}"
    )


def test_another_user_cannot_read_a_private_chats_context_breakdown(
    make_user, upstream, compaction
):
    """A stranger cannot read a private chat's breakdown over HTTP or receive it on a socket."""
    compaction(threshold=1_000_000)
    tag = uuid.uuid4().hex[:6]
    prompt = f"private harbour note [{tag}]"
    upstream.queue(reply.text("private reply", match=reply.answering(prompt)))
    owner, stranger = make_user(), make_user()
    with (
        connected(owner) as owner_socket,
        connected(stranger) as stranger_socket,
        owner.client() as owner_client,
        stranger.client() as stranger_client,
    ):
        turn, _ = ask(
            owner_client,
            prompt,
            history=[{"role": "system", "content": LONG_SYSTEM_PROMPT}],
            session_id=owner_socket.sid,
        )
        owner_chat = owner_client.get(f"/api/v1/chats/{turn.chat_id}")
        stranger_get = stranger_client.get(f"/api/v1/chats/{turn.chat_id}")
        stranger_share = stranger_client.get(f"/api/v1/chats/share/{turn.chat_id}")
        stranger_compact = stranger_client.post(f"/api/v1/chats/{turn.chat_id}/compact")
        owner_live = breakdown_events(owner_socket, turn.chat_id)
        stranger_chat_events = stranger_socket.events_of(turn.chat_id)
        stranger_all_breakdowns = [
            entry
            for entry in list(stranger_socket.events)
            if isinstance(
                ((entry.get("data") or {}).get("data") or {}).get("context_breakdown"), dict
            )
        ]

    assert owner_chat.status_code == 200, owner_chat.text
    owner_body = owner_chat.json()
    owner_breakdown = owner_body["chat"]["history"]["messages"][turn.assistant_message_id].get(
        "contextBreakdown"
    )
    assert owner_live and owner_breakdown and owner_breakdown["system"] > 100, (
        f"control: owner did not receive their own breakdown: live={owner_live}, "
        f"stored={owner_breakdown}"
    )
    assert (owner_body.get("context_usage") or {}).get("tokens", 0) > 0

    assert stranger_get.status_code == 401, (
        f"stranger read a private chat (HTTP {stranger_get.status_code}): {stranger_get.text[:200]}"
    )
    assert "contextBreakdown" not in stranger_get.text
    assert "context_usage" not in stranger_get.text
    assert stranger_share.status_code == 401, (
        f"stranger read a private chat via /share (HTTP {stranger_share.status_code})"
    )
    assert stranger_compact.status_code == 401, (
        f"stranger compacted a private chat (HTTP {stranger_compact.status_code})"
    )
    assert stranger_chat_events == [], (
        f"stranger socket received events for owner's private chat: {stranger_chat_events}"
    )
    assert stranger_all_breakdowns == [], (
        f"stranger socket received another user's context_breakdown: {stranger_all_breakdowns}"
    )


def test_context_breakdown_counts_a_workspace_models_system_prompt(admin, make_user, upstream):
    """A workspace model's configured system prompt is sent to the model and belongs in system."""
    tag = uuid.uuid4().hex[:6]
    model_id = f"sys-breakdown-{tag}"
    prompt = f"workspace model system prompt check [{tag}]"
    account = make_user()
    with admin.client() as client:
        created = client.post(
            "/api/v1/models/create",
            json={
                "id": model_id,
                "base_model_id": MOCK_MODEL_ID,
                "name": f"System Breakdown {tag}",
                "meta": {},
                "params": {"system": LONG_SYSTEM_PROMPT},
                "access_grants": [
                    {"principal_type": "user", "principal_id": account.id, "permission": "read"}
                ],
            },
        )
        assert created.status_code == 200, created.text
    upstream.queue(reply.text("workspace ok", match=reply.answering(prompt)))
    try:
        with connected(account) as socket, account.client() as client:
            listed = client.get("/api/models", params={"refresh": True})
            assert listed.status_code == 200, listed.text
            turn, _ = ask(client, prompt, model=model_id, session_id=socket.sid)
            stored = stored_messages(client, turn.chat_id)[turn.assistant_message_id]
            live = breakdown_events(socket, turn.chat_id)
    finally:
        with admin.client() as client:
            client.post("/api/v1/models/model/delete", json={"id": model_id})

    sent = last_chat_request_matching(upstream, prompt)
    assert sent["messages"][0]["role"] == "system", (
        f"control: provider did not receive the model system prompt: {sent['messages']}"
    )
    assert LONG_SYSTEM_PROMPT in sent["messages"][0]["content"]
    breakdown = stored.get("contextBreakdown")
    assert live and breakdown == live[-1]
    assert breakdown["system"] > 100, (
        f"workspace model's ~800-char system prompt was sent to the provider, "
        f"but contextBreakdown reported system={breakdown['system']} ({breakdown})"
    )


def test_manual_compaction_updates_the_stored_context_breakdown_summary(
    make_user, upstream, compaction
):
    """Compacting on demand updates the chat's stored contextBreakdown summary immediately."""
    compaction(threshold=1_000_000)
    tag = uuid.uuid4().hex[:6]
    filler = "harbour dispatch ledger entry " * 25
    q1 = f"manual turn 1 [{tag}] {filler}"
    q2 = f"manual turn 2 [{tag}] {filler}"
    upstream.queue(
        reply.text(f"manual reply 1 [{tag}] {filler}", match=reply.answering(q1)),
        reply.text(f"manual reply 2 [{tag}] {filler}", match=reply.answering(q2)),
        reply.text(LONG_SUMMARY, match=is_summary_request),
    )
    owner = make_user()
    with owner.client() as client:
        system_history = [{"role": "system", "content": LONG_SYSTEM_PROMPT}]
        turn1, _ = ask(client, q1, history=system_history)
        turn2, _ = ask(
            client,
            q2,
            chat_id=turn1.chat_id,
            parent_id=turn1.assistant_message_id,
            history=system_history,
        )
        before_tokens = context_tokens(client, turn1.chat_id)
        before_breakdown = stored_breakdown(client, turn1.chat_id, turn2.assistant_message_id)
        compacted = client.post(f"/api/v1/chats/{turn1.chat_id}/compact")
        assert compacted.status_code == 200, compacted.text
        compact_result = compacted.json()
        after_stored = stored_messages(client, turn1.chat_id)[turn2.assistant_message_id]

    assert compact_result["compacted"] is True, compact_result
    assert compact_result["context_usage"]["tokens"] < before_tokens
    assert after_stored.get("contextSummary") == LONG_SUMMARY
    assert before_breakdown["system"] > 100 and before_breakdown["summary"] == 0
    after_breakdown = after_stored.get("contextBreakdown") or {}
    assert after_breakdown.get("summary", 0) > 50, (
        f"after compacting on demand, context_usage dropped from {before_tokens} to "
        f"{compact_result['context_usage']['tokens']} tokens and contextSummary was saved, "
        f"but contextBreakdown still reported summary={after_breakdown.get('summary')} "
        f"({after_breakdown})"
    )
