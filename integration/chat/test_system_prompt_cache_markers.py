"""Regression: prompt cache markers on a system message never reached the provider.

Issue open-webui/open-webui#36126, fix PR open-webui/open-webui#36127. A client or a filter puts
`cache_control` on the system message, so a provider or gateway such as OpenRouter or LiteLLM
caches the system prompt. Before every request Open WebUI joined all system messages into one
plain string, which dropped every marker, so the system prompt was never cached. With a marker
present the system prompt now goes out as text blocks that keep each marker after the same text;
without one it is sent as one string as before. The first version of the fix counted only the
first of those blocks in the context usage breakdown, so a 2,500-token system prompt showed as
one token.

Discriminates: the marker tests fail on dev 2730fe125 (the provider gets one string without
a marker) and pass on the fix f5e7cf2af; the breakdown test passes on both and fails on
35ee530cb (the first version of the fix); the unmarked tests pass on all three.
"""

from __future__ import annotations

import contextlib
import uuid
from typing import Iterator

import pytest

from harness import upstream as reply
from harness.actors import Actor
from harness.chat import ask
from harness.python_tools import EVERYONE_READS
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

EPHEMERAL = {"type": "ephemeral"}
ONE_HOUR = {"type": "ephemeral", "ttl": "1h"}
INTRO = "You are the harbour office assistant."
RULES = "Berths are assigned first come, first served. Pilots board at the outer buoy."
TODAY = "Today is a Tuesday."
MODEL_PROMPT = "Answer in one short sentence."


def system_prompt_sent(body: dict) -> tuple[str, list[tuple[str, dict]]]:
    """The system prompt the provider got, and the prompt up to each cache marker in it."""
    roles = [message["role"] for message in body["messages"]]
    assert roles.count("system") == 1 and roles[0] == "system", (
        f"the provider did not get exactly one system message at the start: {roles}"
    )
    system = body["messages"][0]
    if isinstance(system["content"], str):
        parts = [(system["content"], system.get("cache_control"))]
    else:
        parts = [(block["text"], block.get("cache_control")) for block in system["content"]]
    texts, cached_prefixes = [], []
    for text, marker in parts:
        texts.append(text)
        if marker:
            cached_prefixes.append(("\n".join(texts), marker))
    return "\n".join(texts), cached_prefixes


def request_sent(upstream, question: str) -> dict:
    [sent] = [
        body
        for body in upstream.chat_requests()
        if any(question in str(message.get("content")) for message in body.get("messages", []))
    ]
    return sent


def ask_with_system(
    user: Actor, upstream, system_messages: list[dict], model: str = MOCK_MODEL_ID
) -> dict:
    """Ask through the chat completions API; returns the request the provider received."""
    question = f"Which berth is free? [{uuid.uuid4().hex[:8]}]"
    upstream.queue(reply.text("Berth 5.", match=reply.answering(question)))
    request = {
        "model": model,
        "stream": False,
        "messages": [*system_messages, {"role": "user", "content": question}],
    }
    with user.client() as client:
        response = client.post("/api/chat/completions", json=request)
    assert response.status_code == 200, response.text
    return request_sent(upstream, question)


@contextlib.contextmanager
def model_with_system_prompt(admin: Actor, system_prompt: str) -> Iterator[str]:
    """A workspace model over the scripted model with a system prompt of its own."""
    model_id = f"harbour-{uuid.uuid4().hex[:8]}"
    form = {
        "id": model_id,
        "name": model_id,
        "base_model_id": MOCK_MODEL_ID,
        "meta": {},
        "params": {"system": system_prompt},
        "access_grants": [EVERYONE_READS],
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
        assert created.status_code == 200, f"creating {model_id} failed: {created.text}"
        try:
            client.get("/api/models").raise_for_status()  # registers the model for chats
            yield model_id
        finally:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


# ---------------------------------------------------------------- narrow

MARKED_SYSTEM_PROMPTS = {
    "a-marked-block": (
        [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": INTRO},
                    {"type": "text", "text": RULES, "cache_control": EPHEMERAL},
                ],
            }
        ],
        f"{INTRO}\n{RULES}",
        [(f"{INTRO}\n{RULES}", EPHEMERAL)],
    ),
    "a-marked-message": (
        [{"role": "system", "content": RULES, "cache_control": EPHEMERAL}],
        RULES,
        [(RULES, EPHEMERAL)],
    ),
    "the-first-of-two-messages": (
        [
            {"role": "system", "content": RULES, "cache_control": ONE_HOUR},
            {"role": "system", "content": TODAY},
        ],
        f"{RULES}\n{TODAY}",
        [(RULES, ONE_HOUR)],
    ),
}


@pytest.mark.parametrize(
    "system_messages, prompt, cached_prefixes",
    MARKED_SYSTEM_PROMPTS.values(),
    ids=MARKED_SYSTEM_PROMPTS.keys(),
)
def test_a_cache_marker_on_the_system_prompt_reaches_the_provider(
    user, upstream, system_messages, prompt, cached_prefixes
):
    sent = ask_with_system(user, upstream, system_messages)

    assert system_prompt_sent(sent) == (prompt, cached_prefixes), (
        "the system prompt's cache marker did not reach the provider after the text it was put "
        f"on, so the provider never caches it (#36126); it got {sent['messages'][0]!r}"
    )


def test_a_cache_marker_on_an_anthropic_clients_system_prompt_reaches_the_provider(user, upstream):
    question = f"Which berth is free? [{uuid.uuid4().hex[:8]}]"
    upstream.queue(reply.text("Berth 5.", match=reply.answering(question)))
    request = {
        "model": MOCK_MODEL_ID,
        "max_tokens": 64,
        "system": [
            {"type": "text", "text": INTRO},
            {"type": "text", "text": RULES, "cache_control": EPHEMERAL},
        ],
        "messages": [{"role": "user", "content": question}],
    }
    with user.client() as client:
        response = client.post("/api/v1/messages", json=request)
    assert response.status_code == 200, response.text

    sent = request_sent(upstream, question)
    assert system_prompt_sent(sent) == (f"{INTRO}\n{RULES}", [(f"{INTRO}\n{RULES}", EPHEMERAL)]), (
        "an Anthropic client's system prompt lost its cache marker on the way to the provider "
        f"(#36126); it got {sent['messages'][0]!r}"
    )


# ---------------------------------------------------------------- broad


def test_a_cache_marker_survives_the_models_own_system_prompt(admin, user, upstream):
    marked = MARKED_SYSTEM_PROMPTS["a-marked-block"][0]

    with model_with_system_prompt(admin, MODEL_PROMPT) as model_id:
        sent = ask_with_system(user, upstream, marked, model=model_id)

    prompt = f"{MODEL_PROMPT}\n{INTRO}\n{RULES}"
    assert system_prompt_sent(sent) == (prompt, [(prompt, EPHEMERAL)]), (
        "with the model's own system prompt added, the client's cache marker did not end the "
        f"same system prompt at the provider; it got {sent['messages'][0]!r}"
    )


# ---------------------------------------------------------------- nearby


@pytest.mark.parametrize(
    "system_messages",
    [
        [
            {
                "role": "system",
                "content": [{"type": "text", "text": INTRO}, {"type": "text", "text": RULES}],
            }
        ],
        [{"role": "system", "content": INTRO}, {"role": "system", "content": RULES}],
    ],
    ids=["blocks", "two-messages"],
)
def test_a_system_prompt_without_markers_is_sent_as_one_text(user, upstream, system_messages):
    sent = ask_with_system(user, upstream, system_messages)

    assert sent["messages"][0] == {"role": "system", "content": f"{INTRO}\n{RULES}"}


def test_the_context_breakdown_counts_a_marked_system_prompt_in_full(make_user, upstream):
    long_rules = "Pilots board at the outer buoy and berths are assigned in order. " * 150
    owner = make_user()
    breakdowns = {}
    with owner.client() as client:
        for label, marker in (("unmarked", {}), ("marked", {"cache_control": EPHEMERAL})):
            question = f"Which berth is free? [{uuid.uuid4().hex[:8]}]"
            upstream.queue(reply.text("Berth 5.", match=reply.answering(question)))
            system = {
                "role": "system",
                "content": [
                    {"type": "text", "text": INTRO},
                    {"type": "text", "text": long_rules, **marker},
                ],
            }
            _, stored = ask(client, question, history=[system])
            breakdowns[label] = stored.get("contextBreakdown")

    assert isinstance(breakdowns["unmarked"], dict) and breakdowns["unmarked"]["system"] > 2_000, (
        f"control: the unmarked system prompt was not counted: {breakdowns}"
    )
    assert breakdowns["marked"] == breakdowns["unmarked"], (
        "the context usage breakdown counted less of the system prompt once it carried a cache "
        f"marker: {breakdowns}"
    )
