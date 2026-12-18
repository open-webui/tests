"""Regression: prompt cache markers on a system message never reached the provider.

Issue open-webui/open-webui#36126, fix PR open-webui/open-webui#36127. A client or a filter puts
`cache_control` on the system message, so a provider or gateway such as OpenRouter or LiteLLM
caches the system prompt. Before every request Open WebUI joined all system messages into one
plain string, which dropped every marker, so the system prompt was never cached. With a marker
present the system prompt now goes out as text blocks that keep each marker after the same text;
without one it is sent as one string as before. The first version of the fix counted only the
first of those blocks in the context usage breakdown, so a 2,500-token system prompt showed as
one token.

Azure OpenAI refuses a request that carries `cache_control` anywhere and caches prompts on its
own, so since 3d3b0a398 (v0.14.1) markers are taken off a request to an Azure OpenAI
connection, while the text, content blocks and tools stay as sent. A client's markers on any
other connection still reach it where they were. The Azure stand-in here refuses a marked
request the way Azure does. The top-level marker that OpenRouter and Anthropic document for
automatic caching is not taken off: only Azure's deployment URL format drops it, with every
other unknown field, so on the v1 URL format and with the Responses API type Azure still gets
it and the client gets Azure's 400. That was open-webui/open-webui#36673, fixed by
open-webui/open-webui#36674.

Discriminates: the marker tests fail on dev 2730fe125 (the provider gets one string without
a marker) and pass on the fix f5e7cf2af; the breakdown test passes on both and fails on
35ee530cb (the first version of the fix); the unmarked tests pass on all three. On dev
62e9c8285 the Azure deployment URL cases pass and fail in a backend copy that never strips the
markers (Azure gets them and the client gets Azure's 400); every Azure test fails in a copy
that strips them for every connection (the other connection loses its markers).
"""

from __future__ import annotations

import contextlib
import uuid
from typing import Iterator

import pytest

from harness import upstream as reply
from harness.actors import Actor
from harness.chat import ask
from harness.listener import Answer, Listener, ReceivedRequest, json_answer
from harness.python_tools import EVERYONE_READS
from harness.responses_provider import RESPONSES_MODEL, connect_responses
from harness.second_provider import OPENAI_CONFIG
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

EPHEMERAL = {"type": "ephemeral"}
ONE_HOUR = {"type": "ephemeral", "ttl": "1h"}
INTRO = "You are the harbour office assistant."
RULES = "Berths are assigned first come, first served. Pilots board at the outer buoy."
TODAY = "Today is a Tuesday."
MODEL_PROMPT = "Answer in one short sentence."
TIDES = "Tide table: high water at 06:12 and 18:40, low water at 00:05 and 12:27."
FREE_BERTHS = "Berths 5 and 7 are free."
AZURE_REPLY = "Berth 7 is free."
AZURE_API_VERSION = "2024-10-21"
# the base URL of each Azure format, after the listener's address
AZURE_URLS = {"deployment-url": "", "v1-url": "/openai/v1"}
BERTH_SCHEMA = {"type": "object", "properties": {"length_m": {"type": "number"}}}
BERTH_TOOL = {
    "type": "function",
    "function": {
        "name": "find_free_berth",
        "description": "Free berths for a vessel of the given length",
        "parameters": BERTH_SCHEMA,
    },
}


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


# ---------------------------------------------------------------- Azure OpenAI


def markers_in(value, path: str = "") -> dict[str, dict]:
    """Every cache marker in a request, keyed by where it sits."""
    found = {}
    if isinstance(value, dict):
        if "cache_control" in value:
            found[path or "top level"] = value["cache_control"]
        for key, item in value.items():
            found.update(markers_in(item, f"{path}.{key}" if path else key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.update(markers_in(item, f"{path}[{index}]"))
    return found


def answer_like_azure(request: ReceivedRequest) -> Answer:
    """Azure OpenAI's answer, which is a refusal for a request with a cache marker anywhere."""
    if markers_in(request.json()):
        error = {"message": "Unrecognized request argument supplied: cache_control"}
        return json_answer({"error": {**error, "type": "invalid_request_error"}}, status=400)
    if request.path.split("?")[0].endswith("/responses"):
        return json_answer(responses_result(AZURE_REPLY))
    message = {"role": "assistant", "content": AZURE_REPLY}
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    return json_answer({"id": "chatcmpl-1", "object": "chat.completion", "choices": [choice]})


def responses_result(text: str) -> dict:
    """A whole Responses API result, as a non-streamed call gets it."""
    content = [{"type": "output_text", "text": text}]
    output = [{"type": "message", "role": "assistant", "content": content}]
    return {"id": "resp_1", "object": "response", "status": "completed", "output": output}


@pytest.fixture
def connect_azure(admin, listener, preserve):
    """`connect_azure(url_format, **config)` adds the listener as an Azure OpenAI connection
    in that URL format and returns the deployment it serves."""
    preserve(OPENAI_CONFIG)
    listener.route("POST", "/openai/*", answer_like_azure)

    def connect(url_format: str, **config) -> str:
        deployment = f"harbour-gpt-{uuid.uuid4().hex[:8]}"
        connection = {
            "enable": True,
            "azure": True,
            "api_version": AZURE_API_VERSION,
            "model_ids": [deployment],
            **config,
        }
        with admin.client() as client:
            current = client.get(OPENAI_CONFIG[0])
            assert current.status_code == 200, current.text
            connections = current.json()
            index = str(len(connections["OPENAI_API_BASE_URLS"]))
            base_url = f"{listener.base_url}{AZURE_URLS[url_format]}"
            updated = {
                **connections,
                "OPENAI_API_BASE_URLS": [*connections["OPENAI_API_BASE_URLS"], base_url],
                "OPENAI_API_KEYS": [*connections["OPENAI_API_KEYS"], "azure-key"],
                "OPENAI_API_CONFIGS": {**connections["OPENAI_API_CONFIGS"], index: connection},
            }
            saved = client.post(OPENAI_CONFIG[1], json=updated)
            assert saved.status_code == 200, saved.text
            listed = client.get("/api/models")
            assert listed.status_code == 200, listed.text
        offered = {model["id"] for model in listed.json()["data"]}
        assert deployment in offered, f"the Azure deployment {deployment} was never offered"
        return deployment

    return connect


def new_question() -> str:
    return f"Which berth is free? [{uuid.uuid4().hex[:8]}]"


def request_to_azure(listener: Listener, question: str) -> dict:
    """The chat request Azure got for `question`; the Anthropic token count probe is not one."""
    with listener.lock:
        sent = [
            entry.json()
            for entry in listener.received
            if entry.path.split("?")[0].endswith(("/chat/completions", "/responses"))
            and question.encode() in entry.body
        ]
    assert len(sent) == 1, f"Azure got {len(sent)} chat requests for one question"
    return sent[0]


def marked_chat_request(model: str, question: str) -> dict:
    """A chat request with cache markers on the system message, a content block and a tool, and
    the top-level one that asks OpenRouter or Anthropic for automatic caching."""
    return {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": RULES, "cache_control": EPHEMERAL},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": TIDES, "cache_control": ONE_HOUR},
                    {"type": "text", "text": question},
                ],
            },
        ],
        "tools": [{**BERTH_TOOL, "cache_control": EPHEMERAL}],
        "cache_control": EPHEMERAL,
    }


def marked_anthropic_request(model: str, question: str) -> dict:
    """An Anthropic client's tool loop with cache markers on the system prompt, the tool, the
    question and the tool result."""
    berth_tool = BERTH_TOOL["function"]
    tool_use = {"type": "tool_use", "id": "toolu_1", "name": berth_tool["name"], "input": {}}
    result = {"type": "text", "text": FREE_BERTHS, "cache_control": ONE_HOUR}
    return {
        "model": model,
        "max_tokens": 64,
        "system": [
            {"type": "text", "text": INTRO},
            {"type": "text", "text": RULES, "cache_control": EPHEMERAL},
        ],
        "tools": [
            {
                "name": berth_tool["name"],
                "description": berth_tool["description"],
                "input_schema": BERTH_SCHEMA,
                "cache_control": EPHEMERAL,
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": question, "cache_control": EPHEMERAL}],
            },
            {"role": "assistant", "content": [{**tool_use, "input": {"length_m": 12}}]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [result]}],
            },
        ],
    }


def message_text(message: dict) -> str:
    content = message.get("content") or ""
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content)


def responses_texts(body: dict) -> list[str]:
    """The texts of a Responses API request in order, its instructions first."""
    texts = [body["instructions"]] if body.get("instructions") else []
    for item in body.get("input") or []:
        texts.extend(part["text"] for part in item.get("content") or [] if "text" in part)
    return texts


@pytest.mark.parametrize("url_format", AZURE_URLS)
@pytest.mark.parametrize("endpoint", ["/api/chat/completions", "/openai/chat/completions"])
def test_azure_gets_a_request_without_cache_markers_and_other_connections_keep_them(
    admin, listener, upstream, connect_azure, endpoint, url_format
):
    deployment = connect_azure(url_format)
    question = new_question()

    with admin.client() as client:
        answered = client.post(endpoint, json=marked_chat_request(deployment, question))

    sent = request_to_azure(listener, question)
    assert markers_in(sent) == {}, (
        "cache markers reached Azure OpenAI, which refuses a request carrying them: "
        f"{markers_in(sent)}"
    )
    assert system_prompt_sent(sent) == (RULES, []), (
        f"Azure got another system prompt than the client sent: {sent['messages'][0]!r}"
    )
    assert sent["messages"][1:] == [
        {
            "role": "user",
            "content": [{"type": "text", "text": TIDES}, {"type": "text", "text": question}],
        }
    ], f"Azure got other content blocks than the client sent: {sent['messages'][1:]!r}"
    assert sent.get("tools") == [BERTH_TOOL], f"Azure got another tool: {sent.get('tools')!r}"
    assert answered.status_code == 200, f"the client got no reply from Azure: {answered.text}"
    replied = answered.json()["choices"][0]["message"]["content"]
    assert replied == AZURE_REPLY, f"the client got another reply than Azure's: {answered.text}"

    other_question = new_question()
    upstream.queue(reply.text("Berth 5.", match=reply.answering(other_question)))
    marked = marked_chat_request(MOCK_MODEL_ID, other_question)
    with admin.client() as client:
        answered = client.post(endpoint, json=marked)
    assert answered.status_code == 200, answered.text

    sent = request_sent(upstream, other_question)
    assert system_prompt_sent(sent) == (RULES, [(RULES, EPHEMERAL)]), (
        f"a connection that is not Azure lost the system prompt's marker: {sent['messages'][0]!r}"
    )
    kept = (sent["messages"][1:], sent.get("tools"), sent.get("cache_control"))
    assert kept == (marked["messages"][1:], marked["tools"], EPHEMERAL), (
        "a connection that is not Azure lost the markers on the content block, the tool or the "
        f"top level: {markers_in(sent)}"
    )


@pytest.mark.parametrize("url_format", AZURE_URLS)
def test_azure_gets_an_anthropic_clients_tool_loop_without_cache_markers(
    admin, listener, upstream, connect_azure, url_format
):
    deployment = connect_azure(url_format)
    question = new_question()

    with admin.client() as client:
        answered = client.post(
            "/api/v1/messages", json=marked_anthropic_request(deployment, question)
        )

    sent = request_to_azure(listener, question)
    assert markers_in(sent) == {}, (
        "an Anthropic client's cache markers reached Azure OpenAI, which refuses a request "
        f"carrying them: {markers_in(sent)}"
    )
    assert system_prompt_sent(sent) == (f"{INTRO}\n{RULES}", []), (
        f"Azure got another system prompt than the client sent: {sent['messages'][0]!r}"
    )
    assert sent.get("tools") == [BERTH_TOOL], f"Azure got another tool: {sent.get('tools')!r}"
    conversation = [(message["role"], message_text(message)) for message in sent["messages"][1:]]
    assert conversation == [("user", question), ("assistant", ""), ("tool", FREE_BERTHS)], (
        f"Azure got another conversation than the client sent: {sent['messages'][1:]!r}"
    )
    [call] = sent["messages"][2]["tool_calls"]
    assert (call["id"], call["function"]["name"]) == ("toolu_1", "find_free_berth"), call
    assert sent["messages"][3]["tool_call_id"] == "toolu_1", sent["messages"][3]
    assert answered.status_code == 200, f"the client got no reply from Azure: {answered.text}"
    texts = [block["text"] for block in answered.json()["content"] if block["type"] == "text"]
    assert texts == [AZURE_REPLY], f"the client got another reply than Azure's: {answered.text}"

    other_question = new_question()
    upstream.queue(reply.text("Berth 5.", match=reply.mentioning(other_question)))
    with admin.client() as client:
        answered = client.post(
            "/api/v1/messages", json=marked_anthropic_request(MOCK_MODEL_ID, other_question)
        )
    assert answered.status_code == 200, answered.text

    sent = request_sent(upstream, other_question)
    assert markers_in(sent) == {
        "tools[0]": EPHEMERAL,
        "messages[0].content[1]": EPHEMERAL,
        "messages[1].content[0]": EPHEMERAL,
        "messages[3].content[0]": ONE_HOUR,
    }, f"a connection that is not Azure did not get every marker where it was: {sent!r}"


@pytest.mark.parametrize("url_format", AZURE_URLS)
def test_azure_gets_a_responses_request_without_cache_markers(
    admin, listener, connect_azure, url_format
):
    deployment = connect_azure(url_format, api_type="responses")
    question = new_question()

    with admin.client() as client:
        answered = client.post(
            "/api/chat/completions", json=marked_chat_request(deployment, question)
        )

    sent = request_to_azure(listener, question)
    assert markers_in(sent) == {}, (
        "cache markers reached Azure OpenAI's Responses API, which refuses a request carrying "
        f"them: {markers_in(sent)}"
    )
    assert responses_texts(sent) == [RULES, TIDES, question], (
        f"Azure got other texts than the client sent: {sent!r}"
    )
    tools = [(tool.get("name"), tool.get("parameters")) for tool in sent.get("tools") or []]
    assert tools == [("find_free_berth", BERTH_SCHEMA)], f"Azure got another tool: {sent!r}"
    assert answered.status_code == 200, f"the client got no reply from Azure: {answered.text}"
    replied = answered.json()["choices"][0]["message"]["content"]
    assert replied == AZURE_REPLY, f"the client got another reply than Azure's: {answered.text}"

    with admin.client() as client:
        responses = connect_responses(client, listener)
    responses.answer(json_answer(responses_result("Berth 5.")))
    other_question = new_question()
    with admin.client() as client:
        answered = client.post(
            "/api/chat/completions", json=marked_chat_request(RESPONSES_MODEL, other_question)
        )
    assert answered.status_code == 200, answered.text

    [sent] = [body for body in responses.sent() if other_question in str(body)]
    assert markers_in(sent) == {
        "input[0].content[0]": EPHEMERAL,
        "input[1].content[0]": ONE_HOUR,
        "tools[0]": EPHEMERAL,
        "top level": EPHEMERAL,
    }, f"a Responses connection that is not Azure did not get every marker where it was: {sent!r}"
