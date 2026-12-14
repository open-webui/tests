"""Regression: a connection's custom headers carry the calling user's own User Variables.

An admin writes `{{user.variables.<name>}}` in a connection's custom headers (#36191, da921c7f5)
and every request to that provider then sends the value the calling user saved under
Settings > Profile > User Variables. A variable the user never set becomes an empty value, so the
raw placeholder never reaches the provider, and one user's value never goes out on another
user's request. It works on OpenAI-compatible and Ollama connections.

Discriminates: passes on dev da921c7f5; with it reverted the provider receives the placeholder
text as written (`{{user.variables.team}}`) for every user.
"""

from __future__ import annotations

import pytest

from harness.chat import ask
from harness.ollama_provider import OLLAMA_CONFIG, connect_ollama, serve_ollama
from harness.second_provider import OPENAI_CONFIG

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

OLLAMA_MODEL = "llama3:latest"
TEAM_HEADER = "X-Team"
HEADERS = {TEAM_HEADER: "{{user.variables.team}}"}


def save_variables(actor, variables: dict) -> None:
    with actor.client() as client:
        saved = client.post("/api/v1/users/user/variables/update", json={"variables": variables})
    assert saved.status_code == 200, saved.text


def header_of(request, name: str) -> str | None:
    by_name = {key.lower(): value for key, value in request.headers.items()}
    return by_name.get(name.lower())


@pytest.fixture
def openai_headers(admin, preserve):
    """The mock provider's connection, sending `HEADERS`."""
    preserve(OPENAI_CONFIG)

    def connect(headers: dict) -> None:
        with admin.client() as client:
            config = client.get(OPENAI_CONFIG[0]).json()
            connection = config["OPENAI_API_CONFIGS"].get("0", {})
            config["OPENAI_API_CONFIGS"] = {
                **config["OPENAI_API_CONFIGS"],
                "0": {**connection, "headers": headers},
            }
            client.post(OPENAI_CONFIG[1], json=config).raise_for_status()

    connect(HEADERS)
    return connect


def chat_to_openai(actor, upstream, prompt: str) -> str | None:
    """The `X-Team` header the provider received for this user's chat, None when absent."""
    with actor.client() as client:
        _, message = ask(client, prompt)
    assert message["content"], "the chat got no reply"
    sent = [
        request
        for request in upstream.requests_to("/chat/completions")
        if request.body and prompt in str(request.body.get("messages"))
    ]
    assert sent, f"the provider never received {prompt!r}"
    return header_of(sent[-1], TEAM_HEADER)


@pytest.fixture
def ollama(preserve, listener):
    preserve(OLLAMA_CONFIG)
    server = serve_ollama(listener, OLLAMA_MODEL)
    server.loaded.append(OLLAMA_MODEL)
    return server


def chat_to_ollama(actor, server, prompt: str) -> str | None:
    with actor.client() as client:
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        _, message = ask(client, prompt, model=OLLAMA_MODEL)
    assert message["content"] == "pong", message
    sent = [
        request
        for request in server.listener.requests_to("/api/chat")
        if prompt in request.body.decode()
    ]
    assert sent, f"the Ollama server never received {prompt!r}"
    return header_of(sent[-1], TEAM_HEADER)


# --- OpenAI-compatible connection ---------------------------------------------------------------


def test_each_user_sends_their_own_value_through_the_same_connection(
    openai_headers, make_user, upstream
):
    first, second = make_user(), make_user()
    save_variables(first, {"team": "harbour"})
    save_variables(second, {"team": "lighthouse"})

    assert chat_to_openai(first, upstream, "first asks one") == "harbour"
    assert chat_to_openai(second, upstream, "second asks one") == "lighthouse"
    # back to back again: nothing sticks from the previous request
    assert chat_to_openai(first, upstream, "first asks two") == "harbour"
    assert chat_to_openai(second, upstream, "second asks two") == "lighthouse"


def test_a_user_without_the_variable_sends_an_empty_value_and_still_chats(
    openai_headers, make_user, upstream
):
    saved, unset = make_user(), make_user()
    save_variables(saved, {"team": "harbour"})

    assert chat_to_openai(saved, upstream, "saved asks") == "harbour"
    sent = chat_to_openai(unset, upstream, "unset asks")
    assert sent == "", f"a variable the user never set reached the provider as {sent!r}"
    assert chat_to_openai(saved, upstream, "saved asks again") == "harbour"


def test_a_user_who_only_has_other_variables_sends_an_empty_value(
    openai_headers, make_user, upstream
):
    person = make_user()
    save_variables(person, {"language": "de"})

    sent = chat_to_openai(person, upstream, "other keys asks")
    assert sent == "", f"{{{{user.variables.team}}}} reached the provider as {sent!r}"


def test_a_changed_value_is_sent_on_the_next_chat(openai_headers, make_user, upstream):
    person = make_user()
    save_variables(person, {"team": "harbour"})
    assert chat_to_openai(person, upstream, "before the change") == "harbour"

    save_variables(person, {"team": "lighthouse"})
    assert chat_to_openai(person, upstream, "after the change") == "lighthouse"

    save_variables(person, {})
    assert chat_to_openai(person, upstream, "after clearing") == ""


def test_the_variable_sits_next_to_other_placeholders_in_one_header(
    openai_headers, make_user, upstream
):
    openai_headers({TEAM_HEADER: "{{USER_NAME}}/{{user.variables.team}}/{{user.variables.shift}}"})
    person = make_user()
    save_variables(person, {"team": "harbour"})

    sent = chat_to_openai(person, upstream, "mixed header")
    assert sent == f"{person.name}/harbour/"


def test_a_non_ascii_value_reaches_the_provider_encoded(openai_headers, make_user, upstream):
    person = make_user()
    save_variables(person, {"team": "Zoë"})

    assert chat_to_openai(person, upstream, "non ascii") == "Zo%C3%AB"


# --- Ollama connection --------------------------------------------------------------------------


def test_each_user_sends_their_own_value_to_ollama(make_user, ollama):
    with make_user(role="admin").client() as client:
        connect_ollama(client, ollama.listener, headers=HEADERS)
    first, second = make_user(role="admin"), make_user(role="admin")
    save_variables(first, {"team": "harbour"})
    save_variables(second, {"team": "lighthouse"})

    assert chat_to_ollama(first, ollama, "first asks one") == "harbour"
    assert chat_to_ollama(second, ollama, "second asks one") == "lighthouse"
    assert chat_to_ollama(first, ollama, "first asks two") == "harbour"


def test_an_ollama_user_without_the_variable_sends_an_empty_value(make_user, ollama):
    with make_user(role="admin").client() as client:
        connect_ollama(client, ollama.listener, headers=HEADERS)
    saved, unset = make_user(role="admin"), make_user(role="admin")
    save_variables(saved, {"team": "harbour"})

    assert chat_to_ollama(saved, ollama, "saved asks") == "harbour"
    sent = chat_to_ollama(unset, ollama, "unset asks")
    assert sent == "", f"a variable the user never set reached Ollama as {sent!r}"
