"""Journey: which connection answers a chat, and what a user is told when none can.

Seen through the chat endpoint the web client uses and the stored reply. Two connections serving
one model name answer under their own prefix each, and the provider gets the bare id; without
prefixes the first connection answers the shared name and the second takes over once the first
is switched off. A switched-off OpenAI or Ollama connection's model is refused with "Model not
found", and a model listed by the allowlist of a provider that cannot be reached is stored with
the connection error while the model list still answers. A connection whose URL names
`api.anthropic.com` is listed from every page of Anthropic's model list, by display name, with
the `x-api-key` header (docs: starting-with-anthropic). Verifying an Ollama connection that
refuses the key answers with the server's reason.

With `AIOHTTP_CLIENT_ALLOW_REDIRECTS` at its default `false` (db80296d4d, #37276), OpenAI,
Ollama and image connections reject cross-host redirects and same-host HTTPS-to-HTTP downgrades
across verification, model listing and chat, with verification naming the redirect host, while
same-host redirects are still followed. Setting `AIOHTTP_CLIENT_ALLOW_REDIRECTS=true` restores
following cross-host redirects.

Twin of e2e/admin/test_connection_models_for_users.py, test_connection_provider_types.py and
test_connection_verify_and_refresh.py.

Discriminates: passes on dev 6d6b9a4720; the cross-host and HTTPS-to-HTTP redirect-blocking tests
fail on db80296d4d~1 (OpenAI, Ollama and image connections follow cross-host and downgrade
redirects to the target server). In a backend copy, the merge letting the last connection win a
shared name fails the shared-name test, the prefix kept on the id sent upstream fails the prefix
test, the OpenAI listing ignoring `enable` fails both OpenAI switch-off tests and the Ollama
listing ignoring it the Ollama one, and the Anthropic listing reading only the first page fails
the Anthropic test.
"""

from __future__ import annotations

import uuid

import pytest

from harness.chat import ask
from harness.listener import Listener, ReceivedRequest, json_answer, listening
from harness.ollama_provider import OLLAMA_CONFIG, connect_ollama, serve_ollama
from harness.second_provider import OPENAI_CONFIG, attach, sse

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

# refused at once, so a connection to it fails without waiting
UNREACHABLE = "http://127.0.0.1:9"
ANTHROPIC_PATH = "/api.anthropic.com/v1"
OTHER_HOST = "127.0.0.2"


def redirect_to(location: str, status: int = 302):
    return status, {"Location": location}, b""


def save_ollama(client, urls: list[str], configs: dict[str, dict]) -> None:
    current = client.get(OLLAMA_CONFIG[0]).json()
    updated = {
        **current,
        "ENABLE_OLLAMA_API": True,
        "OLLAMA_BASE_URLS": urls,
        "OLLAMA_API_CONFIGS": configs,
    }
    saved = client.post(OLLAMA_CONFIG[1], json=updated)
    assert saved.status_code == 200, saved.text


def add_openai(client, url: str, key: str = "", **config) -> None:
    current = client.get(OPENAI_CONFIG[0]).json()
    index = str(len(current["OPENAI_API_BASE_URLS"]))
    changed = {
        **current,
        "OPENAI_API_BASE_URLS": [*current["OPENAI_API_BASE_URLS"], url],
        "OPENAI_API_KEYS": [*current["OPENAI_API_KEYS"], key],
        "OPENAI_API_CONFIGS": {**current["OPENAI_API_CONFIGS"], index: {"enable": True, **config}},
    }
    client.post(OPENAI_CONFIG[1], json=changed).raise_for_status()


def switch_off(client, url: str) -> None:
    current = client.get(OPENAI_CONFIG[0]).json()
    index = str(current["OPENAI_API_BASE_URLS"].index(url))
    current["OPENAI_API_CONFIGS"][index] = {**current["OPENAI_API_CONFIGS"][index], "enable": False}
    client.post(OPENAI_CONFIG[1], json=current).raise_for_status()


def listed_models(client) -> dict[str, dict]:
    listed = client.get("/api/models", params={"refresh": True})
    assert listed.status_code == 200, listed.text
    return {model["id"]: model for model in listed.json()["data"]}


def models_sent(listener: Listener) -> list[str]:
    return [request.json()["model"] for request in listener.requests_to("/v1/chat/completions")]


def answer_with(listener: Listener, text: str) -> None:
    listener.route("POST", "/v1/chat/completions", sse({"content": text}))


def test_two_prefixed_connections_serving_one_name_each_answer_with_the_bare_id(
    admin, preserve, listener
):
    preserve(OPENAI_CONFIG)
    north, south = f"north{uuid.uuid4().hex[:4]}", f"south{uuid.uuid4().hex[:4]}"
    with listening() as other, admin.client() as client:
        answer_with(listener, "from the north")
        answer_with(other, "from the south")
        attach(client, listener, "twin", prefix_id=north)
        attach(client, other, "twin", prefix_id=south)

        _, northern = ask(client, "Who are you?", model=f"{north}.twin")
        _, southern = ask(client, "Who are you?", model=f"{south}.twin")

        assert northern["content"] == "from the north"
        assert southern["content"] == "from the south"
        assert models_sent(listener) == ["twin"]
        assert models_sent(other) == ["twin"]


def test_the_first_connection_answers_a_shared_name_until_it_is_switched_off(
    admin, preserve, listener
):
    preserve(OPENAI_CONFIG)
    shared_name = f"twin-{uuid.uuid4().hex[:6]}"
    with listening() as second, admin.client() as client:
        answer_with(listener, "the first answered")
        answer_with(second, "the second answered")
        attach(client, listener, shared_name)
        attach(client, second, shared_name)
        assert list(listed_models(client)).count(shared_name) == 1

        _, before = ask(client, "Who answers?", model=shared_name)
        switch_off(client, f"{listener.base_url}/v1")
        _, after = ask(client, "And now?", model=shared_name)

        assert before["content"] == "the first answered"
        assert after["content"] == "the second answered"
        assert len(models_sent(listener)) == 1


def test_a_switched_off_connections_model_is_refused_as_not_found(admin, preserve, listener):
    preserve(OPENAI_CONFIG)
    prefix = f"off{uuid.uuid4().hex[:6]}"
    answer_with(listener, "still connected")
    with admin.client() as client:
        attach(client, listener, "alpha", prefix_id=prefix)
        switch_off(client, f"{listener.base_url}/v1")

        assert f"{prefix}.alpha" not in listed_models(client)
        refused = client.post(
            "/api/chat/completions",
            json={"model": f"{prefix}.alpha", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert refused.status_code == 400, refused.text
    assert refused.json()["detail"] == "Model not found"
    assert listener.requests_to("/v1/chat/completions") == []


def test_a_switched_off_ollama_connection_lists_nothing_and_refuses_its_model(
    admin, preserve, listener
):
    preserve(OLLAMA_CONFIG)
    prefix = f"farm{uuid.uuid4().hex[:6]}"
    server = serve_ollama(listener, "llama3:latest")
    with admin.client() as client:
        connect_ollama(client, listener, prefix_id=prefix, enable=False)
        models = listed_models(client)
        refused = client.post(
            "/api/chat/completions",
            json={
                "model": f"{prefix}.llama3:latest",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert f"{prefix}.llama3:latest" not in models
    assert refused.status_code == 400, refused.text
    assert refused.json()["detail"] == "Model not found"
    assert server.sent("/api/chat") == []


def test_an_unreachable_allowlisted_model_stores_the_connection_error(admin, preserve):
    preserve(OPENAI_CONFIG)
    prefix = f"gone{uuid.uuid4().hex[:6]}"
    with admin.client() as client:
        add_openai(client, f"{UNREACHABLE}/listed/v1")
        add_openai(client, f"{UNREACHABLE}/allowed/v1", prefix_id=prefix, model_ids=["ghost"])
        models = listed_models(client)
        _, failed = ask(client, "Is anyone there?", model=f"{prefix}.ghost")

    assert f"{prefix}.ghost" in models
    assert "mock-model" in models
    assert failed["error"]["content"] == "Open WebUI: Server Connection Error"


def anthropic_models(request: ReceivedRequest):
    if "after_id=claude-harbor-1" in request.path:
        second = [{"id": "claude-lighthouse-1", "display_name": "Claude Lighthouse"}]
        return json_answer({"data": second, "has_more": False, "last_id": "claude-lighthouse-1"})
    first = [{"id": "claude-harbor-1", "display_name": "Claude Harbor"}]
    return json_answer({"data": first, "has_more": True, "last_id": "claude-harbor-1"})


def test_an_anthropic_connection_lists_every_page_by_display_name(admin, preserve, listener):
    preserve(OPENAI_CONFIG)
    listener.route("GET", f"{ANTHROPIC_PATH}/models", anthropic_models)
    with admin.client() as client:
        add_openai(client, f"{listener.base_url}{ANTHROPIC_PATH}", key="sk-ant-paged")
        models = listed_models(client)

    assert models["claude-harbor-1"]["name"] == "Claude Harbor"
    assert models["claude-lighthouse-1"]["name"] == "Claude Lighthouse"
    listings = listener.requests_to(f"{ANTHROPIC_PATH}/models")
    assert {request.headers.get("x-api-key") for request in listings} == {"sk-ant-paged"}


def test_a_refused_ollama_verification_answers_with_the_servers_reason(admin, listener):
    listener.route("GET", "/api/version", json_answer({"error": "unauthorized"}, status=401))
    with admin.client() as client:
        refused = client.post("/ollama/verify", json={"url": listener.base_url, "key": ""})

    assert refused.status_code == 500
    assert "unauthorized" in refused.json()["detail"]


def test_openai_and_image_connections_block_cross_host_redirects_and_follow_same_host(
    admin, preserve, listener
):
    preserve(OPENAI_CONFIG)
    tag = uuid.uuid4().hex[:6]
    cross_prefix, chat_prefix, same_prefix = f"cr{tag}", f"ch{tag}", f"sm{tag}"

    with listening(host=OTHER_HOST) as other_host, admin.client() as client:
        other_host.route(
            "GET", "/v1/models", json_answer({"object": "list", "data": [{"id": "other-model"}]})
        )
        answer_with(other_host, "from another host")

        listener.route("GET", "/cross/v1/models", redirect_to(f"{other_host.base_url}/v1/models"))
        listener.route(
            "GET",
            "/chat-cross/v1/models",
            json_answer({"object": "list", "data": [{"id": "chat-model"}]}),
        )
        listener.route(
            "POST",
            "/chat-cross/v1/chat/completions",
            redirect_to(f"{other_host.base_url}/v1/chat/completions", status=307),
        )
        listener.route("GET", "/same/v1/models", redirect_to(f"{listener.base_url}/v1/models"))
        listener.route(
            "POST",
            "/same/v1/chat/completions",
            redirect_to(f"{listener.base_url}/v1/chat/completions", status=307),
        )
        listener.route(
            "GET",
            "/v1/models",
            json_answer({"object": "list", "data": [{"id": "same-host-model"}]}),
        )
        answer_with(listener, "from the same host")

        blocked_verify = client.post(
            "/openai/verify", json={"url": f"{listener.base_url}/cross/v1", "key": "sk-test"}
        )
        assert blocked_verify.status_code == 500, blocked_verify.text
        assert OTHER_HOST in blocked_verify.json()["detail"], (
            f"blocked OpenAI verify did not name redirect host {OTHER_HOST}: {blocked_verify.text}"
        )
        assert other_host.received == [], (
            f"OpenAI verify contacted {OTHER_HOST} despite default redirect blocking"
        )

        same_verify = client.post(
            "/openai/verify", json={"url": f"{listener.base_url}/same/v1", "key": "sk-test"}
        )
        assert same_verify.status_code == 200, same_verify.text
        assert [model["id"] for model in same_verify.json()["data"]] == ["same-host-model"]

        blocked_image = client.post(
            "/api/v1/images/connections/verify",
            json={"type": "openai", "url": f"{listener.base_url}/cross/v1", "key": "sk-img"},
        )
        assert blocked_image.status_code >= 400, blocked_image.text
        assert other_host.received == [], (
            f"image connection verify contacted {OTHER_HOST} despite default redirect blocking"
        )

        same_image = client.post(
            "/api/v1/images/connections/verify",
            json={"type": "openai", "url": f"{listener.base_url}/same/v1", "key": "sk-img"},
        )
        assert same_image.status_code == 200, same_image.text
        assert [model["id"] for model in same_image.json()] == ["same-host-model"]

        add_openai(client, f"{listener.base_url}/cross/v1", key="sk-test", prefix_id=cross_prefix)
        add_openai(
            client, f"{listener.base_url}/chat-cross/v1", key="sk-test", prefix_id=chat_prefix
        )
        add_openai(client, f"{listener.base_url}/same/v1", key="sk-test", prefix_id=same_prefix)

        models = listed_models(client)
        assert f"{cross_prefix}.other-model" not in models
        assert f"{chat_prefix}.chat-model" in models
        assert f"{same_prefix}.same-host-model" in models
        assert other_host.received == [], (
            f"OpenAI model listing contacted {OTHER_HOST} despite default redirect blocking"
        )

        _, failed = ask(client, "Hello?", model=f"{chat_prefix}.chat-model")
        assert failed.get("error"), f"cross-host OpenAI chat did not fail: {failed}"
        assert "from another host" not in (failed.get("content") or "")
        assert other_host.received == [], (
            f"OpenAI chat contacted {OTHER_HOST} despite default redirect blocking"
        )

        _, replied = ask(client, "Hello?", model=f"{same_prefix}.same-host-model")
        assert replied["content"] == "from the same host"


def test_ollama_connections_block_cross_host_redirects_and_follow_same_host(
    admin, preserve, listener
):
    preserve(OLLAMA_CONFIG)
    tag = uuid.uuid4().hex[:6]
    cross_prefix, chat_prefix, same_prefix = f"ocr{tag}", f"och{tag}", f"osm{tag}"

    with listening(host=OTHER_HOST) as other_host, admin.client() as client:
        serve_ollama(other_host, "other-ollama:latest")
        serve_ollama(listener, "same-ollama:latest")

        listener.route(
            "GET", "/cross/api/version", redirect_to(f"{other_host.base_url}/api/version")
        )
        listener.route("GET", "/cross/api/tags", redirect_to(f"{other_host.base_url}/api/tags"))
        listener.route(
            "GET",
            "/chat-cross/api/tags",
            json_answer(
                {"models": [{"name": "ollama-chat:latest", "model": "ollama-chat:latest"}]}
            ),
        )
        listener.route(
            "POST",
            "/chat-cross/api/chat",
            redirect_to(f"{other_host.base_url}/api/chat", status=307),
        )
        listener.route("GET", "/same/api/version", redirect_to(f"{listener.base_url}/api/version"))
        listener.route("GET", "/same/api/tags", redirect_to(f"{listener.base_url}/api/tags"))
        listener.route(
            "POST", "/same/api/chat", redirect_to(f"{listener.base_url}/api/chat", status=307)
        )

        blocked_verify = client.post(
            "/ollama/verify", json={"url": f"{listener.base_url}/cross", "key": ""}
        )
        assert blocked_verify.status_code == 500, blocked_verify.text
        assert OTHER_HOST in blocked_verify.json()["detail"], (
            f"blocked Ollama verify did not name redirect host {OTHER_HOST}: {blocked_verify.text}"
        )
        assert other_host.received == [], (
            f"Ollama verify contacted {OTHER_HOST} despite default redirect blocking"
        )

        same_verify = client.post(
            "/ollama/verify", json={"url": f"{listener.base_url}/same", "key": ""}
        )
        assert same_verify.status_code == 200, same_verify.text
        assert same_verify.json()["version"]

        save_ollama(
            client,
            [
                f"{listener.base_url}/cross",
                f"{listener.base_url}/chat-cross",
                f"{listener.base_url}/same",
            ],
            {
                "0": {"prefix_id": cross_prefix},
                "1": {"prefix_id": chat_prefix},
                "2": {"prefix_id": same_prefix},
            },
        )

        models = listed_models(client)
        assert f"{cross_prefix}.other-ollama:latest" not in models
        assert f"{chat_prefix}.ollama-chat:latest" in models
        assert f"{same_prefix}.same-ollama:latest" in models
        assert other_host.received == [], (
            f"Ollama model listing contacted {OTHER_HOST} despite default redirect blocking"
        )

        _, failed = ask(client, "Hello?", model=f"{chat_prefix}.ollama-chat:latest")
        assert failed.get("error"), f"cross-host Ollama chat did not fail: {failed}"
        assert other_host.received == [], (
            f"Ollama chat contacted {OTHER_HOST} despite default redirect blocking"
        )

        _, replied = ask(client, "Hello?", model=f"{same_prefix}.same-ollama:latest")
        assert replied["content"] == "pong"


@pytest.mark.slow
def test_https_to_http_downgrade_redirect_is_blocked_on_the_same_host(instance_with, listener):
    relaxed = instance_with({"AIOHTTP_CLIENT_SESSION_SSL": "false"})
    listener.route(
        "GET", "/v1/models", json_answer({"object": "list", "data": [{"id": "plain-http-model"}]})
    )
    listener.route("GET", "/api/version", json_answer({"version": "0.12.3"}))

    with listening(tls=True) as tls_service, relaxed.client() as client:
        tls_service.route(
            "GET", "/v1/models", json_answer({"object": "list", "data": [{"id": "tls-model"}]})
        )
        tls_service.route(
            "GET", "/stay-tls/v1/models", redirect_to(f"{tls_service.base_url}/v1/models")
        )
        tls_service.route(
            "GET", "/downgrade/v1/models", redirect_to(f"{listener.base_url}/v1/models")
        )
        tls_service.route(
            "GET", "/downgrade/api/version", redirect_to(f"{listener.base_url}/api/version")
        )

        kept_tls = client.post(
            "/openai/verify", json={"url": f"{tls_service.base_url}/stay-tls/v1", "key": "sk-tls"}
        )
        assert kept_tls.status_code == 200, kept_tls.text
        assert [model["id"] for model in kept_tls.json()["data"]] == ["tls-model"]

        openai_downgrade = client.post(
            "/openai/verify", json={"url": f"{tls_service.base_url}/downgrade/v1", "key": "sk-tls"}
        )
        assert openai_downgrade.status_code == 500, openai_downgrade.text
        assert listener.base_url in openai_downgrade.json()["detail"], openai_downgrade.text
        assert listener.received == [], (
            "OpenAI verify followed a same-host HTTPS-to-HTTP downgrade redirect"
        )

        ollama_downgrade = client.post(
            "/ollama/verify", json={"url": f"{tls_service.base_url}/downgrade", "key": ""}
        )
        assert ollama_downgrade.status_code == 500, ollama_downgrade.text
        assert listener.base_url in ollama_downgrade.json()["detail"], ollama_downgrade.text
        assert listener.received == [], (
            "Ollama verify followed a same-host HTTPS-to-HTTP downgrade redirect"
        )


@pytest.mark.slow
def test_allow_redirects_env_restores_cross_host_redirects_for_openai_and_ollama(
    instance_with, preserve, listener
):
    allowed = instance_with({"AIOHTTP_CLIENT_ALLOW_REDIRECTS": "true"})
    preserve(OPENAI_CONFIG, OLLAMA_CONFIG, on=allowed)
    tag = uuid.uuid4().hex[:6]
    openai_prefix, ollama_prefix = f"ao{tag}", f"al{tag}"

    with listening(host=OTHER_HOST) as other_host, allowed.client() as client:
        other_host.route(
            "GET",
            "/v1/models",
            json_answer({"object": "list", "data": [{"id": "redirected-openai"}]}),
        )
        answer_with(other_host, "from redirected openai")
        serve_ollama(other_host, "redirected-ollama:latest")

        listener.route("GET", "/openai/v1/models", redirect_to(f"{other_host.base_url}/v1/models"))
        listener.route(
            "POST",
            "/openai/v1/chat/completions",
            redirect_to(f"{other_host.base_url}/v1/chat/completions", status=307),
        )
        listener.route(
            "GET", "/ollama/api/version", redirect_to(f"{other_host.base_url}/api/version")
        )
        listener.route("GET", "/ollama/api/tags", redirect_to(f"{other_host.base_url}/api/tags"))
        listener.route(
            "POST", "/ollama/api/chat", redirect_to(f"{other_host.base_url}/api/chat", status=307)
        )

        openai_verify = client.post(
            "/openai/verify", json={"url": f"{listener.base_url}/openai/v1", "key": "sk-test"}
        )
        assert openai_verify.status_code == 200, openai_verify.text
        assert [model["id"] for model in openai_verify.json()["data"]] == ["redirected-openai"]

        ollama_verify = client.post(
            "/ollama/verify", json={"url": f"{listener.base_url}/ollama", "key": ""}
        )
        assert ollama_verify.status_code == 200, ollama_verify.text
        assert ollama_verify.json()["version"]

        add_openai(client, f"{listener.base_url}/openai/v1", key="sk-test", prefix_id=openai_prefix)
        save_ollama(client, [f"{listener.base_url}/ollama"], {"0": {"prefix_id": ollama_prefix}})

        models = listed_models(client)
        assert f"{openai_prefix}.redirected-openai" in models
        assert f"{ollama_prefix}.redirected-ollama:latest" in models

        _, openai_reply = ask(client, "Hello?", model=f"{openai_prefix}.redirected-openai")
        assert openai_reply["content"] == "from redirected openai"

        _, ollama_reply = ask(client, "Hello?", model=f"{ollama_prefix}.redirected-ollama:latest")
        assert ollama_reply["content"] == "pong"
