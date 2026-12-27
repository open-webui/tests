"""Journey: every web search engine the admin can pick hands the model its hits, filtered by domain.

With an engine saved and Web Search asked for in the chat, the model's `search_web` call reaches
that engine's API with the query and the admin's key, and the model is given back the links,
titles and snippets the engine listed. With `!elsewhere.example` in the domain filter list, the
hit from that domain is kept from the model, whichever engine found it. Every engine's API is
played by `harness/search_apis.py`, the fixed public hosts through its proxy, on an instance of
its own. The browser twin, e2e/retrieval/test_web_search_engines.py, sets each engine up in the
admin panel. DuckDuckGo, SearXNG and the external engine have modules of their own.

Not here: Sougou, whose Tencent Cloud SDK is not among the backend's requirements. Exa is sent
the filter list and filters on its side, and the docs say the list is not applied to Jina, so
neither has a filter case.

Azure AI Search and `SERPSTACK_HTTPS` were wired into admin web search settings in 8fa07ae2d3
(PR #36939). Saving Azure AI Search credentials through the retrieval config API drives searches
and domain filtering, and toggling `SERPSTACK_HTTPS` switches Serpstack requests between HTTPS
and HTTP without restarting.

Red on dev ebc6add67, each naming the engine: Kagi applies the filter to its parsed results, which
have no `get`, so a filtered search fails (open-webui/open-webui#32004, fixed by e0b0edfeb);
Perplexity Search is handed the filter list and never applies it (open-webui/open-webui#32005, fixed
by 4b088a4a9).

Discriminates: passes on dev ebc6add67 for every other engine; in a backend copy whose `search_web`
tool hands the model the engine's hits without their snippets, every engine case fails, and with
the domain filter skipped in `get_filtered_results` every filter case fails.

No engine writes the query into the default server log (fix 8d7b71f6c, PR
open-webui/open-webui#33701); on a backend copy with 8d7b71f6c reverted the Exa and Ollama cases
fail. Nor does any engine write the hits it found there, the external engine included
(open-webui/open-webui#34129): on dev 262a8c6f7 the Kagi, Mojeek, Serply, SerpApi, Firecrawl,
Yandex and external cases fail, and they pass on the fix branch
Classic298:fix/retrieved-content-in-info-logs.
"""

from __future__ import annotations

import json

import pytest

from harness.actors import admin_of, create_user
from harness.search_apis import (
    API_KEY,
    ENGINES,
    ENGINES_BY_NAME,
    Hit,
    carries,
    engine_settings,
    search_apis_env,
    serving_search_apis,
)
from harness.tool_calls import run_tool
from harness.web_retrieval import (
    RETRIEVAL_CONFIG,
    save_web_settings,
    serve_search_results,
    web_settings_restored,
)

pytestmark = [
    pytest.mark.journey,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

WITH_WEB_SEARCH = {"features": {"web_search": True}}
HARBOUR = Hit("https://harbour.example/ferry", "Ferry times", "The ferry leaves at noon.")
ELSEWHERE = Hit("https://elsewhere.example/ferry", "Other ferries", "Another ferry at one.")
NO_FILTER_CASE = {"exa", "jina"}  # Exa filters on its side; the docs exempt Jina
OPEN_FILTER_ISSUES = {
    "kagi": " (open-webui/open-webui#32004)",
    "perplexity_search": " (open-webui/open-webui#32005)",
}


@pytest.fixture(scope="module")
def apis():
    with serving_search_apis() as serving:
        yield serving


@pytest.fixture(scope="module")
def searching(instance_with, apis):
    return instance_with(search_apis_env(apis))


@pytest.fixture
def searching_admin(searching):
    with admin_of(searching).client() as client, web_settings_restored(client):
        yield client


def search(searching, query: str) -> list[dict] | dict:
    with create_user(searching).client() as client:
        found = run_tool(
            client, searching.upstream, "search_web", {"query": query}, **WITH_WEB_SEARCH
        )
    return json.loads(found)


@pytest.mark.parametrize("engine", ENGINES, ids=lambda engine: engine.name)
def test_the_model_gets_the_hits_the_engine_found(engine, searching, searching_admin, apis):
    engine.serve(apis, [HARBOUR, ELSEWHERE])
    save_web_settings(searching_admin, **engine_settings(engine, apis, result_count=2))
    log_offset = searching.log_size()

    found = search(searching, "ferry harbour")

    assert found == engine.found([HARBOUR, ELSEWHERE])
    logged = searching.log_since(log_offset)
    assert "ferry harbour" not in logged, (
        f"searching with {engine.name} wrote the query into the default server log (#33701)"
    )
    assert HARBOUR.snippet not in logged, (
        f"searching with {engine.name} wrote what it found into the default server log (#34129)"
    )
    [sent] = engine.searches(apis)[-1:]
    assert carries(sent, "ferry harbour"), f"{engine.name} was not asked the query: {sent}"
    if engine.name not in {"yacy", "openserp"}:  # neither takes a key
        assert carries(sent, API_KEY), f"{engine.name} was not sent the admin's key: {sent}"


def test_the_external_engine_keeps_its_hits_out_of_the_default_log(
    searching, searching_admin, apis
):
    save_web_settings(searching_admin, **serve_search_results(apis.listener, [HARBOUR.link]))
    log_offset = searching.log_size()

    found = search(searching, "ferry external")

    assert [hit["link"] for hit in found] == [HARBOUR.link], found
    assert f"snippet of {HARBOUR.link}" not in searching.log_since(log_offset), (
        "searching with the external engine wrote what it found into the default server log"
        " (#34129)"
    )


@pytest.mark.parametrize(
    "engine",
    [engine for engine in ENGINES if engine.name not in NO_FILTER_CASE],
    ids=lambda engine: engine.name,
)
def test_a_blocked_domain_is_kept_from_the_model(engine, searching, searching_admin, apis):
    engine.serve(apis, [HARBOUR, ELSEWHERE])
    save_web_settings(
        searching_admin,
        **engine_settings(engine, apis, result_count=2),
        WEB_SEARCH_DOMAIN_FILTER_LIST=["!elsewhere.example"],
    )

    found = search(searching, "ferry filtered")

    issue = OPEN_FILTER_ISSUES.get(engine.name, "")
    assert isinstance(found, list), (
        f"{engine.name} failed with the domain filter on{issue}: {found}"
    )
    links = [hit["link"] for hit in found]
    assert ELSEWHERE.link not in links, f"{engine.name} ignored the domain filter list{issue}"
    assert HARBOUR.link in links


@pytest.mark.regression
def test_serpstack_https_switches_between_https_and_http(searching, searching_admin, apis):
    serpstack = ENGINES_BY_NAME["serpstack"]
    serpstack.serve(apis, [HARBOUR, ELSEWHERE])

    for https_enabled, expected_scheme in ((True, "https"), (False, "http")):
        save_web_settings(
            searching_admin,
            **engine_settings(serpstack, apis, result_count=2),
            SERPSTACK_HTTPS=https_enabled,
        )
        stored = searching_admin.get(RETRIEVAL_CONFIG[0]).json()["web"]
        assert stored["SERPSTACK_HTTPS"] is https_enabled, stored

        before = len(apis.proxied_schemes)
        found = search(searching, f"ferry serpstack {expected_scheme}")

        assert found == serpstack.found([HARBOUR, ELSEWHERE]), found
        assert apis.proxied_schemes[before:] == [("api.serpstack.com", expected_scheme)], (
            f"SERPSTACK_HTTPS={https_enabled} did not use {expected_scheme}: "
            f"{apis.proxied_schemes[before:]}"
        )
