"""Journey: a router model sends each message to the model its rules pick.

A router model has patterns (regular expressions, not case-sensitive, checked first and in list
order against the current branch of the conversation, kept as written, spaces included),
conditions (plain-language text scored together in one call by either the Decisions API or a
connected model using Structured Outputs, the most likely one winning if it reaches the threshold)
and default models picked by a strategy (First: the top one; Random: any of them per message). A
pattern match never asks the Decisions API or the Structured Outputs model. A Decisions API or
Structured Outputs scoring call that fails, stalls or answers nonsense hands the message to the
default models, and the user still gets an answer. The Decisions API gets the router's model and
key and one question per condition; Structured Outputs sends a strict JSON schema request to the
configured connected model without calling the Decisions API. Both receive the default prompt with
the recent chat history, or the admin's prompt with its modifiers filled in, and never the target
model's or chat's system prompt; routing prompts and schemas never leak into the target model's
messages. Saving refuses a router that routes to a router, an invalid pattern, an invalid scoring
engine, Structured Outputs without a model and a threshold outside 0 to 1. A router without default
models fails a message that matches nothing with an error. A router switched off or deleted refuses
new messages, and a deleted one's chats still open. A user who may use the router but not the model
a rule picks gets an error, never another model's answer. `ROUTER_MODELS` makes a router at boot
that routes like a saved one. The model a rule picks answers as it would when picked in the chat,
in a new chat and a saved one: its bound tools are offered as native tools, its default-on and
always-on filters run on the question, the stream and the stored reply, and its own parameters
(temperature, Function Calling) win over Model Defaults. Only the tool permission mode stays the
router's: with Ask for approval on the router and Full access on the picked model, a routed tool
call waits for Allow or Deny, runs once when allowed and the picked model answers with its
result, and never runs when denied, the model told of the denial.
Behaviour from docs/features/administration/router-models.md, the Tool Approval section of
docs/features/extensibility/plugin/tools/index.mdx and Admin Settings > Models.

Every target is a preset of the scripted model whose system prompt marks the provider requests
routed to it, the Decisions API is a local listener scripted per test (`harness.router_models`),
and the Structured Outputs scorer is a dedicated provider model on the scripted upstream.

Discriminates (dev d599f7a08 / dev c4588285f, backend copies): patterns checked case-sensitively
turns the pattern test red; the last matching pattern winning turns the order test red; routing on
the newest message only turns the earlier-message test red; the least likely condition winning, and
a threshold compared with `>`, each turn the conditions test red; the last default under First
turns the threshold test red; Random always taking the first default turns the Random test red; a
Decisions failure re-raised turns all nine failure cases red; the Decisions timeout raised to 60
seconds turns the stalled test red; the default prompt sending the whole chat turns the history and
long chat tests red; a custom prompt ignored turns the custom prompt test red; routing on the
client's messages with system messages kept turns the system prompt test red; the three access
checks on the picked model removed turn the access test red; a route to a router allowed turns the
router-to-router test red; a switched-off row still listed turns the switch test red; a delete that
saves nothing turns the delete test red; `ROUTER_MODELS` read as empty turns its test red. On dev
c4588285f, relaxing `engine` to `str` and skipping the empty `model_id` check turns the three
Structured Outputs config-refusal cases red; setting `strict` to `False` turns the Structured
Outputs schema test red; evaluating conditions before patterns turns the Structured Outputs pattern
bypass test red; re-raising scoring errors turns all 13 Structured Outputs failure cases red;
ignoring `engine="structured_outputs"` turns the Structured Outputs routing, pattern bypass,
multi-turn and access tests red.

The picked-model test (issue open-webui/open-webui#36297) is red on dev 812bb3864: a routed message
is offered no tool, gets the temperature of Model Defaults and runs only the always-on filter's
inlet. It passes with the fix for #36297 applied to 812bb3864. In backend copies of that fix,
keeping the router's own settings turns it red (Legacy function calling from Model Defaults, so
the tool is not offered natively), as does leaving out the picked model's default filters.

The routed approval test (5b32954a7d, de10d71e3e in v0.14.1) passes on dev 1e898a3fa5. In a
backend copy of it, taking the tool permission mode from the picked model's settings after routing
turns it red (the call runs at once without asking).

Since aa06146780 the router's pick event goes to the page without passing the picked model's
stream filters, which get only the reply's chunks. The stream filter test passes on dev
929085ab46 and fails on 5b32954a7d, the commit before: a filter that expects every event to be a
reply chunk fails on the pick, so the web client's reply loses the model that answered and the
API client gets an empty stream.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import uuid
from typing import Callable, Iterator

import httpx
import pytest

from harness import upstream as reply
from harness.actors import admin_of
from harness.chat import ChatTurn, ask, send_message, wait_for_reply
from harness.listener import ReceivedRequest, json_answer, text_answer
from harness.plugins import installed_function
from harness.python_tools import python_tool
from harness.router_models import (
    DECIDER_KEY,
    DECIDER_MODEL,
    EVERYONE_READS,
    ROUTER_MODELS_CONFIG,
    Decider,
    Target,
    conditions_asked,
    create_target,
    default_routes,
    held_answer,
    queue_target_answers,
    save_router_model,
)
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

LEGAL = "The user asks about contracts or other legal questions"
MEDICAL = "The conversation includes personal or medical details"
CODE_PATTERN = r"def \w+\("


@pytest.fixture
def make_target(admin) -> Iterator[Callable[..., Target]]:
    """`make_target(label)`: a preset of the scripted model everyone may use, unless private.

    `meta` and `params` give the preset its own settings, as the model editor saves them.
    """
    made: list[str] = []

    def create(label: str, private: bool = False, **settings) -> Target:
        with admin.client() as client:
            target = create_target(client, label, private=private, **settings)
        made.append(target.id)
        return target

    yield create
    with admin.client() as client:
        for model_id in made:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


@pytest.fixture
def decider(listener) -> Decider:
    return Decider(listener)


@pytest.fixture
def make_scorer(admin, upstream) -> Iterator[Callable[[], str]]:
    """`make_scorer()`: a public provider model on `upstream` for Structured Outputs scoring."""
    made: list[str] = []

    def create() -> str:
        scorer_id = f"scorer-{uuid.uuid4().hex[:8]}"
        upstream.models.append(scorer_id)
        with admin.client() as client:
            client.get("/api/models", params={"refresh": True}).raise_for_status()
            created = client.post(
                "/api/v1/models/create",
                json={
                    "id": scorer_id,
                    "base_model_id": None,
                    "name": f"Scorer {scorer_id}",
                    "meta": {},
                    "params": {},
                    "access_grants": [EVERYONE_READS],
                },
            )
            assert created.status_code == 200, (
                f"creating the scorer model {scorer_id} failed: {created.text}"
            )
            client.get("/api/models", params={"refresh": True}).raise_for_status()
        made.append(scorer_id)
        return scorer_id

    yield create
    with admin.client() as client:
        for scorer_id in made:
            client.post("/api/v1/models/model/delete", json={"id": scorer_id})
            if scorer_id in upstream.models:
                upstream.models.remove(scorer_id)
        if made:
            client.get("/api/models", params={"refresh": True})


@pytest.fixture
def make_router(admin, preserve) -> Callable[..., str]:
    """`make_router(routes, ...)`: a public router model saved as the panel saves it."""
    preserve(ROUTER_MODELS_CONFIG)

    def create(
        routes: list[dict],
        strategy: str = "first",
        config: dict | None = None,
        router_id: str | None = None,
    ) -> str:
        router_id = router_id or f"router-{uuid.uuid4().hex[:8]}"
        with admin.client() as client:
            save_router_model(
                client,
                router_id,
                f"Router {router_id}",
                routes=routes,
                access_grants=[EVERYONE_READS],
                strategy=strategy,
                config=config,
            )
            client.get("/api/models", params={"refresh": True}).raise_for_status()
        return router_id

    return create


def route_through(
    client: httpx.Client, upstream, router_id: str, prompt: str, targets: list[Target], **send
) -> tuple[ChatTurn, dict]:
    """Send `prompt` to the router, each target ready to answer it as itself."""
    queue_target_answers(upstream, prompt, targets)
    return ask(client, prompt, model=router_id, **send)


def answered_by(answer: dict, targets: list[Target]) -> Target | None:
    return next((target for target in targets if answer.get("content") == target.answer), None)


def expect_answered_by(answer: dict, target: Target, targets: list[Target], why: str) -> None:
    picked = answered_by(answer, targets)
    assert picked == target, (
        f"{why}: expected {target.name} to answer, got {picked.name if picked else None} "
        f"(content {answer.get('content')!r}, error {answer.get('error')})"
    )
    assert answer.get("selectedModelId") == target.id, (
        f"the reply names {answer.get('selectedModelId')} as its model, not {target.id}"
    )
    assert not answer.get("error"), f"the reply carries an error: {answer.get('error')}"


def history_of(*turns: tuple[str, dict]) -> list[dict]:
    """The messages of a branch, as the web client sends them with the next message."""
    messages = []
    for prompt, answer in turns:
        messages += [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer.get("content", "")},
        ]
    return messages


def send_outcome(client: httpx.Client, router_id: str, prompt: str, **send) -> str:
    """What the user is told when a message cannot be answered: the refusal or the stored error."""
    try:
        turn = send_message(client, prompt, model=router_id, **send)
    except AssertionError as refused:
        return str(refused)
    stored = wait_for_reply(client, turn, timeout=30)
    return json.dumps(stored.get("error") or "") if stored.get("error") else ""


# ---------------------------------------------------------------- patterns


def test_a_pattern_match_answers_from_its_model_without_asking_the_decisions_api(
    make_user, upstream, decider, make_target, make_router
):
    code, legal, general = make_target("code"), make_target("legal"), make_target("general")
    targets = [code, legal, general]
    router = make_router(
        [
            {"model_id": code.id, "pattern": CODE_PATTERN},
            {"model_id": legal.id, "condition": LEGAL},
            {"model_id": general.id},
        ],
        config=decider.config(),
    )
    decider.scores = {LEGAL: 0.99}
    tag = uuid.uuid4().hex[:6]

    with make_user().client() as client:
        # upper case: patterns are not case-sensitive
        _, answer = route_through(
            client, upstream, router, f"Why does DEF parse(text): fail on contracts? {tag}", targets
        )
        expect_answered_by(answer, code, targets, "a message matching the pattern")
        assert decider.requests() == [], "a pattern match still asked the Decisions API"

        _, answer = route_through(
            client, upstream, router, f"Can I leave this contract early? {tag}", targets
        )
    expect_answered_by(answer, legal, targets, "a message only the condition matches")
    assert len(decider.requests()) == 1


def test_a_pattern_keeps_its_spaces_and_matches_only_as_written(
    admin, make_user, upstream, make_target, make_router
):
    code, general = make_target("code"), make_target("general")
    targets = [code, general]
    # the docs' own example pattern: "def " and "function " end in a space on purpose;
    # dev strips the trailing one on save (issue not filed yet)
    pattern = "```|def |function "
    router = make_router([{"model_id": code.id, "pattern": pattern}, {"model_id": general.id}])
    with admin.client() as client:
        saved = client.get(ROUTER_MODELS_CONFIG[0]).json()["ROUTER_MODELS"]
    [stored] = [model for model in saved if model["id"] == router]
    tag = uuid.uuid4().hex[:6]

    with make_user().client() as client:
        _, answer = route_through(
            client, upstream, router, f"Explain function hoisting {tag}", targets
        )
        expect_answered_by(answer, code, targets, "a message with 'function ' in it")
        _, answer = route_through(
            client, upstream, router, f"What is the default functionality? {tag}", targets
        )
    expect_answered_by(answer, general, targets, "'default' and 'functionality' hold no 'def '")
    assert stored["meta"]["routes"][0]["pattern"] == pattern, (
        f"saving changed the pattern {pattern!r} to {stored['meta']['routes'][0]['pattern']!r}"
    )


def test_the_first_listed_pattern_wins_when_several_match(
    make_user, upstream, make_target, make_router
):
    first, second, general = make_target("first"), make_target("second"), make_target("general")
    targets = [first, second, general]
    in_order = make_router(
        [
            {"model_id": first.id, "pattern": "invoice"},
            {"model_id": second.id, "pattern": "invoice|python"},
            {"model_id": general.id},
        ]
    )
    swapped = make_router(
        [
            {"model_id": second.id, "pattern": "invoice|python"},
            {"model_id": first.id, "pattern": "invoice"},
            {"model_id": general.id},
        ]
    )
    prompt = f"Write python that totals an invoice {uuid.uuid4().hex[:6]}"

    with make_user().client() as client:
        _, answer = route_through(client, upstream, in_order, prompt, targets)
        expect_answered_by(answer, first, targets, "both patterns match, the first is listed first")
        _, answer = route_through(client, upstream, swapped, prompt + " again", targets)
    expect_answered_by(answer, second, targets, "both patterns match, the second is listed first")


def test_a_pattern_matches_an_earlier_message_of_the_branch_but_not_one_edited_away(
    make_user, upstream, make_target, make_router
):
    code, general = make_target("code"), make_target("general")
    targets = [code, general]
    router = make_router([{"model_id": code.id, "pattern": "```"}, {"model_id": general.id}])
    tag = uuid.uuid4().hex[:6]
    snippet = f"Fix this:\n```\nprint(1\n```\n{tag}"

    with make_user().client() as client:
        first, first_answer = route_through(client, upstream, router, snippet, targets)
        expect_answered_by(first_answer, code, targets, "a message with a code block")

        follow_up = f"And what is the weather like? {tag}"
        _, answer = route_through(
            client,
            upstream,
            router,
            follow_up,
            targets,
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
            history=history_of((snippet, first_answer)),
        )
        expect_answered_by(answer, code, targets, "a follow-up after a code block in the branch")

        # the first message edited: a new branch from the top of the same chat
        edited = f"What is the weather like today? {tag}"
        _, answer = route_through(
            client, upstream, router, edited, targets, chat_id=first.chat_id, parent_id=None
        )
    expect_answered_by(answer, general, targets, "a branch without the code block")


# ---------------------------------------------------------------- conditions and defaults


def test_the_decisions_api_scores_every_condition_in_one_call_and_the_most_likely_wins(
    make_user, upstream, decider, make_target, make_router
):
    legal, medical, general = make_target("legal"), make_target("medical"), make_target("general")
    targets = [legal, medical, general]
    router = make_router(
        [
            {"model_id": legal.id, "condition": LEGAL},
            {"model_id": medical.id, "condition": MEDICAL},
            {"model_id": general.id},
        ],
        config=decider.config(threshold=0.5),
    )
    tag = uuid.uuid4().hex[:6]

    with make_user().client() as client:
        decider.scores = {LEGAL: 0.6, MEDICAL: 0.9}
        _, answer = route_through(
            client, upstream, router, f"My doctor and my landlord both wrote {tag}", targets
        )
        expect_answered_by(answer, medical, targets, "the medical condition scored highest")

        [request] = decider.requests()
        assert request.headers.get("Authorization") == f"Bearer {DECIDER_KEY}", (
            f"the router's key was not sent: {request.headers.get('Authorization')}"
        )
        assert request.json().get("model") == DECIDER_MODEL
        assert sorted(conditions_asked(request, [LEGAL, MEDICAL])) == sorted([LEGAL, MEDICAL]), (
            f"each condition is not its own question: {request.json().get('questions')}"
        )
        assert len(request.json()["questions"]) == 2

        decider.scores = {LEGAL: 0.5, MEDICAL: 0.2}
        _, answer = route_through(
            client, upstream, router, f"Is this clause enforceable? {tag}", targets
        )
    expect_answered_by(answer, legal, targets, "the legal condition scored exactly the threshold")
    assert len(decider.requests()) == 2, "the Decisions API was not called once per message"


def test_when_no_condition_reaches_the_threshold_the_top_default_model_answers(
    make_user, upstream, decider, make_target, make_router
):
    legal, general, spare = make_target("legal"), make_target("general"), make_target("spare")
    targets = [legal, general, spare]
    router = make_router(
        [
            {"model_id": legal.id, "condition": LEGAL},
            {"model_id": general.id},
            {"model_id": spare.id},
        ],
        strategy="first",
        config=decider.config(threshold=0.8),
    )
    decider.scores = {LEGAL: 0.79}

    with make_user().client() as client:
        for turn in range(3):
            _, answer = route_through(
                client, upstream, router, f"Read this lease {turn} {uuid.uuid4().hex[:6]}", targets
            )
            expect_answered_by(answer, general, targets, "no condition reached 0.8, strategy First")
    assert len(decider.requests()) == 3


def test_random_spreads_unmatched_messages_over_the_default_models_only(
    make_user, upstream, make_target, make_router
):
    code, left, right = make_target("code"), make_target("left"), make_target("right")
    targets = [code, left, right]
    router = make_router(
        [
            {"model_id": code.id, "pattern": "```"},
            {"model_id": left.id},
            {"model_id": right.id},
        ],
        strategy="random",
    )

    picked = []
    with make_user().client() as client:
        # 16 draws miss one of two defaults once in 32768 runs
        for turn in range(16):
            _, answer = route_through(
                client, upstream, router, f"Tell me a story {turn} {uuid.uuid4().hex[:6]}", targets
            )
            assert not answer.get("error"), f"a Random reply failed: {answer.get('error')}"
            picked.append(answered_by(answer, targets))
    names = {target.name if target else None for target in picked}
    assert names == {left.name, right.name}, f"Random did not pick among the defaults: {names}"


def test_a_router_without_conditions_never_calls_the_decisions_api(
    make_user, upstream, decider, make_target, make_router
):
    code, general, legal = make_target("code"), make_target("general"), make_target("legal")
    targets = [code, general, legal]
    plain = make_router(
        [{"model_id": code.id, "pattern": "```"}, {"model_id": general.id}],
        config=decider.config(),
    )
    with_condition = make_router(
        [{"model_id": legal.id, "condition": LEGAL}, {"model_id": general.id}],
        config=decider.config(),
    )
    decider.scores = {LEGAL: 0.1}
    tag = uuid.uuid4().hex[:6]

    with make_user().client() as client:
        for turn in range(2):
            _, answer = route_through(client, upstream, plain, f"Hello {turn} {tag}", targets)
            expect_answered_by(
                answer, general, targets, "nothing matched on a router without conditions"
            )
        assert decider.requests() == [], "a router without conditions called the Decisions API"

        _, answer = route_through(client, upstream, with_condition, f"Hello there {tag}", targets)
    expect_answered_by(answer, general, targets, "the condition scored low")
    assert len(decider.requests()) == 1


# ---------------------------------------------------------------- a failing Decisions API


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _names(request: ReceivedRequest) -> list[str]:
    return [question["name"] for question in request.json()["questions"]]


def _predicates(request: ReceivedRequest, probability, names: list[str] | None = None) -> dict:
    asked = names if names is not None else _names(request)
    return {
        "answers": [
            {"type": "predicate", "name": name, "probability": probability} for name in asked
        ]
    }


BROKEN_ANSWERS = {
    "server error": lambda request: json_answer({"error": "overloaded"}, status=500),
    "rejected key": lambda request: json_answer({"error": "invalid api key"}, status=401),
    "not json": lambda request: text_answer("the route is legal", content_type="text/plain"),
    "no probabilities": lambda request: json_answer({"result": "legal"}),
    "unknown condition": lambda request: json_answer(
        _predicates(request, 0.99, names=["a-condition-nobody-asked"])
    ),
    "probability above one": lambda request: json_answer(_predicates(request, 1.7)),
    "negative probability": lambda request: json_answer(_predicates(request, -0.5)),
    "a condition left out": lambda request: json_answer(
        _predicates(request, 0.99, names=_names(request)[:1])
    ),
}


@pytest.mark.parametrize("failure", [*BROKEN_ANSWERS, "unreachable"])
def test_a_failing_decisions_api_hands_the_message_to_the_default_model(
    failure, make_user, upstream, decider, make_target, make_router
):
    legal, medical, general = make_target("legal"), make_target("medical"), make_target("general")
    targets = [legal, medical, general]
    if failure == "unreachable":
        config = decider.config(base_url=f"http://127.0.0.1:{_closed_port()}/v1")
    else:
        decider.answer = BROKEN_ANSWERS[failure]
        config = decider.config()
    router = make_router(
        [
            {"model_id": legal.id, "condition": LEGAL},
            {"model_id": medical.id, "condition": MEDICAL},
            {"model_id": general.id},
        ],
        config=config,
    )

    with make_user().client() as client:
        _, answer = route_through(
            client, upstream, router, f"Is my contract valid? {uuid.uuid4().hex[:6]}", targets
        )
    expect_answered_by(answer, general, targets, f"the Decisions API failed ({failure})")
    expected_calls = 0 if failure == "unreachable" else 1
    assert len(decider.requests()) == expected_calls


def test_a_stalled_decisions_api_is_given_up_on_within_seconds(
    make_user, upstream, decider, make_target, make_router
):
    legal, general = make_target("legal"), make_target("general")
    targets = [legal, general]
    release = threading.Event()
    decider.answer = held_answer(
        release, json_answer({"answers": [{"type": "predicate", "name": "x", "probability": 1}]})
    )
    router = make_router(
        [{"model_id": legal.id, "condition": LEGAL}, {"model_id": general.id}],
        config=decider.config(),
    )

    try:
        with make_user().client() as client:
            started = time.monotonic()
            _, answer = route_through(
                client, upstream, router, f"Review my contract {uuid.uuid4().hex[:6]}", targets
            )
            waited = time.monotonic() - started
    finally:
        release.set()
    expect_answered_by(answer, general, targets, "the Decisions API never answered")
    # Since dev 0b7f8b249 the call ends at the Decisions API's own 15 second limit.
    assert waited < 25, f"the reply waited {waited:.0f}s on a Decisions API that never answered"
    assert len(decider.requests()) == 1, "the stalled Decisions API was asked more than once"


# ---------------------------------------------------------------- what the Decisions API gets


def _converse(
    client: httpx.Client, upstream, router: str, prompts: list[str], targets: list[Target]
) -> list[dict]:
    """Send `prompts` as one chat, each after the reply to the one before; returns the replies."""
    turns: list[tuple[str, dict]] = []
    chat_id, parent_id = None, None
    for prompt in prompts:
        turn, answer = route_through(
            client,
            upstream,
            router,
            prompt,
            targets,
            chat_id=chat_id,
            parent_id=parent_id,
            history=history_of(*turns),
        )
        assert not answer.get("error"), f"a reply failed: {answer.get('error')}"
        turns.append((prompt, answer))
        chat_id, parent_id = turn.chat_id, turn.assistant_message_id
    return [answer for _, answer in turns]


def test_the_default_prompt_gives_the_decisions_api_the_recent_history_only(
    make_user, upstream, decider, make_target, make_router
):
    legal, general = make_target("legal"), make_target("general")
    targets = [legal, general]
    router = make_router(
        [{"model_id": legal.id, "condition": LEGAL}, {"model_id": general.id}],
        config=decider.config(),
    )
    tag = uuid.uuid4().hex[:6]
    markers = [f"turn-{number}-{tag}" for number in range(10)]

    with make_user().client() as client:
        _converse(
            client, upstream, router, [f"Note {marker} please" for marker in markers], targets
        )

    last_input = decider.inputs()[-1]
    assert markers[-1] in last_input, (
        f"the Decisions API did not get the new message: {last_input!r}"
    )
    assert markers[-2] in last_input, f"the Decisions API got no earlier turn: {last_input!r}"
    assert markers[0] not in last_input, (
        f"the Decisions API got the whole chat, the first of ten turns included: {last_input!r}"
    )


def test_a_long_chat_keeps_the_decisions_request_bounded(
    make_user, upstream, decider, make_target, make_router
):
    legal, general = make_target("legal"), make_target("general")
    targets = [legal, general]
    router = make_router(
        [{"model_id": legal.id, "condition": LEGAL}, {"model_id": general.id}],
        config=decider.config(),
    )
    tag = uuid.uuid4().hex[:6]
    long_message = f"start-{tag} " + "the quick brown fox jumps over the lazy dog " * 10_000

    with make_user().client() as client:
        _converse(client, upstream, router, [long_message, f"short-{tag}", long_message], targets)

    [*_, last] = decider.requests()
    assert len(last.body) < 50_000, (
        f"the Decisions request grew with the chat: {len(last.body)} bytes for a chat of "
        f"{2 * len(long_message)} characters"
    )
    assert f"start-{tag}" in str(last.json()["input"]), "the new message was cut from the input"


def test_a_custom_prompt_replaces_the_decisions_input_and_fills_its_modifiers(
    make_user, upstream, decider, make_target, make_router
):
    legal, general = make_target("legal"), make_target("general")
    targets = [legal, general]
    routes = [{"model_id": legal.id, "condition": LEGAL}, {"model_id": general.id}]
    newest_only = make_router(routes, config=decider.config(prompt="Route this: {{prompt}}"))
    last_two = make_router(routes, config=decider.config(prompt="Recent:\n{{MESSAGES:END:2}}"))
    tag = uuid.uuid4().hex[:6]
    prompts = [f"first-{tag}", f"second-{tag}", f"third-{tag}"]

    with make_user().client() as client:
        _converse(client, upstream, newest_only, prompts, targets)
        newest_input = decider.inputs()[-1]
        replies = _converse(client, upstream, last_two, prompts, targets)
    last_two_input = decider.inputs()[-1]

    assert newest_input.strip() == f"Route this: third-{tag}", (
        f"a prompt without {{{{MESSAGES}}}} sent more than the new message: {newest_input!r}"
    )
    assert last_two_input.startswith("Recent:"), (
        f"the custom prompt was not used: {last_two_input!r}"
    )
    assert f"third-{tag}" in last_two_input and replies[1]["content"] in last_two_input, (
        f"{{{{MESSAGES:END:2}}}} did not hold the last two messages: {last_two_input!r}"
    )
    assert f"second-{tag}" not in last_two_input and f"first-{tag}" not in last_two_input, (
        f"{{{{MESSAGES:END:2}}}} held more than the last two messages: {last_two_input!r}"
    )


def test_the_decisions_api_sees_neither_the_targets_nor_the_chats_system_prompt(
    make_user, upstream, decider, make_target, make_router
):
    legal, general = make_target("legal"), make_target("general")
    targets = [legal, general]
    router = make_router(
        [{"model_id": legal.id, "condition": LEGAL}, {"model_id": general.id}],
        config=decider.config(),
    )
    tag = uuid.uuid4().hex[:6]
    chat_system = f"The user's own system prompt {tag}."
    decider.scores = {LEGAL: 0.9}

    with make_user().client() as client:
        first_prompt = f"Can my landlord keep the deposit? {tag}"
        first, first_answer = route_through(
            client,
            upstream,
            router,
            first_prompt,
            targets,
            history=[{"role": "system", "content": chat_system}],
        )
        expect_answered_by(first_answer, legal, targets, "the legal condition scored high")
        _, answer = route_through(
            client,
            upstream,
            router,
            f"And the notice period? {tag}",
            targets,
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
            history=[
                {"role": "system", "content": chat_system},
                *history_of((first_prompt, first_answer)),
            ],
        )
    expect_answered_by(answer, legal, targets, "the follow-up")

    inputs = decider.inputs()
    assert len(inputs) == 2 and first_prompt in inputs[-1], f"unexpected Decisions inputs: {inputs}"
    leaked = [
        text
        for text in (legal.marker, general.marker, chat_system)
        if any(text in sent for sent in inputs)
    ]
    assert not leaked, f"the Decisions API was sent system prompts: {leaked}"


# ---------------------------------------------------------------- access and lifecycle


def test_a_user_without_access_to_the_picked_model_gets_an_error_not_another_models_answer(
    make_user, upstream, make_target, make_scorer, make_router
):
    secret, general = make_target("secret", private=True), make_target("general")
    targets = [secret, general]
    scorer_id = make_scorer()
    pattern_router = make_router(
        [{"model_id": secret.id, "pattern": "payroll"}, {"model_id": general.id}]
    )
    structured_router = make_router(
        [{"model_id": secret.id, "condition": LEGAL}, {"model_id": general.id}],
        config=structured_config(scorer_id),
    )
    pattern_prompt = f"Show me the payroll numbers {uuid.uuid4().hex[:6]}"
    structured_prompt = f"Review my confidential contract {uuid.uuid4().hex[:6]}"
    queue_target_answers(upstream, pattern_prompt, targets)
    _queue_structured_scores(upstream, scorer_id, {LEGAL: 0.95})
    queue_target_answers(upstream, structured_prompt, targets)

    with make_user().client() as client:
        for router, prompt, kind in [
            (pattern_router, pattern_prompt, "pattern"),
            (structured_router, structured_prompt, "Structured Outputs condition"),
        ]:
            told = send_outcome(client, router, prompt)
            assert told, f"a user without access to the {kind}-picked model got no error"
            assert secret.answer not in told and general.answer not in told, (
                f"the user was answered on {kind} route: {told}"
            )

    reached = [body for body in upstream.chat_requests() if secret.was_sent(body)]
    assert not reached, "the model the user may not use was sent the message"
    assert not any(general.was_sent(body) for body in upstream.chat_requests()), (
        "the message went to the default model in place of the one the rule picked"
    )
    assert len(_scorer_requests(upstream, scorer_id)) == 1


def test_saving_a_router_that_routes_to_a_router_is_refused(admin, preserve, make_router):
    preserve(ROUTER_MODELS_CONFIG)
    existing = make_router(default_routes(MOCK_MODEL_ID))
    with admin.client() as client:
        before = client.get(ROUTER_MODELS_CONFIG[0]).json()["ROUTER_MODELS"]
        for routes, what in [
            (default_routes(existing), "another router model"),
            (default_routes("self-router"), "itself"),
        ]:
            router = {
                "id": "self-router",
                "name": "Self Router",
                "meta": {"routes": routes, "strategy": "first"},
            }
            saved = client.post(ROUTER_MODELS_CONFIG[1], json={"ROUTER_MODELS": [*before, router]})
            assert saved.status_code == 400, f"a router routing to {what} was saved: {saved.text}"
            assert "router" in saved.json().get("detail", "").lower(), (
                f"the refusal does not say why: {saved.text}"
            )
        after = client.get(ROUTER_MODELS_CONFIG[0]).json()["ROUTER_MODELS"]
    assert after == before


@pytest.mark.parametrize(
    "route, decisions, reason",
    [
        ({"pattern": "([unclosed"}, None, "pattern"),
        ({"condition": LEGAL}, {"threshold": 1.5}, "threshold"),
        ({"condition": LEGAL}, {"threshold": -0.1}, "threshold"),
        (
            {"condition": LEGAL},
            {"engine": "invalid_engine", "model_id": MOCK_MODEL_ID},
            "engine",
        ),
        (
            {"condition": LEGAL},
            {"engine": "structured_outputs", "model_id": ""},
            "model",
        ),
        (
            {"condition": LEGAL},
            {"engine": "structured_outputs", "model_id": "   "},
            "model",
        ),
        (
            {"condition": LEGAL},
            {"engine": "structured_outputs", "model_id": MOCK_MODEL_ID, "threshold": 1.5},
            "threshold",
        ),
        (
            {"condition": LEGAL},
            {"engine": "structured_outputs", "model_id": MOCK_MODEL_ID, "threshold": -0.1},
            "threshold",
        ),
    ],
    ids=[
        "invalid regex",
        "threshold above one",
        "negative threshold",
        "invalid engine",
        "structured outputs without model",
        "structured outputs blank model",
        "structured outputs threshold above one",
        "structured outputs negative threshold",
    ],
)
def test_saving_a_rule_the_router_cannot_use_is_refused_with_the_reason(
    route, decisions, reason, admin, preserve
):
    preserve(ROUTER_MODELS_CONFIG)
    if decisions and "engine" in decisions:
        config = {"decisions": decisions}
    elif decisions:
        config = {
            "decisions": {
                "api_base_url": "http://127.0.0.1:9/v1",
                "model": DECIDER_MODEL,
                **decisions,
            }
        }
    else:
        config = {}
    router = {
        "id": f"router-{uuid.uuid4().hex[:8]}",
        "name": "Broken Router",
        "meta": {"routes": [{"model_id": MOCK_MODEL_ID, **route}, {"model_id": MOCK_MODEL_ID}]},
        "config": config,
    }
    with admin.client() as client:
        before = client.get(ROUTER_MODELS_CONFIG[0]).json()["ROUTER_MODELS"]
        saved = client.post(ROUTER_MODELS_CONFIG[1], json={"ROUTER_MODELS": [*before, router]})
        after = client.get(ROUTER_MODELS_CONFIG[0]).json()["ROUTER_MODELS"]
    assert 400 <= saved.status_code < 500, f"the broken rule was saved: {saved.text}"
    assert reason in saved.text.lower(), f"the refusal does not name the {reason}: {saved.text}"
    assert after == before


def test_a_message_matching_nothing_on_a_router_without_defaults_fails_with_an_error(
    make_user, upstream, make_target, make_router
):
    code = make_target("code")
    router = make_router([{"model_id": code.id, "pattern": "```"}])
    prompt = f"Hello there {uuid.uuid4().hex[:6]}"
    queue_target_answers(upstream, prompt, [code])

    with make_user().client() as client:
        told = send_outcome(client, router, prompt)

    assert told, "a message no rule matched got no error"
    assert code.answer not in told
    assert not any(reply.answering(prompt)(body) for body in upstream.chat_requests())


def _listed(client: httpx.Client, model_id: str) -> bool:
    models = client.get("/api/models")
    assert models.status_code == 200, models.text
    return any(model["id"] == model_id for model in models.json()["data"])


def test_a_router_switched_off_refuses_messages_until_switched_back_on(
    admin, make_user, upstream, make_target, make_router
):
    general = make_target("general")
    router = make_router(default_routes(general.id))
    member = make_user()

    def toggle() -> None:
        with admin.client() as client:
            toggled = client.post("/api/v1/models/model/toggle", params={"id": router})
            assert toggled.status_code == 200, toggled.text

    toggle()
    with member.client() as client:
        assert not _listed(client, router), "a router switched off is still offered"
        told = send_outcome(client, router, f"Hello {uuid.uuid4().hex[:6]}")
        assert told, "a router switched off still answered"

    toggle()
    with member.client() as client:
        assert _listed(client, router), "a router switched back on is not offered"
        _, answer = route_through(
            client, upstream, router, f"Hello {uuid.uuid4().hex[:6]}", [general]
        )
    expect_answered_by(answer, general, [general], "the router switched back on")


def test_a_deleted_routers_chat_still_opens_and_a_new_message_there_gets_an_error(
    admin, make_user, upstream, make_target, make_router
):
    general = make_target("general")
    router = make_router(default_routes(general.id))
    member = make_user()
    prompt = f"Remember this {uuid.uuid4().hex[:6]}"

    with member.client() as client:
        turn, answer = route_through(client, upstream, router, prompt, [general])
        expect_answered_by(answer, general, [general], "before the router was deleted")

    with admin.client() as client:
        current = client.get(ROUTER_MODELS_CONFIG[0]).json()["ROUTER_MODELS"]
        kept = [model for model in current if model["id"] != router]
        deleted = client.post(ROUTER_MODELS_CONFIG[1], json={"ROUTER_MODELS": kept})
        assert deleted.status_code == 200, deleted.text

    with member.client() as client:
        assert not _listed(client, router), "a deleted router is still offered"
        stored = client.get(f"/api/v1/chats/{turn.chat_id}")
        assert stored.status_code == 200, (
            f"the deleted router's chat no longer opens: {stored.text}"
        )
        messages = stored.json()["chat"]["history"]["messages"]
        assert messages[turn.assistant_message_id].get("content") == general.answer
        told = send_outcome(
            client,
            router,
            f"Still there? {uuid.uuid4().hex[:6]}",
            chat_id=turn.chat_id,
            parent_id=turn.assistant_message_id,
            history=history_of((prompt, answer)),
        )
    assert "not found" in told.lower(), (
        f"a new message to a deleted router did not say so: {told!r}"
    )


@pytest.mark.slow
def test_a_router_from_router_models_routes_like_one_saved_in_the_panel(instance_with):
    tag = uuid.uuid4().hex[:6]
    code_id, general_id = f"env-code-{tag}", f"env-general-{tag}"
    router = {
        "id": f"env-router-{tag}",
        "name": f"Env Router {tag}",
        "meta": {
            "routes": [{"model_id": code_id, "pattern": "```"}, {"model_id": general_id}],
            "strategy": "first",
        },
    }
    booted = instance_with({"ROUTER_MODELS": json.dumps([router])})
    admin = admin_of(booted)
    with admin.client() as client:
        code = create_target(client, "env code", model_id=code_id)
        general = create_target(client, "env general", model_id=general_id)

        saved = client.get(ROUTER_MODELS_CONFIG[0]).json()["ROUTER_MODELS"]
        assert router["id"] in [model["id"] for model in saved], (
            f"ROUTER_MODELS was not loaded: {saved}"
        )
        client.get("/api/models", params={"refresh": True}).raise_for_status()
        assert _listed(client, router["id"]), "the router from ROUTER_MODELS is not offered"

        targets = [code, general]
        _, answer = route_through(client, booted.upstream, router["id"], f"```x``` {tag}", targets)
        expect_answered_by(answer, code, targets, "a code block, from ROUTER_MODELS")
        _, answer = route_through(client, booted.upstream, router["id"], f"Hi {tag}", targets)
    expect_answered_by(answer, general, targets, "nothing matched, from ROUTER_MODELS")


# ---------------------------------------------------------------- what the picked model brings

MODELS_CONFIG = ("/api/v1/configs/models", "/api/v1/configs/models")
TIDE_TOOL = '''
class Tools:
    async def get_tide(self, harbour: str) -> str:
        """
        Today's high tide at a harbour.

        :param harbour: The harbour.
        """
        return f"High tide in {harbour} at 14:05"
'''
# what the chat page sends for a model with no tools, filters or chat controls of its own
NOTHING_PICKED = {
    "tool_ids": [],
    "params": {"model_controls": {}},
    "features": {
        "voice": False,
        "image_generation": False,
        "video_generation": False,
        "code_interpreter": False,
        "web_search": False,
    },
}


def marking_filter(mark: str, toggle: bool) -> str:
    """A filter that marks the question, each streamed piece and the stored reply with `mark`."""
    toggle_line = "self.toggle = True" if toggle else "pass"
    return f"""
class Filter:
    def __init__(self):
        {toggle_line}

    async def inlet(self, body):
        body["messages"][-1]["content"] += " [{mark} inlet]"
        return body

    async def stream(self, event):
        for choice in event.get("choices", []):
            if choice.get("delta", {{}}).get("content"):
                choice["delta"]["content"] += " [{mark} stream]"
        return event

    async def outlet(self, body):
        body["messages"][-1]["content"] += " [{mark} outlet]"
        return body
"""


def send_tide_question(
    client: httpx.Client, upstream, model_id: str, target: Target, prompt: str, **send
) -> tuple[ChatTurn, str]:
    """`target` looks the tide up with its tool, then answers; returns the turn and the harbour."""
    harbour = f"Harbour {uuid.uuid4().hex[:6]}"
    asked = reply.answering(prompt)

    def asked_of_target(body: dict) -> bool:
        return target.was_sent(body) and asked(body)

    upstream.queue(
        reply.tool_call("get_tide", {"harbour": harbour}, match=asked_of_target),
        reply.text(target.answer, match=asked_of_target),
    )
    return send_message(client, prompt, model=model_id, **send), harbour


def ask_about_the_tide(
    client: httpx.Client, upstream, model_id: str, target: Target, prompt: str, **send
) -> tuple[ChatTurn, dict]:
    """`target` looks the tide up with its tool, then answers; only `target` is scripted."""
    turn, _ = send_tide_question(client, upstream, model_id, target, prompt, **send)
    return turn, wait_for_reply(client, turn)


def stored_content(client: httpx.Client, turn: ChatTurn, marks: list[str]) -> str:
    """The stored reply once it carries every mark, or as it stands after ten seconds."""
    deadline = time.monotonic() + 10
    while True:
        stored = client.get(f"/api/v1/chats/{turn.chat_id}")
        stored.raise_for_status()
        message = stored.json()["chat"]["history"]["messages"][turn.assistant_message_id]
        content = str(message.get("content"))
        if all(mark in content for mark in marks) or time.monotonic() > deadline:
            return content
        time.sleep(0.2)


def expect_the_targets_own_setup(
    client: httpx.Client, upstream, turn: ChatTurn, answer: dict, prompt: str, target: Target, how
) -> None:
    """What a message to `target` gets when it is picked in the chat, read where a user sees it."""
    sent = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
    assert sent, f"{how}: the provider never got the message"
    assert all(target.was_sent(body) for body in sent), (
        f"{how}: a request for the message did not go to {target.name}"
    )
    first = sent[0]
    offered = sorted(tool["function"]["name"] for tool in first.get("tools") or [])
    assert "get_tide" in offered, (
        f"{how}: the tool bound to {target.name} was not offered to the provider as a native "
        f"tool (#36297), offered {offered}"
    )
    assert first.get("temperature") == 0.3, (
        f"{how}: the provider got temperature {first.get('temperature')}, not the 0.3 of "
        f"{target.name} over the 0.9 of Model Defaults (#36297)"
    )
    questions = [message for message in first["messages"] if message["role"] == "user"]
    question = str(questions[-1]["content"])
    for mark in ("[toggled inlet]", "[always inlet]"):
        assert mark in question, (
            f"{how}: the filter behind {mark} did not run on the question (#36297): {question!r}"
        )
    tool_results = [
        str(message.get("content")) for message in sent[-1]["messages"] if message["role"] == "tool"
    ]
    assert any("High tide in Harbour" in result for result in tool_results), (
        f"{how}: the tool's answer never reached the model (#36297): {tool_results}"
    )
    marks = ["[toggled stream]", "[toggled outlet]", "[always stream]", "[always outlet]"]
    content = stored_content(client, turn, marks)
    assert target.answer in content, f"{how}: the reply is not the model's answer: {content!r}"
    missing = [mark for mark in marks if mark not in content]
    assert not missing, (
        f"{how}: the reply went without the filter stages {missing} (#36297): {content!r}"
    )
    assert not answer.get("error"), f"{how}: the reply carries an error: {answer.get('error')}"


def test_the_picked_model_answers_with_its_own_tools_filters_and_parameters(
    admin, make_user, preserve, upstream, make_target, make_router
):
    """Regression test for #36297, fixed by #36310."""
    preserve(MODELS_CONFIG)
    with admin.client() as client:
        current = client.get(MODELS_CONFIG[0])
        assert current.status_code == 200, current.text
        # Legacy here shows whether the picked model's own Native wins
        defaults = {"temperature": 0.9, "function_calling": "legacy"}
        saved = client.post(
            MODELS_CONFIG[1], json={**current.json(), "DEFAULT_MODEL_PARAMS": defaults}
        )
        assert saved.status_code == 200, saved.text
    tag = uuid.uuid4().hex[:6]

    with (
        python_tool(admin, TIDE_TOOL, name=f"Tides {tag}") as tool_id,
        installed_function(admin, marking_filter("toggled", toggle=True)) as toggled_id,
        installed_function(admin, marking_filter("always", toggle=False)) as always_id,
    ):
        tides = make_target(
            "tides",
            meta={
                "toolIds": [tool_id],
                "filterIds": [toggled_id, always_id],
                "defaultFilterIds": [toggled_id],
            },
            params={"temperature": 0.3, "function_calling": "native"},
        )
        router = make_router([{"model_id": tides.id}])
        with make_user().client() as client:
            models = client.get("/api/models", params={"refresh": True})
            assert models.status_code == 200, models.text
            listed = {model["id"]: model for model in models.json()["data"]}
            # the chat page turns on what the model list gives the picked model
            picked = listed[tides.id]["info"]["meta"]
            direct = {
                **NOTHING_PICKED,
                "tool_ids": picked.get("toolIds"),
                "filter_ids": picked.get("defaultFilterIds"),
            }
            assert direct["tool_ids"] == [tool_id], f"the model list lost its tool: {picked}"
            assert direct["filter_ids"] == [toggled_id], f"the model list lost its filter: {picked}"

            prompt = f"When is high tide today? {tag}"
            turn, answer = ask_about_the_tide(client, upstream, tides.id, tides, prompt, **direct)
            expect_the_targets_own_setup(
                client, upstream, turn, answer, prompt, tides, "picked directly"
            )

            prompt = f"When is high tide in the new chat? {tag}"
            first, answer = ask_about_the_tide(
                client, upstream, router, tides, prompt, **NOTHING_PICKED
            )
            expect_the_targets_own_setup(
                client, upstream, first, answer, prompt, tides, "routed in a new chat"
            )
            assert answer.get("selectedModelId") == tides.id, (
                f"the routed reply names {answer.get('selectedModelId')} as its model"
            )

            follow_up = f"And when is high tide later? {tag}"
            turn, answer = ask_about_the_tide(
                client,
                upstream,
                router,
                tides,
                follow_up,
                chat_id=first.chat_id,
                parent_id=first.assistant_message_id,
                history=history_of((prompt, answer)),
                **NOTHING_PICKED,
            )
            expect_the_targets_own_setup(
                client, upstream, turn, answer, follow_up, tides, "routed in a saved chat"
            )
            assert answer.get("selectedModelId") == tides.id, (
                f"the routed follow-up names {answer.get('selectedModelId')} as its model"
            )


CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
REJECTED = "Error: tool call rejected by user."
# the tide tool, noting each harbour it really looked up in `ledger`
LOGGED_TIDE_TOOL = '''
class Tools:
    async def get_tide(self, harbour: str) -> str:
        """
        Today's high tide at a harbour.

        :param harbour: The harbour.
        """
        with open({ledger!r}, "a") as ledger:
            ledger.write(harbour + "\\n")
        return f"High tide in {{harbour}} at 14:05"
'''


def set_tool_approval_mode(client: httpx.Client, model_id: str, mode: str) -> None:
    """Save `mode` as the tool permission mode in the model's own settings."""
    current = client.get("/api/v1/models/model", params={"id": model_id})
    assert current.status_code == 200, f"reading {model_id} failed: {current.text}"
    row = current.json()
    updated = client.post(
        "/api/v1/models/model/update",
        json={
            "id": model_id,
            "base_model_id": row.get("base_model_id"),
            "name": row["name"],
            "meta": row.get("meta") or {},
            "params": {**(row.get("params") or {}), "tool_approval_mode": mode},
            "access_grants": [],
        },
    )
    assert updated.status_code == 200, f"saving {mode} on {model_id} failed: {updated.text}"


def resolve_call(client: httpx.Client, turn: ChatTurn, action: str) -> httpx.Response:
    """Allow (`approve`) or Deny (`reject`) the reply's waiting tool call."""
    return client.post(
        f"/api/v1/chats/{turn.chat_id}/messages/{turn.assistant_message_id}/resolve",
        json={"call_id": "call_1", "action": action},
    )


def stored_reply(client: httpx.Client, turn: ChatTurn) -> dict:
    stored = client.get(f"/api/v1/chats/{turn.chat_id}")
    assert stored.status_code == 200, stored.text
    return stored.json()["chat"]["history"]["messages"][turn.assistant_message_id]


def call_statuses(client: httpx.Client, turn: ChatTurn) -> dict[str, str]:
    output = stored_reply(client, turn).get("output") or []
    return {
        item.get("call_id"): item.get("status")
        for item in output
        if item.get("type") == "function_call"
    }


def wait_until_waiting_for_approval(client: httpx.Client, turn: ChatTurn) -> None:
    deadline = time.monotonic() + 20
    seen: dict = {}
    while time.monotonic() < deadline:
        output = stored_reply(client, turn).get("output") or []
        calls = [item for item in output if item.get("type") == "function_call"]
        seen = {item.get("call_id"): item.get("status") for item in calls}
        if seen.get("call_1") == "pending":
            return
        # With Redis the live reply shows the call completed once its arguments are in, a
        # moment before it pauses for approval, so only a result proves the tool ran.
        results = [
            item.get("call_id") for item in output if item.get("type") == "function_call_output"
        ]
        if "call_1" in results:
            break
        time.sleep(0.2)
    raise AssertionError(f"the routed tool call never waited for approval; calls stood at {seen}")


def waiting_in_chat_list(client: httpx.Client, chat_id: str) -> bool:
    listed = client.get("/api/v1/chats/")
    assert listed.status_code == 200, listed.text
    [entry] = [chat for chat in listed.json() if chat["id"] == chat_id]
    return entry["pending_approval"]


def tide_tool_results(upstream, prompt: str) -> list[str]:
    final = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)][-1]
    return [str(entry["content"]) for entry in reply.conversation(final) if entry["role"] == "tool"]


def test_a_routed_tool_call_waits_for_approval_when_the_router_asks_and_the_picked_model_would_not(
    admin, make_user, preserve, upstream, make_target, make_router, tmp_path
):
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0])
        assert current.status_code == 200, current.text
        # with Auto off, a chat that sets no mode of its own runs its calls with Full access
        saved = client.post(
            CHAT_CONFIG[1],
            json={
                **current.json(),
                "ENABLE_TOOL_PERMISSIONS": True,
                "ENABLE_TOOL_PERMISSIONS_AUTO": False,
            },
        )
        assert saved.status_code == 200, saved.text
    ledger = tmp_path / "tides.txt"
    ledger.touch()
    tag = uuid.uuid4().hex[:6]

    source = LOGGED_TIDE_TOOL.format(ledger=str(ledger))
    with python_tool(admin, source, name=f"Tides {tag}") as tool_id:
        tides = make_target(
            "tides",
            meta={"toolIds": [tool_id]},
            params={"function_calling": "native", "tool_approval_mode": "full"},
        )
        router = make_router([{"model_id": tides.id}])
        with admin.client() as client:
            set_tool_approval_mode(client, router, "ask")

        with make_user().client() as client:
            prompt = f"When is high tide today? {tag}"
            turn, harbour = send_tide_question(
                client, upstream, router, tides, prompt, **NOTHING_PICKED
            )
            wait_until_waiting_for_approval(client, turn)
            sent = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
            assert len(sent) == 1 and tides.was_sent(sent[0]), (
                f"the reply did not stop at {tides.name}'s tool call to wait for approval: "
                f"{len(sent)} provider requests"
            )
            assert ledger.read_text() == "", (
                f"the tool ran before the user allowed it, under {tides.name}'s Full access "
                f"instead of the router's Ask for approval: {ledger.read_text()!r}"
            )
            assert waiting_in_chat_list(client, turn.chat_id), (
                "the chat list does not show the routed reply waiting for approval"
            )

            allowed = resolve_call(client, turn, "approve")
            assert allowed.status_code == 200, f"Allow was refused: {allowed.text}"
            answer = wait_for_reply(client, turn)
            assert ledger.read_text().splitlines() == [harbour], (
                f"the allowed tool did not run exactly once: {ledger.read_text()!r}"
            )
            final = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
            assert tides.was_sent(final[-1]), (
                f"the reply did not go back to {tides.name} after Allow"
            )
            results = tide_tool_results(upstream, prompt)
            assert results == [f"High tide in {harbour} at 14:05"], (
                f"the tool's answer did not reach {tides.name}: {results}"
            )
            assert tides.answer in str(answer.get("content")), (
                f"the allowed reply is not {tides.name}'s answer: {answer.get('content')!r}"
            )
            assert answer.get("selectedModelId") == tides.id, (
                f"the allowed reply names {answer.get('selectedModelId')} as its model"
            )
            assert not answer.get("error"), f"the allowed reply carries an error: {answer}"
            allowed_statuses = call_statuses(client, turn)
            assert allowed_statuses == {"call_1": "completed"}, (
                f"the reply does not mark the allowed call as done: {allowed_statuses}"
            )
            assert not waiting_in_chat_list(client, turn.chat_id), (
                "the chat still shows as waiting after Allow"
            )

            prompt = f"When is high tide tonight? {tag}"
            turn, harbour = send_tide_question(
                client, upstream, router, tides, prompt, **NOTHING_PICKED
            )
            wait_until_waiting_for_approval(client, turn)
            denied = resolve_call(client, turn, "reject")
            assert denied.status_code == 200, f"Deny was refused: {denied.text}"
            answer = wait_for_reply(client, turn)
            denied_statuses = call_statuses(client, turn)
            still_waiting = waiting_in_chat_list(client, turn.chat_id)

    assert harbour not in ledger.read_text(), f"a denied tool ran: {ledger.read_text()!r}"
    results = tide_tool_results(upstream, prompt)
    assert results == [REJECTED], f"{tides.name} was not told the call was denied: {results}"
    assert tides.answer in str(answer.get("content")), (
        f"the reply after Deny is not {tides.name}'s answer: {answer.get('content')!r}"
    )
    assert "High tide in" not in json.dumps(answer), f"the denied tool's answer shows: {answer}"
    assert not answer.get("error"), f"the reply after Deny carries an error: {answer}"
    assert denied_statuses == {"call_1": "rejected"}, (
        f"the reply does not mark the call as denied: {denied_statuses}"
    )
    assert not still_waiting, "the chat still shows as waiting after Deny"


# ---------------------------------------------------------------- structured outputs


def structured_config(
    model_id: str,
    threshold: float = 0.5,
    prompt: str = "",
    base_url: str | None = None,
) -> dict:
    """The router model's `config` using Structured Outputs on `model_id`."""
    decisions: dict = {
        "engine": "structured_outputs",
        "model_id": model_id,
        "threshold": threshold,
        "prompt": prompt,
    }
    if base_url is not None:
        decisions["api_base_url"] = base_url
    return {"decisions": decisions}


def _scorer_requests(upstream, scorer_id: str) -> list[dict]:
    return [body for body in upstream.chat_requests() if body.get("model") == scorer_id]


def _schema_property_names(request_body: dict) -> list[str]:
    schema = request_body["response_format"]["json_schema"]["schema"]
    return list(schema["properties"].keys())


def _scoring_payload(request_body: dict) -> dict:
    users = [msg for msg in request_body.get("messages", []) if msg.get("role") == "user"]
    assert users, f"the Structured Outputs scoring request has no user message: {request_body}"
    return json.loads(users[-1]["content"])


def _queue_structured_scores(upstream, scorer_id: str, scores: dict[str, float]) -> None:
    """Queue one Structured Outputs scoring reply mapping each asked condition to its score."""

    def score_body(body: dict) -> str:
        payload = _scoring_payload(body)
        result = {}
        for question in payload["questions"]:
            asked = json.dumps(question)
            result[question["name"]] = next(
                (score for text, score in scores.items() if text in asked), 0.0
            )
        return json.dumps(result)

    upstream.queue(reply.text(score_body, match=lambda body: body.get("model") == scorer_id))


def _stored_router(client: httpx.Client, router_id: str) -> dict:
    saved = client.get(ROUTER_MODELS_CONFIG[0])
    assert saved.status_code == 200, saved.text
    matches = [model for model in saved.json()["ROUTER_MODELS"] if model["id"] == router_id]
    assert len(matches) == 1, f"expected router {router_id} in saved config, got {matches}"
    return matches[0]


def test_structured_outputs_scores_conditions_with_a_strict_schema_and_routes_to_the_winner(
    admin, make_user, upstream, decider, make_target, make_scorer, make_router
):
    legal, medical, general = make_target("legal"), make_target("medical"), make_target("general")
    targets = [legal, medical, general]
    scorer_id = make_scorer()
    # Keep a stale Decisions API URL in config, as happens when switching engines in the panel.
    router = make_router(
        [
            {"model_id": legal.id, "condition": LEGAL},
            {"model_id": medical.id, "condition": MEDICAL},
            {"model_id": general.id},
        ],
        config=structured_config(scorer_id, threshold=0.5, base_url=decider.base_url),
    )
    with admin.client() as client:
        stored_decisions = _stored_router(client, router)["config"]["decisions"]
    assert stored_decisions["engine"] == "structured_outputs", stored_decisions
    assert stored_decisions["model_id"] == scorer_id, stored_decisions
    assert stored_decisions["threshold"] == 0.5, stored_decisions

    tag = uuid.uuid4().hex[:6]
    first_prompt = f"My doctor and my landlord both wrote {tag}"

    with make_user().client() as client:
        _queue_structured_scores(upstream, scorer_id, {LEGAL: 0.6, MEDICAL: 0.9})
        _, answer = route_through(client, upstream, router, first_prompt, targets)
        expect_answered_by(answer, medical, targets, "the medical condition scored highest")

        assert decider.requests() == [], (
            "Structured Outputs called the Decisions API instead of the configured model"
        )
        [scoring_request] = _scorer_requests(upstream, scorer_id)
        assert scoring_request.get("stream") is False, (
            f"the Structured Outputs scoring call streamed: {scoring_request}"
        )
        response_format = scoring_request.get("response_format") or {}
        assert response_format.get("type") == "json_schema", (
            f"the scoring request did not ask for a JSON schema: {response_format}"
        )
        json_schema = response_format.get("json_schema") or {}
        assert json_schema.get("strict") is True, (
            f"the Structured Outputs schema is not strict: {json_schema}"
        )
        schema = json_schema.get("schema") or {}
        assert schema.get("type") == "object" and schema.get("additionalProperties") is False, (
            f"unexpected Structured Outputs schema object constraints: {schema}"
        )
        properties = schema.get("properties") or {}
        assert len(properties) == 2 and all(
            spec == {"type": "number"} for spec in properties.values()
        ), f"the schema does not declare one numeric property per condition: {properties}"
        assert set(schema.get("required") or []) == set(properties), (
            f"the schema does not require every condition property: {schema}"
        )

        payload = _scoring_payload(scoring_request)
        assert first_prompt in str(payload.get("input")), (
            f"the scoring input omitted the user's message: {payload}"
        )
        questions = payload.get("questions") or []
        assert {question["name"] for question in questions} == set(properties), (
            f"the question names do not match the schema properties: {questions} vs {properties}"
        )
        asked_conditions = [
            condition
            for question in questions
            for condition in (LEGAL, MEDICAL)
            if condition in json.dumps(question)
        ]
        assert sorted(asked_conditions) == sorted([LEGAL, MEDICAL]), (
            f"not every condition was sent to the scoring model: {questions}"
        )

        # Boundary: equal to threshold wins.
        _queue_structured_scores(upstream, scorer_id, {LEGAL: 0.5, MEDICAL: 0.2})
        _, answer = route_through(
            client, upstream, router, f"Is this clause enforceable? {tag}", targets
        )
        expect_answered_by(answer, legal, targets, "the legal condition scored exactly 0.5")

        # Below threshold falls back to default.
        _queue_structured_scores(upstream, scorer_id, {LEGAL: 0.49, MEDICAL: 0.2})
        _, answer = route_through(client, upstream, router, f"Tell me a short joke {tag}", targets)
        expect_answered_by(answer, general, targets, "no condition reached the 0.5 threshold")

        # Tie above threshold picks the condition listed higher.
        _queue_structured_scores(upstream, scorer_id, {LEGAL: 0.8, MEDICAL: 0.8})
        _, answer = route_through(
            client, upstream, router, f"Medical malpractice contract {tag}", targets
        )
        expect_answered_by(answer, legal, targets, "tied conditions pick the higher-listed route")

    assert decider.requests() == []
    assert len(_scorer_requests(upstream, scorer_id)) == 4, (
        "Structured Outputs did not score once per message"
    )


STRUCTURED_BROKEN_ANSWERS: dict[str, Callable[[str], reply.Reply]] = {
    "server error": lambda scorer_id: reply.error(
        500, "overloaded", match=lambda body: body.get("model") == scorer_id
    ),
    "rejected key": lambda scorer_id: reply.error(
        401, "invalid api key", match=lambda body: body.get("model") == scorer_id
    ),
    "not json": lambda scorer_id: reply.text(
        "the route is legal", match=lambda body: body.get("model") == scorer_id
    ),
    "json array": lambda scorer_id: reply.text(
        "[0.9, 0.1]", match=lambda body: body.get("model") == scorer_id
    ),
    "empty object": lambda scorer_id: reply.text(
        "{}", match=lambda body: body.get("model") == scorer_id
    ),
    "unknown route": lambda scorer_id: reply.text(
        json.dumps({"a-route-nobody-asked": 0.99}),
        match=lambda body: body.get("model") == scorer_id,
    ),
    "missing a route": lambda scorer_id: reply.text(
        lambda body: json.dumps({_schema_property_names(body)[0]: 0.99}),
        match=lambda body: body.get("model") == scorer_id,
    ),
    "probability above one": lambda scorer_id: reply.text(
        lambda body: json.dumps({name: 1.7 for name in _schema_property_names(body)}),
        match=lambda body: body.get("model") == scorer_id,
    ),
    "negative probability": lambda scorer_id: reply.text(
        lambda body: json.dumps({name: -0.5 for name in _schema_property_names(body)}),
        match=lambda body: body.get("model") == scorer_id,
    ),
    "boolean probability": lambda scorer_id: reply.text(
        lambda body: json.dumps({name: True for name in _schema_property_names(body)}),
        match=lambda body: body.get("model") == scorer_id,
    ),
    "non-numeric probability": lambda scorer_id: reply.text(
        lambda body: json.dumps({name: "high" for name in _schema_property_names(body)}),
        match=lambda body: body.get("model") == scorer_id,
    ),
}


@pytest.mark.parametrize(
    "failure", [*STRUCTURED_BROKEN_ANSWERS, "unknown scoring model", "router as scoring model"]
)
def test_a_failing_structured_outputs_model_hands_the_message_to_the_default_model(
    failure, make_user, upstream, decider, make_target, make_scorer, make_router
):
    legal, medical, general = make_target("legal"), make_target("medical"), make_target("general")
    targets = [legal, medical, general]
    router_id = f"router-{uuid.uuid4().hex[:8]}"
    if failure == "unknown scoring model":
        scorer_id = f"missing-scorer-{uuid.uuid4().hex[:8]}"
    elif failure == "router as scoring model":
        scorer_id = router_id
    else:
        scorer_id = make_scorer()
        upstream.queue(STRUCTURED_BROKEN_ANSWERS[failure](scorer_id))

    router = make_router(
        [
            {"model_id": legal.id, "condition": LEGAL},
            {"model_id": medical.id, "condition": MEDICAL},
            {"model_id": general.id},
        ],
        config=structured_config(scorer_id),
        router_id=router_id,
    )

    with make_user().client() as client:
        _, answer = route_through(
            client, upstream, router, f"Is my contract valid? {uuid.uuid4().hex[:6]}", targets
        )
    expect_answered_by(answer, general, targets, f"Structured Outputs failed ({failure})")
    assert decider.requests() == []
    expected_calls = 0 if failure in ("unknown scoring model", "router as scoring model") else 1
    assert len(_scorer_requests(upstream, scorer_id)) == expected_calls


def test_a_pattern_match_bypasses_structured_outputs_scoring(
    admin, make_user, upstream, decider, make_target, make_scorer, make_router
):
    code, legal, general = make_target("code"), make_target("legal"), make_target("general")
    targets = [code, legal, general]
    scorer_id = make_scorer()
    router = make_router(
        [
            {"model_id": code.id, "pattern": CODE_PATTERN},
            {"model_id": legal.id, "condition": LEGAL},
            {"model_id": general.id},
        ],
        config=structured_config(scorer_id),
    )
    with admin.client() as client:
        stored_decisions = _stored_router(client, router)["config"]["decisions"]
    assert stored_decisions["engine"] == "structured_outputs"
    assert stored_decisions["model_id"] == scorer_id

    tag = uuid.uuid4().hex[:6]
    with make_user().client() as client:
        _, answer = route_through(
            client, upstream, router, f"Why does DEF parse(text): fail on contracts? {tag}", targets
        )
        expect_answered_by(answer, code, targets, "a message matching the pattern")
        assert _scorer_requests(upstream, scorer_id) == [], (
            "a pattern match still called the Structured Outputs scoring model"
        )
        assert decider.requests() == []
        assert len(upstream.chat_requests()) == 1, (
            f"a pattern match made extra model calls: {len(upstream.chat_requests())}"
        )

        _queue_structured_scores(upstream, scorer_id, {LEGAL: 0.95})
        _, answer = route_through(
            client, upstream, router, f"Can I leave this contract early? {tag}", targets
        )
    expect_answered_by(answer, legal, targets, "a message only the condition matches")
    assert len(_scorer_requests(upstream, scorer_id)) == 1
    assert decider.requests() == []


def test_structured_outputs_multi_turn_routes_cleanly_without_leaking_routing_prompts(
    admin, make_user, upstream, make_target, make_scorer, make_router
):
    legal, medical, general = make_target("legal"), make_target("medical"), make_target("general")
    targets = [legal, medical, general]
    scorer_id = make_scorer()
    routes = [
        {"model_id": legal.id, "condition": LEGAL},
        {"model_id": medical.id, "condition": MEDICAL},
        {"model_id": general.id},
    ]
    router = make_router(routes, config=structured_config(scorer_id, threshold=0.5))
    custom_prompt = "Route this: {{prompt}}"
    custom_router = make_router(
        routes, config=structured_config(scorer_id, threshold=0.5, prompt=custom_prompt)
    )
    with admin.client() as client:
        assert _stored_router(client, custom_router)["config"]["decisions"]["prompt"] == (
            custom_prompt
        )

    tag = uuid.uuid4().hex[:6]
    chat_system = f"The user's own system prompt {tag}."
    turn1_prompt = f"Can my landlord keep the deposit? {tag}"
    turn2_prompt = f"My doctor also advised rest for a week {tag}"
    turn3_prompt = f"What is a good name for a dog? {tag}"

    with make_user().client() as client:
        _queue_structured_scores(upstream, scorer_id, {LEGAL: 0.9, MEDICAL: 0.1})
        first, first_answer = route_through(
            client,
            upstream,
            router,
            turn1_prompt,
            targets,
            history=[{"role": "system", "content": chat_system}],
        )
        expect_answered_by(first_answer, legal, targets, "turn 1 matched legal")

        _queue_structured_scores(upstream, scorer_id, {LEGAL: 0.1, MEDICAL: 0.9})
        second, second_answer = route_through(
            client,
            upstream,
            router,
            turn2_prompt,
            targets,
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
            history=[
                {"role": "system", "content": chat_system},
                *history_of((turn1_prompt, first_answer)),
            ],
        )
        expect_answered_by(second_answer, medical, targets, "turn 2 switched to medical")

        _queue_structured_scores(upstream, scorer_id, {LEGAL: 0.1, MEDICAL: 0.1})
        _, third_answer = route_through(
            client,
            upstream,
            router,
            turn3_prompt,
            targets,
            chat_id=second.chat_id,
            parent_id=second.assistant_message_id,
            history=[
                {"role": "system", "content": chat_system},
                *history_of((turn1_prompt, first_answer), (turn2_prompt, second_answer)),
            ],
        )
        expect_answered_by(third_answer, general, targets, "turn 3 fell back to default")

        scorer_reqs = _scorer_requests(upstream, scorer_id)
        assert len(scorer_reqs) == 3, f"expected 3 scoring calls, got {len(scorer_reqs)}"
        turn2_input = str(_scoring_payload(scorer_reqs[1])["input"])
        turn3_input = str(_scoring_payload(scorer_reqs[2])["input"])
        assert turn1_prompt in turn2_input and turn2_prompt in turn2_input, (
            f"turn 2 scoring did not receive recent history: {turn2_input!r}"
        )
        assert turn2_prompt in turn3_input and turn3_prompt in turn3_input, (
            f"turn 3 scoring did not receive recent history: {turn3_input!r}"
        )

        leaked_system = [
            text
            for text in (legal.marker, medical.marker, general.marker, chat_system)
            if any(text in json.dumps(req.get("messages", [])) for req in scorer_reqs)
        ]
        assert not leaked_system, (
            f"the Structured Outputs scorer received system prompts: {leaked_system}"
        )

        schema_keys = _schema_property_names(scorer_reqs[0])
        target_reqs = [body for body in upstream.chat_requests() if body.get("model") != scorer_id]
        assert len(target_reqs) == 3, f"expected 3 target model calls, got {len(target_reqs)}"
        routing_markers = (
            "estimate the probability",
            "Return only JSON",
            LEGAL,
            MEDICAL,
            *schema_keys,
        )
        for index, req in enumerate(target_reqs, start=1):
            assert "response_format" not in req, (
                f"turn {index} target model received the routing response_format: {req}"
            )
            serialized = json.dumps(req.get("messages", []))
            leaked_routing = [marker for marker in routing_markers if marker in serialized]
            assert not leaked_routing, (
                f"turn {index} target model received routing prompt data: {leaked_routing}"
            )

        turn3_convo = [
            (msg["role"], msg["content"])
            for msg in target_reqs[2].get("messages", [])
            if msg.get("role") in ("user", "assistant")
        ]
        assert turn3_convo == [
            ("user", turn1_prompt),
            ("assistant", first_answer["content"]),
            ("user", turn2_prompt),
            ("assistant", second_answer["content"]),
            ("user", turn3_prompt),
        ], f"turn 3 target conversation was altered: {turn3_convo}"

        # Custom prompt modifiers apply to Structured Outputs input the same way.
        custom_turn1 = f"first-custom-{tag}"
        custom_turn2 = f"second-custom-{tag}"
        _queue_structured_scores(upstream, scorer_id, {LEGAL: 0.9, MEDICAL: 0.1})
        c1, c1_answer = route_through(client, upstream, custom_router, custom_turn1, targets)
        _queue_structured_scores(upstream, scorer_id, {LEGAL: 0.9, MEDICAL: 0.1})
        route_through(
            client,
            upstream,
            custom_router,
            custom_turn2,
            targets,
            chat_id=c1.chat_id,
            parent_id=c1.assistant_message_id,
            history=history_of((custom_turn1, c1_answer)),
        )

    custom_input = str(_scoring_payload(_scorer_requests(upstream, scorer_id)[-1])["input"])
    assert custom_input.strip() == f"Route this: {custom_turn2}", (
        f"a custom prompt without {{{{MESSAGES}}}} sent more than the new message: {custom_input!r}"
    )


# ---------------------------------------------------------------- stream filters


def logging_stream_filter(mark: str) -> str:
    """A stream filter that logs every event it is given and expects each to be a reply chunk."""
    return f"""
import json


class Filter:
    async def stream(self, event):
        print("STREAM-FILTER {mark} " + json.dumps(event))
        for choice in event["choices"]:
            if choice.get("delta", {{}}).get("content"):
                choice["delta"]["content"] += " [{mark}]"
        return event
"""


def events_the_filter_saw(log: str, mark: str) -> list[dict]:
    prefix = f"STREAM-FILTER {mark} "
    return [json.loads(line.split(prefix, 1)[1]) for line in log.splitlines() if prefix in line]


def streamed_text(response: httpx.Response) -> str:
    text = ""
    for line in response.text.splitlines():
        payload = line.removeprefix("data:").strip()
        if not line.startswith("data:") or payload == "[DONE]":
            continue
        for choice in json.loads(payload).get("choices") or []:
            text += (choice.get("delta") or {}).get("content") or ""
    return text


@pytest.mark.parametrize("client_kind", ["web client", "API client"])
def test_a_stream_filter_on_the_picked_model_sees_the_reply_but_never_the_routers_pick(
    admin, make_user, instance, upstream, make_target, make_router, client_kind
):
    """Since aa06146780 the router's pick event goes to the page without the stream filters."""
    mark = f"logged-{uuid.uuid4().hex[:6]}"
    with installed_function(admin, logging_stream_filter(mark)) as filter_id:
        harbour = make_target("harbour", meta={"filterIds": [filter_id]})
        router = make_router([{"model_id": harbour.id}])
        prompt = f"Where can I moor tonight? {mark}"
        offset = instance.log_size()
        with make_user().client() as client:
            if client_kind == "web client":
                turn, answer = route_through(client, upstream, router, prompt, [harbour])
                assert answer.get("selectedModelId") == harbour.id and not answer.get("error"), (
                    f"the routed reply names {answer.get('selectedModelId')} as its model "
                    f"(error {answer.get('error')})"
                )
                shown = stored_content(client, turn, [f"[{mark}]"])
            else:
                queue_target_answers(upstream, prompt, [harbour])
                streamed = client.post(
                    "/api/chat/completions",
                    json={
                        "model": router,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": True,
                    },
                )
                assert streamed.status_code == 200, streamed.text
                shown = streamed_text(streamed)
        seen = events_the_filter_saw(instance.log_since(offset), mark)

    assert harbour.answer in shown and f"[{mark}]" in shown, (
        f"the {client_kind} got {shown!r}, not the routed reply as the stream filter marked it"
    )
    assert any(event.get("choices") for event in seen), (
        f"the stream filter was never given a chunk of the routed reply: {seen}"
    )
    picks = [event for event in seen if "selected_model_id" in json.dumps(event)]
    assert not picks, (
        f"the stream filter was given the router's pick as if it were a reply chunk: {picks}"
    )
