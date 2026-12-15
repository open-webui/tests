"""Journey: the prompt suggestions on the new chat screen, narrowed by typing, model and language.

The new chat screen lists the instance's default prompt suggestions under Suggested. Typing into
the chat input narrows the list to the suggestions that match the text, and text that matches
none leaves no suggestion and no Suggested label. A suggestion with an empty title shows its
prompt with the word Prompt beneath and sends that prompt when pressed. A model with suggestions
of its own shows those in place of the defaults, and the defaults return once the plain model is
picked again. A browser in a language the admin gave suggestions of their own sees those.

Discriminates: passes on dev ebc6add67. On a build whose suggestions ignore the typed text both
narrowing tests fail, one that ignores the model's own suggestions fails the model test, one that
ignores the localized suggestions fails the language test and one that drops the Prompt label
fails the untitled test.

Since 0.14.0 a model with no suggestions of its own shows the Activity feed in place of the
defaults, with chats waiting for tool approval listed first and marked as such; clicking an item
opens its chat or resource, a model with its own suggestions keeps showing those, and the Activity
menu's Show, From and Sort by choices narrow or reorder the list and survive a reload.
Discriminates: passes on dev c4588285f for the Activity tests (the default-suggestion tests stay
red on c4588285f while open-webui#35809 leaks workspace edits into a regular user's feed).
"""

from __future__ import annotations

import re
import time
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.actors import Actor
from harness.backends import wait_until
from harness.chat import send_message
from harness.upstream import MOCK_MODEL_ID
from utils.chat_ui import chat_input, expect_reply

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

TIDES = {"title": ["Tide table", "for the harbour"], "content": "When is high tide today?"}
KNOTS = {"title": ["Knots", "for sailors"], "content": "Teach me to tie a bowline."}
UNTITLED = {"title": ["", ""], "content": "Describe the lighthouse at dusk."}
GERMAN = {"title": ["Gezeiten", "im Hafen"], "content": "Wann ist heute Hochwasser?"}


@pytest.fixture
def default_suggestions(admin):
    """`default_suggestions(suggestions, i18n)` saves the instance's defaults, restored after."""
    with admin.client() as client:
        before = client.get("/api/config").json()

    def save(suggestions: list[dict], i18n: dict | None = None) -> None:
        with admin.client() as client:
            saved = client.post(
                "/api/v1/configs/suggestions", json={"suggestions": suggestions, "i18n": i18n or {}}
            )
        saved.raise_for_status()

    yield save
    save(before["default_prompt_suggestions"], before.get("default_prompt_suggestions_i18n"))


def suggestions(page: Page, heading: str = "Suggested") -> Locator:
    return page.get_by_role("list", name=heading, exact=True).get_by_role("listitem")


def suggestion(page: Page, text: str, heading: str = "Suggested") -> Locator:
    return suggestions(page, heading=heading).filter(has_text=text)


def type_into_input(page: Page, text: str) -> None:
    expect(chat_input(page)).to_be_visible()
    chat_input(page).click()
    page.keyboard.type(text)


def test_typing_narrows_the_suggestions_to_the_matching_ones(
    page_for, make_user, default_suggestions
):
    default_suggestions([TIDES, KNOTS])
    page = page_for(make_user())
    expect(suggestion(page, "Tide table")).to_be_visible()
    expect(suggestion(page, "Knots")).to_be_visible()

    type_into_input(page, "bowline")

    expect(suggestion(page, "Knots")).to_be_visible()
    expect(suggestion(page, "Tide table")).to_have_count(0)


def test_text_that_matches_no_suggestion_leaves_none(page_for, make_user, default_suggestions):
    default_suggestions([TIDES, KNOTS])
    page = page_for(make_user())
    expect(page.get_by_text("Suggested", exact=True)).to_be_visible()
    expect(suggestions(page)).to_have_count(2)

    type_into_input(page, "zzzzqqqqxxxx")

    expect(suggestions(page)).to_have_count(0)
    expect(page.get_by_text("Suggested", exact=True)).to_have_count(0)


def test_a_suggestion_without_a_title_shows_and_sends_its_prompt(
    page_for, make_user, default_suggestions, upstream
):
    default_suggestions([UNTITLED])
    page = page_for(make_user())
    shown = suggestion(page, UNTITLED["content"])
    expect(shown).to_contain_text("Prompt")

    upstream.queue(reply.text("Golden light.", match=reply.answering(UNTITLED["content"])))
    shown.click()

    expect_reply(page, "Golden light.")
    sent = next(filter(reply.answering(UNTITLED["content"]), upstream.chat_requests()))
    assert reply.conversation(sent)[-1] == {
        "role": "user",
        "content": UNTITLED["content"],
    }


@pytest.fixture
def model_with_suggestions(admin, make_user):
    """A fresh user and a preset only they may read, with one suggestion of its own."""
    account = make_user()
    model_id = f"sailing-{uuid.uuid4().hex[:8]}"
    form = {
        "id": model_id,
        "base_model_id": MOCK_MODEL_ID,
        "name": model_id,
        "meta": {"suggestion_prompts": [KNOTS]},
        "params": {},
        "access_grants": [
            {"principal_type": "user", "principal_id": account.id, "permission": "read"}
        ],
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
        assert created.status_code == 200, created.text
    yield account, model_id
    with admin.client() as client:
        client.post("/api/v1/models/model/delete", json={"id": model_id})


def test_a_models_own_suggestions_replace_the_defaults(
    page_for, model_with_suggestions, default_suggestions
):
    default_suggestions([TIDES])
    account, model_id = model_with_suggestions
    page = page_for(account, path=f"/?model={model_id}")

    expect(page.get_by_role("button", name=f"Selected model: {model_id}")).to_be_visible()
    expect(suggestion(page, "Knots")).to_be_visible()
    expect(suggestion(page, "Tide table")).to_have_count(0)

    page.goto(f"/?model={MOCK_MODEL_ID}")
    expect(
        page.get_by_role("button", name=re.compile(f"Selected model: {MOCK_MODEL_ID}"))
    ).to_be_visible()
    expect(suggestion(page, "Tide table")).to_be_visible()
    expect(suggestion(page, "Knots")).to_have_count(0)


def test_a_browser_in_another_language_sees_the_suggestions_for_it(
    page_for, make_user, default_suggestions
):
    default_suggestions([TIDES], {"de-DE": {"suggestion_prompts": [GERMAN]}})

    german = page_for(make_user(), locale="de-DE")
    expect(suggestion(german, "Gezeiten", heading="Vorgeschlagen")).to_be_visible()
    expect(suggestion(german, "Tide table", heading="Vorgeschlagen")).to_have_count(0)

    english = page_for(make_user(), locale="en-US")
    expect(suggestion(english, "Tide table")).to_be_visible()
    expect(suggestion(english, "Gezeiten")).to_have_count(0)


CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
APPROVAL_WAIT = 20.0
RECENT_CHATS = 5


@pytest.fixture
def tool_approval_on(admin, preserve) -> None:
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        saved = client.post(CHAT_CONFIG[1], json={**current, "ENABLE_TOOL_PERMISSIONS": True})
    assert saved.status_code == 200, saved.text


def _past_chats(owner: Actor, count: int) -> list[str]:
    """`count` completed chats updated a minute apart, newest first; returns their titles."""
    now = int(time.time())
    titles = [f"Voyage log {index}" for index in range(count)]
    forms = []
    for age, title in enumerate(titles, start=1):
        ts = now - age * 60
        question = {
            "id": "q1",
            "parentId": None,
            "childrenIds": ["a1"],
            "role": "user",
            "content": f"{title}?",
            "timestamp": ts,
        }
        answer = {
            "id": "a1",
            "parentId": "q1",
            "childrenIds": [],
            "role": "assistant",
            "model": MOCK_MODEL_ID,
            "content": f"Logged {title}.",
            "done": True,
            "timestamp": ts,
        }
        history = {"currentId": "a1", "messages": {"q1": question, "a1": answer}}
        chat = {"title": title, "history": history}
        forms.append({"chat": chat, "updated_at": ts, "created_at": ts})
    with owner.client() as client:
        imported = client.post("/api/v1/chats/import", json={"chats": forms})
    assert imported.status_code == 200, imported.text
    return titles


def _waiting_chat(owner: Actor, upstream) -> str:
    """A new chat whose tool call waits for the owner's approval; returns its title."""
    question = f"when does the ferry leave? {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.tool_call("get_current_timestamp", {}, match=reply.answering(question)))
    with owner.client() as client:
        turn = send_message(client, question, params={"tool_approval_mode": "ask"})

        def waiting() -> bool:
            stored = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"]
            output = stored["history"]["messages"][turn.assistant_message_id].get("output") or []
            return any(item.get("status") == "pending" for item in output)

        assert wait_until(waiting, timeout=APPROVAL_WAIT), "the tool call never waited"
        return client.get(f"/api/v1/chats/{turn.chat_id}").json()["title"]


def _activity_list(page: Page) -> Locator:
    return page.get_by_role("list", name="Activity")


def _open_activity_menu(page: Page) -> None:
    """Open the More menu beside the Activity heading; the composer has a More button too."""
    heading = page.get_by_role("heading", name="Activity", exact=True)
    more = page.get_by_role("button", name="More", exact=True)
    header = page.locator("div").filter(has=heading).filter(has=more).last
    header.get_by_role("button", name="More", exact=True).click()
    expect(page.get_by_role("menu")).to_be_visible()


def _pick_activity_menu(page: Page, menu: str, choice: str) -> None:
    _open_activity_menu(page)
    trigger = page.get_by_role("menu").get_by_role("menuitem", name=re.compile(f"^{menu}"))
    trigger.click()
    option = page.get_by_role("menuitemradio", name=choice, exact=True)
    expect(option).to_be_visible()
    with page.expect_response(lambda response: "/api/v1/activity/" in response.url) as fetched:
        option.click()
    assert fetched.value.ok, fetched.value.text()
    expect(page.get_by_role("menu")).to_have_count(0)


def _activity_menu_checked(page: Page, menu: str, expected: str) -> None:
    _open_activity_menu(page)
    trigger = page.get_by_role("menu").get_by_role("menuitem", name=re.compile(f"^{menu}"))
    expect(trigger).to_contain_text(expected)
    trigger.click()
    option = page.get_by_role("menuitemradio", name=expected, exact=True)
    expect(option).to_have_attribute("aria-checked", "true")
    page.keyboard.press("Escape")
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)


def test_recent_chats_replace_the_defaults_and_mark_the_one_waiting_for_approval(
    page_for, model_with_suggestions, default_suggestions, upstream, tool_approval_on
):
    default_suggestions([TIDES])
    account, model_id = model_with_suggestions
    older = _past_chats(account, RECENT_CHATS)
    waiting_title = _waiting_chat(account, upstream)
    shown = [waiting_title, *older]
    page = page_for(account, path=f"/?model={MOCK_MODEL_ID}")

    activity = _activity_list(page)
    expect(activity.get_by_role("listitem")).to_have_count(len(shown))
    expect(
        activity.get_by_role("listitem").first,
        "the chat waiting for approval was not listed first",
    ).to_contain_text(waiting_title)
    for title in shown:
        expect(activity.get_by_role("link", name=re.compile(re.escape(title)))).to_be_visible()
    expect(suggestion(page, "Tide table")).to_have_count(0)
    waiting_row = activity.get_by_role("listitem").filter(has_text=waiting_title)
    expect(
        waiting_row.get_by_role("status", name="Waiting for approval"),
        "the chat waiting for approval is not marked",
    ).to_be_visible()
    expect(activity.get_by_role("status", name="Waiting for approval")).to_have_count(1)

    activity.get_by_role("link", name=re.compile(re.escape(older[0]))).click()
    expect(page).to_have_url(re.compile(r"/c/"))
    expect(page.get_by_text(f"{older[0]}?")).to_be_visible()

    # a model with suggestions of its own keeps them in place of the activity feed
    page.goto(f"/?model={model_id}")
    expect(suggestion(page, "Knots")).to_be_visible()
    expect(_activity_list(page)).to_have_count(0)


def test_activity_menus_filter_sort_persist_across_reload_and_open_a_resource(page_for, make_user):
    account = make_user()
    tag = uuid.uuid4().hex[:6]
    [chat_title] = _past_chats(account, 1)
    draft_title = f"Draft itinerary {tag}"
    note_title = f"Dock notes {tag}"
    note_body = f"Check mooring lines {tag}."
    with account.client() as client:
        draft = client.post("/api/v1/chats/new", json={"chat": {"title": draft_title}})
        assert draft.status_code == 200, draft.text
        note = client.post(
            "/api/v1/notes/create",
            json={"title": note_title, "data": {"content": {"md": note_body}}},
        )
        assert note.status_code == 200, note.text
        note_id = note.json()["id"]

    page = page_for(account, path=f"/?model={MOCK_MODEL_ID}")
    activity = _activity_list(page)
    chat_link = activity.get_by_role("link", name=re.compile(re.escape(chat_title)))
    draft_link = activity.get_by_role("link", name=re.compile(re.escape(draft_title)))
    note_link = activity.get_by_role("link", name=re.compile(re.escape(note_title)))

    expect(chat_link).to_be_visible()
    expect(note_link).to_be_visible()
    expect(draft_link).to_have_count(0)

    _pick_activity_menu(page, "Show", "Notes")
    expect(note_link).to_be_visible()
    expect(chat_link).to_have_count(0)

    _pick_activity_menu(page, "Show", "Chats")
    expect(chat_link).to_be_visible()
    expect(note_link).to_have_count(0)

    _pick_activity_menu(page, "Show", "Tasks")
    expect(page.get_by_text("No activity", exact=True)).to_be_visible()
    expect(activity.get_by_role("listitem")).to_have_count(0)

    _pick_activity_menu(page, "Show", "All")
    expect(chat_link).to_be_visible()
    expect(note_link).to_be_visible()

    _pick_activity_menu(page, "From", "Agents")
    expect(chat_link).to_be_visible()
    expect(note_link).to_have_count(0)

    _pick_activity_menu(page, "From", "People")
    expect(note_link).to_be_visible()
    expect(chat_link).to_have_count(0)

    _pick_activity_menu(page, "From", "Everyone")
    _pick_activity_menu(page, "Show", "Chats")
    _pick_activity_menu(page, "Sort by", "Last activity")
    expect(chat_link).to_be_visible()
    expect(draft_link).to_be_visible()

    _pick_activity_menu(page, "Sort by", "Newest")
    expect(chat_link).to_be_visible()
    expect(draft_link).to_have_count(0)

    _pick_activity_menu(page, "Show", "Notes")
    _pick_activity_menu(page, "From", "People")
    _pick_activity_menu(page, "Sort by", "Last activity")
    expect(note_link).to_be_visible()

    page.reload()
    expect(note_link).to_be_visible()
    expect(chat_link).to_have_count(0)
    _activity_menu_checked(page, "Show", "Notes")
    _activity_menu_checked(page, "From", "People")
    _activity_menu_checked(page, "Sort by", "Last activity")

    note_link.click()
    expect(page).to_have_url(re.compile(rf"/notes/{re.escape(note_id)}"))
    expect(page.get_by_text(note_body)).to_be_visible()
