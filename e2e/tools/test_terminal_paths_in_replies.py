"""Journey: a path in a reply opens on the terminal picked for the chat.

A real Open Terminal runs with a folder of the test's own in its home. In a chat with the
terminal picked, an absolute path the model writes, in its text or as inline code, is a button
with the tooltip "Open" (1334b9c74, b19b1906a). A path to a file opens the file in a tab of its
own, selected and showing its text, and opening it again with Enter brings back that tab instead
of opening another. A path to a folder opens Files in that folder. A path to a file that is not
there says "File not found.", a path in a folder the terminal cannot read says "Failed to load
directory", and neither opens a tab. Inline code holding a path opens it instead of copying it;
other inline code still copies.

App routes (`/c/...`, `/notes/...`), links, a bare `/word` and paths with `..` in them stay plain
text. Once the terminal is taken off the chat no path is a button and inline code copies again,
and a chat shared by link shows its paths as plain text.

Discriminates: passes on the dev 035630ec0 build, three runs. Every test fails on the build of
the feature's parent 4095e2172, where a path in a reply is plain text.
"""

from __future__ import annotations

import stat
import uuid
from pathlib import Path

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.chat_history import seed_chat
from harness.terminal_server import TERMINAL_SERVERS_CONFIG
from utils.cached_chat import choose_terminal
from utils.chat_surface import main_chat
from utils.chat_ui import last_reply, send, stop_button
from utils.clipboard import NOTHING_COPIED, copied, loopback_clipboard, write_text
from utils.file_browser import expect_listed, file_browser
from utils.file_views import connect_for, file_text, tab
from utils.user_terminals import listed_terminal, open_terminal_menu

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

COPIED = "Copied to clipboard"
# the folder is there and can be entered, but not listed
UNLISTABLE = stat.S_IWUSR | stat.S_IXUSR


@pytest.fixture
def dock(open_terminal) -> Path:
    """A folder of the test's own in the terminal's home, holding two files."""
    folder = open_terminal.home / f"dock-{uuid.uuid4().hex[:6]}"
    folder.mkdir()
    (folder / "manifest.txt").write_text("twelve crates of pears\n")
    (folder / "tally.txt").write_text("forty barrels\n")
    return folder


@pytest.fixture
def person(make_user):
    return make_user()


@pytest.fixture
def terminal(admin, person, preserve, open_terminal) -> str:
    """The Open Terminal, connected for the person; its name."""
    preserve(TERMINAL_SERVERS_CONFIG)
    return connect_for(admin, person, open_terminal)


def _answer(page: Page, upstream, question: str, answer: str, ends_with: str) -> Locator:
    """Ask `question`, have the model answer `answer` and wait for it to finish; the reply."""
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    send(page, question)
    expect(last_reply(page)).to_contain_text(ends_with)
    expect(stop_button(page)).to_have_count(0)
    return last_reply(page)


def _opens(scope: Locator) -> Locator:
    """What in `scope` opens on the terminal: a button with the tooltip Open."""
    return scope.get_by_role("button").and_(scope.page.get_by_title("Open", exact=True))


def _open_button(scope: Locator, path: Path | str) -> Locator:
    return _opens(scope).and_(scope.get_by_role("button", name=str(path), exact=True))


def _code(scope: Locator, text: Path | str) -> Locator:
    """The inline code reading `text`."""
    return scope.locator("code").get_by_text(str(text), exact=True)


def _toast(page: Page, text: str) -> Locator:
    return page.locator("[data-sonner-toast]").get_by_text(text, exact=True)


def test_a_file_or_folder_path_in_a_reply_opens_it_on_the_terminal(
    page_for, person, terminal, dock, upstream
):
    manifest, tally = dock / "manifest.txt", dock / "tally.txt"
    page = page_for(person)
    choose_terminal(page, terminal)
    question = f"where is the cargo listed? {uuid.uuid4().hex[:6]}"
    answer = (
        f"The crates are listed in {manifest}. The barrels are counted in `{tally}`. "
        f"Both are in {dock}, at the quay."
    )
    answered = _answer(page, upstream, question, answer, "at the quay.")

    _open_button(answered, manifest).click()
    expect(tab(page, "manifest.txt")).to_have_attribute("aria-selected", "true")
    expect(file_text(file_browser(page))).to_contain_text("twelve crates of pears")

    main_chat(page).show()
    _open_button(answered, tally).click()
    expect(tab(page, "tally.txt")).to_have_attribute("aria-selected", "true")
    expect(file_text(file_browser(page))).to_contain_text("forty barrels")
    expect(_toast(page, COPIED), "inline code holding a path was copied").to_have_count(0)

    main_chat(page).show()
    _open_button(answered, tally).press("Enter")
    expect(tab(page, "tally.txt")).to_have_attribute("aria-selected", "true")
    expect(tab(page, "tally.txt"), "the file opened a second tab").to_have_count(1)
    expect(_toast(page, COPIED), "inline code holding a path was copied").to_have_count(0)

    main_chat(page).show()
    _open_button(answered, dock).click()
    expect(tab(page, dock.name)).to_have_attribute("aria-selected", "true")
    expect_listed(file_browser(page), "manifest.txt", "tally.txt")


def test_a_path_to_nothing_on_the_terminal_says_so_and_opens_no_tab(
    page_for, person, terminal, dock, upstream
):
    gone = dock / "gone.txt"
    sealed = dock / "sealed"
    sealed.mkdir()
    (sealed / "log.txt").write_text("locked away\n")
    sealed.chmod(UNLISTABLE)
    page = page_for(person)
    choose_terminal(page, terminal)
    question = f"where did the log go? {uuid.uuid4().hex[:6]}"
    answer = f"It was in {gone}, then in `{sealed / 'log.txt'}`, as the harbour master said."
    answered = _answer(page, upstream, question, answer, "as the harbour master said.")

    try:
        _open_button(answered, gone).click()
        expect(_toast(page, "File not found.")).to_be_visible()
        _open_button(answered, sealed / "log.txt").click()
        expect(_toast(page, "Failed to load directory")).to_be_visible()
    finally:
        sealed.chmod(stat.S_IRWXU)

    expect(main_chat(page).tab).to_have_attribute("aria-selected", "true")
    for name in ("gone.txt", "sealed", "log.txt"):
        expect(tab(page, name), f"a path to nothing opened a {name} tab").to_have_count(0)


def test_only_a_real_path_is_a_button_and_only_with_the_terminal_picked(
    page_for, person, terminal, dock, upstream
):
    manifest = dock / "manifest.txt"
    climbing = f"{dock}/../{dock.name}/tally.txt"
    page = page_for(person)
    reader = loopback_clipboard(page, person)
    choose_terminal(page, terminal)
    question = f"what else is there? {uuid.uuid4().hex[:6]}"
    not_paths = ["/c/0d1e2f30-4a5b-4c6d-8e7f-8091a2b3c4d5", "/notes/x", "/help", "../x", climbing]
    answer = (
        f"The list is {manifest}, or `{manifest}`. Also see {not_paths[0]} and {not_paths[1]}, "
        f"https://example.com/a/b, {not_paths[2]}, {not_paths[3]} and {climbing}. "
        "Build it with `npm run build` or `../x`, then rest."
    )
    answered = _answer(page, upstream, question, answer, "then rest.")

    for text in [*not_paths, "https://example.com/a/b"]:
        opens = answered.get_by_title("Open", exact=True).filter(has_text=text)
        expect(opens, f"{text} opens on the terminal").to_have_count(0)
    expect(_open_button(answered, manifest)).to_have_count(2)
    expect(_opens(answered), "more than the real path opens").to_have_count(2)
    _code(answered, "npm run build").click()
    expect(_toast(page, COPIED)).to_be_visible()
    assert copied(reader) == "npm run build", "inline code that is no path was not copied"

    open_terminal_menu(page, terminal)
    listed_terminal(page, terminal).click()
    expect(page.get_by_role("menu")).to_have_count(0)

    expect(_opens(answered), "a path opens with no terminal picked").to_have_count(0)
    expect(answered).to_contain_text(f"The list is {manifest}, or {manifest}.")
    write_text(page, NOTHING_COPIED)
    _code(answered, manifest).click()
    assert copied(reader) == str(manifest), "inline code with no terminal picked did not copy"


def test_a_shared_chat_shows_the_paths_of_its_replies_as_plain_text(
    page_for, person, terminal, dock
):
    manifest = dock / "manifest.txt"
    answer = f"The crates are listed in {manifest} and in `{manifest}`."
    with person.client() as client:
        chat_id, _ = seed_chat(
            client,
            [
                {"role": "user", "content": "where are the crates listed?"},
                {"role": "assistant", "content": answer},
            ],
        )
        shared = client.post(f"/api/v1/chats/{chat_id}/share")
    assert shared.status_code == 200, shared.text
    page = page_for(person, path=f"/c/{chat_id}")
    choose_terminal(page, terminal)
    expect(_open_button(last_reply(page), manifest)).to_have_count(2)

    page.goto(f"/s/{shared.json()['share_id']}")
    shown = last_reply(page)
    expect(shown).to_contain_text(f"listed in {manifest} and in {manifest}.")
    expect(_opens(shown), "the shared chat offers to open a path").to_have_count(0)
    reader = loopback_clipboard(page, person)
    _code(shown, manifest).click()
    assert copied(reader) == str(manifest), "inline code in the shared chat was not copied"
