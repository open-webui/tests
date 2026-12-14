"""Journey: two people in a channel see each other's messages, reactions and thread replies live.

Two fresh accounts share a group channel, each with it open in a browser of their own. A message
one of them sends shows up on the other's screen without a reload; a reaction the other adds
shows on the sender's screen with its count, and a reply in the message's thread shows there as
a reply count that opens the thread. While one of them types, the other sees "<name> is
typing..." above the input, which goes once the message arrives. Each paragraph of a message shows
on a line of its own. From dev 26dd07f01 (#35666) they ran together on one line
(open-webui/open-webui#35733).

Discriminates: passes on dev ac00d40e3; in a backend copy, with the new message emitted to no
room the post test fails (the reader sees nothing until a reload), and with the reaction event
sent under a type the page does not handle the reaction test fails at the count; in a frontend
copy that never sends the typing event, the typing test fails (checked on dev ebc6add67). The
paragraph test fails on dev 22fbeabe5 and passes on its build with the fix patched in. The
reaction test was retargeted for 2a48bc7ee, which names each emoji in the picker by its short code:
passes on dev 40dfd56cc.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.channel_quotes import enable_channels, group_channel, post_message
from utils.channel_messages import message_action
from utils.chat_ui import chat_input, send
from utils.emoji_picker import pick_emoji

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


@pytest.fixture
def people(admin, preserve, make_user):
    """The author and the reader of one group channel, with its id."""
    preserve("admin_config")
    enable_channels(admin)
    author, reader = make_user(), make_user()
    return author, reader, group_channel(author, reader)


@pytest.fixture
def channel_pages(people, page_for):
    """The author's and the reader's pages, both open on one group channel."""
    author, reader, channel_id = people
    pages = (
        page_for(author, path=f"/channels/{channel_id}"),
        page_for(reader, path=f"/channels/{channel_id}"),
    )
    for page in pages:
        expect(chat_input(page)).to_be_visible()
    return pages


def _message(page: Page, text: str) -> Locator:
    return page.locator("[id^='message-']").filter(has_text=text).first


def test_a_message_reaches_the_other_member_without_a_reload(channel_pages):
    author_page, reader_page = channel_pages
    send(author_page, "the ferry leaves at nine")
    expect(_message(reader_page, "the ferry leaves at nine")).to_be_visible()


def test_a_reaction_and_a_thread_reply_reach_the_author_live(channel_pages):
    author_page, reader_page = channel_pages
    send(author_page, "who brings the maps?")
    on_reader = _message(reader_page, "who brings the maps?")
    expect(on_reader).to_be_visible()

    message_action(on_reader, "Add Reaction").click()
    pick_emoji(reader_page, "rocket")
    on_author = _message(author_page, "who brings the maps?")
    expect(on_author.get_by_role("button", name="rocket 1")).to_be_visible()

    message_action(on_reader, "Reply in Thread").click()
    reader_page.get_by_label("Reply to thread...").click()
    reader_page.keyboard.type("I will, and a compass")
    reader_page.keyboard.press("Enter")

    replies = on_author.get_by_role("button", name="1 Replies")
    expect(replies).to_be_visible()
    replies.click()
    expect(author_page.get_by_text("I will, and a compass")).to_be_visible()


def test_the_other_member_sees_who_is_typing_until_the_message_arrives(people, channel_pages):
    author, _, _ = people
    author_page, reader_page = channel_pages
    typing = reader_page.get_by_text(f"{author.name} is typing...")
    expect(typing).to_have_count(0)

    chat_input(author_page).click()
    author_page.keyboard.type("the boat is ready")

    expect(typing).to_be_visible()
    author_page.keyboard.press("Enter")
    expect(_message(reader_page, "the boat is ready")).to_be_visible()
    expect(typing).to_have_count(0)


@pytest.mark.regression
def test_each_paragraph_of_a_message_shows_on_a_line_of_its_own(people, page_for):
    """Channel message paragraphs ran together on one line (open-webui/open-webui#35733)."""
    author, reader, channel_id = people
    post_message(author, channel_id, "the ferry leaves at nine\n\nbring a warm coat")
    message = _message(page_for(reader, path=f"/channels/{channel_id}"), "bring a warm coat")
    first = message.get_by_text("the ferry leaves at nine", exact=True)
    second = message.get_by_text("bring a warm coat", exact=True)
    expect(first).to_be_visible()
    expect(second).to_be_visible()

    first_box, second_box = first.bounding_box(), second.bounding_box()
    assert second_box["y"] >= first_box["y"] + first_box["height"], (
        "the second paragraph runs on in the line of the first "
        f"(open-webui/open-webui#35733): {first_box} {second_box}"
    )
    assert second_box["x"] == first_box["x"], (
        "the second paragraph does not start where the first does "
        f"(open-webui/open-webui#35733): {first_box} {second_box}"
    )
