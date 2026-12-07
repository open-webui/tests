"""Journey: an automation the model makes in a chat is kept on the Automations pages as asked.

A person asks in a chat for a daily check that keeps answering in this chat. The scripted model
calls its `manage_automation` tool with `method="create"` the way the tool describes (since dev
d11d602db replacing `create_automation`, and since dev 00bc5c3dc a prompt action with `new_chat`
false and a schedule with a start date). The Automations list shows it with its daily time and
Ongoing chat as its destination; its page opens with the prompt, the schedule and the destination
and without a Save button, since nothing was changed; and Run now posts the run into the chat it
was asked in, which opens from the run in Activity.

The stored values and where runs go are pinned over HTTP in
integration/tools/test_builtin_planning_tools.py; this test pins what the pages show for them.

Discriminates: on dev a5f6748ce a backend copy whose `manage_automation` drops `new_chat` (every
run starts a new chat) turns it red at the list's destination, and a backend copy whose runner
never continues a chat turns it red at the run's chat.
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import expect

from harness import automations
from harness import upstream as reply
from utils.automations_page import (
    automation_page,
    automation_row,
    expect_instructions,
    expect_schedule,
    property_row,
    run_entries,
    run_now,
)
from utils.chat_ui import conversation, expect_reply, send

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

# the tool's own example form; starts in 2099 so only Run now runs it
DAILY_AT_NINE = "DTSTART:20990101T090000\nRRULE:FREQ=DAILY"
CHAT_URL = re.compile(r"/c/([0-9a-f-]{36})")


def test_an_automation_made_in_a_chat_is_listed_opens_unchanged_and_runs_into_that_chat(
    page_for, scheduler, upstream
):
    tag = uuid.uuid4().hex[:6]
    asked = f"check the ferry every morning and tell me here ({tag})"
    prompt = f"Check today's ferry times ({tag})"
    name = f"Ferry check {tag}"
    fields = automations.create_tool_arguments(name, prompt, DAILY_AT_NINE)
    fields["action"]["new_chat"] = False
    arguments = {"method": "create", "automation": fields}
    upstream.queue(
        reply.tool_call("manage_automation", arguments, match=reply.answering(asked)),
        reply.text("Scheduled for every morning.", match=reply.answering(asked)),
    )
    page = page_for(scheduler)

    send(page, asked)
    expect_reply(page, "Scheduled for every morning.")
    expect(page).to_have_url(CHAT_URL)
    chat_id = CHAT_URL.search(page.url).group(1)
    with scheduler.client() as client:
        listed = client.get("/api/v1/automations/list").json()["items"]
    [automation] = [item for item in listed if item["name"] == name]

    page.goto("/automations")
    page.get_by_role("textbox", name="Search Automations").fill(name)
    row = automation_row(page, name)
    expect(row).to_contain_text(re.compile(r"Daily at 9:00\s?AM · Ongoing chat"))
    row.click()

    expect(page).to_have_url(re.compile(f"/automations/{automation['id']}$"))
    expect_instructions(page, prompt)
    expect_schedule(page, "day", at="09:00")
    expect(property_row(page, "Destination")).to_contain_text("Ongoing chat")
    expect(property_row(page, "Status")).to_contain_text("Active")
    expect(
        automation_page(page).get_by_role("button", name="Save", exact=True),
        "the page offers Save for an automation nobody changed",
    ).to_have_count(0)

    upstream.queue(reply.text(f"The 07:40 ferry runs ({tag}).", match=reply.answering(prompt)))
    run_now(page, scheduler, automation["id"])
    run_entries(page).first.click()

    expect(page).to_have_url(re.compile(f"/c/{chat_id}"))
    expect_reply(page, f"The 07:40 ferry runs ({tag}).")
    expect(conversation(page)).to_contain_text(asked)
    expect(conversation(page)).to_contain_text(prompt)
