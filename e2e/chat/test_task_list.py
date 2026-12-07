"""Journey: the to-do list a model keeps while it works shows above the message box.

A model with the builtin tools plans its work and ticks a to-do off by rewriting the list with
`write_todos` (replaced `create_todos` and `update_todo` in 222785d71). While the reply is still
being written the chat shows the list above its message box, with how many to-dos are done and
each to-do's text. The count follows each tick as it happens, the list comes back after a reload
while the model still works, and it goes once the reply ends.

Runs in the main chat and in every way a side chat starts and every state it can be in but a
temporary one (`utils/chat_surface.py`): a to-do list is stored with its chat, so a temporary chat
has none. A side chat never shows the list (open-webui/open-webui#34015, fix PR
open-webui/open-webui#34064), so the test is red there on dev c15f28649.

Discriminates: the side chat variants fail on dev c15f28649 (#34015) and pass on the build of
#34064; the main chat variant fails in a frontend build that never shows the to-do list, with
the live event of the second `write_todos` call dropped (the count stays at 0) and with `todos`
left out of the chat the page loads (the list is gone after the reload), all on dev 22fbeabe5.
"""

from __future__ import annotations

import threading
import uuid

import pytest
from playwright.sync_api import expect

from harness import upstream as reply
from harness.python_tools import EVERYONE_READS
from harness.upstream import MOCK_MODEL_ID
from utils.chat_surface import EVERYWHERE, TEMPORARY_SIDE
from utils.chat_ui import REPLY_TIMEOUT_MS, expect_reply, send, start_from_link

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

TODOS = [
    {"id": "ticket", "content": "Buy a ferry ticket"},
    {"id": "pack", "content": "Pack a rain jacket"},
]
UPDATED_TODOS = [
    {**TODOS[0], "status": "completed"},
    TODOS[1],
]


@pytest.fixture
def planning_model(admin):
    model_id = f"planner-{uuid.uuid4().hex[:6]}"
    form = {
        "id": model_id,
        "name": f"Trip planner {model_id[-6:]}",
        "base_model_id": MOCK_MODEL_ID,
        "meta": {"capabilities": {"builtin_tools": True}},
        "params": {"function_calling": "native"},
        "access_grants": [EVERYONE_READS],
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
        assert created.status_code == 200, created.text
        yield model_id
        client.post("/api/v1/models/model/delete", json={"id": model_id})


# several models: each answer's to-dos belong to the one chat, the list shows above its message box;
# a temporary chat keeps no to-do list, in the main chat either (to-dos are stored with the chat)
@pytest.mark.chat_surfaces(*(place for place in EVERYWHERE if place != TEMPORARY_SIDE))
def test_the_task_list_shows_above_the_message_box_while_the_model_works(
    chat_for, make_user, upstream, planning_model
):
    """In a side chat: open-webui/open-webui#34015."""
    chat = chat_for(make_user())
    question = f"plan my trip to the island ({uuid.uuid4().hex[:6]})"
    listed = threading.Event()
    reloaded = threading.Event()
    upstream.queue(
        reply.tool_call("write_todos", {"todos": TODOS}, match=reply.answering(question)),
        reply.tool_call(
            "write_todos",
            {"todos": UPDATED_TODOS},
            call_id="call_2",
            hold=listed,
            match=reply.answering(question),
        ),
        reply.text("The ticket is bought.", hold=reloaded, match=reply.answering(question)),
    )
    start_from_link(chat, f"/?models={planning_model}")
    send(chat, question)

    expect(
        chat.panel.get_by_text("0 out of 2 to-dos completed"),
        f"the {chat.place} shows no to-do list while it works",
    ).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    expect(chat.panel.get_by_text("2. Pack a rain jacket", exact=True)).to_be_visible()
    listed.set()
    expect(
        chat.panel.get_by_text("1 out of 2 to-dos completed"),
        f"the {chat.place} does not count the ticked to-do",
    ).to_be_visible(timeout=REPLY_TIMEOUT_MS)

    chat = chat.reload()
    todo_list = chat.panel.get_by_text("1 out of 2 to-dos completed")
    expect(todo_list, f"the {chat.place} lost its to-do list on a reload").to_be_visible(
        timeout=REPLY_TIMEOUT_MS
    )
    expect(chat.panel.get_by_text("1. Buy a ferry ticket", exact=True)).to_be_visible()
    reloaded.set()
    expect_reply(chat, "The ticket is bought.")
    expect(todo_list).to_have_count(0)
