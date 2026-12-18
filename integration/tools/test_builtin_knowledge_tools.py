"""Journey: the model browses, searches and reads knowledge bases and the files of a chat.

A chat on a model with no knowledge attached is offered tools over every knowledge base the
account can read: list and search the bases, find and grep their files, read a file by lines or
characters and query the chunks. A model with knowledge attached gets `list_knowledge` and the
scoped search in their place, and still shows a knowledge base only to accounts that may read
it; an attached note comes back whole. On a model that reads attached files through tools
(`file_context` off) the chat's own files are listed, grepped and queried, and a file the
account cannot read is left out even when the chat names it. `display_file` (`f2cdbbebe`) is
offered wherever a knowledge base or chat file can be read and shows a file the account can
read, named in `path` by its id or content URL, at the asked page; anyone else's file, or a
missing one, answers "File not found". A file read by a line range stops at the last whole
line within the read size limit and says where to go on (`ad66f2c41`, PR #33696, issue #33607:
the range came back whole, however large). Since PR #36573 (8e2cdfe2f5) `list_knowledge` pages a
base's files in the order the knowledge base page shows them, most recently updated first, so a
file edited there comes first, and a page of `count=0` still lists one file.

The scripted model calls each tool and the test reads the result it was sent back.

Discriminates: in a backend copy, `view_file` skipping its access check turns the stranger
read red (retargeted from `view_knowledge_file` and `list_knowledge_bases` after `c4ccae698`
merged them into `view_file` and `search_knowledge_bases`); `grep_knowledge_files` searching
without the account filter turned the grep test red; `list_knowledge` listing attached bases
without the read check turned the attached stranger test red; `search_knowledge_files`
skipping the attachment check turned the attached search test red;
`_get_accessible_chat_files` skipping `_has_read_access_to_file` turned the foreign chat file
test red; and the knowledge toggle ignored turned the toggle test red. On dev c5981aaea:
`display_file` skipping its access check turned the cannot-read test red; dropping it from
the chat-file tools, or offering it always, turned the offered test red; and dropping the page
turned the page test red. Reverting ad66f2c41 on dev f659c0d12 turned the line range test red
(both tools returned all 2,500 lines, past the limit). The newest-first test passes on dev
d1afcc925 and fails on 8e2cdfe2f5's parent (the edited file stays where it was and `count=0`
lists none).
"""

from __future__ import annotations

import contextlib
import json
import time
import uuid
from typing import Iterator

import pytest

from harness import upstream as reply
from harness.chat import ask
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.python_tools import EVERYONE_READS
from harness.tool_calls import (
    offered_tool_specs,
    offered_tools,
    run_tool,
    without_citation_context,
    without_paragraph_markers,
)
from harness.upstream import MOCK_MODEL_ID
from harness.web_retrieval import RETRIEVAL_CONFIG

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

HERON_LINES = [
    "Grey herons nest in colonies.",
    "They stand still for minutes.",
    "A grey heron can live twenty years.",
    "Nests are reused every spring.",
]
LEDGER_TEXT = "heron budget: 4000\nsecret line"
KNOWLEDGE_TOOLS = {
    "search_knowledge_bases",
    "query_knowledge_bases",
    "grep_knowledge_files",
    "search_knowledge_files",
    "query_knowledge_files",
    "view_file",
}


def call(
    actor, upstream, tool: str, model: str = MOCK_MODEL_ID, files=None, chat_files=None, **arguments
):
    """The tool result the model got for `actor` in a chat with `files`, parsed when JSON."""
    chat = {
        "model": model,
        **({"files": files} if files else {}),
        **({"chat_files": chat_files} if chat_files else {}),
    }
    with actor.client() as client:
        result = without_citation_context(run_tool(client, upstream, tool, arguments, **chat))
    try:
        return json.loads(result)
    except ValueError:
        return result


@pytest.fixture
def library(admin, make_user):
    """A field guide of two files shared with a reader, and a ledger nobody was granted.

    The admin owns both, so the reader sees the guide only through its grant; names are unique
    per test.
    """
    reader, stranger = make_user(), make_user()
    tag = uuid.uuid4().hex[:8]
    reader_grant = {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
    with (
        admin.client() as client,
        knowledge_base(client, f"Field guide {tag}", [reader_grant]) as guide_id,
        knowledge_base(client, f"Ledger {tag}") as ledger_id,
    ):
        client.post(
            f"/api/v1/knowledge/{guide_id}/update",
            json={
                "name": f"Field guide {tag}",
                "description": f"wading birds {tag}",
                "access_grants": [reader_grant],
            },
        ).raise_for_status()
        herons = add_text_file(client, guide_id, f"herons-{tag}.md", "\n".join(HERON_LINES))
        grebes = add_text_file(client, guide_id, f"grebes-{tag}.txt", "Grebes dive.")
        ledger = add_text_file(client, ledger_id, f"ledger-{tag}.md", LEDGER_TEXT)
        yield {
            "reader": reader,
            "stranger": stranger,
            "tag": tag,
            "guide_id": guide_id,
            "ledger_id": ledger_id,
            "herons": herons,
            "grebes": grebes,
            "ledger": ledger,
        }


# --- no knowledge attached: every readable knowledge base -----------------------------------


def test_the_knowledge_bases_listed_are_the_readable_ones(library, upstream):
    listed = call(library["reader"], upstream, "search_knowledge_bases", count=100)

    by_id = {entry["id"]: entry for entry in listed}
    assert library["guide_id"] in by_id and library["ledger_id"] not in by_id, listed
    assert by_id[library["guide_id"]]["file_count"] == 2
    assert by_id[library["guide_id"]]["description"] == f"wading birds {library['tag']}"


def test_a_knowledge_base_is_found_by_its_description(library, upstream):
    found = call(library["reader"], upstream, "search_knowledge_bases", query=library["tag"])
    stranger_found = call(
        library["stranger"], upstream, "search_knowledge_bases", query="wading birds"
    )

    assert [entry["id"] for entry in found] == [library["guide_id"]]
    assert library["guide_id"] not in {entry["id"] for entry in stranger_found}


def test_files_are_found_by_name_within_readable_knowledge_bases(library, upstream):
    reader, tag = library["reader"], library["tag"]

    found = call(reader, upstream, "search_knowledge_files", query=f"herons-{tag}")
    scoped = call(
        reader, upstream, "search_knowledge_files", query=tag, knowledge_id=library["guide_id"]
    )
    refused = call(
        reader, upstream, "search_knowledge_files", query=tag, knowledge_id=library["ledger_id"]
    )

    assert [(entry["id"], entry["knowledge_id"]) for entry in found] == [
        (library["herons"], library["guide_id"])
    ]
    assert {entry["id"] for entry in scoped} == {library["herons"], library["grebes"]}
    assert refused == {"error": f"Access denied to knowledge base {library['ledger_id']}"}


def test_grep_searches_only_readable_files(library, upstream):
    reader = library["reader"]

    hits = call(reader, upstream, "grep_knowledge_files", pattern="heron").splitlines()
    counted = call(
        reader,
        upstream,
        "grep_knowledge_files",
        pattern="GREY",
        case_insensitive=True,
        count_only=True,
    )

    assert [hit.split("  ", 1)[1] for hit in hits] == [
        f"herons-{library['tag']}.md:1: Grey herons nest in colonies.",
        f"herons-{library['tag']}.md:3: A grey heron can live twenty years.",
    ], f"grep reached a file the account cannot read: {hits}"
    assert counted.splitlines()[-1] == "[2 total matches]"


def test_a_knowledge_file_is_read_by_lines_and_by_characters(library, upstream):
    reader, herons = library["reader"], library["herons"]

    by_lines = call(reader, upstream, "view_file", file_id=herons, start_line=2, end_line=3)
    first_page = call(reader, upstream, "view_file", file_id=herons, max_chars=10)
    next_page = call(reader, upstream, "view_file", file_id=herons, offset=10, max_chars=10)

    assert (
        by_lines["content"]
        == "2: They stand still for minutes.\n3: A grey heron can live twenty years."
    )
    assert (by_lines["total_lines"], by_lines["next_start_line"]) == (4, 4)
    assert by_lines["knowledge_id"] == library["guide_id"]
    assert first_page["content"] + next_page["content"] == "\n".join(HERON_LINES)[:20]
    assert (first_page["next_offset"], next_page["offset"]) == (10, 10)


def test_a_stranger_cannot_read_a_knowledge_file(library, upstream):
    refused = call(library["stranger"], upstream, "view_file", file_id=library["herons"])

    assert refused == {"error": "File not found"}, f"a stranger read a knowledge file: {refused}"


def test_querying_returns_chunks_of_readable_knowledge_bases_only(library, upstream):
    reader = library["reader"]

    chunks = call(reader, upstream, "query_knowledge_files", query="heron", count=10)
    of_ledger = call(
        reader,
        upstream,
        "query_knowledge_files",
        query="heron",
        knowledge_ids=[library["ledger_id"]],
    )

    sources = {chunk["file_id"] for chunk in chunks}
    assert {library["herons"], library["grebes"]} <= sources, chunks
    assert library["ledger"] not in sources
    assert of_ledger == [], f"a foreign knowledge base was queried: {of_ledger}"


def test_knowledge_bases_are_ranked_among_readable_ones_only(library, upstream):
    ranked = call(library["stranger"], upstream, "query_knowledge_bases", query="wading birds")

    ids = {entry["id"] for entry in ranked}
    assert library["guide_id"] not in ids, f"a foreign knowledge base was ranked: {ranked}"


# --- knowledge attached to the model --------------------------------------------------------


@contextlib.contextmanager
def preset(admin, knowledge: list[dict], **meta) -> Iterator[str]:
    """A model every account may chat with, carrying `knowledge` and `meta`; yields its id."""
    model_id = f"preset-{uuid.uuid4().hex[:8]}"
    form = {
        "id": model_id,
        "base_model_id": MOCK_MODEL_ID,
        "name": model_id,
        "meta": {"knowledge": knowledge, **meta},
        "params": {},
        "access_grants": [EVERYONE_READS],
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
        assert created.status_code == 200, created.text
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        try:
            yield model_id
        finally:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


@pytest.fixture
def attached(library, admin):
    """A preset with the field guide and a note of the reader's attached."""
    with library["reader"].client() as client:
        note = client.post(
            "/api/v1/notes/create",
            json={"title": "Lake note", "data": {"content": {"md": "herons at dusk"}}},
        )
    assert note.status_code == 200, note.text
    knowledge = [
        {"type": "collection", "id": library["guide_id"], "name": "Field guide"},
        {"type": "note", "id": note.json()["id"], "name": "Lake note"},
    ]
    with preset(admin, knowledge) as model_id:
        yield {**library, "model": model_id, "note_id": note.json()["id"]}


def test_list_knowledge_shows_what_is_attached(attached, upstream):
    reader, model = attached["reader"], attached["model"]

    summary = call(reader, upstream, "list_knowledge", model=model)
    detail = call(
        reader, upstream, "list_knowledge", model=model, knowledge_id=attached["guide_id"], count=1
    )

    assert [entry["id"] for entry in summary["knowledge_bases"]] == [attached["guide_id"]]
    assert "files" not in summary["knowledge_bases"][0]
    assert summary["notes"] == [{"id": attached["note_id"], "title": "Lake note"}]
    listing = detail["knowledge_bases"][0]
    assert (listing["files_count"], listing["files_total"], listing["has_more"]) == (1, 2, True)


def test_an_attached_knowledge_base_stays_hidden_from_a_stranger(attached, upstream):
    listed = call(attached["stranger"], upstream, "list_knowledge", model=attached["model"])

    assert listed == {"knowledge_bases": [], "files": [], "notes": []}, (
        f"a stranger saw knowledge they cannot read through the model: {listed}"
    )


def _file_stamp(client, file_id: str) -> int:
    fetched = client.get(f"/api/v1/files/{file_id}")
    assert fetched.status_code == 200, fetched.text
    return fetched.json()["updated_at"]


def _wait_past_the_second_of(stamp: int) -> None:
    # file times have one-second resolution, so a later change needs a later second
    time.sleep(max(0.0, stamp + 1 - time.time()))


def _page_order(client, knowledge_id: str) -> list[str]:
    """The files in the order the knowledge base page lists them by default."""
    listed = client.get(
        f"/api/v1/knowledge/{knowledge_id}/files",
        params={"order_by": "updated_at", "direction": "desc"},
    )
    assert listed.status_code == 200, listed.text
    return [entry["id"] for entry in listed.json()["items"]]


def test_list_knowledge_pages_a_knowledge_base_newest_first(admin, make_user, upstream):
    reader = make_user()
    tag = uuid.uuid4().hex[:8]
    reader_grant = {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
    with (
        admin.client() as client,
        knowledge_base(client, f"Tide log {tag}", [reader_grant]) as kb_id,
    ):
        older = add_text_file(client, kb_id, f"spring-{tag}.txt", "Spring tides.")
        _wait_past_the_second_of(_file_stamp(client, older))
        newer = add_text_file(client, kb_id, f"neap-{tag}.txt", "Neap tides.")

        with preset(admin, [{"type": "collection", "id": kb_id, "name": "Tide log"}]) as model:

            def listed(**arguments) -> list[str]:
                result = call(
                    reader, upstream, "list_knowledge", model=model, knowledge_id=kb_id, **arguments
                )
                [entry] = result["knowledge_bases"]
                return [file["id"] for file in entry["files"]]

            assert _page_order(client, kb_id) == [newer, older]
            assert listed() == [newer, older], (
                "the model was not shown the newest file first, as the knowledge base page shows it"
            )

            _wait_past_the_second_of(_file_stamp(client, newer))
            edited = client.post(
                f"/api/v1/files/{older}/data/content/update",
                json={"content": "Spring tides, revised."},
            )
            assert edited.status_code == 200, edited.text
            assert _page_order(client, kb_id) == [older, newer]
            assert listed() == [older, newer], (
                "a file edited on the knowledge base page did not move to the top for the model"
            )

            assert listed(skip=1, count=1) == [newer], "the second page did not hold the other file"
            # a page of no files would never move the model on to the next one
            assert listed(count=0) == [older], "count=0 listed no file"


def test_the_attached_search_stays_within_the_attachment(attached, upstream):
    reader, model = attached["reader"], attached["model"]

    found = call(reader, upstream, "search_knowledge_files", model=model, query="grebes")
    outside = call(
        reader,
        upstream,
        "search_knowledge_files",
        model=model,
        query="x",
        knowledge_id=attached["ledger_id"],
    )

    assert [entry["id"] for entry in found] == [attached["grebes"]]
    assert outside == {
        "error": f"Knowledge base {attached['ledger_id']} is not attached to this model"
    }


def test_an_attached_note_is_returned_whole_with_the_chunks(attached, upstream):
    chunks = call(
        attached["reader"],
        upstream,
        "query_knowledge_files",
        model=attached["model"],
        query="herons",
    )

    assert chunks[0] == {
        "content": "herons at dusk",
        "source": "Lake note",
        "note_id": attached["note_id"],
        "type": "note",
    }
    assert {chunk.get("file_id") for chunk in chunks[1:]} <= {
        attached["herons"],
        attached["grebes"],
    }


def test_the_knowledge_toggle_withdraws_the_knowledge_tools(admin, make_user, upstream):
    account = make_user()
    with preset(admin, [], builtinTools={"knowledge": False}) as model_id:
        with account.client() as client:
            without = offered_tools(client, upstream, model=model_id)
            with_them = offered_tools(client, upstream)

    assert not KNOWLEDGE_TOOLS & without, f"the knowledge toggle is off, yet: {without}"
    assert KNOWLEDGE_TOOLS <= with_them


# --- files attached to the chat -------------------------------------------------------------


@pytest.fixture
def file_reader(admin):
    """A model that reads a chat's files through tools rather than having them in context."""
    capabilities = {"file_upload": True, "file_context": False}
    with preset(admin, [], capabilities=capabilities) as model_id:
        yield model_id


def chat_files(*file_ids: str) -> list[dict]:
    return [{"type": "file", "id": file_id, "name": file_id} for file_id in file_ids]


def test_the_chats_files_are_listed_grepped_and_queried(library, file_reader, upstream):
    reader, herons = library["reader"], library["herons"]
    files = chat_files(herons)

    listed = call(reader, upstream, "list_chat_files", model=file_reader, chat_files=files)
    grepped = call(
        reader, upstream, "grep_chat_files", model=file_reader, chat_files=files, pattern="nest"
    )
    queried = call(
        reader, upstream, "query_chat_files", model=file_reader, chat_files=files, query="heron"
    )
    unattached = call(
        reader,
        upstream,
        "grep_chat_files",
        model=file_reader,
        chat_files=files,
        pattern="x",
        file_id=library["grebes"],
    )

    assert [(entry["id"], entry["filename"]) for entry in listed] == [
        (herons, f"herons-{library['tag']}.md")
    ]
    assert grepped == f"{herons}  herons-{library['tag']}.md:1: Grey herons nest in colonies."
    assert {chunk["file_id"] for chunk in queried} == {herons}
    assert unattached == {"error": "File not found"}


def test_a_chat_naming_someone_elses_file_cannot_read_it(library, file_reader, upstream):
    files = chat_files(library["ledger"])

    listed = call(
        library["reader"], upstream, "list_chat_files", model=file_reader, chat_files=files
    )
    grepped = call(
        library["reader"],
        upstream,
        "grep_chat_files",
        model=file_reader,
        chat_files=files,
        pattern="secret",
    )

    assert listed == [], f"a foreign file was listed as the chat's own: {listed}"
    assert grepped == {"error": "No accessible files found"}


# the server's read size limit when VIEW_FILE_MAX_CHARS is unset
READ_LIMIT = 100_000
LONG_LINES = [f"line {number}: {'heron ' * 9}" for number in range(1, 2501)]


def test_a_line_range_read_stops_at_the_read_size_limit(admin, file_reader, preserve, upstream):
    # a whole-file line range once returned every line and overflowed the context (#33607),
    # and citation markers added after the cap pushed it over again (#35161); serialized JSON
    # also exceeded the 100k default tool output limit (#35811, PR #35829); the limit is
    # on the file's own text, so the `[N#P] ` markers are not counted
    tag = uuid.uuid4().hex[:8]
    preserve(RETRIEVAL_CONFIG)
    with admin.client() as client, knowledge_base(client, f"Long {tag}") as knowledge_id:
        # embedding a file this long takes minutes; the tools read the stored text
        bypass = {"BYPASS_EMBEDDING_AND_RETRIEVAL": True}
        assert client.post(RETRIEVAL_CONFIG[1], json=bypass).status_code == 200
        file_id = add_text_file(client, knowledge_id, f"long-{tag}.txt", "\n".join(LONG_LINES))
        whole_file = {"file_id": file_id, "start_line": 1, "end_line": len(LONG_LINES)}
        reads = {
            "knowledge file": call(admin, upstream, "view_file", **whole_file),
            "chat file": call(
                admin,
                upstream,
                "view_file",
                model=file_reader,
                chat_files=chat_files(file_id),
                **whole_file,
            ),
        }

    assert len("\n".join(LONG_LINES)) > READ_LIMIT
    for case, read in reads.items():
        text = without_paragraph_markers(read["content"], "1")
        assert len(text) <= READ_LIMIT, (
            f"view_file ({case}) returned {len(text)} characters of the file for a line range"
        )
        last_shown = read["next_start_line"] - 1
        assert read["truncated"] and read["showing_lines"] == f"1-{last_shown}", read.keys()
        assert text.endswith(f"\n{last_shown}: {LONG_LINES[last_shown - 1]}"), (
            f"view_file ({case}) did not end on whole line {last_shown}"
        )


# --- showing a file in the chat ---------------------------------------------------------------


SHOWN_FIELDS = ("type", "source", "displayed", "path", "name", "content_type", "page")


def content_url(file_id: str) -> str:
    return f"/api/v1/files/{file_id}/content"


def upload(actor, filename: str, text: str) -> str:
    """Upload `text` as a file of `actor`'s own, in no knowledge base; returns its id."""
    with actor.client() as client:
        uploaded = client.post(
            "/api/v1/files/",
            params={"process": "true", "process_in_background": "false"},
            files={"file": (filename, text.encode(), "text/plain")},
        )
    assert uploaded.status_code == 200, f"uploading {filename} failed: {uploaded.text}"
    return uploaded.json()["id"]


def test_display_file_is_offered_only_with_knowledge_files_or_chat_files(attached, admin, upstream):
    reader, files = attached["reader"], chat_files(attached["herons"])
    knowledge_off = {"knowledge": False}
    note_only = [{"type": "note", "id": attached["note_id"], "name": "Lake note"}]
    capabilities = {"file_upload": True, "file_context": False}
    with (
        preset(admin, [], builtinTools=knowledge_off, capabilities=capabilities) as files_only,
        preset(admin, note_only) as notes_only,
        reader.client() as client,
    ):
        offered = {
            "every knowledge base": offered_tools(client, upstream),
            "an attached knowledge base": offered_tools(client, upstream, model=attached["model"]),
            "chat files": offered_tools(client, upstream, model=files_only, chat_files=files),
            "knowledge off, no chat files": offered_tools(client, upstream, model=files_only),
            "only a note attached": offered_tools(client, upstream, model=notes_only),
        }

    shown_with = {case for case, tools in offered.items() if "display_file" in tools}
    assert shown_with == {"every knowledge base", "an attached knowledge base", "chat files"}, (
        f"display_file was offered with {sorted(shown_with)}"
    )
    assert "manage_note" in offered["only a note attached"]


# --- a note attached to a model, with and without the Notes tools -----------------------------


def stored_note_text(actor, note_id: str) -> str:
    with actor.client() as client:
        return client.get(f"/api/v1/notes/{note_id}").json()["data"]["content"]["md"]


def note_titles(actor) -> set[str]:
    with actor.client() as client:
        return {note["title"] for note in client.get("/api/v1/notes/").json()}


def view_then_update(actor, upstream, model: str, note_id: str, content: str) -> dict:
    """What `manage_note` answered the update, after the model viewed the note in the same reply."""
    prompt = f"view then rewrite the note ({uuid.uuid4().hex[:8]})"
    answering = reply.answering(prompt)
    upstream.queue(
        reply.tool_call("manage_note", {"method": "view", "note_id": note_id}, match=answering),
        reply.tool_call(
            "manage_note",
            {"method": "update", "note_id": note_id, "content": content},
            "call_2",
            match=answering,
        ),
        reply.text("done", match=answering),
    )
    with actor.client() as client:
        ask(client, prompt, model=model)
    [*_, final] = [request for request in upstream.chat_requests() if answering(request)]
    results = [entry["content"] for entry in reply.conversation(final) if entry["role"] == "tool"]
    assert len(results) == 2, f"the model's two tool calls did not both run: {final['messages']}"
    return json.loads(results[-1])


def test_a_note_attached_without_the_notes_tools_can_only_be_viewed(attached, admin, upstream):
    reader, note_id = attached["reader"], attached["note_id"]
    note_only = [{"type": "note", "id": note_id, "name": "Lake note"}]
    before = note_titles(reader)
    with preset(admin, note_only, builtinTools={"notes": False}) as model:
        with reader.client() as client:
            specs = offered_tool_specs(client, upstream, model=model)
        viewed = call(reader, upstream, "manage_note", model=model, method="view", note_id=note_id)
        created = call(
            reader,
            upstream,
            "manage_note",
            model=model,
            method="create",
            title="Sneaky",
            content="made by the model",
        )
        updated = view_then_update(reader, upstream, model, note_id, "rewritten by the model")

    assert "search_notes" not in specs, f"the Notes tools were offered: {sorted(specs)}"
    assert specs["manage_note"]["parameters"]["properties"]["method"]["enum"] == ["view"], (
        f"manage_note offers more than viewing for an attached note: {specs['manage_note']}"
    )
    assert (viewed["title"], viewed["content"]) == ("Lake note", "herons at dusk"), viewed
    assert created.get("code") == "read_only", f"the model created a note: {created}"
    assert updated.get("code") == "read_only", f"the model edited an attached note: {updated}"
    assert stored_note_text(reader, note_id) == "herons at dusk"
    assert note_titles(reader) == before, "a note was created through a view-only model"


def test_a_view_only_attached_note_model_still_refuses_notes_the_account_cannot_read(
    attached, admin, make_user, upstream
):
    reader, owner = attached["reader"], make_user()
    with owner.client() as client:
        private = client.post(
            "/api/v1/notes/create", json={"title": "Private", "data": {"content": {"md": "mine"}}}
        ).json()["id"]
    note_only = [{"type": "note", "id": attached["note_id"], "name": "Lake note"}]
    with preset(admin, note_only, builtinTools={"notes": False}) as model:
        refused = call(reader, upstream, "manage_note", model=model, method="view", note_id=private)

    assert refused == {"error": "Access denied"}, f"a view-only model leaked a note: {refused}"


def test_with_the_notes_tools_on_an_attached_note_model_has_the_full_manage_note(
    attached, admin, upstream
):
    reader, note_id = attached["reader"], attached["note_id"]
    note_only = [{"type": "note", "id": note_id, "name": "Lake note"}]
    with preset(admin, note_only) as model:
        with reader.client() as client:
            specs = offered_tool_specs(client, upstream, model=model)
        updated = view_then_update(reader, upstream, model, note_id, "rewritten by the model")
        created = call(
            reader,
            upstream,
            "manage_note",
            model=model,
            method="create",
            title="Fresh note",
            content="made by the model",
        )

    assert "search_notes" in specs, f"the Notes tools were not offered: {sorted(specs)}"
    methods = specs["manage_note"]["parameters"]["properties"]["method"]["enum"]
    assert sorted(methods) == ["create", "update", "view"], methods
    assert updated.get("status") == "success", updated
    assert stored_note_text(reader, note_id) == "rewritten by the model"
    assert created.get("status") == "success", created
    assert "Fresh note" in note_titles(reader)


def test_a_readable_file_is_displayed_at_the_asked_page(library, file_reader, upstream):
    reader = library["reader"]
    own_file = upload(reader, "tide-table.txt", "high water at noon")

    from_knowledge = call(reader, upstream, "display_file", path=library["herons"], page=2)
    from_the_chat = call(
        reader,
        upstream,
        "display_file",
        model=file_reader,
        chat_files=chat_files(own_file),
        path=content_url(own_file),
    )

    shown = {key: from_knowledge.get(key) for key in SHOWN_FIELDS}
    assert shown == {
        "type": "file",
        "source": "open_webui",
        "displayed": True,
        "path": content_url(library["herons"]),
        "name": f"herons-{library['tag']}.md",
        "content_type": "text/plain",
        "page": 2,
    }, f"a knowledge file the account can read was not displayed: {from_knowledge}"
    assert (from_the_chat.get("path"), from_the_chat.get("name")) == (
        content_url(own_file),
        "tide-table.txt",
    ), f"the account's own chat file was not displayed: {from_the_chat}"
    assert "page" not in from_the_chat


def test_display_file_shows_nothing_the_account_cannot_read(library, file_reader, upstream):
    reader, stranger = library["reader"], library["stranger"]
    strangers_file = upload(stranger, "private-log.txt", "not for the reader")

    refused = {
        "another account's knowledge file": call(
            reader, upstream, "display_file", path=library["ledger"]
        ),
        "another account's knowledge file by its URL": call(
            reader, upstream, "display_file", path=content_url(library["ledger"])
        ),
        "another account's chat file": call(
            reader,
            upstream,
            "display_file",
            model=file_reader,
            chat_files=chat_files(strangers_file),
            path=strangers_file,
        ),
        "a missing file": call(reader, upstream, "display_file", path=str(uuid.uuid4())),
    }

    shown = {
        case: result
        for case, result in refused.items()
        if not isinstance(result, dict) or result.get("error") != "File not found"
    }
    assert not shown, f"display_file answered other than 'File not found': {shown}"
