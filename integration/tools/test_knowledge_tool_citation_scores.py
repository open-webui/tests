"""Regression & journey: knowledge tool relevance scores and paragraph-level citations (`[1#2]`).

Fix PR open-webui/open-webui#31307 (merged as `1c813902e`, issue open-webui/open-webui#29776)
in `utils/middleware.py`. With native function calling, `query_knowledge_files` and
`query_chat_files` return a distance per chunk, but the step that groups a tool's chunks into
the reply's citation sources dropped it, so those citations never showed the relevance
percentage that classic retrieval shows for the same knowledge base. Each grouped source now
carries a `distances` list aligned with its documents.

In 0.14.0 (`376e77cee`, `e0eb2297d`, PR #35167 / #35165), multi-paragraph sources in preloaded
RAG and built-in knowledge/file tool results (`query_knowledge_files`, `query_chat_files`,
`view_file`, which absorbed `view_knowledge_file` in `c4ccae698`) number each paragraph as
`[N#P]` in the text handed to the model, include the paragraph-citation instructions in the
default RAG template, preserve `[N#P]` markers in the stored assistant reply and save aligned
`paragraphs` spans (`id`, `start`, `end`) on each stored source alongside the original unmarked
document text. Single-paragraph sources omit `#P` markers and `paragraphs`, multi-chunk hits
from the same file number each chunk, multi-turn chats keep a source's paragraph numbers while
its text is unchanged (dev `61f876c9b`; a changed document takes new numbers above the old ones)
and unauthorized knowledge bases leak neither chunks nor paragraph citations.

The scripted model calls each tool and the test reads the sources stored on the reply, which is
what the citation list renders after a reload. Since dev 98f7a6146 a small chat file goes to the
model whole, unsearched, so the chat file test turns the full-text threshold off.

Twin of e2e/tools/test_knowledge_tool_citation_scores.py.

Discriminates: passes on dev a5f6748ce (all 15 pass after #35838 / `f0dc4732f` fixed the
Markdown Header Text Splitter blank-line collapse from #35835 and `c4ccae698` merged
`view_knowledge_file` into `view_file`). With the relevance-score fix (`1c813902e`) reverted,
both search tools carry no `distances`; mutating `get_source_paragraphs` to disable paragraph
numbering turns all 10 paragraph-citation tests red (5 pass); dropping the per-document
paragraph numbers saved in `get_citation_ids` turns the multi-turn test red (14 pass);
dropping the KB ACL check in `query_knowledge_files` turns the unauthorized-KB test red (14 pass).
"""

from __future__ import annotations

import json
import re
import uuid

import pytest

from harness import upstream as reply
from harness.chat import ChatTurn, ask
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.model_presets import preset_with_capabilities
from harness.python_tools import EVERYONE_READS
from harness.tool_calls import without_citation_context
from harness.upstream import MOCK_MODEL_ID
from harness.web_retrieval import RETRIEVAL_CONFIG

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

NOTES = "Grey herons nest in colonies near water and hunt fish in the shallows."
LEDGER = "The heron survey budget for the spring is four thousand."
MULTI_PARAGRAPHS = [
    "Grey herons build stick nests high in riverside alder trees each spring.",
    "Adult herons stand motionless in shallow water until a trout swims within reach.",
    "Young birds fledge after seven weeks and disperse along nearby drainage ditches.",
]
MULTI_PARAGRAPH_DOC = "\n\n".join(MULTI_PARAGRAPHS)
SECRET_PARAGRAPHS = [
    "Vault canary alpha nine describes a private reserve restricted to admins.",
    "Vault canary beta seven records confidential grey heron nesting coordinates.",
]
SECRET_PARAGRAPH_DOC = "\n\n".join(SECRET_PARAGRAPHS)
PARAGRAPH_INSTRUCTION_SNIPPET = "[1#4]"
SOURCE_ID_RE = re.compile(r'<source id="(\d+)"[^>]*name="([^"]+)"')


def read_grant(account) -> list[dict]:
    return [{"principal_type": "user", "principal_id": account.id, "permission": "read"}]


@pytest.fixture
def library(admin, make_user):
    """A knowledge base of two files shared with a reader; yields the reader, its id, the files."""
    reader = make_user()
    tag = uuid.uuid4().hex[:8]
    with (
        admin.client() as client,
        knowledge_base(client, f"Birds {tag}", read_grant(reader)) as knowledge_id,
    ):
        notes = add_text_file(client, knowledge_id, f"herons-{tag}.txt", NOTES)
        ledger = add_text_file(client, knowledge_id, f"ledger-{tag}.txt", LEDGER)
        yield reader, knowledge_id, {notes, ledger}


@pytest.fixture
def file_reader(admin):
    """A preset that reads a chat's files through tools, so `query_chat_files` is offered."""
    model_id = f"file-reader-{uuid.uuid4().hex[:8]}"
    form = {
        "id": model_id,
        "base_model_id": MOCK_MODEL_ID,
        "name": "File reader",
        "meta": {"capabilities": {"file_upload": True, "file_context": False}},
        "params": {},
        "access_grants": [EVERYONE_READS],
    }
    with admin.client() as client:
        client.post("/api/v1/models/create", json=form).raise_for_status()
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        yield model_id
        client.post("/api/v1/models/model/delete", json={"id": model_id})


@pytest.fixture
def preloaded_model(admin):
    """A preset with Preload files enabled so attached files and collections enter RAG context."""
    with preset_with_capabilities(admin, {"file_upload": True, "file_context": True}) as model_id:
        yield model_id


def run_cited_tool(
    actor,
    upstream,
    tool: str,
    arguments: dict,
    *,
    answer: str | reply.Reply = "done",
    **chat,
) -> tuple[ChatTurn, dict, str]:
    """Run one tool turn and return the chat turn, stored reply and raw tool message content."""
    prompt = f"use {tool} {uuid.uuid4().hex[:8]}"
    answering = reply.answering(prompt)
    closing = answer if isinstance(answer, reply.Reply) else reply.text(answer, match=answering)
    upstream.queue(reply.tool_call(tool, arguments, match=answering), closing)
    with actor.client() as client:
        turn, message = ask(client, prompt, **chat)
    sent = [request for request in upstream.chat_requests() if answering(request)]
    assert sent, f"the provider never received {prompt!r}"
    sent_back = reply.conversation(sent[-1])
    tool_messages = [entry["content"] for entry in sent_back if entry["role"] == "tool"]
    assert tool_messages, f"{tool} never produced a tool result: {sent_back}"
    return turn, message, tool_messages[-1]


def cited_by_tool(actor, upstream, tool: str, arguments: dict, **chat) -> tuple[list, list]:
    """The sources stored on the reply, and the chunks the tool handed the model."""
    _, message, tool_result = run_cited_tool(actor, upstream, tool, arguments, **chat)
    return message.get("sources") or [], json.loads(without_citation_context(tool_result))


def upload_user_file(actor, filename: str, text: str) -> str:
    with actor.client() as client:
        uploaded = client.post(
            "/api/v1/files/",
            params={"process": "true", "process_in_background": "false"},
            files={"file": (filename, text.encode(), "text/plain")},
        )
    assert uploaded.status_code == 200, f"uploading {filename} failed: {uploaded.text}"
    return uploaded.json()["id"]


def assert_every_document_is_scored(sources: list[dict]) -> None:
    assert sources, "the reply cites nothing"
    for source in sources:
        scores = source.get("distances")
        assert scores, f"a cited source carries no relevance scores: {source}"
        assert len(scores) == len(source["document"]), source
        assert all(isinstance(score, (int, float)) for score in scores), scores


def assert_paragraphs_match_document(
    source: dict,
    expected_paragraphs: list[str],
    *,
    citation_id: int = 1,
    expected_ids: list[int] | None = None,
) -> None:
    """Assert a stored source keeps unmarked text and exact paragraph spans aligned to it."""
    assert source.get("citation_ids") == [citation_id], (
        f"expected citation_ids [{citation_id}], got {source.get('citation_ids')}"
    )
    documents = source.get("document") or []
    assert len(documents) == 1, f"expected 1 stored document, got {documents}"
    doc = documents[0]
    assert f"[{citation_id}#" not in doc, f"stored document kept raw paragraph markers: {doc!r}"
    assert len(source.get("metadata") or []) == len(documents), source

    paragraphs_by_doc = source.get("paragraphs")
    assert paragraphs_by_doc and len(paragraphs_by_doc) == len(documents), (
        f"stored source is missing paragraph metadata aligned with document: {source}"
    )
    entries = paragraphs_by_doc[0]
    wanted_ids = expected_ids or list(range(1, len(expected_paragraphs) + 1))
    assert [entry["id"] for entry in entries] == wanted_ids, (
        f"expected paragraph ids {wanted_ids}, got {entries}"
    )
    sliced = [doc[entry["start"] : entry["end"]] for entry in entries]
    assert sliced == expected_paragraphs, (
        f"stored paragraph offsets do not slice to the expected paragraphs: {sliced!r}"
    )


def assert_marked_paragraphs_in_text(
    text: str,
    expected_paragraphs: list[str],
    *,
    citation_id: int = 1,
    start_number: int = 1,
) -> None:
    for offset, paragraph in enumerate(expected_paragraphs):
        marker = f"[{citation_id}#{start_number + offset}] {paragraph}"
        assert marker in text, f"missing paragraph marker {marker!r} in model text: {text!r}"


def source_ids_by_name(text: str) -> dict[str, int]:
    return {name: int(number) for number, name in SOURCE_ID_RE.findall(text)}


# --- narrow: the knowledge search's citations keep their scores -----------------------------


def test_knowledge_file_citations_carry_their_relevance_scores(library, upstream):
    reader, knowledge_id, _ = library

    sources, _ = cited_by_tool(
        reader,
        upstream,
        "query_knowledge_files",
        {"query": "heron", "knowledge_ids": [knowledge_id], "count": 10},
    )

    assert_every_document_is_scored(sources)


def test_chat_file_citations_carry_their_relevance_scores(
    admin, preserve, library, file_reader, upstream
):
    reader, _, file_ids = library
    preserve(RETRIEVAL_CONFIG)
    # since 98f7a6146 a small chat file goes whole, unsearched and so unscored
    with admin.client() as client:
        saved = client.post(RETRIEVAL_CONFIG[1], json={"RAG_FULL_TEXT_THRESHOLD": 0})
        assert saved.status_code == 200, saved.text
    files = [{"type": "file", "id": file_id, "name": file_id} for file_id in sorted(file_ids)]

    sources, _ = cited_by_tool(
        reader, upstream, "query_chat_files", {"query": "heron"}, model=file_reader, files=files
    )

    assert_every_document_is_scored(sources)


# --- broad: the scores are the tool's own, one per chunk, grouped by file -------------------


def test_each_score_is_the_distance_the_tool_returned(library, upstream):
    reader, knowledge_id, file_ids = library

    sources, chunks = cited_by_tool(
        reader,
        upstream,
        "query_knowledge_files",
        {"query": "heron", "knowledge_ids": [knowledge_id], "count": 10},
    )

    returned = {(chunk["file_id"], chunk["content"], chunk["distance"]) for chunk in chunks}
    cited = {
        (source["source"]["id"], document, score)
        for source in sources
        for document, score in zip(source["document"], source["distances"])
    }
    assert cited == returned
    assert {source["source"]["id"] for source in sources} == file_ids


# --- nearby: the citations themselves are unchanged -----------------------------------------


def test_the_citations_still_name_their_files_and_text(library, upstream):
    reader, knowledge_id, file_ids = library

    sources, _ = cited_by_tool(
        reader,
        upstream,
        "query_knowledge_files",
        {"query": "heron", "knowledge_ids": [knowledge_id], "count": 10},
    )

    assert {source["source"]["id"] for source in sources} == file_ids
    assert {document for source in sources for document in source["document"]} == {NOTES, LEDGER}
    for source in sources:
        assert len(source["metadata"]) == len(source["document"])


def test_an_empty_search_cites_nothing(admin, make_user, upstream):
    reader = make_user()
    with (
        admin.client() as client,
        knowledge_base(client, f"Empty {uuid.uuid4().hex[:8]}", read_grant(reader)) as knowledge_id,
    ):
        sources, chunks = cited_by_tool(
            reader,
            upstream,
            "query_knowledge_files",
            {"query": "heron", "knowledge_ids": [knowledge_id]},
        )

    assert chunks == []
    assert sources == []


# --- 0.14.0 paragraph-level citations: tools, preloaded RAG, boundaries & ACLs --------------


@pytest.mark.parametrize(
    ("tool", "scope"),
    [
        pytest.param("query_knowledge_files", "knowledge", id="query_knowledge_files"),
        pytest.param("query_chat_files", "chat", id="query_chat_files"),
        pytest.param("view_file", "knowledge", id="view_file-knowledge"),
        pytest.param("view_file", "chat", id="view_file-chat"),
    ],
)
def test_multi_paragraph_tool_citations_mark_and_store_paragraphs(
    tool, scope, admin, make_user, preserve, file_reader, upstream
):
    reader = make_user()
    tag = uuid.uuid4().hex[:8]
    filename = f"heron-guide-{tag}.txt"
    kb_name = f"Heron guide {tag}"
    answer_text = "Adult herons stand motionless until a trout swims within reach [1#2]."
    with (
        admin.client() as client,
        knowledge_base(client, kb_name, read_grant(reader)) as knowledge_id,
    ):
        chat_options: dict = {}
        if tool == "view_file" and scope == "chat":
            file_id = upload_user_file(reader, filename, MULTI_PARAGRAPH_DOC)
            arguments = {"file_id": file_id}
            chat_options = {
                "model": file_reader,
                "chat_files": [{"type": "file", "id": file_id, "name": filename}],
            }
        else:
            file_id = add_text_file(client, knowledge_id, filename, MULTI_PARAGRAPH_DOC)
            if tool == "query_knowledge_files":
                arguments = {"query": "heron trout", "knowledge_ids": [knowledge_id], "count": 5}
            elif tool == "view_file":
                arguments = {"file_id": file_id}
            else:
                preserve(RETRIEVAL_CONFIG)
                # keep chat files on the searched path rather than full-text preload
                saved = client.post(RETRIEVAL_CONFIG[1], json={"RAG_FULL_TEXT_THRESHOLD": 0})
                assert saved.status_code == 200, saved.text
                arguments = {"query": "heron trout"}
                chat_options = {
                    "model": file_reader,
                    "files": [{"type": "file", "id": file_id, "name": filename}],
                }

        _, message, raw_tool_result = run_cited_tool(
            reader, upstream, tool, arguments, answer=answer_text, **chat_options
        )

    assert PARAGRAPH_INSTRUCTION_SNIPPET in raw_tool_result, (
        f"{tool} omitted paragraph-citation instructions from the tool context: {raw_tool_result!r}"
    )
    assert f'<source id="1" name="{filename}"' in raw_tool_result, (
        f"{tool} omitted the <source id='1'> tag for {filename}: {raw_tool_result!r}"
    )
    payload = json.loads(without_citation_context(raw_tool_result))
    shown_content = (
        payload["content"]
        if isinstance(payload, dict)
        else "\n\n".join(c["content"] for c in payload)
    )
    assert_marked_paragraphs_in_text(shown_content, MULTI_PARAGRAPHS, citation_id=1)

    assert message.get("content") == answer_text, (
        f"stored reply altered the [1#2] citation marker: {message.get('content')!r}"
    )
    sources = message.get("sources") or []
    assert len(sources) == 1, f"expected 1 stored source for {tool}, got {sources}"
    source = sources[0]
    assert source["source"]["id"] == file_id
    assert source["source"]["name"] == filename
    assert_paragraphs_match_document(source, MULTI_PARAGRAPHS, citation_id=1)
    assert source["document"][0] == MULTI_PARAGRAPH_DOC
    if tool == "view_file" and scope == "knowledge":
        assert source["metadata"][0].get("knowledge_name") == kb_name
    elif tool == "view_file" and scope == "chat":
        assert "knowledge_name" not in source["metadata"][0]
    if tool in ("query_knowledge_files", "query_chat_files"):
        assert_every_document_is_scored(sources)


@pytest.mark.parametrize("attachment_kind", ["collection", "file"])
def test_preloaded_rag_citations_mark_and_store_paragraphs(
    attachment_kind, admin, make_user, preloaded_model, upstream
):
    """open-webui/open-webui#35835 (red on dev c4588285f for knowledge collections)."""
    reader = make_user()
    tag = uuid.uuid4().hex[:8]
    filename = f"heron-rag-{tag}.txt"
    collection_name = f"Heron RAG {tag}"
    question = f"How do adult herons catch fish? {tag}"
    answer_text = "Adult herons wait motionless in shallow water for trout [1#2]."
    answering = reply.answering(question)

    with admin.client() as admin_client:
        if attachment_kind == "collection":
            with knowledge_base(admin_client, collection_name, read_grant(reader)) as knowledge_id:
                file_id = add_text_file(admin_client, knowledge_id, filename, MULTI_PARAGRAPH_DOC)
                attachment = {"type": "collection", "id": knowledge_id, "name": collection_name}
                upstream.queue(reply.text(answer_text, match=answering))
                with reader.client() as reader_client:
                    _, message = ask(
                        reader_client, question, model=preloaded_model, files=[attachment]
                    )
                expected_source_id = knowledge_id
                expected_source_name = collection_name
        else:
            file_id = upload_user_file(reader, filename, MULTI_PARAGRAPH_DOC)
            attachment = {"type": "file", "id": file_id, "name": filename}
            upstream.queue(reply.text(answer_text, match=answering))
            with reader.client() as reader_client:
                _, message = ask(reader_client, question, model=preloaded_model, files=[attachment])
            expected_source_id = file_id
            expected_source_name = filename

    sent = [request for request in upstream.chat_requests() if answering(request)]
    assert sent, f"provider never received {question!r}"
    prompt_blob = "\n".join(str(entry.get("content")) for entry in sent[-1]["messages"])
    assert PARAGRAPH_INSTRUCTION_SNIPPET in prompt_blob, (
        f"preloaded RAG ({attachment_kind}) omitted paragraph citation instructions: "
        f"{prompt_blob!r}"
    )
    assert f'<source id="1" name="{expected_source_name}"' in prompt_blob, (
        f"preloaded RAG ({attachment_kind}) omitted <source id='1'> for "
        f"{expected_source_name}: {prompt_blob!r}"
    )
    assert_marked_paragraphs_in_text(prompt_blob, MULTI_PARAGRAPHS, citation_id=1)

    assert message.get("content") == answer_text, (
        f"stored RAG reply lost the [1#2] citation marker: {message.get('content')!r}"
    )
    sources = message.get("sources") or []
    assert len(sources) == 1, f"expected 1 stored source for {attachment_kind}, got {sources}"
    source = sources[0]
    assert source["source"]["id"] == expected_source_id
    assert source["source"]["name"] == expected_source_name
    assert source["metadata"][0]["file_id"] == file_id
    assert source["metadata"][0]["name"] == filename
    assert_paragraphs_match_document(source, MULTI_PARAGRAPHS, citation_id=1)
    assert source["document"][0] == MULTI_PARAGRAPH_DOC


def test_single_paragraph_sources_omit_paragraph_markers_while_multi_paragraph_sources_include_them(
    admin, make_user, upstream
):
    """open-webui/open-webui#35835 (red on dev c4588285f)."""
    reader = make_user()
    tag = uuid.uuid4().hex[:8]
    single_name = f"single-{tag}.txt"
    multi_name = f"multi-{tag}.txt"

    def write_reply(request_body: dict) -> str:
        tool_text = "\n".join(
            str(entry.get("content"))
            for entry in reply.conversation(request_body)
            if entry.get("role") == "tool"
        )
        ids = source_ids_by_name(tool_text)
        return (
            f"Herons nest in colonies [{ids[single_name]}] and ambush trout [{ids[multi_name]}#2]."
        )

    with (
        admin.client() as client,
        knowledge_base(client, f"Mixed {tag}", read_grant(reader)) as knowledge_id,
    ):
        single_id = add_text_file(client, knowledge_id, single_name, NOTES)
        multi_id = add_text_file(client, knowledge_id, multi_name, MULTI_PARAGRAPH_DOC)
        prompt = f"compare single and multi {tag}"
        answering = reply.answering(prompt)
        upstream.queue(
            reply.tool_call(
                "query_knowledge_files",
                {"query": "heron", "knowledge_ids": [knowledge_id], "count": 10},
                match=answering,
            ),
            reply.text(write_reply, match=answering),
        )
        with reader.client() as reader_client:
            _, message = ask(reader_client, prompt)

    sent = [request for request in upstream.chat_requests() if answering(request)]
    tool_result = [
        entry["content"] for entry in reply.conversation(sent[-1]) if entry["role"] == "tool"
    ][-1]
    ids = source_ids_by_name(tool_result)
    assert set(ids) == {single_name, multi_name}, (
        f"missing sources in tool context: {tool_result!r}"
    )
    chunks_by_file = {
        chunk["file_id"]: chunk["content"]
        for chunk in json.loads(without_citation_context(tool_result))
    }

    single_citation_id = ids[single_name]
    multi_citation_id = ids[multi_name]
    assert f"[{single_citation_id}#" not in chunks_by_file[single_id], (
        "single-paragraph source unexpectedly received paragraph markers: "
        f"{chunks_by_file[single_id]!r}"
    )
    assert chunks_by_file[single_id] == NOTES
    assert_marked_paragraphs_in_text(
        chunks_by_file[multi_id], MULTI_PARAGRAPHS, citation_id=multi_citation_id
    )

    expected_reply = (
        f"Herons nest in colonies [{single_citation_id}] and ambush trout [{multi_citation_id}#2]."
    )
    assert message.get("content") == expected_reply
    sources_by_file = {source["source"]["id"]: source for source in message.get("sources") or []}
    assert set(sources_by_file) == {single_id, multi_id}

    single_source = sources_by_file[single_id]
    assert single_source.get("citation_ids") == [single_citation_id]
    assert "paragraphs" not in single_source, (
        f"single-paragraph source should not store paragraphs metadata: {single_source}"
    )

    multi_source = sources_by_file[multi_id]
    assert_paragraphs_match_document(multi_source, MULTI_PARAGRAPHS, citation_id=multi_citation_id)


def test_multiple_single_paragraph_chunks_from_one_file_get_paragraph_markers(
    admin, make_user, preserve, upstream
):
    reader = make_user()
    tag = uuid.uuid4().hex[:8]
    filename = f"chunked-{tag}.txt"
    chunk_texts = [
        "Grey herons forage along tidal estuaries during low autumn tides.",
        "Young herons practice striking minnows along quiet willow canals.",
    ]
    preserve(RETRIEVAL_CONFIG)
    with (
        admin.client() as client,
        knowledge_base(client, f"Chunked {tag}", read_grant(reader)) as knowledge_id,
    ):
        saved = client.post(
            RETRIEVAL_CONFIG[1],
            json={
                "TEXT_SPLITTER": "",
                "ENABLE_MARKDOWN_HEADER_TEXT_SPLITTER": False,
                "CHUNK_SIZE": 75,
                "CHUNK_OVERLAP": 0,
                "CHUNK_MIN_SIZE_TARGET": 0,
            },
        )
        assert saved.status_code == 200, saved.text
        file_id = add_text_file(client, knowledge_id, filename, "\n\n".join(chunk_texts))
        _, message, raw_tool_result = run_cited_tool(
            reader,
            upstream,
            "query_knowledge_files",
            {"query": "heron", "knowledge_ids": [knowledge_id], "count": 10},
            answer="Herons forage on estuaries [1#1] and canals [1#2].",
        )

    chunks = json.loads(without_citation_context(raw_tool_result))
    assert len(chunks) == 2, f"expected 2 chunks from one file, got {chunks}"
    assert chunks[0]["content"].startswith("[1#1] "), chunks
    assert chunks[1]["content"].startswith("[1#2] "), chunks

    sources = message.get("sources") or []
    assert len(sources) == 1, f"expected chunks grouped into 1 source, got {sources}"
    source = sources[0]
    assert source["source"]["id"] == file_id
    assert source["citation_ids"] == [1, 1]
    assert len(source["document"]) == 2
    assert len(source["distances"]) == 2
    paragraphs = source.get("paragraphs")
    assert paragraphs and len(paragraphs) == 2, source
    assert [[entry["id"] for entry in doc_paras] for doc_paras in paragraphs] == [[1], [2]]
    sliced = {
        doc[doc_paras[0]["start"] : doc_paras[0]["end"]]
        for doc, doc_paras in zip(source["document"], paragraphs)
    }
    assert sliced == set(chunk_texts), f"chunk paragraph spans mismatch: {sliced!r}"
    assert message.get("content") == "Herons forage on estuaries [1#1] and canals [1#2]."


def test_a_source_keeps_its_paragraph_numbers_across_turns_until_its_text_changes(
    admin, make_user, upstream
):
    reader = make_user()
    tag = uuid.uuid4().hex[:8]
    filename = f"series-{tag}.txt"
    answers = [
        "Herons ambush trout in the shallows [1#2].",
        "On a second look, the ambush is still paragraph two [1#2].",
        "After the rewrite, the ambush moved to paragraph five [1#5].",
    ]
    rewritten = [
        MULTI_PARAGRAPHS[0],
        "Adult herons stand motionless in shallow water until a perch swims within reach.",
        MULTI_PARAGRAPHS[2],
    ]
    history: list[dict] = []
    turns = []

    with (
        admin.client() as client,
        knowledge_base(client, f"Series {tag}", read_grant(reader)) as knowledge_id,
    ):
        file_id = add_text_file(client, knowledge_id, filename, MULTI_PARAGRAPH_DOC)
        for index, answer in enumerate(answers):
            if index == 2:
                edited = client.post(
                    f"/api/v1/files/{file_id}/data/content/update",
                    json={"content": "\n\n".join(rewritten)},
                )
                assert edited.status_code == 200, edited.text
            chat = {}
            if turns:
                chat = {
                    "chat_id": turns[-1][0].chat_id,
                    "parent_id": turns[-1][0].assistant_message_id,
                    "history": list(history),
                }
            turn, stored, raw = run_cited_tool(
                reader, upstream, "view_file", {"file_id": file_id}, answer=answer, **chat
            )
            turns.append((turn, stored, raw))
            history += [
                {"role": "user", "content": f"read the heron guide {index}"},
                {"role": "assistant", "content": answer},
            ]

    shown = [json.loads(without_citation_context(raw))["content"] for _, _, raw in turns]
    # The unchanged document keeps its numbers, so the next question shows [1#1] again.
    assert_marked_paragraphs_in_text(shown[0], MULTI_PARAGRAPHS, citation_id=1, start_number=1)
    assert_marked_paragraphs_in_text(shown[1], MULTI_PARAGRAPHS, citation_id=1, start_number=1)
    # A changed document of the same source takes new numbers above the old ones.
    assert_marked_paragraphs_in_text(shown[2], rewritten, citation_id=1, start_number=4)
    for number in (1, 2, 3):
        assert f"[1#{number}] " not in shown[2], (
            f"the rewritten document reused paragraph number [1#{number}]: {shown[2]!r}"
        )

    for (_, stored, _), answer in zip(turns, answers):
        assert stored.get("content") == answer
    assert_paragraphs_match_document(
        turns[0][1]["sources"][0], MULTI_PARAGRAPHS, citation_id=1, expected_ids=[1, 2, 3]
    )
    assert_paragraphs_match_document(
        turns[1][1]["sources"][0], MULTI_PARAGRAPHS, citation_id=1, expected_ids=[1, 2, 3]
    )
    assert_paragraphs_match_document(
        turns[2][1]["sources"][0], rewritten, citation_id=1, expected_ids=[4, 5, 6]
    )


def test_unauthorized_knowledge_base_leaks_no_paragraph_citations(
    admin, make_user, preloaded_model, upstream
):
    reader = make_user()
    tag = uuid.uuid4().hex[:8]
    allowed_name = f"allowed-{tag}.txt"
    secret_name = f"secret-{tag}.txt"

    with (
        admin.client() as client,
        knowledge_base(client, f"Allowed {tag}", read_grant(reader)) as allowed_kb,
        knowledge_base(client, f"Secret {tag}", []) as secret_kb,
    ):
        allowed_file_id = add_text_file(client, allowed_kb, allowed_name, MULTI_PARAGRAPH_DOC)
        secret_file_id = add_text_file(client, secret_kb, secret_name, SECRET_PARAGRAPH_DOC)

        # 1. Tool query targeting only the unauthorized KB cites nothing
        _, secret_only_reply, secret_only_raw = run_cited_tool(
            reader,
            upstream,
            "query_knowledge_files",
            {"query": "vault canary heron", "knowledge_ids": [secret_kb], "count": 10},
        )
        assert json.loads(without_citation_context(secret_only_raw)) == []
        assert secret_only_reply.get("sources") in (None, [])
        for canary in SECRET_PARAGRAPHS:
            assert canary not in secret_only_raw

        # 2. Mixed tool query returns chunks and sources only from the authorized KB
        _, mixed_reply, mixed_raw = run_cited_tool(
            reader,
            upstream,
            "query_knowledge_files",
            {"query": "heron vault canary", "knowledge_ids": [allowed_kb, secret_kb], "count": 10},
            answer="Only allowed notes apply [1].",
        )
        mixed_chunks = json.loads(without_citation_context(mixed_raw))
        assert {chunk["file_id"] for chunk in mixed_chunks} == {allowed_file_id}
        assert secret_file_id not in mixed_raw and secret_name not in mixed_raw
        for canary in SECRET_PARAGRAPHS:
            assert canary not in mixed_raw
        mixed_sources = mixed_reply.get("sources") or []
        assert [source["source"]["id"] for source in mixed_sources] == [allowed_file_id]

        # 3. Direct file read marks paragraphs for the authorized file, refuses the unauthorized one
        _, allowed_view_reply, allowed_view_raw = run_cited_tool(
            reader,
            upstream,
            "view_file",
            {"file_id": allowed_file_id},
            answer="Allowed file paragraph two [1#2].",
        )
        allowed_view_content = json.loads(without_citation_context(allowed_view_raw))["content"]
        assert_marked_paragraphs_in_text(allowed_view_content, MULTI_PARAGRAPHS, citation_id=1)
        assert_paragraphs_match_document(
            allowed_view_reply["sources"][0], MULTI_PARAGRAPHS, citation_id=1
        )

        _, view_reply, view_raw = run_cited_tool(
            reader,
            upstream,
            "view_file",
            {"file_id": secret_file_id},
        )
        assert "error" in json.loads(without_citation_context(view_raw))
        assert "<source " not in view_raw
        assert view_reply.get("sources") in (None, [])
        for canary in SECRET_PARAGRAPHS:
            assert canary not in view_raw

        # 4. Preloaded RAG attaching authorized and unauthorized items cites only the authorized KB
        question = f"What do the vault notes say about herons? {tag}"
        answering = reply.answering(question)
        upstream.queue(reply.text("Only the allowed guide is cited [1].", match=answering))
        with reader.client() as reader_client:
            _, rag_reply = ask(
                reader_client,
                question,
                model=preloaded_model,
                files=[
                    {"type": "collection", "id": allowed_kb, "name": f"Allowed {tag}"},
                    {"type": "collection", "id": secret_kb, "name": f"Secret {tag}"},
                    {"type": "file", "id": secret_file_id, "name": secret_name},
                ],
            )
        sent = [request for request in upstream.chat_requests() if answering(request)]
        assert sent, f"provider never received {question!r}"
        rag_prompt = "\n".join(str(entry.get("content")) for entry in sent[-1]["messages"])
        assert f'<source id="1" name="Allowed {tag}"' in rag_prompt
        assert secret_file_id not in rag_prompt and secret_name not in rag_prompt
        for canary in SECRET_PARAGRAPHS:
            assert canary not in rag_prompt
        rag_sources = rag_reply.get("sources") or []
        assert [source["source"]["id"] for source in rag_sources] == [allowed_kb]
        assert {meta["file_id"] for meta in rag_sources[0]["metadata"]} == {allowed_file_id}
