"""Journey: native audio and video input capabilities (`audio_input` and `video_input`).

Commit 6a22ce070f added model capabilities for sending attached audio and video files directly to
the model provider instead of transcribing or retrieving them through file context. Both
capabilities default to off so providers that do not accept native media keep receiving plain
messages. When `audio_input` is ticked, attached WAV and MP3 files reach an OpenAI-compatible
provider as base64 `input_audio` parts (replayed on later turns), reach a Responses API provider
as `input_audio` parts with `audio_url` data URLs (fix 78405bce1d, #37399 / #37386) and reach an
Ollama provider in the user message's `images` list. When `video_input` is ticked, attached MP4
and WebM files reach the provider as base64 `video_url` data URLs, while `.ts` source files
arriving as `video/mp2t` stay out. Files sent natively are skipped by RAG file context retrieval
while non-media files attached beside them are still injected. Another account's private media is
dropped before saving on a chat and falls back to a placeholder when referenced inline without
leaking bytes. Missing media falls back to a placeholder text part too. Large `input_audio` and
`video_url` parts count as a fixed token cost in context usage rather than by base64 text length.

ffmpeg is not required by these tests. Non-WAV/MP3 transcoding through `convert_audio_to_wav` is
therefore not exercised here.

Discriminates: passes on dev da0363513c (8/8). `test_responses_api_forwards_native_input_audio`
fails on 78405bce1d~1 (Responses API receives the Chat Completions nested `input_audio` shape
without `audio_url`). In a backend copy with `media_files` injection in `middleware.py` disabled
and `'input_audio', 'video_url'` removed from `_estimate_messages_tokens` in
`context_compaction.py`, all 8 tests fail. In a second backend copy keeping injection intact while
undoing `media_file_ids` RAG exclusion, Responses `input_audio` forwarding, Ollama `input_audio`
mapping to `images` and the `video/mp2t` exclusion in `get_media_capability`, the four matching
tests fail and the other four pass.
"""

from __future__ import annotations

import base64
import contextlib
import io
import uuid
import wave
from typing import Iterator

import httpx
import pytest

from harness import responses_provider as responses_api
from harness import upstream as reply
from harness.chat import ask
from harness.chat_history import seed_chat
from harness.ollama_provider import OLLAMA_CONFIG, chat_stream, connect_ollama, serve_ollama
from harness.python_tools import EVERYONE_READS
from harness.second_provider import OPENAI_CONFIG
from harness.upstream import MOCK_MODEL_ID, conversation

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
OLLAMA_MODEL = "audio-llama:latest"


def _make_wav() -> bytes:
    """A minimal valid 16 kHz mono 16-bit PCM WAV clip."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 320)
    return buf.getvalue()


# Minimal MPEG-1 Layer 3 frame (44.1 kHz, 128 kbps, 417 bytes)
MP3_BYTES = b"\xff\xfb\x90\x00" + b"\x00" * 413
# Minimal ISO BMFF MP4 container (`ftyp` + empty `mdat`)
MP4_BYTES = b"\x00\x00\x00\x14ftypisom\x00\x00\x02\x00isom\x00\x00\x00\x08mdat"
# Minimal EBML header declaring the `webm` DocType
WEBM_BYTES = b"\x1a\x45\xdf\xa3\x93\x42\x82\x84webm\x42\x87\x81\x02\x42\x85\x81\x02"
WAV_BYTES = _make_wav()
TS_SOURCE_BYTES = b"export const greeting: string = 'hello';\n"


@contextlib.contextmanager
def media_preset(
    admin,
    capabilities: dict | None = None,
    *,
    base_model: str = MOCK_MODEL_ID,
) -> Iterator[str]:
    """A workspace model preset over `base_model` with the given `capabilities`."""
    model_id = f"media-{uuid.uuid4().hex[:8]}"
    form = {
        "id": model_id,
        "name": model_id,
        "base_model_id": base_model,
        "meta": {"capabilities": capabilities} if capabilities is not None else {},
        "params": {"function_calling": "native"},
        "access_grants": [EVERYONE_READS],
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
        assert created.status_code == 200, f"creating preset {model_id} failed: {created.text}"
        try:
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
            yield model_id
        finally:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


def upload_media(
    client: httpx.Client,
    filename: str,
    data: bytes,
    content_type: str,
    *,
    process: bool = False,
) -> dict:
    """Upload a file and return the attachment item shape the web client sends in chat."""
    params = (
        {"process": "true", "process_in_background": "false"} if process else {"process": "false"}
    )
    uploaded = client.post(
        "/api/v1/files/",
        params=params,
        files={"file": (filename, data, content_type)},
    )
    assert uploaded.status_code == 200, f"uploading {filename} failed: {uploaded.text}"
    stored = uploaded.json()
    return {
        "type": "file",
        "id": stored["id"],
        "url": f"/api/v1/files/{stored['id']}",
        "name": filename,
        "content_type": (stored.get("meta") or {}).get("content_type") or content_type,
        "size": len(data),
        "status": "uploaded",
    }


def _request_for(upstream, prompt: str) -> dict:
    matches = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
    assert matches, f"the provider never received a request for {prompt!r}"
    return matches[-1]


def _user_parts(request: dict, index: int = -1) -> list[dict]:
    users = [entry for entry in conversation(request) if entry.get("role") == "user"]
    assert users, f"no user message reached the provider: {request}"
    content = users[index].get("content")
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": str(content)}]


def _parts_of_type(parts: list[dict], part_type: str) -> list[dict]:
    return [part for part in parts if isinstance(part, dict) and part.get("type") == part_type]


def test_native_audio_and_video_capabilities_default_off_and_are_gated_separately(
    admin, make_user, upstream
):
    account = make_user()
    tag = uuid.uuid4().hex[:6]
    default_prompt = f"check defaults {tag}"
    audio_only_prompt = f"audio only {tag}"
    video_only_prompt = f"video only {tag}"

    upstream.queue(
        reply.text("default ok", match=reply.answering(default_prompt)),
        reply.text("audio ok", match=reply.answering(audio_only_prompt)),
        reply.text("video ok", match=reply.answering(video_only_prompt)),
    )

    with (
        media_preset(admin, {"audio_input": True}) as audio_model,
        media_preset(admin, {"video_input": True}) as video_model,
        account.client() as client,
    ):
        wav = upload_media(client, "clip.wav", WAV_BYTES, "audio/wav")
        mp4 = upload_media(client, "clip.mp4", MP4_BYTES, "video/mp4")
        ts_file = upload_media(client, "index.ts", TS_SOURCE_BYTES, "video/mp2t")

        ask(client, default_prompt, model=MOCK_MODEL_ID, message_files=[wav, mp4])
        ask(client, audio_only_prompt, model=audio_model, message_files=[wav, mp4])
        ask(client, video_only_prompt, model=video_model, message_files=[wav, mp4, ts_file])

    default_parts = _user_parts(_request_for(upstream, default_prompt))
    assert not _parts_of_type(default_parts, "input_audio"), (
        f"a default model received native input_audio with audio_input off: {default_parts}"
    )
    assert not _parts_of_type(default_parts, "video_url"), (
        f"a default model received native video_url with video_input off: {default_parts}"
    )

    audio_only_parts = _user_parts(_request_for(upstream, audio_only_prompt))
    assert len(_parts_of_type(audio_only_parts, "input_audio")) == 1, (
        f"an audio_input model did not receive the WAV as input_audio: {audio_only_parts}"
    )
    assert not _parts_of_type(audio_only_parts, "video_url"), (
        f"an audio_input-only model received video_url: {audio_only_parts}"
    )

    video_only_parts = _user_parts(_request_for(upstream, video_only_prompt))
    assert not _parts_of_type(video_only_parts, "input_audio"), (
        f"a video_input-only model received input_audio: {video_only_parts}"
    )
    video_parts = _parts_of_type(video_only_parts, "video_url")
    assert len(video_parts) == 1, (
        f"only the MP4 (not video/mp2t .ts) should reach a video_input model: {video_parts}"
    )
    assert video_parts[0]["video_url"]["url"].startswith("data:video/mp4;base64,"), video_parts


def test_audio_input_sends_wav_and_mp3_natively_and_replays_across_turns(
    admin, make_user, upstream
):
    account = make_user()
    tag = uuid.uuid4().hex[:6]
    first_prompt = f"listen to the wav {tag}"
    second_prompt = f"now compare the mp3 {tag}"

    upstream.queue(
        reply.text("heard wav", match=reply.answering(first_prompt)),
        reply.text("heard both", match=reply.answering(second_prompt)),
    )

    with media_preset(admin, {"audio_input": True}) as audio_model, account.client() as client:
        wav = upload_media(client, "voice.wav", WAV_BYTES, "audio/wav")
        mp3 = upload_media(client, "song.mp3", MP3_BYTES, "audio/mpeg")

        turn1, reply1 = ask(client, first_prompt, model=audio_model, message_files=[wav])
        _, reply2 = ask(
            client,
            second_prompt,
            model=audio_model,
            chat_id=turn1.chat_id,
            parent_id=turn1.assistant_message_id,
            message_files=[mp3],
        )

    assert reply1["content"] == "heard wav"
    assert reply2["content"] == "heard both"

    expected_wav = {"data": base64.b64encode(WAV_BYTES).decode(), "format": "wav"}
    expected_mp3 = {"data": base64.b64encode(MP3_BYTES).decode(), "format": "mp3"}

    first_parts = _user_parts(_request_for(upstream, first_prompt))
    assert any(first_prompt in p.get("text", "") for p in _parts_of_type(first_parts, "text")), (
        f"the user prompt text was lost beside input_audio: {first_parts}"
    )
    assert [p["input_audio"] for p in _parts_of_type(first_parts, "input_audio")] == [
        expected_wav
    ], f"the uploaded WAV did not reach the provider as base64 wav input_audio: {first_parts}"

    second_req = _request_for(upstream, second_prompt)
    replayed_turn1 = _user_parts(second_req, index=0)
    turn2_parts = _user_parts(second_req, index=1)
    assert [p["input_audio"] for p in _parts_of_type(replayed_turn1, "input_audio")] == [
        expected_wav
    ], f"turn 1's WAV was not replayed as input_audio on turn 2: {replayed_turn1}"
    assert [p["input_audio"] for p in _parts_of_type(turn2_parts, "input_audio")] == [
        expected_mp3
    ], f"turn 2's MP3 did not reach the provider as base64 mp3 input_audio: {turn2_parts}"


def test_video_input_sends_mp4_and_webm_as_base64_video_urls(admin, make_user, upstream):
    account = make_user()
    tag = uuid.uuid4().hex[:6]
    prompt = f"describe both videos {tag}"
    upstream.queue(reply.text("saw both clips", match=reply.answering(prompt)))

    with media_preset(admin, {"video_input": True}) as video_model, account.client() as client:
        mp4 = upload_media(client, "sample.mp4", MP4_BYTES, "video/mp4")
        webm = upload_media(client, "sample.webm", WEBM_BYTES, "video/webm")
        _, answer = ask(client, prompt, model=video_model, message_files=[mp4, webm])

    assert answer["content"] == "saw both clips"
    parts = _user_parts(_request_for(upstream, prompt))
    assert any(prompt in p.get("text", "") for p in _parts_of_type(parts, "text")), parts
    urls = [p["video_url"]["url"] for p in _parts_of_type(parts, "video_url")]
    assert urls == [
        f"data:video/mp4;base64,{base64.b64encode(MP4_BYTES).decode()}",
        f"data:video/webm;base64,{base64.b64encode(WEBM_BYTES).decode()}",
    ], f"the uploaded videos did not reach the provider as base64 video_url data URLs: {urls}"


def test_native_media_skips_rag_file_context_while_other_files_still_inject(
    admin, make_user, upstream
):
    account = make_user()
    tag = uuid.uuid4().hex[:6]
    audio_transcript = f"AUDIO_TRANSCRIPT_MARKER_{tag}"
    video_transcript = f"VIDEO_TRANSCRIPT_MARKER_{tag}"
    note_text = f"PLAIN_NOTE_MARKER_{tag}"
    native_prompt = f"check native bypass {tag}"
    fallback_prompt = f"check fallback retrieval {tag}"

    upstream.queue(
        reply.text("native answer", match=reply.answering(native_prompt)),
        reply.text("fallback answer", match=reply.answering(fallback_prompt)),
    )

    with (
        media_preset(
            admin, {"audio_input": True, "video_input": True, "file_context": True}
        ) as native_model,
        media_preset(admin, {"file_context": True}) as fallback_model,
        account.client() as client,
    ):
        wav = upload_media(client, "memo.wav", WAV_BYTES, "audio/wav")
        mp4 = upload_media(client, "demo.mp4", MP4_BYTES, "video/mp4")
        note = upload_media(client, "notes.txt", note_text.encode(), "text/plain", process=True)

        # Store transcripts on the media files to prove RAG skips them only when sent natively
        for file_item, transcript in ((wav, audio_transcript), (mp4, video_transcript)):
            saved = client.post(
                f"/api/v1/files/{file_item['id']}/data/content/update",
                json={"content": transcript},
            )
            assert saved.status_code == 200, saved.text

        attached = [{**item, "context": "full"} for item in (wav, mp4, note)]
        ask(client, native_prompt, model=native_model, chat_files=attached)
        ask(client, fallback_prompt, model=fallback_model, chat_files=attached)

    native_req = _request_for(upstream, native_prompt)
    native_parts = _user_parts(native_req)
    assert len(_parts_of_type(native_parts, "input_audio")) == 1, native_parts
    assert len(_parts_of_type(native_parts, "video_url")) == 1, native_parts
    native_wire = str(native_req["messages"])
    assert note_text in native_wire, (
        "the plain text file beside native media was dropped from file context retrieval"
    )
    assert audio_transcript not in native_wire, (
        "an audio file already sent as input_audio also had its transcript injected by RAG"
    )
    assert video_transcript not in native_wire, (
        "a video file already sent as video_url also had its transcript injected by RAG"
    )

    fallback_req = _request_for(upstream, fallback_prompt)
    fallback_parts = _user_parts(fallback_req)
    assert not _parts_of_type(fallback_parts, "input_audio"), fallback_parts
    assert not _parts_of_type(fallback_parts, "video_url"), fallback_parts
    fallback_wire = str(fallback_req["messages"])
    assert note_text in fallback_wire
    assert audio_transcript in fallback_wire, (
        "with audio_input off the audio file's transcript was not retrieved by file context"
    )
    assert video_transcript in fallback_wire, (
        "with video_input off the video file's transcript was not retrieved by file context"
    )


def test_foreign_or_missing_media_falls_back_without_leaking_bytes(admin, make_user, upstream):
    owner = make_user()
    stranger = make_user()
    tag = uuid.uuid4().hex[:6]
    prompt = f"try foreign media {tag}"
    inline_prompt = f"try inline foreign media {tag}"
    upstream.queue(
        reply.text("handled safely", match=reply.answering(prompt)),
        reply.text("inline handled safely", match=reply.answering(inline_prompt)),
    )

    secret_wav = WAV_BYTES + b"SECRET_AUDIO_BYTES"
    secret_mp4 = MP4_BYTES + b"SECRET_VIDEO_BYTES"
    with owner.client() as owner_client:
        foreign_wav = upload_media(owner_client, "private.wav", secret_wav, "audio/wav")
        foreign_mp4 = upload_media(owner_client, "private.mp4", secret_mp4, "video/mp4")

    missing_wav_id = f"missing-{uuid.uuid4()}"
    missing_wav = {
        "type": "file",
        "id": missing_wav_id,
        "url": f"/api/v1/files/{missing_wav_id}",
        "name": "gone.wav",
        "content_type": "audio/wav",
    }
    missing_mp4_id = f"missing-{uuid.uuid4()}"
    missing_mp4 = {
        "type": "file",
        "id": missing_mp4_id,
        "url": f"/api/v1/files/{missing_mp4_id}",
        "name": "gone.mp4",
        "content_type": "video/mp4",
    }

    with (
        media_preset(admin, {"audio_input": True, "video_input": True}) as media_model,
        stranger.client() as stranger_client,
    ):
        turn, answer = ask(
            stranger_client,
            prompt,
            model=media_model,
            message_files=[foreign_wav, foreign_mp4, missing_wav, missing_mp4],
        )
        stored_chat = stranger_client.get(f"/api/v1/chats/{turn.chat_id}")
        assert stored_chat.status_code == 200, stored_chat.text
        stored_user_message = stored_chat.json()["chat"]["history"]["messages"][
            turn.user_message_id
        ]

        # Also exercise middleware's own access check on inline file URLs outside saved chat files
        foreign_wav_url = f"/api/v1/files/{foreign_wav['id']}/content"
        foreign_mp4_url = f"/api/v1/files/{foreign_mp4['id']}/content"
        inline_resp = stranger_client.post(
            "/api/chat/completions",
            json={
                "model": media_model,
                "stream": False,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": inline_prompt},
                            {"type": "input_audio", "input_audio": {"url": foreign_wav_url}},
                            {"type": "video_url", "video_url": {"url": foreign_mp4_url}},
                        ],
                    }
                ],
            },
        )
        assert inline_resp.status_code == 200, inline_resp.text

    secret_wav_b64 = base64.b64encode(secret_wav).decode()
    secret_mp4_b64 = base64.b64encode(secret_mp4).decode()

    assert answer["content"] == "handled safely"
    saved_ids = {f.get("id") for f in stored_user_message.get("files") or []}
    assert foreign_wav["id"] not in saved_ids, (
        f"another user's audio attachment was saved on the chat: {saved_ids}"
    )
    assert foreign_mp4["id"] not in saved_ids, (
        f"another user's video attachment was saved on the chat: {saved_ids}"
    )

    req = _request_for(upstream, prompt)
    parts = _user_parts(req)
    assert not _parts_of_type(parts, "input_audio"), f"foreign/missing audio leaked: {parts}"
    assert not _parts_of_type(parts, "video_url"), f"foreign/missing video leaked: {parts}"
    wire = str(req["messages"])
    assert secret_wav_b64 not in wire, "another user's audio bytes leaked"
    assert secret_mp4_b64 not in wire, "another user's video bytes leaked"
    assert foreign_wav["id"] not in wire, "another user's audio id reached the provider"
    assert foreign_mp4["id"] not in wire, "another user's video id reached the provider"
    texts = [p.get("text", "") for p in _parts_of_type(parts, "text")]
    assert sum("[audio could not be loaded]" in t for t in texts) == 1, texts
    assert sum("[video could not be loaded]" in t for t in texts) == 1, texts

    inline_req = _request_for(upstream, inline_prompt)
    inline_parts = _user_parts(inline_req)
    assert not _parts_of_type(inline_parts, "input_audio"), (
        f"inline foreign audio leaked: {inline_parts}"
    )
    assert not _parts_of_type(inline_parts, "video_url"), (
        f"inline foreign video leaked: {inline_parts}"
    )
    inline_wire = str(inline_req["messages"])
    assert secret_wav_b64 not in inline_wire, "another user's audio bytes leaked inline"
    assert secret_mp4_b64 not in inline_wire, "another user's video bytes leaked inline"
    inline_texts = [p.get("text", "") for p in _parts_of_type(inline_parts, "text")]
    assert sum("[audio could not be loaded]" in t for t in inline_texts) == 1, inline_texts
    assert sum("[video could not be loaded]" in t for t in inline_texts) == 1, inline_texts


def test_responses_api_forwards_native_input_audio(admin, listener, preserve):
    preserve(OPENAI_CONFIG)
    tag = uuid.uuid4().hex[:6]
    prompt = f"responses audio {tag}"

    with admin.client() as client:
        provider = responses_api.connect_responses(client, listener)
        provider.answer(
            responses_api.events_stream(
                *responses_api.message("heard via responses"), responses_api.completed()
            )
        )
        wav = upload_media(client, "prompt.wav", WAV_BYTES, "audio/wav")
        mp3 = upload_media(client, "song.mp3", MP3_BYTES, "audio/mpeg")
        with media_preset(
            admin, {"audio_input": True}, base_model=responses_api.RESPONSES_MODEL
        ) as preset_id:
            _, answer = ask(client, prompt, model=preset_id, message_files=[wav, mp3])

    assert answer["content"] == "heard via responses"
    [sent] = provider.sent()
    users = [item for item in responses_api.conversation(sent) if item.get("role") == "user"]
    assert users, f"no user message reached /v1/responses: {sent}"
    content = users[-1]["content"]
    assert any(prompt in p.get("text", "") for p in _parts_of_type(content, "input_text")), (
        f"the user prompt text was lost beside input_audio on /v1/responses: {content}"
    )
    audio_parts = _parts_of_type(content, "input_audio")
    assert audio_parts == [
        {
            "type": "input_audio",
            "audio_url": f"data:audio/wav;base64,{base64.b64encode(WAV_BYTES).decode()}",
        },
        {
            "type": "input_audio",
            "audio_url": f"data:audio/mpeg;base64,{base64.b64encode(MP3_BYTES).decode()}",
        },
    ], f"Responses API did not receive input_audio with audio_url data URLs: {content}"


def test_ollama_receives_native_input_audio_in_images_field(admin, listener, preserve):
    preserve(OLLAMA_CONFIG)
    server = serve_ollama(listener, OLLAMA_MODEL)
    tag = uuid.uuid4().hex[:6]
    on_prompt = f"ollama audio on {tag}"
    off_prompt = f"ollama audio off {tag}"

    with admin.client() as client:
        connect_ollama(client, listener)
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        wav = upload_media(client, "voice.wav", WAV_BYTES, "audio/wav")

        server.queue_chat(
            chat_stream(OLLAMA_MODEL, {"content": "heard ollama"}),
            chat_stream(OLLAMA_MODEL, {"content": "text only"}),
        )
        with (
            media_preset(admin, {"audio_input": True}, base_model=OLLAMA_MODEL) as audio_preset,
            media_preset(admin, {}, base_model=OLLAMA_MODEL) as default_preset,
        ):
            _, on_reply = ask(client, on_prompt, model=audio_preset, message_files=[wav])
            _, off_reply = ask(client, off_prompt, model=default_preset, message_files=[wav])

    assert on_reply["content"] == "heard ollama"
    assert off_reply["content"] == "text only"

    on_req, off_req = server.chat_requests()[-2:]
    on_user = [m for m in conversation(on_req) if m.get("role") == "user"][-1]
    off_user = [m for m in conversation(off_req) if m.get("role") == "user"][-1]
    assert on_user.get("images") == [base64.b64encode(WAV_BYTES).decode()], (
        f"Ollama did not receive native audio bytes in the images field: {on_user}"
    )
    assert "images" not in off_user, f"Ollama received images with audio_input off: {off_user}"


def test_inline_audio_and_video_parts_use_fixed_token_estimate(admin, make_user, preserve):
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        updated = client.post(
            CHAT_CONFIG[1],
            json={
                **current,
                "ENABLE_CONTEXT_COMPACTION": True,
                "CONTEXT_COMPACTION_TOKEN_THRESHOLD": 20_000,
                "CONTEXT_COMPACTION_TOKEN_CAP": 20_000,
            },
        )
        assert updated.status_code == 200, updated.text

    # ~100k tokens each if base64 were counted as text; 1000 tokens each with media accounting
    big_b64 = base64.b64encode(bytes(300_000)).decode()
    content = [
        {"type": "text", "text": "describe these"},
        {"type": "input_audio", "input_audio": {"data": big_b64, "format": "wav"}},
        {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{big_b64}"}},
    ]
    with make_user().client() as client:
        chat_id, _ = seed_chat(
            client,
            [
                {"role": "user", "content": content},
                {"role": "assistant", "content": "noted"},
            ],
        )
        usage = client.get(f"/api/v1/chats/{chat_id}").json()["context_usage"]

    tokens = usage["tokens"]
    assert 2_000 <= tokens < 5_000, (
        f"input_audio and video_url parts were estimated as {tokens} tokens instead of ~2000"
    )
