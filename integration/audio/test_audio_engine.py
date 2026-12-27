"""Journey: voice settings, speech and transcription through an OpenAI-compatible audio engine.

The admin points both directions at the engine the way the audio settings page saves them. A
user's voice picker then lists the engine's own voices and models, reading a message aloud sends
the engine the configured model, the chosen voice and the key, and a recording comes back as the
engine's transcript, and a transcription the engine refuses reports the engine's own reason.
Putting the settings back leaves local Whisper selected as before. The refusal test is red on dev
ebc6add67: the failed response is released before its body is read, so only the engine's status
("429, message='Too Many Requests'") reaches the user, never the reason it gives
(open-webui/open-webui#32009, fixed by 6faf54031).

Discriminates: in a backend copy, `get_available_voices` answering the built-in OpenAI voices
without asking a custom endpoint, `_tts_openai` leaving out the configured model and
`_transcribe_openai` posting to `/transcriptions` each turn one test red. Dropping the
`audio.stt.allowed_extensions` check in `/api/v1/audio/transcriptions` turns the allowed
extensions test red (wired into admin audio settings in 6ac7c6cd78, PR #36942).
"""

from __future__ import annotations

import io
import uuid
import wave

import pytest

from harness.audio_engine import (
    AUDIO_CONFIG,
    SPEECH,
    SPEECH_MODEL,
    TRANSCRIPT,
    VOICE,
    serve_audio_engine,
    using_audio_engine,
)
from harness.listener import json_answer

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]


@pytest.fixture
def engine(admin, listener):
    engine = serve_audio_engine(listener)
    with admin.client() as client, using_audio_engine(client, engine):
        yield engine


def _recording() -> bytes:
    """A tenth of a second of silence, as a WAV file."""
    recording = io.BytesIO()
    with wave.open(recording, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b"\x00\x00" * 1600)
    return recording.getvalue()


def test_the_voice_picker_lists_the_engines_voices_and_models(engine, make_user):
    with make_user().client() as client:
        voices = client.get("/api/v1/audio/voices")
        models = client.get("/api/v1/audio/models")

    assert voices.status_code == 200, voices.text
    assert voices.json()["voices"] == [{"id": VOICE, "name": "The Narrator"}]
    assert models.status_code == 200, models.text
    assert models.json()["models"] == [{"id": SPEECH_MODEL}]
    assert engine.listener.requests_to("/audio/voices"), "the engine was never asked its voices"


def test_a_message_read_aloud_is_the_engines_speech(engine, make_user):
    text = f"read this aloud {uuid.uuid4().hex}"
    with make_user().client() as client:
        spoken = client.post("/api/v1/audio/speech", json={"input": text, "voice": VOICE})

    assert spoken.status_code == 200, spoken.text
    assert spoken.content == SPEECH
    sent = engine.speech_requests()
    assert sent == [{"input": text, "voice": VOICE, "model": SPEECH_MODEL}], sent
    headers = engine.listener.requests_to("/audio/speech")[0].headers
    assert headers["Authorization"] == "Bearer sk-audio"


def test_a_recording_comes_back_as_the_engines_transcript(engine, make_user):
    recording = _recording()
    with make_user().client() as client:
        transcribed = client.post(
            "/api/v1/audio/transcriptions",
            files={"file": ("recording.wav", recording, "audio/wav")},
        )

    assert transcribed.status_code == 200, transcribed.text
    assert transcribed.json()["text"] == TRANSCRIPT
    sent = engine.transcription_requests()
    assert len(sent) == 1 and recording in sent[0].body
    assert b'name="model"' in sent[0].body and b"whisper-1" in sent[0].body


def test_a_transcription_the_engine_refuses_reports_the_engines_reason(engine, make_user):
    refusal = {"error": {"message": "Quota exceeded for whisper-1.", "type": "insufficient_quota"}}
    engine.listener.route("POST", "/audio/transcriptions", json_answer(refusal, 429))
    with make_user().client() as client:
        transcribed = client.post(
            "/api/v1/audio/transcriptions",
            files={"file": ("recording.wav", _recording(), "audio/wav")},
        )

    assert transcribed.status_code >= 400
    assert "Quota exceeded for whisper-1." in transcribed.text, (
        "the engine's own error message never reaches the user (open-webui/open-webui#32009): "
        f"{transcribed.text}"
    )


def test_putting_the_settings_back_keeps_local_whisper(admin, listener):
    engine = serve_audio_engine(listener)
    with admin.client() as client:
        before = client.get(AUDIO_CONFIG[0]).json()
        with using_audio_engine(client, engine) as saved:
            assert saved["stt"]["ENGINE"] == "openai"
        after = client.get(AUDIO_CONFIG[0]).json()

    assert after == before


def _set_allowed_extensions(admin, extensions: list[str]) -> None:
    with admin.client() as client:
        current = client.get(AUDIO_CONFIG[0]).json()
        updated = client.post(
            AUDIO_CONFIG[1],
            json={
                "tts": current["tts"],
                "stt": {**current["stt"], "ALLOWED_EXTENSIONS": extensions},
            },
        )
        assert updated.status_code == 200, updated.text
        stored = client.get(AUDIO_CONFIG[0]).json()
        assert stored["stt"]["ALLOWED_EXTENSIONS"] == extensions, stored


@pytest.mark.regression
def test_allowed_extensions_controls_which_recordings_can_be_transcribed(engine, admin, make_user):
    recording = _recording()
    person = make_user()
    _set_allowed_extensions(admin, ["wav"])

    with person.client() as client:
        allowed = client.post(
            "/api/v1/audio/transcriptions",
            files={"file": ("recording.wav", recording, "audio/wav")},
        )
        upper = client.post(
            "/api/v1/audio/transcriptions",
            files={"file": ("recording.WAV", recording, "audio/wav")},
        )
        count_before_rejects = len(engine.transcription_requests())
        disallowed = client.post(
            "/api/v1/audio/transcriptions",
            files={"file": ("recording.mp3", recording, "audio/mpeg")},
        )
        no_ext = client.post(
            "/api/v1/audio/transcriptions",
            files={"file": ("recording", recording, "audio/wav")},
        )

    assert allowed.status_code == 200 and allowed.json()["text"] == TRANSCRIPT, allowed.text
    assert upper.status_code == 200 and upper.json()["text"] == TRANSCRIPT, upper.text
    assert disallowed.status_code == 400, (
        f"disallowed extension was not rejected: {disallowed.status_code} {disallowed.text}"
    )
    assert "Invalid audio file extension" in disallowed.text, disallowed.text
    assert no_ext.status_code == 400, (
        f"recording without an extension was not rejected: {no_ext.status_code} {no_ext.text}"
    )
    assert len(engine.transcription_requests()) == count_before_rejects, (
        "a rejected recording still reached the transcription engine"
    )

    _set_allowed_extensions(admin, [])
    with person.client() as client:
        any_allowed = client.post(
            "/api/v1/audio/transcriptions",
            files={"file": ("recording.mp3", recording, "audio/mpeg")},
        )

    assert any_allowed.status_code == 200 and any_allowed.json()["text"] == TRANSCRIPT, (
        f"empty ALLOWED_EXTENSIONS did not accept all extensions: "
        f"{any_allowed.status_code} {any_allowed.text}"
    )
