"""Journey: a user's own audio settings and the admin's audio tab, on an OpenAI-shaped engine.

The admin's Audio tab points speech and transcription at `harness.audio_engine`, which is what
e2e/admin/test_admin_settings_tabs.py saves through the tab itself. On top of that a user's
Settings > Audio tab: the voice a user picks is the one sent when a reply is read aloud, and the
audio plays; Auto-Playback reads a fresh reply with no tap, and with it off a click or a key in
the chat plays no sound of its own; dictation from the chat input sends the recording to the
engine and its transcript lands in the chat input, unsent; Instant
Auto-Send sends that transcript as the message. On the admin side, moving either engine to the
browser's Web API hides that engine's controls, and once saved the user's tab and the voice call
button follow. Allowed File Extensions under Admin Settings > Audio (#36942) normalizes saved
extensions, persists across reloads, hides for the Web API engine and filters voice transcription
uploads. Saving a temporary chat during a standard voice call (#37131, fix 7ffb412f63) saves the
chat and navigates to its address while keeping the active call running.

Since 78613d86f a voice call speaks with a user's Kokoro.js (Browser) voice when the admin set no
server speech engine; before it the call fell back to the browser's own speechSynthesis. The
Kokoro model is a download the suite cannot make, so the page's Kokoro worker is replaced by one
that answers each sentence with silence, and speechSynthesis records what it is asked to say.

Discriminates: passes on the dev 176d31d1d build; in a frontend copy, a read aloud that ignores
the user's saved voice turns the voice test red, a finished reply that never presses its speak
button turns the auto-playback test red (on dev f659c0d12, a copy with 456849a4f undone, whose
first click plays a silent clip to unlock audio whatever the setting, turns the auto-playback
off test red), a recording that is never transcribed turns the dictation test red, a transcript
that is not submitted turns the auto-send test red, and the speech-to-text controls or the chat's
call button staying on the page for the Web API turn the hide test red. The Allowed File Extensions
test passes on dev 329d62a727 (fix 6ac7c6cd78, #36942) and fails before it (no Allowed File
Extensions field in Admin Settings > Audio). The temporary-chat Save Chat standard voice call test
passes on dev 329d62a727 (fix 7ffb412f63, #37131) and fails before it (Save Chat ended the call).
The Kokoro call test
passes on dev c31423955 and turns red in a build of it whose call plays its audio only for a
server speech engine, as before 78613d86f (the reply goes to speechSynthesis, no Kokoro
audio plays).

`test_a_call_speaks_with_the_users_kokoro_voice_when_the_server_has_no_speech_engine` is red on dev
c4c10aa25 (open-webui/open-webui#33557): a call started in a new chat loses its Voice tab and End
call button when the first message saves the chat, and a standard call's reply stays blank.
"""

from __future__ import annotations

import base64
import json
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.audio_engine import AUDIO_CONFIG, SPEECH_MODEL, TRANSCRIPT, VOICE, AudioEngine
from harness.chat_history import seed_chat
from utils import admin_settings
from utils.chat_ui import chat_input, conversation, expect_reply, send, turn_temporary
from utils.speech_audio import silent_wav
from utils.voice_call import (
    TURN_TIMEOUT_MS,
    call_panel,
    end_call_button,
    start_call,
    wait_for_transcriptions,
)

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

OWN_VOICE = "storyteller"
# the page drops a clip's source once it ends, so playback is recorded as it starts
RECORD_PLAYBACK = """
window.playedSources = [];
document.addEventListener('playing', (event) => window.playedSources.push(event.target.src), true);
"""
PLAYED = "() => window.playedSources.some((source) => source.startsWith('blob:'))"


def _silent_mp3(frames: int = 20) -> bytes:
    """Half a second of silence as MPEG-1 layer 3 frames; Chromium refuses the harness stub."""
    header = b"\xff\xfb\x90\xc4"
    return b"".join(header + b"\x00" * (417 - 4) for _ in range(frames))


@pytest.fixture
def playable_speech(speech_engine) -> AudioEngine:
    speech_engine.speech = _silent_mp3()
    return speech_engine


def _is_speech(response) -> bool:
    return response.url.endswith("/api/v1/audio/speech")


def _is_settings_save(response) -> bool:
    return "/user/settings/update" in response.url


def audio_tab(page: Page) -> Locator:
    """The user's Settings > Audio tab, freshly loaded."""
    page.goto("/?settings=audio")
    tab = page.locator("#tab-audio")
    expect(tab.get_by_role("switch", name="Auto-Playback Response")).to_be_visible()
    return tab


def save(page: Page, tab: Locator) -> None:
    with page.expect_response(_is_settings_save):
        tab.get_by_role("button", name="Save").click()
    expect(page.get_by_text("Settings saved successfully!").first).to_be_visible()


def turn_on(page: Page, tab: Locator, setting: str) -> None:
    """Flip a switch that saves on its own."""
    switch = tab.get_by_role("switch", name=setting)
    with page.expect_response(_is_settings_save):
        switch.click()
    expect(switch).to_be_checked()


def open_answer(page: Page, actor, answer: str) -> None:
    with actor.client() as client:
        chat_id, _ = seed_chat(
            client,
            [{"role": "user", "content": "story?"}, {"role": "assistant", "content": answer}],
        )
    page.goto(f"/c/{chat_id}")
    expect(page.get_by_text(answer)).to_be_visible()


def dictate(page: Page) -> None:
    expect(chat_input(page)).to_be_visible()
    page.get_by_role("button", name="Voice Input").click()
    expect(page.get_by_text("0:02", exact=True)).to_be_visible()
    page.get_by_role("button", name="Confirm recording").click()


def spoken_with(engine: AudioEngine, text: str) -> dict:
    requests = [request for request in engine.speech_requests() if request["input"] == text]
    assert requests, f"{text!r} was never sent to the engine, only {engine.speech_requests()}"
    return requests[-1]


def test_a_users_own_voice_is_the_one_a_reply_is_read_in(page_for, make_user, playable_speech):
    playable_speech.voices[OWN_VOICE] = "The Storyteller"
    owner = make_user()
    page = page_for(owner)
    page.add_init_script(RECORD_PLAYBACK)
    tab = audio_tab(page)
    voice_box = tab.get_by_role("combobox", name="Voice")
    expect(voice_box).to_have_value(VOICE)
    voice_box.fill(OWN_VOICE)
    save(page, tab)
    expect(audio_tab(page).get_by_role("combobox", name="Voice")).to_have_value(OWN_VOICE)

    # the server caches speech by its text, so the answer is this test's own
    answer = f"The keeper lights lamp {uuid.uuid4().hex[:6]}."
    open_answer(page, owner, answer)
    with page.expect_response(_is_speech) as spoken:
        page.get_by_role("button", name="Read Aloud").click()

    assert spoken.value.ok, spoken.value.text()
    page.wait_for_function(PLAYED)
    request = spoken_with(playable_speech, answer)
    assert (request["voice"], request["model"]) == (OWN_VOICE, SPEECH_MODEL), request


def test_auto_playback_reads_a_new_reply_without_a_tap(
    page_for, make_user, playable_speech, upstream
):
    page = page_for(make_user())
    page.add_init_script(RECORD_PLAYBACK)
    turn_on(page, audio_tab(page), "Auto-Playback Response")

    question = "what does the keeper do at dusk?"
    answer = f"The keeper lights lamp {uuid.uuid4().hex[:6]}."
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    page.goto("/")
    with page.expect_response(_is_speech) as spoken:
        send(page, question)
        expect_reply(page, answer)

    assert spoken.value.ok, spoken.value.text()
    page.wait_for_function(PLAYED)
    request = spoken_with(playable_speech, answer)
    assert (request["voice"], request["model"]) == (VOICE, SPEECH_MODEL), request


def test_with_auto_playback_off_clicks_and_keys_in_the_chat_play_no_sound(
    page_for, make_user, playable_speech
):
    owner = make_user()
    with owner.client() as client:
        saved = client.post(
            "/api/v1/users/user/settings/update", json={"ui": {"responseAutoPlayback": False}}
        )
    assert saved.status_code == 200, saved.text
    page = page_for(owner)
    page.add_init_script(RECORD_PLAYBACK)
    answer = f"The keeper lights lamp {uuid.uuid4().hex[:6]}."
    open_answer(page, owner, answer)

    chat_input(page).click()
    page.keyboard.type("one more question")
    # the reply read aloud plays after anything the clicks and keys started
    with page.expect_response(_is_speech):
        page.get_by_role("button", name="Read Aloud").click()
    page.wait_for_function(PLAYED)

    played = page.evaluate("window.playedSources")
    unasked = [source[:30] for source in played if not source.startswith("blob:")]
    assert not unasked, f"the page played sound nobody asked for: {unasked}"


def test_dictation_puts_the_engines_transcript_in_the_chat_input(
    voice_page_for, make_user, speech_engine
):
    page = voice_page_for(make_user())
    dictate(page)

    expect(chat_input(page)).to_contain_text(TRANSCRIPT)
    expect(conversation(page).locator(".chat-user")).to_have_count(0)
    sent = speech_engine.transcription_requests()
    assert len(sent) == 1, f"expected one recording, the engine got {len(sent)}"
    assert b'name="model"' in sent[0].body and b"whisper-1" in sent[0].body


def test_instant_auto_send_sends_the_transcript_as_the_message(
    voice_page_for, make_user, speech_engine, upstream
):
    page = voice_page_for(make_user())
    turn_on(page, audio_tab(page), "Instant Auto-Send After Voice Transcription")
    upstream.queue(reply.text("Foxes noted.", match=reply.answering(TRANSCRIPT)))
    page.goto("/")
    dictate(page)

    expect(conversation(page).locator(".chat-user")).to_contain_text(TRANSCRIPT)
    expect_reply(page, "Foxes noted.")
    expect(chat_input(page)).to_have_text("")


def test_the_web_api_engines_hide_their_controls_for_the_admin_and_the_user(
    page_for, make_user, speech_engine
):
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/audio")
    settings = admin_page.get_by_role("dialog")
    tts_engine = settings.get_by_role("combobox", name="Text-to-Speech Engine")
    stt_engine = settings.get_by_role("combobox", name="Speech-to-Text Engine")
    expect(tts_engine).to_have_value("openai")
    expect(stt_engine).to_have_value("openai")
    expect(settings.get_by_role("textbox", name="API Base URL")).to_have_count(2)
    # the engine's voice box takes typed names; Web API's is a pick of the browser's voices
    voice = settings.get_by_role("combobox", name="TTS Voice")
    expect(voice.get_by_role("option")).to_have_count(0)
    expect(settings.get_by_role("combobox", name="TTS Model")).to_be_visible()
    expect(settings.get_by_text("Supported MIME Types")).to_be_visible()
    expect(settings.get_by_label("Allowed File Extensions", exact=True)).to_be_visible()

    tts_engine.select_option(label="Web API")
    expect(settings.get_by_role("textbox", name="API Base URL")).to_have_count(1)
    expect(voice.get_by_role("option", name="Default")).to_have_count(1)
    expect(settings.get_by_role("combobox", name="TTS Model")).to_have_count(0)
    expect(settings.get_by_role("combobox", name="STT Model")).to_have_count(1)

    stt_engine.select_option(label="Web API")
    expect(settings.get_by_role("textbox", name="API Base URL")).to_have_count(0)
    expect(settings.get_by_role("textbox", name="API Key")).to_have_count(0)
    expect(settings.get_by_role("combobox", name="STT Model")).to_have_count(0)
    expect(settings.get_by_text("Supported MIME Types")).to_have_count(0)
    expect(settings.get_by_label("Allowed File Extensions", exact=True)).to_have_count(0)
    admin_settings.save(settings)

    page = page_for(make_user())
    tab = audio_tab(page)
    expect(tab.get_by_role("combobox", name="Text-to-Speech Engine")).to_be_visible()
    expect(tab.get_by_role("combobox", name="Speech-to-Text Engine")).to_have_count(0)
    expect(tab.get_by_role("textbox", name="Speech-to-Text Language")).to_have_count(0)
    expect(tab.get_by_text("Allow non-local voices")).to_be_visible()
    page.goto("/")
    expect(chat_input(page)).to_be_visible()
    # a call needs server speech-to-text, so the Web STT engine hides the call button (#32970)
    expect(page.get_by_role("button", name="Send message")).to_be_visible()
    expect(page.get_by_role("button", name="Voice mode")).to_have_count(0)


# Kokoro.js runs in a worker that downloads its model; this one answers at once with silence
FAKE_KOKORO = """(speech) => {
    window.kokoro = { asked: [], urls: [], played: [], synthesized: [] };
    const RealWorker = window.Worker;
    const wav = Uint8Array.from(atob(speech), (character) => character.charCodeAt(0));
    class FakeKokoro extends EventTarget {
        answer(data) {
            const event = new MessageEvent('message', { data });
            setTimeout(() => {
                this.onmessage?.(event);
                this.dispatchEvent(event);
            });
        }
        postMessage(message) {
            if (message.type === 'init') this.answer({ status: 'init:complete' });
            if (message.type !== 'generate') return;
            window.kokoro.asked.push(message.payload.text);
            const url = URL.createObjectURL(new Blob([wav], { type: 'audio/wav' }));
            window.kokoro.urls.push(url);
            this.answer({ status: 'generate:complete', audioUrl: url });
        }
        terminate() {}
    }
    window.Worker = function (url, options) {
        return String(url).includes('kokoro') ? new FakeKokoro() : new RealWorker(url, options);
    };
    speechSynthesis.speak = (utterance) => window.kokoro.synthesized.push(utterance.text);
    document.addEventListener(
        'playing',
        (event) => {
            const source = event.target.src;
            if (window.kokoro.urls.includes(source)) window.kokoro.played.push(source);
        },
        true
    );
}"""


def test_a_call_speaks_with_the_users_kokoro_voice_when_the_server_has_no_speech_engine(
    voice_page_for, make_user, admin, speech_engine, upstream
):
    with admin.client() as client:
        current = client.get(AUDIO_CONFIG[0]).json()
        current["tts"]["ENGINE"] = ""
        saved = client.post(AUDIO_CONFIG[1], json=current)
    assert saved.status_code == 200, saved.text
    caller = make_user()
    with caller.client() as client:
        kokoro = {"audio": {"tts": {"engine": "browser-kokoro"}}}
        saved = client.post("/api/v1/users/user/settings/update", json={"ui": kokoro})
    assert saved.status_code == 200, saved.text
    speech_engine.transcript = f"tell me about the lamp {uuid.uuid4().hex[:6]}"
    answer = f"The keeper lights lamp {uuid.uuid4().hex[:6]}."
    upstream.queue(reply.text(answer, match=reply.answering(speech_engine.transcript)))
    page = voice_page_for(caller)
    speech = base64.b64encode(silent_wav(1)).decode()
    page.add_init_script(f"({FAKE_KOKORO})({json.dumps(speech)})")
    page.reload()

    start_call(page)

    expect_reply(page, answer)
    page.wait_for_function("() => window.kokoro.played.length > 0", timeout=TURN_TIMEOUT_MS)
    spoken = page.evaluate("() => window.kokoro")
    assert spoken["asked"] == [answer], spoken
    assert spoken["synthesized"] == [], "the browser's own voice spoke the reply"


@pytest.mark.regression
def test_allowed_audio_file_extensions_save_normalize_and_filter_transcriptions(
    page_for, make_user, admin, speech_engine
):
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/audio")
    settings = admin_page.get_by_role("dialog")
    # wait for GET /api/v1/audio/config to populate the tab before editing allowed extensions
    expect(settings.get_by_role("combobox", name="Speech-to-Text Engine")).to_have_value("openai")
    extensions_input = settings.get_by_label("Allowed File Extensions", exact=True)
    expect(extensions_input).to_be_visible()

    extensions_input.fill(".MP3, wav ")
    admin_settings.save(settings)

    with admin.client() as client:
        stored = client.get(AUDIO_CONFIG[0]).json()
    assert stored["stt"]["ALLOWED_EXTENSIONS"] == ["mp3", "wav"], stored

    admin_page.goto("/admin/settings/audio")
    reloaded = admin_page.get_by_role("dialog")
    reloaded_input = reloaded.get_by_label("Allowed File Extensions", exact=True)
    expect(reloaded_input).to_have_value("mp3, wav")

    # Allowed extension reaches the transcription engine, disallowed extension is refused
    caller = make_user()
    audio_bytes = silent_wav(1)
    with caller.client() as client:
        allowed = client.post(
            "/api/v1/audio/transcriptions",
            files={"file": ("clip.wav", audio_bytes, "audio/wav")},
        )
        assert allowed.status_code == 200, allowed.text
        assert allowed.json()["text"] == TRANSCRIPT
        calls_after_wav = len(speech_engine.transcription_requests())

        refused = client.post(
            "/api/v1/audio/transcriptions",
            files={"file": ("clip.ogg", audio_bytes, "audio/ogg")},
        )
        assert refused.status_code == 400, refused.text
        assert "extension" in refused.text.lower(), refused.text
        assert len(speech_engine.transcription_requests()) == calls_after_wav, (
            "disallowed audio extension still reached the speech engine"
        )

    # Clearing the list accepts any extension again
    reloaded_input.fill("")
    admin_settings.save(reloaded)
    with admin.client() as client:
        assert client.get(AUDIO_CONFIG[0]).json()["stt"]["ALLOWED_EXTENSIONS"] == []
    with caller.client() as client:
        accepted = client.post(
            "/api/v1/audio/transcriptions",
            files={"file": ("clip.ogg", audio_bytes, "audio/ogg")},
        )
        assert accepted.status_code == 200, accepted.text
        assert accepted.json()["text"] == TRANSCRIPT


@pytest.mark.regression
def test_saving_a_temporary_chat_during_a_standard_voice_call_keeps_the_call_alive(
    voice_page_for, make_user, speech_engine, upstream
):
    speech_engine.speech = _silent_mp3()
    speech_engine.transcript = f"is the channel clear {uuid.uuid4().hex[:6]}"
    answer = f"Channel is clear {uuid.uuid4().hex[:6]}."
    upstream.queue(reply.text(answer, match=reply.answering(speech_engine.transcript)))
    caller = make_user()
    page = voice_page_for(caller)
    turn_temporary(page)

    start_call(page)
    wait_for_transcriptions(speech_engine, 1)
    expect_reply(page, answer)
    expect(call_panel(page)).to_be_visible()
    assert "/c/" not in page.url, f"temporary chat unexpectedly navigated before save: {page.url}"

    page.get_by_role("button", name="Save Chat", exact=True).click()
    expect(page.get_by_text("Conversation saved successfully")).to_be_visible()
    page.wait_for_url("**/c/**", timeout=TURN_TIMEOUT_MS)

    expect(call_panel(page), "Save Chat ended the standard voice call").to_be_visible()
    expect(end_call_button(page)).to_be_visible()

    end_call_button(page).click()
    expect(call_panel(page)).to_have_count(0)
