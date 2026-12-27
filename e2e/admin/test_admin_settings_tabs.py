"""Journey: the Documents, Web Search, Audio and Images tabs of the admin settings take effect.

Each test changes a setting the way an admin does, saves it, reloads the tab to see it stuck and
then uses it from a chat. Documents: a custom RAG template wraps the text of a file uploaded to the
chat. Web Search: an external engine on a local stand-in answers the model's search. Audio: an
OpenAI-compatible speech engine on a local stand-in reads a reply aloud. Images: a Gemini image
connection on a local stand-in draws the picture the model asks for. Every test works as a fresh
admin and puts the settings back afterwards.

`test_a_saved_image_engine_draws_the_models_picture` is red now and then on dev 896056690: since
de73bb830 the reply in a new chat sometimes stays blank until a reload although the server saved it
whole (open-webui/open-webui#32091, fixed by 958ad3673).

Discriminates: passes on dev ac00d40e3; in a backend copy, with `/api/v1/retrieval/config/update`
ignoring `RAG_TEMPLATE` the documents test fails (the template never sticks), with it ignoring
`WEB_SEARCH_ENGINE` the web search test fails (the engine is unset after the reload), with
`/api/v1/audio/config/update` dropping the TTS voice the audio test fails (the voice is back to
`alloy`), and with `/api/v1/images/config/update` dropping the Gemini API key the images test
fails (the engine refuses the request and no image shows). The images test moved to the image
connection dialog of e1d272252 and passes on the dev 00bd84944 build. The RAG template is found by
its label since 0072c9974 (#35551) and passes on dev 22fbeabe5.
"""

from __future__ import annotations

import json
import time
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.audio_engine import (
    AUDIO_NAMESPACE,
    CONFIG_IMPORT,
    SPEECH_MODEL,
    VOICE,
    serve_audio_engine,
)
from harness.image_engines import (
    GEMINI_API_KEY,
    IMAGEN_MODEL,
    IMAGES_CONFIG,
    image_settings,
    save_image_settings,
    serve_gemini,
)
from harness.listener import json_answer
from harness.web_retrieval import RETRIEVAL_CONFIG
from utils.admin_settings import save
from utils.chat_ui import (
    chat_input,
    conversation,
    expect_reply,
    last_reply,
    open_input_menu,
    send,
    turn_on_integration,
)
from utils.image_settings import add_connection, add_model_id, configure_connection, save_connection

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


def _open_tab(page: Page, tab: str) -> Locator:
    """The admin settings on `tab`, freshly loaded from the server."""
    page.goto(f"/admin/settings/{tab}")
    return _settings_dialog(page)


def _settings_dialog(page: Page) -> Locator:
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("tab", selected=True)).to_be_visible()
    return settings


@pytest.mark.usefixtures("file_context_on")
def test_a_saved_rag_template_wraps_an_uploaded_file(page_for, make_user, preserve, upstream):
    preserve(RETRIEVAL_CONFIG)
    marker = f"Answer from these notes only, batch {uuid.uuid4().hex[:6]}."
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/documents")
    settings = _settings_dialog(admin_page)
    template = settings.get_by_role("textbox", name="RAG Template", exact=True)
    template.fill(f"{marker}\n<context>{{{{CONTEXT}}}}</context>")
    save(settings)

    settings = _open_tab(admin_page, "documents")
    expect(template).to_have_value(f"{marker}\n<context>{{{{CONTEXT}}}}</context>")

    question = "which shelf holds the atlas?"
    upstream.queue(reply.text("The top shelf.", match=reply.answering(question)))
    admin_page.goto("/")
    menu = open_input_menu(admin_page)
    with admin_page.expect_file_chooser() as chooser:
        menu.get_by_role("menuitem", name="Upload Files").click()
    chooser.value.set_files(
        {
            "name": "shelves.txt",
            "mimeType": "text/plain",
            "buffer": b"The atlas is on the top shelf.",
        }
    )
    expect(admin_page.get_by_role("button", name="shelves.txt")).to_be_visible()
    send(admin_page, question)
    expect_reply(admin_page, "The top shelf.")

    sent = json.dumps(next(filter(reply.answering(question), upstream.chat_requests())))
    assert marker in sent, "the saved RAG template was not used"
    assert "The atlas is on the top shelf." in sent


def test_a_saved_search_engine_answers_the_models_web_search(
    page_for, make_user, preserve, listener, upstream
):
    preserve(RETRIEVAL_CONFIG)
    listener.route(
        "POST",
        "/search",
        json_answer(
            [
                {
                    "link": "https://birds.example/kestrels",
                    "title": "Kestrel census",
                    "snippet": "Kestrels number 412 in the county.",
                }
            ]
        ),
    )
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/web")
    settings = _settings_dialog(admin_page)
    settings.get_by_role("switch", name="Web Search", exact=True).click()
    settings.get_by_role("combobox", name="Web Search Engine").select_option("external")
    settings.get_by_role("textbox", name="External Web Search URL").fill(
        f"{listener.base_url}/search"
    )
    settings.get_by_role("textbox", name="Enter External Web Search API Key").fill("search-key")
    settings.get_by_role("switch", name="Bypass Web Loader").click()
    save(settings)

    settings = _open_tab(admin_page, "web")
    expect(settings.get_by_role("switch", name="Web Search", exact=True)).to_be_checked()
    expect(settings.get_by_role("combobox", name="Web Search Engine")).to_have_value("external")

    question = "how many kestrels are there?"
    upstream.queue(
        reply.tool_call("search_web", {"query": "kestrel count"}, match=reply.answering(question)),
        reply.text("There are 412 kestrels.", match=reply.answering(question)),
    )
    admin_page.goto("/")
    expect(chat_input(admin_page)).to_be_visible()
    turn_on_integration(admin_page, "Web Search")
    send(admin_page, question)
    expect_reply(admin_page, "There are 412 kestrels.")

    searches = listener.requests_to("/search")
    assert [search.json()["query"] for search in searches] == ["kestrel count"]
    assert searches[0].headers["Authorization"] == "Bearer search-key"
    answered = list(filter(reply.answering(question), upstream.chat_requests()))
    tool_results = [
        entry["content"] for entry in answered[-1]["messages"] if entry["role"] == "tool"
    ]
    assert any("Kestrels number 412" in result for result in tool_results), tool_results


@pytest.fixture
def audio_restored(admin):
    """Puts the audio settings back through the config import, as `harness.audio_engine` does."""
    with admin.client() as client:
        snapshot = client.get(AUDIO_NAMESPACE)
        snapshot.raise_for_status()
    yield
    with admin.client() as client:
        restored = client.post(CONFIG_IMPORT, json={"config": snapshot.json()})
    assert restored.status_code == 200, f"restoring the audio settings failed: {restored.text}"


def _first_speech_request(engine, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if requests := engine.speech_requests():
            return requests[0]
        time.sleep(0.2)
    raise AssertionError("the speech engine was never asked to read the reply")


def test_a_saved_speech_engine_reads_a_reply_aloud(
    page_for, make_user, audio_restored, listener, upstream
):
    engine = serve_audio_engine(listener)
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/audio")
    settings = _settings_dialog(admin_page)
    # wait for GET /api/v1/audio/config to populate the tab before switching engines
    expect(settings.get_by_label("Allowed File Extensions", exact=True)).not_to_have_value("")
    # local Whisper would load a model on save, which an offline instance cannot
    settings.get_by_role("combobox", name="Speech-to-Text Engine").select_option(label="OpenAI")
    settings.get_by_role("combobox", name="Text-to-Speech Engine").select_option(label="OpenAI")
    # switching the engine saves at once; edits made before that save answers count as saved
    expect(admin_page.get_by_text("Settings saved successfully!").first).to_be_visible()
    for base_url_box in settings.get_by_role("textbox", name="API Base URL").all():
        base_url_box.fill(engine.base_url)
    for key_box in settings.get_by_role("textbox", name="API Key").all():
        key_box.fill("sk-audio")
    settings.get_by_role("combobox", name="TTS Voice").fill(VOICE)
    settings.get_by_role("combobox", name="TTS Model").fill(SPEECH_MODEL)
    save(settings)

    settings = _open_tab(admin_page, "audio")
    expect(settings.get_by_role("combobox", name="Text-to-Speech Engine")).to_have_value("openai")
    expect(settings.get_by_role("combobox", name="TTS Voice")).to_have_value(VOICE)

    spoken = f"The ferry leaves at noon, pier {uuid.uuid4().hex[:4]}."
    upstream.queue(reply.text(spoken, match=reply.answering("when does the ferry leave?")))
    admin_page.goto("/")
    send(admin_page, "when does the ferry leave?")
    expect_reply(admin_page, spoken)
    last_reply(admin_page).hover()
    conversation(admin_page).get_by_role("button", name="Read Aloud").last.click()

    request = _first_speech_request(engine)
    assert (request["voice"], request["model"]) == (VOICE, SPEECH_MODEL), request
    assert request["input"] in spoken


def test_a_saved_image_engine_draws_the_models_picture(
    page_for, make_user, admin, preserve, listener, upstream
):
    preserve(IMAGES_CONFIG)
    with admin.client() as client:
        save_image_settings(client, **image_settings(generation=False, edit=False))
    serve_gemini(listener)
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/images")
    settings = _settings_dialog(admin_page)
    settings.get_by_role("switch", name="Image Generation").click()
    dialog = add_connection(admin_page, settings, "Gemini")
    dialog.get_by_label("URL", exact=True).fill(listener.base_url)
    dialog.get_by_placeholder("API Key").fill(GEMINI_API_KEY)
    add_model_id(dialog, IMAGEN_MODEL)
    save_connection(admin_page, dialog)
    save(settings)

    settings = _open_tab(admin_page, "images")
    expect(settings.get_by_role("switch", name="Image Generation")).to_be_checked()
    dialog = configure_connection(admin_page, settings, "Gemini")
    expect(dialog.get_by_label("Connection Type")).to_have_value("gemini")
    expect(dialog.get_by_placeholder("API Key")).to_have_value(GEMINI_API_KEY)

    question = "draw a red square"
    upstream.queue(
        reply.tool_call(
            "generate_image", {"prompt": "a red square"}, match=reply.answering(question)
        ),
        reply.text("Here is your red square.", match=reply.answering(question)),
    )
    admin_page.goto("/")
    expect(chat_input(admin_page)).to_be_visible()
    turn_on_integration(admin_page, "Image")
    send(admin_page, question)
    expect_reply(admin_page, "Here is your red square.")
    expect(last_reply(admin_page).get_by_role("img")).to_be_visible()
    assert listener.requests_to(f"/models/{IMAGEN_MODEL}:predict")
