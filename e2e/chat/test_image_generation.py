"""Journey: image generation in the chat, from the admin's engine settings to the stored picture.

The admin adds an OpenAI compatible image connection in Admin Settings > Images and points it at a
local stand-in for OpenAI's image endpoints (`harness.channel_chat.serve_openai_images`). A user
then turns on Image under Integrations, the model calls `generate_image` (native tool calling, the
default) and the picture shows in the reply and is still there after a reload. Asked for a change,
the model calls `generate_image` with `image_urls` on the picture it drew. The Image switch is
offered only while the admin has image generation on and the user holds the image generation
permission, a model with image generation on by default starts with the chip lit, and an engine
that fails leaves no picture and shows its error in the tool result.

`test_a_model_with_image_generation_by_default_starts_with_the_chip_on` is red now and then on dev
7b7dba6ee: since de73bb830 a live update to the reply can write back an older copy of it, so the
picture drops out of the reply, or the reply stays blank, until a reload
(open-webui/open-webui#32091, fixed by 958ad3673). With the chat list answering 1.5 s late, dev
22102e4a2 lost the reply and its picture in 5 of 5 runs and a build without the per-update copy in
none.

The Image chip shows only with Show Input Selections on (off by default since dev 834c47ee0), so the
tests that look for it turn it on for their account. Discriminates: passes on dev 176d31d1d with its
built frontend, and with the connection dialog of e1d272252 on the dev 00bd84944 build. In a backend
copy, with `/api/v1/images/config/update` dropping the connection's key the settings test fails (the
key is empty after the reload), with `generate_image` not storing its files on the chat message the
reload test fails (the picture is gone after the reload), with `edit_image` left out of the builtin
tools the edit test fails (no edited picture) and with `generate_image` answering an empty success
on errors the failing engine test fails. In a frontend build, with the composer ignoring the admin
switch and the user permission the two toggle tests fail, and with the model's default features
ignored the default feature test fails (no Image chip).

With several image connections the Image entry names the image model in use, and its arrow opens
the models the user was granted, grouped by connection; the one picked there draws. A user with
a single image model gets no choice. The picker test passes on the dev f80a4f782 build and fails
on a backend copy whose image model list skips the connections' access (the user granted one
model is offered all four).

Every test but the admin's engine setup runs in the main chat and in a side chat (that one is about
Admin Settings > Images and stays on a page of its own); the side variants are green on dev
c15f28649 and on the side chat rework build (open-webui/open-webui#34064). Retargeted the edit step
for 325e066a6 (which merged `edit_image` into `generate_image` via `image_urls`), green on dev
a5f6748ce.
"""

from __future__ import annotations

import base64
import json
import re

import pytest
from playwright.sync_api import Locator, expect

from harness import upstream as reply
from harness.access import make_group
from harness.channel_chat import drawing_model, serve_openai_images
from harness.image_engines import (
    EVERYONE,
    IMAGES_CONFIG,
    PNG_BASE64,
    image_connection,
    image_settings,
    save_image_settings,
)
from harness.listener import json_answer
from utils.admin_settings import save
from utils.chat_surface import ChatSurface
from utils.chat_ui import (
    REPLY_TIMEOUT_MS,
    Chat,
    chat_input,
    close_menu,
    expect_reply,
    last_reply,
    open_integrations_menu,
    replies,
    send,
    show_input_selections,
    start_from_link,
    tool_step,
    turn_on_integration,
)
from utils.image_settings import (
    add_connection,
    add_model_id,
    configure_connection,
    open_image_settings,
    save_connection,
)
from utils.tooltips import tooltip_button

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

DRAWN_PNG = base64.b64decode(PNG_BASE64)
# a 1x1 green PNG, what the stand-in answers for an edit
EDITED_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC"
)
FILE_CONTENT_URL = re.compile(r"/api/v1/files/[^/]+/content$")


@pytest.fixture
def image_engine(admin, preserve, listener):
    """`image_engine(**overrides)` points the admin's image settings at the OpenAI stand-in."""
    preserve(IMAGES_CONFIG)
    settings = serve_openai_images(listener)

    def configure(**overrides) -> None:
        with admin.client() as client:
            save_image_settings(client, **{**settings, **overrides})

    return configure


@pytest.fixture
def denied_image_generation(admin, preserve):
    """Take the image generation permission away from every account by default."""
    preserve("permissions")
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["features"]["image_generation"] = False
        saved = client.post("/api/v1/users/default/permissions", json=permissions)
    saved.raise_for_status()


def open_chat(chat: Chat) -> Chat:
    expect(chat_input(chat)).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    return chat


def turn_on_image(chat: Chat) -> None:
    turn_on_integration(chat, "Image")


def image_chip(chat: ChatSurface) -> Locator:
    """The lit Image chip beside the chat input."""
    form = chat.panel.locator("form")
    chat.page.wait_for_function(
        "(form) => [...form.querySelectorAll('button')].some((button) => {"
        "button.parentElement?.dispatchEvent(new Event('pointerenter'));"
        "return button.parentElement?._tippy?.props.content === 'Image';})",
        arg=form.element_handle(),
    )
    return tooltip_button(form, "Image")


def reply_image(chat: Chat, reply_index: int = -1) -> Locator:
    return replies(chat).nth(reply_index).get_by_role("img")


def stored_picture(actor, url: str) -> bytes:
    with actor.client() as client:
        fetched = client.get(url)
    assert fetched.status_code == 200, fetched.text
    return fetched.content


def tool_results(upstream, prompt: str) -> list[str]:
    follow_ups = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
    return [
        entry["content"] for entry in reply.conversation(follow_ups[-1]) if entry["role"] == "tool"
    ]


def draw(chat: Chat, upstream, prompt: str, answer: str) -> None:
    upstream.queue(
        reply.tool_call("generate_image", {"prompt": prompt}, match=reply.answering(prompt)),
        reply.text(answer, match=reply.answering(prompt)),
    )
    send(chat, prompt)
    expect_reply(chat, answer)


def test_an_admin_sets_up_the_openai_engine_and_it_draws(
    page_for, make_user, admin, preserve, listener, upstream
):
    preserve(IMAGES_CONFIG)
    with admin.client() as client:
        save_image_settings(client, **image_settings(generation=False, edit=False))
    serve_openai_images(listener)
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/images")
    settings = admin_page.get_by_role("dialog")
    expect(settings.get_by_role("switch", name="Image Generation")).to_be_visible()
    settings.get_by_role("switch", name="Image Generation").click()
    dialog = add_connection(admin_page, settings, "OpenAI compatible")
    dialog.get_by_label("Name", exact=True).fill("Stand-in OpenAI")
    dialog.get_by_label("URL", exact=True).fill(listener.base_url)
    dialog.get_by_placeholder("API Key").fill("sk-drawn")
    add_model_id(dialog, "dall-e-2")
    save_connection(admin_page, dialog)
    save(settings)

    settings = open_image_settings(admin_page)
    expect(settings.get_by_role("switch", name="Image Generation")).to_be_checked()
    dialog = configure_connection(admin_page, settings, "Stand-in OpenAI")
    expect(dialog.get_by_label("Connection Type")).to_have_value("openai")
    expect(dialog.get_by_label("URL", exact=True)).to_have_value(listener.base_url)
    expect(dialog.get_by_placeholder("API Key")).to_have_value("sk-drawn")
    expect(dialog.get_by_role("button", name="Remove dall-e-2 from list.")).to_be_visible()

    admin_page.goto("/")
    turn_on_image(open_chat(admin_page))
    draw(admin_page, upstream, "draw a lighthouse", "Here is your lighthouse.")
    expect(reply_image(admin_page)).to_be_visible()
    [generation] = listener.requests_to("/images/generations")
    assert generation.headers.get("Authorization") == "Bearer sk-drawn"
    assert generation.json()["prompt"] == "draw a lighthouse"


def test_the_image_switch_follows_the_admin_setting(chat_for, make_user, image_engine):
    image_engine(ENABLE_IMAGE_GENERATION=False, ENABLE_IMAGE_EDIT=False)
    chat = open_chat(chat_for(make_user()))
    image_switch = open_integrations_menu(chat).get_by_role(
        "menuitemcheckbox", name="Image", exact=True
    )
    expect(image_switch).to_have_count(0)

    image_engine()
    chat = chat.reload()
    expect(
        open_integrations_menu(open_chat(chat)).get_by_role(
            "menuitemcheckbox", name="Image", exact=True
        )
    ).to_be_visible()


def test_a_user_without_the_permission_gets_no_image_switch(
    chat_for, make_user, image_engine, denied_image_generation
):
    image_engine()
    chat = open_chat(chat_for(make_user()))
    image_switch = open_integrations_menu(chat).get_by_role(
        "menuitemcheckbox", name="Image", exact=True
    )
    expect(image_switch).to_have_count(0)


def test_a_drawn_picture_is_stored_and_shows_after_a_reload(
    chat_for, make_user, image_engine, listener, upstream
):
    image_engine()
    person = make_user()
    show_input_selections(person)
    chat = open_chat(chat_for(person))
    turn_on_image(chat)
    expect(image_chip(chat)).to_be_visible()
    draw(chat, upstream, "draw a red square", "Here is your red square.")
    expect(reply_image(chat)).to_be_visible()
    source = reply_image(chat).get_attribute("src")
    assert FILE_CONTENT_URL.search(source), f"the picture is not a stored file: {source}"
    assert listener.requests_to("/images/generations"), "the engine was never asked"

    expect(chat.page).to_have_url(re.compile(r"/c/"))
    chat = chat.reload()
    expect_reply(chat, "Here is your red square.")
    expect(reply_image(chat)).to_be_visible()
    expect(reply_image(chat)).to_have_attribute("src", source)
    assert stored_picture(person, source) == DRAWN_PNG


def test_the_model_edits_the_picture_it_drew(chat_for, make_user, image_engine, listener, upstream):
    image_engine()
    listener.route(
        "POST", "/images/edits", json_answer({"data": [{"b64_json": EDITED_PNG_BASE64}]})
    )
    person = make_user()
    chat = open_chat(chat_for(person))
    turn_on_image(chat)
    draw(chat, upstream, "draw a red square", "Here is your red square.")
    [drawn] = json.loads(tool_results(upstream, "draw a red square")[0])["images"]

    change = "now make it green"
    upstream.queue(
        reply.tool_call(
            "generate_image",
            {"prompt": "make it green", "image_urls": [drawn["url"]]},
            match=reply.answering(change),
        ),
        reply.text("Now it is green.", match=reply.answering(change)),
    )
    send(chat, change)
    expect_reply(chat, "Now it is green.")
    expect(reply_image(chat)).to_be_visible()
    edited_source = reply_image(chat).get_attribute("src")
    assert edited_source != reply_image(chat, 0).get_attribute("src")
    assert stored_picture(person, edited_source) == base64.b64decode(EDITED_PNG_BASE64)
    [edit] = listener.requests_to("/images/edits")
    assert DRAWN_PNG in edit.body, "the edit engine never got the drawn picture"


def test_a_model_with_image_generation_by_default_starts_with_the_chip_on(
    chat_for, make_user, admin, image_engine, listener, upstream
):
    image_engine()
    with admin.client() as client, drawing_model(client) as model_id:
        person = make_user(role="admin")
        show_input_selections(person)
        chat = chat_for(person)
        start_from_link(chat, f"/?models={model_id}")
        open_chat(chat)
        expect(image_chip(chat)).to_be_visible()
        draw(chat, upstream, "draw a blue circle", "Here is your blue circle.")
        expect(reply_image(chat)).to_be_visible()
    assert listener.requests_to("/images/generations"), "the engine was never asked"


def test_a_failing_engine_shows_its_error_and_no_picture(
    chat_for, make_user, image_engine, listener, upstream
):
    image_engine()
    listener.route("POST", "/images/generations", json_answer({"error": "engine down"}, 500))
    chat = open_chat(chat_for(make_user()))
    turn_on_image(chat)
    draw(chat, upstream, "draw a red square", "I could not draw that.")

    [result] = tool_results(upstream, "draw a red square")
    assert "error" in json.loads(result), f"the model was not told the engine failed: {result}"
    expect(reply_image(chat)).to_have_count(0)
    failed = tool_step(last_reply(chat), "Failed to generate image", "generate_image")
    failed.click()
    expect(last_reply(chat).get_by_text(re.compile("Internal Server Error"))).to_be_visible()


def studio(listener, name: str, models: tuple[str, ...], grants: list[dict], **options) -> dict:
    """An OpenAI compatible connection called `name`, served under its own path of `listener`."""
    path = f"/{name.lower().replace(' ', '-')}"
    listener.route(
        "POST", f"{path}/images/generations", json_answer({"data": [{"b64_json": PNG_BASE64}]})
    )
    connection = image_connection(
        path.strip("/"),
        "openai",
        listener.base_url + path,
        "sk-studio",
        models=models,
        access_grants=grants,
        **options,
    )
    return {**connection, "name": name}


def test_a_user_picks_one_of_their_image_models_from_the_image_entry(
    chat_for, make_user, admin, preserve, listener, upstream
):
    preserve(IMAGES_CONFIG)
    picker, single = make_user(), make_user()
    studio_b_group = make_group(admin, [picker])
    studio_b_grants = [
        {"principal_type": "group", "principal_id": studio_b_group, "permission": "read"}
    ]
    connections = [
        studio(listener, "Studio A", ("a-sketch",), EVERYONE),
        studio(listener, "Studio B", ("b-paint",), studio_b_grants),
        studio(listener, "Studio B Retouch", ("b-touchup",), studio_b_grants, generates=False),
        studio(listener, "Vault", ("vault-model",), []),
    ]
    with admin.client() as client:
        save_image_settings(client, **image_settings(*connections))

    chat = open_chat(chat_for(single))
    page = chat.page if isinstance(chat, ChatSurface) else chat
    # the menu reads the image models when it first opens; reopened, it shows them
    with page.expect_response(lambda response: "/api/v1/images/models" in response.url) as loaded:
        open_integrations_menu(chat)
    assert [model["name"] for model in loaded.value.json()] == ["a-sketch"], loaded.value.text()
    close_menu(chat)
    menu = open_integrations_menu(chat)
    expect(menu.get_by_role("menuitemcheckbox", name="Image", exact=True)).to_be_visible()
    expect(menu.get_by_role("menuitem", name="Choose image model")).to_have_count(0)

    chat = open_chat(chat_for(picker))
    menu = open_integrations_menu(chat)
    image_entry = menu.get_by_role("menuitemcheckbox", name=re.compile(r"^Image\b"))
    expect(image_entry).to_have_accessible_name(re.compile(r"^Image\s+Default$"))
    menu.get_by_role("menuitem", name="Choose image model").click()
    models = menu.page.get_by_role("dialog", name="Image model", exact=True).get_by_role(
        "menu", name="Image model", exact=True
    )
    expect(models.get_by_role("menuitemradio", name="Default")).to_have_attribute(
        "aria-checked", "true"
    )
    expect(models.get_by_role("menuitemradio", name="a-sketch")).to_be_visible()
    expect(
        models.get_by_role("menuitemradio", name=re.compile(r"^b-touchup\s+Edit only$"))
    ).to_be_visible()
    for heading in ("Studio A", "Studio B", "Studio B Retouch"):
        expect(models.get_by_text(heading, exact=True)).to_be_visible()
    expect(models.get_by_text("vault-model")).to_have_count(0)
    expect(models.get_by_text("Vault", exact=True)).to_have_count(0)

    models.get_by_role("menuitemradio", name="b-paint").click()
    expect(image_entry).to_have_accessible_name(re.compile(r"^Image\s+b-paint$"))
    expect(image_entry).to_have_attribute("aria-checked", "true")
    close_menu(chat)
    draw(chat, upstream, "draw a red buoy", "Here is your red buoy.")

    expect(reply_image(chat)).to_be_visible()
    asked = [call.json()["model"] for call in listener.requests_to("/studio-b/images/generations")]
    assert asked == ["b-paint"], f"the picked image model was not the one drawing: {asked}"
    assert listener.requests_to("/studio-a/images/generations") == [], (
        "the default model drew although the user picked another"
    )
