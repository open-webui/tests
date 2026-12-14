"""Journey: a person paints the area of a picture to change and sends it for editing.

With image editing on, the full-screen viewer of a picture attached to the composer offers Edit
area. The person paints on the picture and presses Done: the viewer closes, the picture is in the
composer again with the painted area shown over it, and Image is on for the next message. Sent,
the message shows the picture with the painted area over it, and the image engine is asked to
edit with that area as its mask.

Discriminates: written against dev 55b4ea435 (ff16a6a71, f89c3cab0) with its built frontend.
"""

from __future__ import annotations

import io
import re

import pytest
from PIL import Image
from playwright.sync_api import Page, expect

from harness import upstream as reply
from harness.channel_chat import serve_openai_images
from harness.image_engines import IMAGES_CONFIG, save_image_settings
from utils.chat_ui import (
    REPLY_TIMEOUT_MS,
    chat_input,
    expect_reply,
    integration_switch,
    open_input_menu,
    send,
)

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

MASK_URL = re.compile(r"/api/v1/files/([^/]+)/content$")


def attached_png() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (200, 200), (30, 90, 160)).save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def image_engine(admin, preserve, listener):
    preserve(IMAGES_CONFIG)
    with admin.client() as client:
        save_image_settings(client, **serve_openai_images(listener))


def uploads_seen(page: Page) -> list[str]:
    """The ids of the files this page uploads, in order."""
    ids: list[str] = []

    def collect(response) -> None:
        is_upload = response.request.method == "POST" and re.search(
            r"/api/v1/files/?(\?|$)", response.url
        )
        if is_upload and response.ok:
            ids.append(response.json()["id"])

    page.on("response", collect)
    return ids


def attach_picture(page: Page) -> None:
    expect(chat_input(page)).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    menu = open_input_menu(page)
    with page.expect_file_chooser() as chooser:
        menu.get_by_role("menuitem", name="Upload Files").click()
    chooser.value.set_files(
        {"name": "harbour.png", "mimeType": "image/png", "buffer": attached_png()}
    )
    expect(page.get_by_role("button", name="Show image preview")).to_be_visible()


def paint_on_picture(page: Page) -> None:
    viewer = page.get_by_role("dialog", name="Image")
    expect(viewer).to_be_visible()
    viewer.get_by_role("button", name="Edit area").click()
    canvas = viewer.locator("canvas")
    expect(canvas).to_be_visible()
    box = canvas.bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.3, box["y"] + box["height"] * 0.5)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.5, steps=8)
    page.mouse.up()


def test_a_painted_area_comes_back_to_the_composer_with_image_on_and_is_sent_as_a_mask(
    page_for, make_user, image_engine, listener, upstream
):
    painter = make_user()
    page = page_for(painter)
    uploaded = uploads_seen(page)
    attach_picture(page)
    expect(page.get_by_role("button", name="Show image preview")).to_have_count(1)
    assert not integration_switch(page, "Image").get_attribute("aria-checked") == "true"
    page.keyboard.press("Escape")

    page.get_by_role("button", name="Show image preview").click()
    paint_on_picture(page)
    page.get_by_role("dialog", name="Image").get_by_role("button", name="Done").click()

    expect(page.get_by_role("dialog", name="Image")).to_have_count(0)
    expect(page.get_by_role("button", name="Show image preview")).to_have_count(1)
    form = page.locator("form")
    composer_overlay = form.locator("img[src*='/api/v1/files/']")
    expect(composer_overlay).to_have_count(2)
    expect(integration_switch(page, "Image")).to_have_attribute("aria-checked", "true")
    page.keyboard.press("Escape")
    assert len(uploaded) == 3, (
        f"expected the picture, its mask and its copy to be stored: {uploaded}"
    )
    _, mask_id, edited_id = uploaded

    change = "make the painted part brighter"
    answer = "Edited the painted part."
    upstream.queue(
        reply.tool_call(
            "generate_image",
            {"prompt": change, "image_urls": [edited_id]},
            match=reply.answering(change),
        ),
        reply.text(answer, match=reply.answering(change)),
    )
    send(page, change)
    expect_reply(page, answer)

    sent_message = page.locator("#messages-container").locator("[id^='message-']").first
    overlay = sent_message.locator(f"img[src$='/api/v1/files/{mask_id}/content']")
    expect(overlay).to_be_visible()
    with painter.client() as client:
        mask = Image.open(io.BytesIO(client.get(f"/api/v1/files/{mask_id}/content").content))
    assert mask.convert("RGBA").getchannel("A").getbbox() is not None, "the stored mask is empty"
    [edit] = listener.requests_to("/images/edits")
    assert b'name="mask"' in edit.body, "the engine was asked to edit without a mask"
