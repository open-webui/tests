"""Journey: an image edited with a painted Edit area or with Markup reaches each image engine right.

In the image viewer a person paints the area to change (Edit area) or draws on the picture
(Markup) and sends it for editing. The browser stores the paint as a file of its own and the copy
of the picture as a file pointing at it (`mask` for an Edit area, `original` for Markup); the edit
then names that picture. Each engine takes the change its own way, read from what the local
stand-in got: OpenAI the picture plus a mask transparent over the area to change, Gemini (which
has no mask) the picture plus a copy with the area tinted red and a line in the prompt saying so,
ComfyUI one picture whose alpha channel is the mask. A mask already in OpenAI's format in the
request is used as it is and never inverted. With Markup the clean picture goes first and the
marked one second, with a line in the prompt. A mask or original that names another account's
file is never loaded, and nothing of that file reaches the engine.

Discriminates: written against dev 55b4ea435 (ff16a6a71, f89c3cab0); with the mask lookup on the
picture's file left out, every engine receives the picture with no mask and the tests fail.
"""

from __future__ import annotations

import base64
import io
import json
from email.parser import BytesParser
from email.policy import default

import pytest
from PIL import Image

from harness.comfyui import FakeComfyUI, comfyui_settings, serving, workflow
from harness.image_engines import (
    GEMINI_IMAGE_MODEL,
    IMAGES_CONFIG,
    PNG_BASE64,
    gemini_calls,
    image_connection,
    image_settings,
    save_image_settings,
    serve_gemini,
)
from harness.listener import json_answer

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

SIZE = 16
GREEN = (0, 160, 0)
MAGENTA = (255, 0, 255)
PAINTED_POINT = (3, 8)
UNTOUCHED_POINT = (12, 8)
PROMPT = "make the sky stormy"


def png_bytes(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def picture(colour=GREEN) -> bytes:
    return png_bytes(Image.new("RGB", (SIZE, SIZE), colour))


def painted_mask() -> bytes:
    """What the Edit area saves: opaque where painted (the left half), transparent elsewhere."""
    mask = Image.new("RGBA", (SIZE, SIZE), (56, 189, 248, 0))
    mask.paste((56, 189, 248, 255), (0, 0, SIZE // 2, SIZE))
    return png_bytes(mask)


def openai_format_mask() -> bytes:
    """OpenAI's own format: transparent over the area to edit (the left half)."""
    mask = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 255))
    mask.paste((0, 0, 0, 0), (0, 0, SIZE // 2, SIZE))
    return png_bytes(mask)


def marked_picture() -> bytes:
    marked = Image.new("RGB", (SIZE, SIZE), GREEN)
    marked.paste((255, 0, 0), (0, 0, SIZE // 2, SIZE))
    return png_bytes(marked)


def decode(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGBA")


def upload(actor, content: bytes, name: str, metadata: dict | None = None) -> str:
    """Store a picture the way the image viewer does and return its file id."""
    form = {"metadata": json.dumps(metadata)} if metadata else {}
    with actor.client() as client:
        uploaded = client.post(
            "/api/v1/files/?process=false",
            files={"file": (name, content, "image/png")},
            data=form,
        )
    assert uploaded.status_code == 200, uploaded.text
    return uploaded.json()["id"]


def masked_file(actor, mask: bytes | None = None, source: bytes | None = None) -> str:
    """A picture stored with its painted mask, as the Edit area's Done stores it."""
    mask_id = upload(actor, mask or painted_mask(), "mask.png")
    return upload(actor, source or picture(), "photo.png", {"mask": mask_id})


def marked_file(actor) -> str:
    """A marked-up picture stored with its clean original, as Markup's Done stores it."""
    original_id = upload(actor, picture(), "photo.png")
    return upload(actor, marked_picture(), "photo.png", {"original": original_id})


def edit(actor, image, **extra):
    with actor.client() as client:
        return client.post("/api/v1/images/edit", json={"image": image, "prompt": PROMPT, **extra})


def multipart_fields(body: bytes, content_type: str) -> list[tuple[str, bytes]]:
    message = BytesParser(policy=default).parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
    )
    return [
        (part.get_param("name", header="content-disposition"), part.get_payload(decode=True))
        for part in message.iter_parts()
    ]


class Sent:
    """What an engine stand-in was sent for one edit: `prompt`, `images` in order, `mask`."""

    def __init__(self, prompt: str, images: list[bytes], mask: bytes | None = None):
        self.prompt = prompt
        self.images = [decode(image) for image in images]
        self.mask = decode(mask) if mask else None


@pytest.fixture
def openai_engine(admin, preserve, listener):
    preserve(IMAGES_CONFIG)
    listener.route("POST", "/images/edits", json_answer({"data": [{"b64_json": PNG_BASE64}]}))
    editor = image_connection(
        "editor", "openai", listener.base_url, "edit-key", models=("gpt-image-1",), generates=False
    )
    with admin.client() as client:
        save_image_settings(client, **image_settings(editor))

    def sent() -> Sent:
        [call] = listener.requests_to("/images/edits")
        fields = multipart_fields(call.body, call.headers["Content-Type"])
        pictures = [data for name, data in fields if name in ("image", "image[]")]
        masks = [data for name, data in fields if name == "mask"]
        [prompt] = [data.decode() for name, data in fields if name == "prompt"]
        assert len(masks) <= 1, "more than one mask was sent"
        return Sent(prompt, pictures, masks[0] if masks else None)

    return sent


@pytest.fixture
def gemini_engine(admin, preserve, listener):
    preserve(IMAGES_CONFIG)
    with admin.client() as client:
        save_image_settings(client, **serve_gemini(listener))

    def sent() -> Sent:
        [call] = gemini_calls(listener, GEMINI_IMAGE_MODEL, "generateContent")
        [content] = call.json()["contents"]
        parts = content["parts"]
        prompt = "".join(part["text"] for part in parts if "text" in part)
        pictures = [
            base64.b64decode(part["inline_data"]["data"]) for part in parts if "inline_data" in part
        ]
        return Sent(prompt, pictures)

    return sent


@pytest.fixture
def comfyui_engine(admin, preserve):
    preserve(IMAGES_CONFIG)
    fake = FakeComfyUI()
    with serving(fake) as base_url, admin.client() as client:
        save_image_settings(client, **comfyui_settings(base_url, workflow()))

        def sent() -> Sent:
            queued = json.dumps(fake.queued)
            return Sent(queued, fake.uploads)

        yield sent


def assert_pixel(image: Image.Image, point, rgb=None, alpha=None, what=""):
    pixel = image.getpixel(point)
    if rgb is not None:
        assert pixel[:3] == rgb, f"{what}: pixel {point} is {pixel}, expected colour {rgb}"
    if alpha is not None:
        assert pixel[3] == alpha, f"{what}: pixel {point} is {pixel}, expected alpha {alpha}"


def test_openai_gets_the_picture_and_a_mask_transparent_over_the_painted_area(
    openai_engine, make_user
):
    painter = make_user()
    file_id = masked_file(painter)

    edited = edit(painter, file_id)

    assert edited.status_code == 200, edited.text
    assert len(edited.json()) == 1
    sent = openai_engine()
    [source] = sent.images
    assert source.size == (SIZE, SIZE)
    assert_pixel(source, PAINTED_POINT, GREEN, what="the picture sent to OpenAI")
    assert_pixel(source, UNTOUCHED_POINT, GREEN, what="the picture sent to OpenAI")
    assert sent.mask is not None, "OpenAI got no mask for a picture stored with a painted mask"
    assert sent.mask.size == (SIZE, SIZE)
    assert_pixel(sent.mask, PAINTED_POINT, alpha=0, what="the mask OpenAI got")
    assert_pixel(sent.mask, UNTOUCHED_POINT, alpha=255, what="the mask OpenAI got")
    assert sent.prompt == PROMPT


def test_the_painted_mask_is_stored_with_the_file(make_user):
    painter = make_user()
    mask_id = upload(painter, painted_mask(), "mask.png")
    file_id = upload(painter, picture(), "photo.png", {"mask": mask_id})

    with painter.client() as client:
        stored = client.get(f"/api/v1/files/{file_id}")
        mask = client.get(f"/api/v1/files/{mask_id}/content")

    assert stored.status_code == 200, stored.text
    assert stored.json()["meta"]["data"]["mask"] == mask_id
    assert mask.status_code == 200 and mask.content == painted_mask()


def test_a_mask_in_the_openai_format_is_sent_as_it_is_and_not_inverted(openai_engine, make_user):
    painter = make_user()
    file_id = upload(painter, picture(), "photo.png")

    edited = edit(
        painter,
        file_id,
        mask=f"data:image/png;base64,{base64.b64encode(openai_format_mask()).decode()}",
    )

    assert edited.status_code == 200, edited.text
    sent = openai_engine()
    assert sent.mask is not None, "OpenAI got no mask although the request carried one"
    assert_pixel(sent.mask, PAINTED_POINT, alpha=0, what="the mask OpenAI got")
    assert_pixel(sent.mask, UNTOUCHED_POINT, alpha=255, what="the mask OpenAI got")
    [source] = sent.images
    assert_pixel(source, PAINTED_POINT, GREEN, what="the picture sent to OpenAI")


def test_a_mask_given_as_a_stored_file_in_the_request_is_used_as_it_is(openai_engine, make_user):
    painter = make_user()
    file_id = upload(painter, picture(), "photo.png")
    mask_id = upload(painter, openai_format_mask(), "mask.png")

    edited = edit(painter, file_id, mask=mask_id)

    assert edited.status_code == 200, edited.text
    sent = openai_engine()
    assert sent.mask is not None
    assert_pixel(sent.mask, PAINTED_POINT, alpha=0, what="the mask OpenAI got")
    assert_pixel(sent.mask, UNTOUCHED_POINT, alpha=255, what="the mask OpenAI got")


def test_gemini_gets_the_picture_a_red_tinted_copy_and_a_line_in_the_prompt(
    gemini_engine, make_user
):
    painter = make_user()
    file_id = masked_file(painter)

    edited = edit(painter, file_id)

    assert edited.status_code == 200, edited.text
    sent = gemini_engine()
    assert len(sent.images) == 2, (
        f"Gemini got {len(sent.images)} pictures, expected the picture and its tinted copy"
    )
    clean, tinted = sent.images
    assert_pixel(clean, PAINTED_POINT, GREEN, what="the picture sent to Gemini")
    assert_pixel(clean, UNTOUCHED_POINT, GREEN, what="the picture sent to Gemini")
    red, green, blue, _ = tinted.getpixel(PAINTED_POINT)
    assert red > 100 and red > green and blue < 60, (
        f"the painted area is not tinted red: {(red, green, blue)}"
    )
    assert_pixel(tinted, UNTOUCHED_POINT, GREEN, what="the unpainted area of the tinted copy")
    assert sent.prompt.startswith(PROMPT) and len(sent.prompt) > len(PROMPT)
    assert "red" in sent.prompt.lower(), f"the prompt does not explain the tint: {sent.prompt!r}"


def test_comfyui_gets_one_picture_whose_alpha_is_the_mask(comfyui_engine, make_user):
    painter = make_user()
    file_id = masked_file(painter)

    edited = edit(painter, file_id)

    assert edited.status_code == 200, edited.text
    sent = comfyui_engine()
    [uploaded] = sent.images
    assert uploaded.size == (SIZE, SIZE)
    assert_pixel(uploaded, PAINTED_POINT, alpha=0, what="the picture ComfyUI got")
    assert_pixel(uploaded, UNTOUCHED_POINT, GREEN, 255, what="the picture ComfyUI got")


@pytest.mark.parametrize("engine", ["openai_engine", "gemini_engine", "comfyui_engine"])
def test_with_markup_the_original_goes_first_and_the_marked_image_second(
    request, engine, make_user
):
    sent_by = request.getfixturevalue(engine)
    painter = make_user()
    file_id = marked_file(painter)

    edited = edit(painter, file_id)

    assert edited.status_code == 200, edited.text
    sent = sent_by()
    assert len(sent.images) == 2, f"{engine} got {len(sent.images)} pictures, expected 2"
    original, marked = sent.images
    assert_pixel(original, PAINTED_POINT, GREEN, what="the first picture")
    assert_pixel(marked, PAINTED_POINT, (255, 0, 0), what="the second picture")
    assert_pixel(marked, UNTOUCHED_POINT, GREEN, what="the second picture")
    if engine != "comfyui_engine":
        assert sent.prompt.startswith(PROMPT) and len(sent.prompt) > len(PROMPT)
        assert "marks" in sent.prompt.lower(), (
            f"the prompt does not mention the marks: {sent.prompt!r}"
        )
    if engine == "openai_engine":
        assert sent.mask is None, "a Markup edit was sent with a mask"


@pytest.mark.parametrize("pointer", ["mask", "original", "request mask"])
def test_a_mask_pointing_at_another_accounts_file_is_never_loaded(
    openai_engine, listener, make_user, pointer
):
    victim, attacker = make_user(), make_user()
    secret = upload(
        victim, png_bytes(Image.new("RGBA", (SIZE, SIZE), MAGENTA + (255,))), "secret.png"
    )
    photo = upload(
        attacker, picture(), "photo.png", {} if pointer == "request mask" else {pointer: secret}
    )

    edit(attacker, photo, **({"mask": secret} if pointer == "request mask" else {}))

    for call in listener.requests_to("/images/edits"):
        fields = multipart_fields(call.body, call.headers["Content-Type"])
        for name, data in fields:
            if name in ("image", "image[]", "mask"):
                assert MAGENTA not in {pixel[:3] for pixel in decode(data).getdata()}, (
                    f"the other account's picture reached the engine as {name!r}"
                )
        assert "mask" not in [name for name, _ in fields], "a mask was sent to the engine"
