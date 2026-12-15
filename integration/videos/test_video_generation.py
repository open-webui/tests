"""Journey: video generation, from the admin's video settings to the video stored on the reply.

New in v0.13.4. An admin turns on Video Generation, adds video connections (OpenAI compatible
servers such as OpenAI and LiteLLM, or OpenRouter) and may pick a default video model; a user
needs the Video Generation permission, off by default, and a chat with Video switched on. The
model then calls the built-in `generate_video` tool: Open WebUI starts a job at the provider,
waits for it, downloads the video and stores it as a file on the reply. A local stand-in plays the
provider (`harness.video_providers`), so each test reads what the provider was sent: the model,
the prompt, the connection's default size and length, the key, an attached image as the first
frame, and the multipart form OpenAI's API takes even for a text-only prompt (#34679).

New in v0.13.5, a ComfyUI connection runs the admin's own video workflow instead
(`harness.comfyui`). The admin imports it in API format and maps its nodes; each request fills
the prompt, size, frame count, frame rate, model and starting image into the mapped nodes, drops
unused mapped media loaders and leaves the rest as saved. The frame count is the length in seconds
times the connection's frame rate, else the workflow's mapped fps, else 24, rounded to 8n+1. The
video the workflow saves is stored on the reply.

The model is chosen in this order: the user's pick in the chat, the chat model's own default
video model, the admin's default, the first model the user can use. A connection shared with
some users offers its models to them alone. A failed job reaches the model as an error and stores
no video.

Discriminates: passes on dev f80a4f782. Each test fails in a backend copy with one edit: the
permission default turned on (start-off test), the connection key dropped on save (settings test),
the permission check left out of `/api/v1/videos/models` and the tool list (permission test), the
model capability check left out of the tool list (tool test), the multipart form sent only with an
image (chat test), the starting image never loaded (image test), `frame_images` never sent to
OpenRouter (OpenRouter test), LiteLLM's video labels ignored (LiteLLM test), the chat's pick and
the model's default ignored (pick order test), connection access skipped (access test) and a
failed job downloaded as if done (failure test). The ComfyUI tests fail with the frame count left
out of the workflow (prompt and frame rate tests), the connection's frame rate left out (prompt
test), the starting image never uploaded (image test), the workflow's fps node ignored when
counting frames (frame rate test), a workflow without a video reported as done (no video test)
and Save Video's output ignored (prompt and image tests).

New in 1f46e4a05: ComfyUI reference-to-video uploads multiple `image_urls`, `video_urls` and
`audio_urls` to ComfyUI's input folder, binds them in order into mapped Load Image, Load Video and
Load Audio nodes, and prunes unfulfilled loader nodes together with their downstream links.
Discriminates (reference-to-video tests): on dev 5168c0b61, the upload/binding/pruning test passes
and goes red in a backend copy when `comfyui_video_generations` uploads only images or when
`_apply_workflow_nodes` drops loader pruning. The reference-audio MIME/extension test is red on dev
5168c0b61 because `get_image_file_item` uses `.lstrip('data:')` instead of `.removeprefix('data:')`
(mangling `audio/x-wav` to `udio/x-wav` and `.png`) and turns green in a backend copy with
`.removeprefix('data:')`.
"""

from __future__ import annotations

import base64
import json
import uuid
from typing import Iterator

import httpx
import pytest

from harness import upstream as reply
from harness.access import grant, make_group
from harness.chat import ask
from harness.comfyui import PNG as SECOND_PICTURE
from harness.comfyui import SAVE_NODE, FakeComfyUI, serving
from harness.image_engines import PNG_BASE64
from harness.listener import json_answer
from harness.upstream import MOCK_MODEL_ID
from harness.video_providers import (
    EVERYONE,
    FAILING_PROMPT,
    FAILURE_MESSAGE,
    VIDEO,
    VIDEO_CONTENT_TYPE,
    VIDEOS_CONFIG,
    created_jobs,
    form_fields,
    job_polls,
    model_ref,
    save_video_settings,
    serve_video_api,
    video_connection,
    video_settings,
)

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

PERMISSIONS = "/api/v1/users/default/permissions"
VIDEO_PERMISSION = {"features": {"video_generation": True}}
VIDEO_ON = {"video_generation": True}
PICTURE = base64.b64decode(PNG_BASE64)
REF_VIDEO = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * 32
REF_AUDIO = (
    b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
    b"\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00data\x04\x00\x00\x00\x00\x00\x00\x00"
)


def tag() -> str:
    return uuid.uuid4().hex[:8]


@pytest.fixture
def videos(admin, preserve, listener):
    """`videos(*connections, **settings)` saves video settings pointing at the stand-in provider."""
    preserve(VIDEOS_CONFIG)
    serve_video_api(listener)

    def configure(*connections: dict, **settings) -> dict:
        with admin.client() as client:
            return save_video_settings(client, video_settings(*connections, **settings))

    return configure


@pytest.fixture
def filmmaker(admin, make_user):
    """A user granted the Video Generation permission through a group of their own."""
    person = make_user()
    make_group(admin, [person], VIDEO_PERMISSION)
    return person


def connection_at(listener, *models: str, **config) -> dict:
    """A public OpenAI compatible connection to the stand-in, under a fresh id."""
    return video_connection(
        f"videos-{tag()}", listener.base_url, models=models, size="1280x720", seconds=8, **config
    )


def make_video(
    client: httpx.Client, upstream, prompt: str, chat_options: dict | None = None, **arguments
) -> tuple[dict, str]:
    """Ask for a video in a chat with Video on, the model calling `generate_video` with `prompt`
    and `arguments`; returns the stored reply and the tool result."""
    answer = f"Here is your video {tag()}."
    request = f"please film {prompt}"
    upstream.queue(
        reply.tool_call(
            "generate_video", {"prompt": prompt, **arguments}, match=reply.answering(request)
        ),
        reply.text(answer, match=reply.answering(request)),
    )
    options = {"features": VIDEO_ON} | (chat_options or {})
    _, stored = ask(client, request, timeout=60, **options)
    follow_ups = [body for body in upstream.chat_requests() if reply.answering(request)(body)]
    results = [
        entry["content"]
        for body in follow_ups
        for entry in reply.conversation(body)
        if entry["role"] == "tool"
    ]
    assert results, f"generate_video never ran; the reply was {stored.get('content')!r}"
    return stored, results[-1]


def videos_on(message: dict) -> list[dict]:
    return [file for file in message.get("files") or [] if file.get("type") == "video"]


def job_for(listener, prompt: str):
    jobs = [job for job in created_jobs(listener) if prompt.encode() in job.body]
    assert len(jobs) == 1, f"the provider got {len(jobs)} jobs for {prompt!r}"
    return jobs[0]


def offered_tools(client: httpx.Client, upstream, **options) -> set[str]:
    prompt = f"which tools are there? {tag()}"
    upstream.queue(reply.text("none", match=reply.answering(prompt)))
    ask(client, prompt, **options)
    sent = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
    assert sent, f"the provider never received {prompt!r}"
    return {tool["function"]["name"] for tool in sent[0].get("tools") or []}


def upload_picture(client: httpx.Client) -> str:
    return upload_file(client, "first.png", PICTURE, "image/png")


def upload_file(client: httpx.Client, filename: str, data: bytes, content_type: str) -> str:
    uploaded = client.post(
        "/api/v1/files/",
        params={"process": "false"},
        files={"file": (filename, data, content_type)},
    )
    assert uploaded.status_code == 200, uploaded.text
    return uploaded.json()["id"]


def test_video_generation_and_its_permission_start_off(admin, user):
    with admin.client() as client:
        settings = client.get(VIDEOS_CONFIG[0])
        defaults = client.get(PERMISSIONS)
    with user.client() as client:
        features = client.get("/api/config").json()["features"]

    assert settings.status_code == 200, settings.text
    assert settings.json()["ENABLE_VIDEO_GENERATION"] is False, settings.json()
    assert features.get("enable_video_generation") is False, features
    assert defaults.json()["features"].get("video_generation") is False, (
        f"the Video Generation permission is not off by default: {defaults.json()['features']}"
    )


def test_an_admin_saves_video_connections_and_reads_them_back(videos, listener, admin, user):
    connection = connection_at(
        listener, "sora-2", "sora-2-pro", key="sk-films", params={"quality": "high"}
    )
    saved = videos(connection, default_model=model_ref(connection["id"], "sora-2-pro"))

    with admin.client() as client:
        read_back = client.get(VIDEOS_CONFIG[0]).json()
        verified = client.post("/api/v1/videos/connections/verify", json=connection)
    [stored] = read_back["VIDEO_CONNECTIONS"]
    assert read_back == saved
    assert read_back["ENABLE_VIDEO_GENERATION"] is True
    assert read_back["VIDEO_GENERATION_DEFAULT_MODEL"] == f"{connection['id']}:sora-2-pro"
    assert (stored["url"], stored["key"]) == (listener.base_url, "sk-films"), stored
    config = stored["config"]
    assert config["model_ids"] == ["sora-2", "sora-2-pro"], config
    assert (config["size"], config["seconds"], config["params"]) == (
        "1280x720",
        8,
        {"quality": "high"},
    ), config
    assert verified.status_code == 200, f"Verify Connection failed: {verified.text}"
    [models_call] = listener.requests_to("/models")
    assert models_call.headers.get("Authorization") == "Bearer sk-films"

    with user.client() as client:
        assert client.get("/api/config").json()["features"]["enable_video_generation"] is True
        assert client.get(VIDEOS_CONFIG[0]).status_code in (401, 403)
        refused = client.post(VIDEOS_CONFIG[1], json=video_settings(enable=False))
    assert refused.status_code in (401, 403), "a user could change the video settings"


def test_a_user_needs_the_video_generation_permission(
    videos, listener, upstream, make_user, filmmaker
):
    connection = connection_at(listener, "sora-2")
    videos(connection)
    without = make_user()

    with without.client() as client:
        listed = client.get("/api/v1/videos/models").json()
        refused = client.post("/api/v1/videos/generations", json={"prompt": "a quiet harbour"})
        offered_without = offered_tools(client, upstream, features=VIDEO_ON)
    assert listed == [], f"a user without the permission is offered video models: {listed}"
    assert refused.status_code == 403, refused.text
    assert "generate_video" not in offered_without
    assert created_jobs(listener) == [], "a refused user still started a video job"

    for permitted in (filmmaker, make_user(role="admin")):
        with permitted.client() as client:
            listed = client.get("/api/v1/videos/models").json()
            offered = offered_tools(client, upstream, features=VIDEO_ON)
        assert [model["id"] for model in listed] == [f"{connection['id']}:sora-2"], listed
        assert "generate_video" in offered, f"{permitted.role} is not offered generate_video"


def test_the_video_tool_needs_the_switch_the_chat_toggle_and_the_model(
    videos, listener, upstream, admin, filmmaker
):
    connection = connection_at(listener, "sora-2")
    videos(connection, enable=False)
    with filmmaker.client() as client:
        assert "generate_video" not in offered_tools(client, upstream, features=VIDEO_ON), (
            "generate_video is offered with Video Generation switched off"
        )
    videos(connection)
    with filmmaker.client() as client:
        assert "generate_video" in offered_tools(client, upstream, features=VIDEO_ON)
        assert "generate_video" not in offered_tools(client, upstream, features={}), (
            "generate_video is offered without Video switched on in the chat"
        )

    for meta in (
        {"capabilities": {"video_generation": False}},
        {"builtinTools": {"video_generation": False}},
    ):
        with admin.client() as client:
            model_id = workspace_model(client, meta)
        with filmmaker.client() as client:
            offered = offered_tools(client, upstream, model=model_id, features=VIDEO_ON)
        assert "generate_video" not in offered, f"generate_video is offered to a model with {meta}"


def workspace_model(client: httpx.Client, meta: dict) -> str:
    """A public workspace model on the mock model with `meta`; returns its id."""
    model_id = f"director-{tag()}"
    form = {
        "id": model_id,
        "name": model_id,
        "base_model_id": MOCK_MODEL_ID,
        "meta": meta,
        "params": {"function_calling": "native"},
        "access_grants": [grant("user", "*", "read")],
    }
    created = client.post("/api/v1/models/create", json=form)
    assert created.status_code == 200, f"creating {model_id} failed: {created.text}"
    client.get("/api/models").raise_for_status()
    return model_id


def test_a_video_made_in_the_chat_is_stored_on_the_reply(videos, listener, upstream, filmmaker):
    connection = connection_at(listener, "sora-2", key="sk-films", params={"quality": "high"})
    videos(connection)
    prompt = f"a lighthouse at dusk {tag()}"

    with filmmaker.client() as client:
        stored, result = make_video(client, upstream, prompt)

        job = job_for(listener, prompt)
        fields = form_fields(job)
        sent = {name: value.decode() for name, (value, _) in fields.items()}
        assert job.headers.get("Authorization") == "Bearer sk-films"
        assert sent == {
            "model": "sora-2",
            "prompt": prompt,
            "seconds": "8",
            "size": "1280x720",
            "quality": "high",
        }, f"the provider was sent {sent}"
        assert job_polls(listener), "Open WebUI never checked on the job or fetched the video"

        [video] = videos_on(stored)
        downloaded = client.get(video["url"])
        assert downloaded.status_code == 200, downloaded.text
        assert downloaded.content == VIDEO, "the stored video is not the one the provider made"
        assert downloaded.headers["content-type"].startswith(VIDEO_CONTENT_TYPE)
    told = json.loads(result)
    assert told.get("status") == "success", f"the model was told {result}"
    assert video["url"] in result, "the model was not told where the video is"


def test_a_video_starts_from_an_image_in_the_chat(videos, listener, upstream, filmmaker):
    videos(connection_at(listener, "sora-2"))
    prompt = f"the boat sails off {tag()}"

    with filmmaker.client() as client:
        file_id = upload_picture(client)
        stored, _ = make_video(
            client, upstream, prompt, image_urls=[f"/api/v1/files/{file_id}/content"]
        )

    fields = form_fields(job_for(listener, prompt))
    assert "input_reference" in fields, f"no first frame was sent: {sorted(fields)}"
    frame, content_type = fields["input_reference"]
    assert (frame, content_type) == (PICTURE, "image/png"), "the first frame is not the image"
    assert len(videos_on(stored)) == 1, stored.get("files")


def test_openrouter_lists_its_video_models_and_takes_json(videos, listener, upstream, admin):
    serve_video_api(listener, openrouter_models=("google/veo-3.1", "kwaivgi/kling-v2.1"))
    connection = connection_at(listener, provider="openrouter")
    with admin.client() as client:
        verified = client.post("/api/v1/videos/connections/verify", json=connection)
    assert verified.status_code == 200, verified.text
    assert [model["id"] for model in verified.json()] == ["google/veo-3.1", "kwaivgi/kling-v2.1"]

    videos(connection)
    person = admin
    prompt = f"a kestrel hovering {tag()}"
    with person.client() as client:
        listed = [model["model"] for model in client.get("/api/v1/videos/models").json()]
        assert listed == ["google/veo-3.1", "kwaivgi/kling-v2.1"], listed
        file_id = upload_picture(client)
        stored, _ = make_video(
            client, upstream, prompt, image_urls=[f"/api/v1/files/{file_id}/content"]
        )
        [video] = videos_on(stored)
        assert client.get(video["url"]).content == VIDEO

    sent = job_for(listener, prompt).json()
    assert (sent["model"], sent["prompt"], sent["duration"], sent["size"]) == (
        "google/veo-3.1",
        prompt,
        8,
        "1280x720",
    ), sent
    [frame] = sent.get("frame_images") or [None]
    assert frame and frame["frame_type"] == "first_frame", f"no first frame was sent: {sent}"
    assert frame["image_url"]["url"] == f"data:image/png;base64,{PNG_BASE64}", frame


def test_a_litellm_connection_offers_only_its_video_models(videos, listener, filmmaker):
    listener.route(
        "GET",
        "/models",
        json_answer({"data": [{"id": model} for model in ("gpt-4o", "sora-2", "veo-3")]}),
    )
    listener.route(
        "GET",
        "/model/info",
        json_answer(
            {
                "data": [
                    {"model_name": "gpt-4o", "model_info": {"mode": "chat"}},
                    {"model_name": "sora-2", "model_info": {"mode": "video_generation"}},
                    {
                        "model_name": "veo-3",
                        "model_info": {"mode": "chat", "supported_endpoints": ["/v1/videos"]},
                    },
                ]
            }
        ),
    )
    connection = connection_at(listener)
    videos(connection)

    with filmmaker.client() as client:
        listed = client.get("/api/v1/videos/models").json()

    assert sorted(model["model"] for model in listed) == ["sora-2", "veo-3"], (
        f"a LiteLLM connection with no model ids offered {[model['model'] for model in listed]}"
    )


def test_the_chat_pick_beats_the_model_default_which_beats_the_admin_default(
    videos, listener, upstream, admin, filmmaker
):
    connection = connection_at(listener, "first-model", "admin-default", "model-default", "picked")
    refs = {
        model: model_ref(connection["id"], model) for model in connection["config"]["model_ids"]
    }
    videos(connection, default_model=refs["admin-default"])
    with admin.client() as client:
        director = workspace_model(client, {"videoModelId": refs["model-default"]})

    with filmmaker.client() as client:
        plain = f"no pick {tag()}"
        make_video(client, upstream, plain)
        on_model = f"model default {tag()}"
        make_video(client, upstream, on_model, chat_options={"model": director})
        picked = f"picked {tag()}"
        make_video(
            client,
            upstream,
            picked,
            chat_options={
                "model": director,
                "features": {"video_generation": {"model": refs["picked"]}},
            },
        )

    def model_sent(prompt: str) -> str:
        return form_fields(job_for(listener, prompt))["model"][0].decode()

    assert model_sent(plain) == "admin-default", "the admin's default video model was not used"
    assert model_sent(on_model) == "model-default", "the chat model's video model was not used"
    assert model_sent(picked) == "picked", "the video model picked in the chat was not used"


def test_a_connection_shared_with_some_users_offers_its_models_to_them_alone(
    videos, listener, upstream, admin, make_user
):
    insider, outsider = make_user(), make_user()
    make_group(admin, [insider, outsider], VIDEO_PERMISSION)
    public = connection_at(listener, "public-model")
    private = connection_at(
        listener, "private-model", access_grants=[grant("user", insider.id, "read")]
    )
    videos(public, private, default_model=model_ref(public["id"], "public-model"))
    private_ref = model_ref(private["id"], "private-model")

    with insider.client() as client:
        insider_models = {model["id"] for model in client.get("/api/v1/videos/models").json()}
    with outsider.client() as client:
        outsider_models = {model["id"] for model in client.get("/api/v1/videos/models").json()}
        refused = client.post(
            "/api/v1/videos/generations", json={"prompt": "a secret", "model": private_ref}
        )
        prompt = f"a private pick {tag()}"
        make_video(
            client,
            upstream,
            prompt,
            chat_options={"features": {"video_generation": {"model": private_ref}}},
        )

    assert private_ref in insider_models, insider_models
    assert outsider_models == {model_ref(public["id"], "public-model")}, outsider_models
    assert refused.status_code == 400, refused.text
    sent_models = [form_fields(job)["model"][0].decode() for job in created_jobs(listener)]
    assert "private-model" not in sent_models, "an outsider's video ran on the private connection"
    assert form_fields(job_for(listener, prompt))["model"][0] == b"public-model"


def test_a_failed_video_job_tells_the_model_and_stores_nothing(
    videos, listener, upstream, filmmaker
):
    videos(connection_at(listener, "sora-2"))

    with filmmaker.client() as client:
        stored, result = make_video(client, upstream, f"{FAILING_PROMPT} {tag()}")

    assert FAILURE_MESSAGE in result, f"the model was not told why the video failed: {result}"
    assert "error" in json.loads(result), result
    assert videos_on(stored) == [], f"a failed job left a video on the reply: {stored['files']}"


COMFYUI_MODEL = "wan2.2_t2v_14B.safetensors"
WORKFLOW_MODEL = "wan-default.safetensors"
WORKFLOW_IMAGE = "workflow-start.png"
NEGATIVE = "blurry, static, watermark"
WORKFLOW_FPS = 16
# the node rows of the connection form, in its order, with each row's default input key
FORM_ROWS = (
    ("prompt", "text"),
    ("negative_prompt", "text"),
    ("model", "unet_name"),
    ("image", "image"),
    ("width", "width"),
    ("height", "height"),
    ("length", "length"),
    ("fps", "fps"),
    ("steps", "steps"),
    ("seed", "seed"),
)
NODE_FOR = {
    "prompt": "6",
    "model": "37",
    "image": "52",
    "width": "55",
    "height": "55",
    "length": "55",
    "fps": "57",
}
ALL_MAPPED = ("prompt", "model", "image", "width", "height", "length", "fps")


def video_workflow() -> dict:
    """A Wan image to video workflow in ComfyUI's API format, ending in Save Video."""
    return {
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["38", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": NEGATIVE, "clip": ["38", 0]}},
        "37": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": WORKFLOW_MODEL, "weight_dtype": "default"},
        },
        "52": {"class_type": "LoadImage", "inputs": {"image": WORKFLOW_IMAGE}},
        "55": {
            "class_type": "WanImageToVideo",
            "inputs": {"width": 640, "height": 640, "length": 33, "batch_size": 1},
        },
        "57": {"class_type": "CreateVideo", "inputs": {"fps": WORKFLOW_FPS}},
        SAVE_NODE: {
            "class_type": "SaveVideo",
            "inputs": {"filename_prefix": "video/ComfyUI", "format": "auto", "codec": "auto"},
        },
    }


def mapped_nodes(*node_types: str) -> list[dict]:
    """The node rows as the connection form saves them: `node_types` mapped, the rest left empty."""
    return [
        {
            "type": node_type,
            "key": key,
            "node_ids": [NODE_FOR[node_type]] if node_type in node_types else [],
        }
        for node_type, key in FORM_ROWS
    ]


def comfyui_connection(fake: FakeComfyUI, *models: str, nodes: list[dict], **config) -> dict:
    """A public ComfyUI video connection running `video_workflow()` with `nodes` mapped."""
    return {
        "id": f"comfyui-{tag()}",
        "name": "ComfyUI",
        "type": "comfyui",
        "url": fake.base_url,
        "key": "",
        "config": {
            "model_ids": list(models),
            "access_grants": EVERYONE,
            "auth_type": "none",
            "workflow": json.dumps(video_workflow()),
            "nodes": nodes,
            **config,
        },
    }


@pytest.fixture
def comfyui() -> Iterator[FakeComfyUI]:
    """A ComfyUI server whose workflows save `VIDEO`."""
    fake = FakeComfyUI(video=VIDEO)
    with serving(fake):
        yield fake


def workflow_run_for(fake: FakeComfyUI, prompt: str) -> dict:
    """The workflow ComfyUI was asked to run for `prompt`."""
    runs = [
        queued["prompt"]
        for queued in fake.queued
        if queued["prompt"].get("6", {}).get("inputs", {}).get("text") == prompt
    ]
    assert len(runs) == 1, f"ComfyUI ran {len(runs)} workflows with the prompt {prompt!r}"
    return runs[0]


def assert_playable_video_on(client: httpx.Client, stored: dict, result: str) -> None:
    [video] = videos_on(stored)
    downloaded = client.get(video["url"])
    assert downloaded.status_code == 200, downloaded.text
    assert downloaded.content == VIDEO, "the stored video is not the one ComfyUI saved"
    assert downloaded.headers["content-type"].startswith(VIDEO_CONTENT_TYPE), downloaded.headers
    told = json.loads(result)
    assert told.get("status") == "success", f"the model was told {result}"
    assert video["url"] in result, "the model was not told where the video is"


def test_a_comfyui_workflow_gets_the_chat_prompt_size_frames_and_frame_rate(
    videos, comfyui, upstream, admin, filmmaker
):
    nodes = mapped_nodes(*ALL_MAPPED)
    connection = comfyui_connection(
        comfyui, COMFYUI_MODEL, nodes=nodes, size="832x480", seconds=8, fps=12
    )
    videos(connection)
    with admin.client() as client:
        [stored_connection] = client.get(VIDEOS_CONFIG[0]).json()["VIDEO_CONNECTIONS"]
    config = stored_connection["config"]
    assert stored_connection["type"] == "comfyui", stored_connection
    assert json.loads(config["workflow"]) == video_workflow(), (
        "the workflow did not save as imported"
    )
    assert config["nodes"] == nodes, f"the node mapping did not save: {config['nodes']}"
    assert (config["size"], config["seconds"], config["fps"]) == ("832x480", 8, 12), config

    prompt = f"a heron lands on a pier {tag()}"
    with filmmaker.client() as client:
        stored, result = make_video(client, upstream, prompt)
        assert_playable_video_on(client, stored, result)

    graph = workflow_run_for(comfyui, prompt)
    sized = graph["55"]["inputs"]
    # 8 seconds at 12 frames per second is 96 frames, sent as 8n+1
    assert (sized["width"], sized["height"], sized["length"]) == (832, 480, 97), (
        f"the size and frame count reached ComfyUI as {sized}"
    )
    assert graph["57"]["inputs"]["fps"] == 12, f"the frame rate reached ComfyUI as {graph['57']}"
    assert graph["37"]["inputs"]["unet_name"] == COMFYUI_MODEL, graph["37"]
    assert graph["7"]["inputs"]["text"] == NEGATIVE, "an unmapped node lost its workflow value"
    assert sized["batch_size"] == 1, "an input nobody mapped lost its workflow value"
    assert "52" not in graph, f"an unused mapped image loader stayed in the workflow: {graph['52']}"
    assert comfyui.uploads == [], "an image was uploaded to ComfyUI for a text-only prompt"


def test_a_comfyui_video_starts_from_the_image_in_the_chat(videos, comfyui, upstream, filmmaker):
    videos(comfyui_connection(comfyui, nodes=mapped_nodes(*ALL_MAPPED), seconds=4))
    prompt = f"the heron takes off {tag()}"

    with filmmaker.client() as client:
        file_id = upload_picture(client)
        stored, result = make_video(
            client, upstream, prompt, image_urls=[f"/api/v1/files/{file_id}/content"]
        )
        assert_playable_video_on(client, stored, result)

    assert comfyui.uploads == [PICTURE], "the chat's image was not uploaded to ComfyUI"
    graph = workflow_run_for(comfyui, prompt)
    assert graph["52"]["inputs"]["image"] == "input.png", (
        f"the image node does not load the uploaded image: {graph['52']}"
    )


def test_comfyui_frames_follow_the_workflow_frame_rate_when_the_connection_sets_none(
    videos, comfyui, upstream, filmmaker
):
    videos(comfyui_connection(comfyui, nodes=mapped_nodes(*ALL_MAPPED), seconds=5))
    at_workflow_rate = f"rain on a window {tag()}"
    with filmmaker.client() as client:
        make_video(client, upstream, at_workflow_rate)

    without_fps_node = [node for node in ALL_MAPPED if node != "fps"]
    videos(comfyui_connection(comfyui, nodes=mapped_nodes(*without_fps_node), seconds=8))
    at_default_rate = f"snow on a roof {tag()}"
    with filmmaker.client() as client:
        make_video(client, upstream, at_default_rate)

    graph = workflow_run_for(comfyui, at_workflow_rate)
    # 5 seconds at the workflow's 16 frames per second
    assert graph["55"]["inputs"]["length"] == 81, graph["55"]
    assert graph["57"]["inputs"]["fps"] == WORKFLOW_FPS, graph["57"]
    assert graph["37"]["inputs"]["unet_name"] == WORKFLOW_MODEL, (
        f"a connection without Model IDs did not keep the workflow's model: {graph['37']}"
    )
    graph = workflow_run_for(comfyui, at_default_rate)
    # 8 seconds at 24 frames per second, the docs' own example
    assert graph["55"]["inputs"]["length"] == 193, graph["55"]


def test_a_comfyui_workflow_that_saves_no_video_tells_the_model(videos, upstream, filmmaker):
    fake = FakeComfyUI()
    with serving(fake):
        videos(comfyui_connection(fake, nodes=mapped_nodes(*ALL_MAPPED)))
        with filmmaker.client() as client:
            stored, result = make_video(client, upstream, f"a still life {tag()}")

    assert fake.queued, "ComfyUI never ran the workflow"
    assert "error" in json.loads(result), f"the model was not told the video failed: {result}"
    assert videos_on(stored) == [], f"a workflow without a video stored one: {stored['files']}"


def reference_video_workflow() -> dict:
    """A ComfyUI reference-to-video workflow mapping two image, two video and two audio loaders."""
    graph = video_workflow()
    graph["53"] = {"class_type": "LoadImage", "inputs": {"image": "second.png"}}
    graph["58"] = {"class_type": "LoadVideo", "inputs": {"file": "ref1.mp4"}}
    graph["59"] = {"class_type": "LoadVideo", "inputs": {"file": "ref2.mp4"}}
    graph["60"] = {"class_type": "LoadAudio", "inputs": {"audio": "voice1.wav"}}
    graph["61"] = {"class_type": "LoadAudio", "inputs": {"audio": "voice2.wav"}}
    graph["55"]["inputs"].update(
        {
            "ref_image_1": ["52", 0],
            "ref_image_2": ["53", 0],
            "ref_video_1": ["58", 0],
            "ref_video_2": ["59", 0],
            "ref_audio_1": ["60", 0],
            "ref_audio_2": ["61", 0],
        }
    )
    return graph


def reference_nodes() -> list[dict]:
    """Node mappings for `reference_video_workflow()` matching the connection modal's keys."""
    return [
        {"type": "prompt", "key": "text", "node_ids": ["6"]},
        {"type": "model", "key": "unet_name", "node_ids": ["37"]},
        {"type": "image", "key": "image", "node_ids": ["52", "53"]},
        {"type": "video", "key": "file", "node_ids": ["58", "59"]},
        {"type": "audio", "key": "audio", "node_ids": ["60", "61"]},
        {"type": "width", "key": "width", "node_ids": ["55"]},
        {"type": "height", "key": "height", "node_ids": ["55"]},
        {"type": "length", "key": "length", "node_ids": ["55"]},
        {"type": "fps", "key": "fps", "node_ids": ["57"]},
    ]


def test_a_comfyui_reference_video_uploads_all_media_and_prunes_unused_loaders(
    videos, upstream, filmmaker
):
    fake = FakeComfyUI(video=VIDEO, keep_upload_names=True)
    with serving(fake):
        connection = comfyui_connection(
            fake,
            nodes=reference_nodes(),
            workflow=json.dumps(reference_video_workflow()),
            seconds=4,
        )
        videos(connection)
        with filmmaker.client() as client:
            first_image_id = upload_file(client, "char.png", PICTURE, "image/png")
            second_image_id = upload_file(client, "bg.png", SECOND_PICTURE, "image/png")
            video_id = upload_file(client, "motion.mp4", REF_VIDEO, "video/mp4")
            audio_id = upload_file(client, "voice.wav", REF_AUDIO, "audio/wav")

            full_prompt = f"combine character and voice {tag()}"
            stored, result = make_video(
                client,
                upstream,
                full_prompt,
                image_urls=[
                    f"/api/v1/files/{first_image_id}/content",
                    f"/api/v1/files/{second_image_id}/content",
                ],
                video_urls=[f"/api/v1/files/{video_id}/content"],
                audio_urls=[f"/api/v1/files/{audio_id}/content"],
            )
            assert_playable_video_on(client, stored, result)
            first_run_uploads = list(fake.uploaded_files)

            sparse_prompt = f"single image without video or audio {tag()}"
            sparse_stored, sparse_result = make_video(
                client,
                upstream,
                sparse_prompt,
                image_urls=[f"/api/v1/files/{first_image_id}/content"],
            )
            assert_playable_video_on(client, sparse_stored, sparse_result)
            second_run_uploads = fake.uploaded_files[len(first_run_uploads) :]

    assert [upload["data"] for upload in first_run_uploads] == [
        PICTURE,
        SECOND_PICTURE,
        REF_VIDEO,
        REF_AUDIO,
    ], "not all reference files were uploaded to ComfyUI in order"
    assert all(upload["type"] == "input" for upload in first_run_uploads), first_run_uploads
    assert first_run_uploads[0]["content_type"] == "image/png", first_run_uploads[0]
    assert str(first_run_uploads[0]["filename"]).endswith(".png"), first_run_uploads[0]
    assert first_run_uploads[1]["content_type"] == "image/png", first_run_uploads[1]
    assert str(first_run_uploads[1]["filename"]).endswith(".png"), first_run_uploads[1]
    assert first_run_uploads[2]["content_type"] == "video/mp4", first_run_uploads[2]
    assert str(first_run_uploads[2]["filename"]).endswith(".mp4"), first_run_uploads[2]

    full_graph = workflow_run_for(fake, full_prompt)
    assert full_graph["52"]["inputs"]["image"] == first_run_uploads[0]["filename"], full_graph["52"]
    assert full_graph["53"]["inputs"]["image"] == first_run_uploads[1]["filename"], full_graph["53"]
    assert full_graph["58"]["inputs"]["file"] == first_run_uploads[2]["filename"], full_graph["58"]
    assert full_graph["60"]["inputs"]["audio"] == first_run_uploads[3]["filename"], full_graph["60"]
    assert "59" not in full_graph, (
        f"unfulfilled second video loader stayed in the workflow: {full_graph['59']}"
    )
    assert "61" not in full_graph, (
        f"unfulfilled second audio loader stayed in the workflow: {full_graph['61']}"
    )
    full_links = full_graph["55"]["inputs"]
    assert full_links["ref_image_1"] == ["52", 0], full_links
    assert full_links["ref_image_2"] == ["53", 0], full_links
    assert full_links["ref_video_1"] == ["58", 0], full_links
    assert full_links["ref_audio_1"] == ["60", 0], full_links
    assert "ref_video_2" not in full_links, (
        f"dangling link to pruned video loader stayed on downstream node: {full_links}"
    )
    assert "ref_audio_2" not in full_links, (
        f"dangling link to pruned audio loader stayed on downstream node: {full_links}"
    )

    assert [upload["data"] for upload in second_run_uploads] == [PICTURE], second_run_uploads
    sparse_graph = workflow_run_for(fake, sparse_prompt)
    assert sparse_graph["52"]["inputs"]["image"] == second_run_uploads[0]["filename"]
    for unused_node in ("53", "58", "59", "60", "61"):
        assert unused_node not in sparse_graph, (
            f"unfulfilled loader node {unused_node} stayed in the workflow: "
            f"{sparse_graph[unused_node]}"
        )
    sparse_links = sparse_graph["55"]["inputs"]
    assert sparse_links["ref_image_1"] == ["52", 0], sparse_links
    for pruned_link in ("ref_image_2", "ref_video_1", "ref_video_2", "ref_audio_1", "ref_audio_2"):
        assert pruned_link not in sparse_links, (
            f"dangling link {pruned_link} stayed on downstream node: {sparse_links}"
        )


def test_a_comfyui_reference_audio_upload_keeps_its_audio_mime_type_and_extension(
    videos, upstream, filmmaker
):
    """open-webui/open-webui#36442: red on dev 5168c0b61 because `get_image_file_item` uses
    `.lstrip('data:')`, stripping the leading `'a'` from every `audio/*` MIME type
    (`audio/x-wav` -> `udio/x-wav`) and uploading reference audio as `.png`."""
    fake = FakeComfyUI(video=VIDEO, keep_upload_names=True)
    with serving(fake):
        connection = comfyui_connection(
            fake,
            nodes=reference_nodes(),
            workflow=json.dumps(reference_video_workflow()),
            seconds=4,
        )
        videos(connection)
        with filmmaker.client() as client:
            audio_id = upload_file(client, "voice.wav", REF_AUDIO, "audio/wav")
            make_video(
                client,
                upstream,
                f"dub the narration {tag()}",
                audio_urls=[f"/api/v1/files/{audio_id}/content"],
            )

    [audio_upload] = fake.uploaded_files
    assert str(audio_upload["content_type"]).startswith("audio/"), (
        f"ComfyUI received a corrupted audio content type: {audio_upload['content_type']!r} "
        f"(filename {audio_upload['filename']!r})"
    )
    assert str(audio_upload["filename"]).endswith(".wav"), (
        f"ComfyUI received reference audio with the wrong file extension: "
        f"{audio_upload['filename']!r} (content type {audio_upload['content_type']!r})"
    )
