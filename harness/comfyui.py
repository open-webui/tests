"""A ComfyUI server played by a local aiohttp app, and the image settings that point at it.

`FakeComfyUI()` finishes every queued prompt at once: it announces the end of the run on the
`/ws` websocket the client waits on and reports one image from the workflow's output node
`SAVE_NODE`, and `/object_info` lists `CHECKPOINTS`. `FakeComfyUI(video=data)` reports a saved
video instead, the way Save Video does, and serves `data` as it. It keeps every queued prompt in
`queued` and every uploaded input image in `uploads`.
`serving(fake)` runs it and yields its base URL, also kept as `fake.base_url`;
`comfyui_settings(base_url, workflow)` is the admin's image configuration for generation and
editing through it. Wrap a change on the shared instance in `preserve(IMAGES_CONFIG)`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from typing import Iterator

from aiohttp import web

from harness.image_engines import image_connection, image_settings
from harness.instance import free_port

PROMPT_ID = "prompt-1"
CHECKPOINTS = ["dream.safetensors", "sketch.safetensors"]
SAVE_NODE = "9"
VIDEO_FILE = "ComfyUI_00001_.webm"
PROMPT_NODE = {"type": "prompt", "node_ids": ["6"], "key": "text"}
IMAGE_NODE = {"type": "image", "node_ids": ["10"], "key": "image"}
# a 1x1 transparent PNG, the image every run produces
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63f8ffff3f0005fe02fea7d6a4a50000000049454e44ae426082"
)


def workflow(save_node_class: str = "SaveImage") -> dict:
    """A prompt, an input image and an output node of `save_node_class`."""
    return {
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "10": {"class_type": "LoadImage", "inputs": {"image": ""}},
        SAVE_NODE: {"class_type": save_node_class, "inputs": {}},
    }


class FakeComfyUI:
    """Queues every prompt as done at once and serves one generated image, or `video`."""

    def __init__(self, video: bytes | None = None, *, keep_upload_names: bool = False) -> None:
        self.video = video
        self.keep_upload_names = keep_upload_names
        self.queued: list[dict] = []
        self.uploads: list[bytes] = []
        self.uploaded_files: list[dict[str, object]] = []
        self.base_url = ""
        self.sockets: dict[str, web.WebSocketResponse] = {}

    async def websocket(self, request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        self.sockets[request.query["clientId"]] = socket
        async for _ in socket:
            pass
        return socket

    async def queue_prompt(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.queued.append(body)
        done = {"type": "executing", "data": {"node": None, "prompt_id": PROMPT_ID}}
        await self.sockets[body["client_id"]].send_str(json.dumps(done))
        return web.json_response({"prompt_id": PROMPT_ID})

    async def history(self, request: web.Request) -> web.Response:
        if self.video is not None:
            saved = {"filename": VIDEO_FILE, "subfolder": "video", "type": "output"}
            output = {"images": [saved], "animated": [True]}
        else:
            output = {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}
        return web.json_response({PROMPT_ID: {"outputs": {SAVE_NODE: output}}})

    async def view(self, request: web.Request) -> web.Response:
        if self.video is not None and request.query.get("filename") == VIDEO_FILE:
            return web.Response(body=self.video, content_type="video/webm")
        return web.Response(body=PNG, content_type="image/png")

    async def object_info(self, request: web.Request) -> web.Response:
        loader = {"input": {"required": {"ckpt_name": [CHECKPOINTS]}}}
        return web.json_response({"CheckpointLoaderSimple": loader})

    async def upload(self, request: web.Request) -> web.Response:
        form = await request.post()
        part = form["image"]
        data = part.file.read()
        self.uploads.append(data)
        self.uploaded_files.append(
            {
                "filename": part.filename,
                "content_type": part.content_type,
                "type": form.get("type"),
                "data": data,
            }
        )
        name = part.filename if self.keep_upload_names and part.filename else "input.png"
        return web.json_response({"name": name})


@contextlib.contextmanager
def serving(fake: FakeComfyUI) -> Iterator[str]:
    app = web.Application()
    app.router.add_get("/ws", fake.websocket)
    app.router.add_post("/prompt", fake.queue_prompt)
    app.router.add_get(f"/history/{PROMPT_ID}", fake.history)
    app.router.add_get("/view", fake.view)
    app.router.add_get("/object_info", fake.object_info)
    app.router.add_post("/api/upload/image", fake.upload)

    # the loop runs on a thread of its own, so a caller that runs a loop (Playwright) can use it
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    runner = web.AppRunner(app)
    asyncio.run_coroutine_threadsafe(runner.setup(), loop).result(timeout=10)
    port = free_port()
    site = web.TCPSite(runner, "127.0.0.1", port)
    asyncio.run_coroutine_threadsafe(site.start(), loop).result(timeout=10)
    fake.base_url = f"http://127.0.0.1:{port}"
    try:
        yield fake.base_url
    finally:
        asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result(timeout=10)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        loop.close()


def comfyui_settings(base_url: str, graph: dict) -> dict:
    """Image settings that generate and edit through ComfyUI at `base_url` running `graph`."""
    comfyui = image_connection(
        "comfyui",
        "comfyui",
        base_url,
        workflow=json.dumps(graph),
        nodes=[PROMPT_NODE],
        edit_workflow=json.dumps(graph),
        edit_nodes=[PROMPT_NODE, IMAGE_NODE],
    )
    return image_settings(comfyui)
