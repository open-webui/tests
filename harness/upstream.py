"""An OpenAI-shaped model provider that records every request and answers from a script.

`reset(mode)` sets the fallback every reply uses (`ok`, `stream` or `error`). `queue(...)` lines
up scripted replies (text, or text written from the request it answers, reasoning, tool calls,
usage or llama.cpp timings, a finish reason, an HTTP error, a slow stream, a late start, a start
held until the test releases it, a stream the provider drops halfway, a stream that ends on the
provider's error) that the next chat completions consume in order; a reply with `match` only
answers a request it accepts, so a title or follow-up task cannot eat the reply meant for the chat.
`requests` holds what Open WebUI actually sent, which is how a test sees the payload it built.
`model_details` adds fields to a model's `/models` entry (context length, modalities), as a
provider that reports them does.
Every chat completion waits `REPLY_START_DELAY` before its reply starts, as a real provider does.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Iterator

from harness import slow_machine

MOCK_MODEL_ID = "mock-model"
# a real provider never answers before Open WebUI's answer to the send reaches the browser
REPLY_START_DELAY = 0.09
# a held reply never released still ends, so it cannot keep a request open after its test
HOLD_LIMIT = 60.0
# how Open WebUI's request for a final answer without tools begins
FINAL_ANSWER_PROMPT = "Tool use has stopped for this response."


@dataclass
class Reply:
    # a list streams one delta per piece; a function writes the reply from the request it answers
    content: str | list[str] | Callable[[dict], str] = ""
    reasoning: str | None = None
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict | None = None
    usage_last: bool = False  # usage in a trailing chunk without choices, as include_usage sends it
    timings: dict | None = None  # llama.cpp's counts, sent on the closing chunk
    status: int = 200
    error_message: str = "upstream failed"
    chunk_delay: float = 0.0
    delay: float = 0.0  # seconds before the reply starts, headers included
    hold: threading.Event | None = None  # the reply starts once the test sets it
    hold_after: int = 0  # pieces streamed before the reply waits for `hold`
    hang_up_after: int | None = None  # pieces streamed before the connection drops unfinished
    # sent in place of the closing chunk, as a gateway relays a provider's error mid-stream
    stream_error: dict | None = None
    match: Callable[[dict], bool] | None = None
    finish_reason: str | None = None  # why the reply ended; stop or tool_calls when unset

    def finish(self) -> str:
        return self.finish_reason or ("tool_calls" if self.tool_calls else "stop")


def text(content: str | list[str] | Callable[[dict], str], **options) -> Reply:
    return Reply(content=content, **options)


def tool_call(name: str, arguments: dict | str, call_id: str = "call_1", **options) -> Reply:
    encoded = arguments if isinstance(arguments, str) else json.dumps(arguments)
    call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": encoded}}
    return Reply(tool_calls=[call], **options)


def error(status: int = 500, message: str = "upstream failed", **options) -> Reply:
    return Reply(status=status, error_message=message, **options)


def failed_stream(
    message: str = "Rate limit reached for requests.", kind: str = "rate_limit_error", **options
) -> Reply:
    """A stream that starts, then ends on the provider's error instead of finishing."""
    return Reply(stream_error={"message": message, "type": kind, "code": "429"}, **options)


def answering(prompt: str) -> Callable[[dict], bool]:
    """A `match` for the requests whose latest user message contains `prompt`.

    The request for a final answer after tool use stopped still answers the user's message:
    since 947510656 (#34759) Open WebUI adds its instruction there as a user message of its own.
    """

    def matches(body: dict) -> bool:
        users = [
            entry
            for entry in body.get("messages", [])
            if entry.get("role") == "user"
            and not str(entry.get("content")).startswith(FINAL_ANSWER_PROMPT)
        ]
        return bool(users) and prompt in str(users[-1].get("content"))

    return matches


def mentioning(prompt: str) -> Callable[[dict], bool]:
    """A `match` for the requests whose user messages contain `prompt` anywhere.

    Unlike `answering` it still accepts the follow-up after a tool call that attached an image,
    which carries the image in a user message of its own after the prompt.
    """

    def matches(body: dict) -> bool:
        users = [entry for entry in body.get("messages", []) if entry.get("role") == "user"]
        return any(prompt in str(entry.get("content")) for entry in users)

    return matches


# Since 7c9c4dd20d (#37396) these context blocks append to the user message as XML tags.
CONTEXT_TAGS = {
    "list_attached_knowledge": "attached_knowledge",
    "list_available_skills": "available_skills",
    "recall_memories": "memory_context",
}
CONTEXT_TOOLS = frozenset(CONTEXT_TAGS)


def conversation(body: dict) -> list[dict]:
    """The messages of `body` without the context rounds Open WebUI adds before each reply."""
    messages = body.get("messages", [])
    context_ids = {
        call["id"]
        for entry in messages
        for call in entry.get("tool_calls") or []
        if call["function"]["name"] in CONTEXT_TOOLS
    }
    kept = []
    for entry in messages:
        if entry.get("role") == "tool" and entry.get("tool_call_id") in context_ids:
            continue
        if not entry.get("tool_calls"):
            kept.append(entry)
            continue
        calls = [call for call in entry["tool_calls"] if call["id"] not in context_ids]
        if calls:
            kept.append({**entry, "tool_calls": calls})
        elif entry.get("content"):
            kept.append({key: value for key, value in entry.items() if key != "tool_calls"})
    return kept


def _split_trailing_context(text: str) -> tuple[str, list[str]]:
    """Split injected trailing `<tag>...</tag>` context blocks off a user text string."""
    blocks: list[str] = []
    end = len(text)
    while True:
        for tag in CONTEXT_TAGS.values():
            close_tag = f"\n</{tag}>"
            if not text.endswith(close_tag, 0, end):
                continue
            open_tag = f"<{tag}>\n"
            inner_end = end - len(close_tag)
            last_close = text.rfind(close_tag, 0, inner_end)
            search_from = last_close + len(close_tag) if last_close != -1 else 0
            pos = text.rfind(f"\n\n{open_tag}", search_from, inner_end)
            if pos != -1:
                start = pos + 2
                next_end = pos
            elif search_from == 0 and text.startswith(open_tag, 0, inner_end):
                start = 0
                next_end = 0
            else:
                continue
            blocks.append(text[start:end])
            end = next_end
            break
        else:
            break
    blocks.reverse()
    return text[:end], blocks


def strip_trailing_context(text: str) -> str:
    """Return user text without the trailing context blocks Open WebUI appended (#37396)."""
    return _split_trailing_context(text)[0]


def _user_context_blocks(body: dict, tag: str) -> list[str]:
    """Every `<tag>...</tag>` context block appended to user messages in `body`, oldest first."""
    open_tag = f"<{tag}>\n"
    blocks: list[str] = []
    for entry in body.get("messages", []):
        if entry.get("role") != "user":
            continue
        content = entry.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    head, found = _split_trailing_context(item.get("text") or "")
                    if not head:
                        blocks.extend(block for block in found if block.startswith(open_tag))
        elif isinstance(content, str):
            _, found = _split_trailing_context(content)
            blocks.extend(block for block in found if block.startswith(open_tag))
    return blocks


def synthetic_context_calls(body: dict) -> list[str]:
    """Legacy synthetic context tool calls still present in `body`."""
    return [
        call["function"]["name"]
        for entry in body.get("messages", [])
        for call in entry.get("tool_calls") or []
        if call.get("function", {}).get("name") in CONTEXT_TOOLS
    ]


def context_results(body: dict, name: str) -> list[str]:
    """What each `name` context block or tool round in `body` gave the model, oldest first."""
    tag = CONTEXT_TAGS.get(name, name if name in CONTEXT_TAGS.values() else None)
    if tag is not None:
        return _user_context_blocks(body, tag)
    messages = body.get("messages", [])
    call_ids = {
        call["id"]
        for entry in messages
        for call in entry.get("tool_calls") or []
        if call["function"]["name"] == name
    }
    return [
        str(entry["content"])
        for entry in messages
        if entry.get("role") == "tool" and entry.get("tool_call_id") in call_ids
    ]


@dataclass
class UpstreamRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: dict | None


@dataclass
class MockUpstream:
    base_url: str
    behaviour: dict
    requests: list[UpstreamRequest] = field(default_factory=list)
    replies: deque[Reply] = field(default_factory=deque)
    models: list[str] = field(default_factory=lambda: [MOCK_MODEL_ID])
    model_details: dict[str, dict] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def reset(self, mode: str = "ok", **options) -> None:
        with self.lock:
            self.behaviour = {"mode": mode, **options}
            self.replies.clear()
            self.requests.clear()
            self.models = [MOCK_MODEL_ID]
            self.model_details = {}

    def queue(self, *replies: Reply) -> None:
        with self.lock:
            self.replies.extend(replies)

    def chat_requests(self) -> list[dict]:
        with self.lock:
            return [
                entry.body
                for entry in self.requests
                if entry.path.endswith("/chat/completions") and entry.body is not None
            ]

    def requests_to(self, suffix: str) -> list[UpstreamRequest]:
        with self.lock:
            return [entry for entry in self.requests if entry.path.endswith(suffix)]

    def next_reply(self, body: dict) -> Reply | None:
        with self.lock:
            for reply in self.replies:
                if reply.match is None or reply.match(body):
                    self.replies.remove(reply)
                    return reply
        return None


def serve() -> tuple[MockUpstream, Callable[[], None]]:
    """Start the provider on a daemon thread; returns it with its shutdown function."""
    upstream = MockUpstream(base_url="", behaviour={"mode": "ok"})
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(upstream))
    # shutdown waits for replies still running, so none writes during interpreter exit
    server.daemon_threads = False
    upstream.base_url = f"http://127.0.0.1:{server.server_port}/v1"
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()

    def shutdown() -> None:
        server.shutdown()
        server.server_close()

    return upstream, shutdown


def _handler(upstream: MockUpstream):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # chunked framing needs it

        def log_message(self, *args) -> None:
            pass

        def handle(self) -> None:
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError):
                pass  # Open WebUI hung up mid-reply, which ends that reply

        def _record(self, body: dict | None) -> None:
            entry = UpstreamRequest(self.command, self.path, dict(self.headers.items()), body)
            with upstream.lock:
                upstream.requests.append(entry)

        def _send_json(self, status: int, payload: dict) -> None:
            encoded = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._record(None)
            if self.path.endswith("/models"):
                data = [
                    {"id": model_id, "object": "model", **upstream.model_details.get(model_id, {})}
                    for model_id in upstream.models
                ]
                self._send_json(200, {"object": "list", "data": data})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                body = json.loads(raw) if raw else {}
            except ValueError:
                body = None
            self._record(body)
            if self.path.endswith("/embeddings"):
                inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
                vectors = [{"embedding": [0.1, 0.2, 0.3]} for _ in inputs]
                self._send_json(200, {"object": "list", "data": vectors})
                return
            if not self.path.endswith("/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            # picked on arrival, so a late answer cannot take the next test's reply
            reply = upstream.next_reply(body or {})
            behaviour = dict(upstream.behaviour)
            time.sleep(slow_machine.cpu_scaled(REPLY_START_DELAY))
            if reply is not None:
                if callable(reply.content):
                    reply = replace(reply, content=reply.content(body or {}))
                self._answer(reply, bool((body or {}).get("stream")))
                return
            mode = behaviour["mode"]
            if mode == "error":
                self._send_json(500, {"error": {"message": "upstream failed"}})
            elif mode == "stream":
                self._stream_repeated(behaviour["chunks"], behaviour["chunk_text"])
            else:
                reply = text(behaviour.get("text", "ok"))
                self._answer(reply, bool((body or {}).get("stream")))

        def _answer(self, reply: Reply, stream: bool) -> None:
            time.sleep(reply.delay)
            if reply.hold is not None and not reply.hold_after:
                reply.hold.wait(HOLD_LIMIT)
            if reply.status != 200:
                self._send_json(reply.status, {"error": {"message": reply.error_message}})
            elif stream:
                self._start_stream()
                for sent, (delta, finish_reason) in enumerate(_deltas(reply)):
                    if reply.hang_up_after is not None and sent > reply.hang_up_after:
                        self.close_connection = True  # no closing chunk: a provider gone down
                        return
                    if reply.hold is not None and reply.hold_after and sent == reply.hold_after:
                        reply.hold.wait(HOLD_LIMIT)
                    if finish_reason and reply.stream_error:
                        self._event({"error": reply.stream_error})
                        break
                    closing_usage = None if reply.usage_last else reply.usage
                    chunk = _chunk(delta, finish_reason, closing_usage if finish_reason else None)
                    if finish_reason and reply.timings:
                        chunk["timings"] = reply.timings
                    self._event(chunk)
                    time.sleep(reply.chunk_delay)
                if reply.usage_last and reply.usage and not reply.stream_error:
                    self._event({**_chunk({}, None, reply.usage), "choices": []})
                self._end_stream()
            else:
                self._send_json(200, _completion(reply))

        def _stream_repeated(self, chunks: int, chunk_text: str) -> None:
            self._start_stream()
            for i in range(chunks):
                delta = {"content": chunk_text} if i else {"role": "assistant", "content": ""}
                self._event(_chunk(delta, None, None))
            self._end_stream()

        def _start_stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

        def _event(self, payload: dict) -> None:
            self._write_chunk(f"data: {json.dumps(payload)}\n\n")

        def _end_stream(self) -> None:
            self._write_chunk("data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def _write_chunk(self, text: str) -> None:
            data = text.encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

    return Handler


def _deltas(reply: Reply) -> Iterator[tuple[dict, str | None]]:
    yield {"role": "assistant", "content": ""}, None
    if reply.reasoning:
        yield {"reasoning_content": reply.reasoning}, None
    pieces = [reply.content] if isinstance(reply.content, str) else reply.content
    for piece in filter(None, pieces):
        yield {"content": piece}, None
    for index, call in enumerate(reply.tool_calls):
        header = {**call, "function": {"name": call["function"]["name"], "arguments": ""}}
        yield {"tool_calls": [{"index": index, **header}]}, None
        arguments = {"arguments": call["function"]["arguments"]}
        yield {"tool_calls": [{"index": index, "function": arguments}]}, None
    yield {}, reply.finish()


def _chunk(delta: dict, finish_reason: str | None, usage: dict | None) -> dict:
    chunk = {
        "id": "mock",
        "object": "chat.completion.chunk",
        "model": MOCK_MODEL_ID,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage:
        chunk["usage"] = usage
    return chunk


def _completion(reply: Reply) -> dict:
    content = reply.content if isinstance(reply.content, str) else "".join(reply.content)
    message: dict = {"role": "assistant", "content": content}
    if reply.reasoning:
        message["reasoning_content"] = reply.reasoning
    if reply.tool_calls:
        message["tool_calls"] = reply.tool_calls
    return {
        "id": "mock",
        "object": "chat.completion",
        "model": MOCK_MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": reply.finish(),
            }
        ],
        "usage": reply.usage or {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
