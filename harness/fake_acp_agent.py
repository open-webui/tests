"""A stand-in coding agent speaking ACP v1 over stdio, for an Open Terminal to run.

Open Terminal starts it in place of an installed agent CLI (`harness.coding_agent` points the
terminal's command override at it), once to discover its models and once per chat turn. Every
JSON-RPC message it receives goes to the JSON-lines file named by `FAKE_AGENT_LOG`, with a
`started` line per process, so a test reads what the agent was asked. What a turn does is chosen
by a marker in the prompt text:

- `[tool]` reports a tool call that reads a file, then answers.
- `[work]` runs two commands (the second fails), reads three files and edits one, then
  answers; `COMMANDS`, `READS` and `EDITED` say what each step does.
- `[permission]` asks the client to allow a command and answers with the option it got back.
- `[escalate]` runs the routine `ROUTINE`, then asks to be allowed the risky `RISKY` and
  answers with `escalation_answer(...)`. Started with `--permission-mode auto`, as Open
  Terminal starts Grok for Auto, its own review approves the routine command; otherwise it
  asks for that one too.
- `[ask]` asks the user a form question and answers with the value it got back.
- `[refuse]` answers the prompt with a JSON-RPC error.
- `[crash]` exits with status 3 halfway through the turn.
- `[slow]` starts answering, then waits for the client to cancel the turn.
- `[steer:<name>]` reads a file, then works on until a file `<name>` shows up in its folder and
  answers `UNSTEERED`: an ACP agent takes no message during its turn. The Codex stand-in in
  `harness/fake_native_agent.py` takes one, and then answers `steered_answer(...)`.
- anything else thinks once and streams back what it heard, with its model and folder.

Its sessions offer a reasoning effort as a `thought_level` config option, with the efforts of the
session's model; picking another model announces that model's efforts with `config_option_update`.
"""

import json
import os
import re
import select
import signal
import sys
import time
import uuid

MODELS = [
    {"modelId": "fake-fast", "name": "Fake Fast"},
    {"modelId": "fake-deep", "name": "Fake Deep"},
]
# the reasoning efforts each model takes
EFFORTS = {"fake-fast": ("low", "medium", "high"), "fake-deep": ("low", "medium", "high", "max")}
REFUSAL = "The fake agent refused the prompt"
CRASH_NOTE = "fake agent crashed on purpose"
# what `[work]` does, also for `harness/fake_native_agent.py`: (command, output, exit code)
COMMANDS = [
    ("echo $((6 * 7)) boats", "42 boats\n", 0),
    (
        "ls /no-such-harbour",
        "ls: cannot access '/no-such-harbour': No such file or directory\n",
        2,
    ),
]
READS = {
    "tides.txt": "high water at noon\n",
    "ferries.txt": "first ferry at six\n",
    "moorings.txt": "berth 4 is free\n",
}
EDITED = "log.txt"
EDITED_BEFORE = "harbour log\nferry at nine\nend of log\n"
EDITED_AFTER = "harbour log\nferry at ten\nend of log\n"
EDITED_DIFF = "@@ -1,3 +1,3 @@\n harbour log\n-ferry at nine\n+ferry at ten\n end of log\n"
WORK_DONE = "The harbour work is done."
# what `[escalate]` does, also for `harness/fake_native_agent.py`
ROUTINE = "git status"
ROUTINE_OUTPUT = "nothing to commit, working tree clean\n"
RISKY = "rm -rf build"
# the routine command's outcome when the agent's own review approved it
SELF_APPROVED = "self-approved"

# what `[steer:<name>]` does, also for `harness/fake_native_agent.py`
STEER = re.compile(r"\[steer:(\w+)\]")
STEER_WAIT = 60
UNSTEERED = "Finished the work as planned."


def steered_answer(text: str) -> str:
    return f"Changed course: {text}"


def released(name: str) -> bool:
    """Whether the test has let a `[steer:<name>]` turn finish."""
    return os.path.exists(os.path.join(os.getcwd(), name))


def wait_until_released(name: str) -> None:
    deadline = time.monotonic() + STEER_WAIT
    while not released(name) and time.monotonic() < deadline:
        time.sleep(0.05)


def escalation_answer(routine: str, risky: str) -> str:
    return f"Routine: {routine}. Escalated: {risky}."


def reviews_itself(arguments: list[str]) -> bool:
    """Whether the agent was started to approve routine actions with its own review."""
    flag = "--permission-mode"
    return flag in arguments and arguments[arguments.index(flag) + 1 :][:1] == ["auto"]


class StdinReader:
    """Line reader on stdin that drains already-buffered lines before exiting on SIGTERM."""

    def __init__(self) -> None:
        self.fd = sys.stdin.fileno()
        self.buffer = b""
        self.eof = False
        self.terminated = False
        self.stop_read, self.stop_write = os.pipe()
        os.set_blocking(self.stop_read, False)
        os.set_blocking(self.stop_write, False)
        signal.signal(signal.SIGTERM, self._on_sigterm)

    def _on_sigterm(self, *_args) -> None:
        self.terminated = True
        try:
            os.write(self.stop_write, b"\x00")
        except OSError:
            pass

    def _read_available(self) -> None:
        while not self.eof and select.select([self.fd], [], [], 0)[0]:
            chunk = os.read(self.fd, 65536)
            if not chunk:
                self.eof = True
                break
            self.buffer += chunk

    def readline(self, timeout: float | None = None) -> str | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            self._read_available()
            if b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                return line.decode("utf-8") + "\n"
            if self.eof or self.terminated:
                if self.buffer:
                    line, self.buffer = self.buffer, b""
                    return line.decode("utf-8")
                return None
            wait = None if deadline is None else max(0.0, deadline - time.monotonic())
            ready, _, _ = select.select([self.fd, self.stop_read], [], [], wait)
            if not ready:
                raise TimeoutError


state = {"model": "fake-fast", "session": None, "next_id": 1000, "stdin": None}


def log(entry: dict) -> None:
    path = os.environ.get("FAKE_AGENT_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")


def send(message: dict) -> None:
    try:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        pass


def receive() -> dict | None:
    reader = state["stdin"]
    line = reader.readline() if reader is not None else sys.stdin.readline()
    if not line:
        return None
    message = json.loads(line)
    log({"pid": os.getpid(), "received": message})
    return message


def update(session_update: str, **fields) -> None:
    send(
        {
            "method": "session/update",
            "params": {
                "sessionId": state["session"],
                "update": {"sessionUpdate": session_update, **fields},
            },
        }
    )


def config_options() -> list[dict]:
    efforts = [
        {"value": effort, "name": effort.title()} for effort in EFFORTS.get(state["model"], ())
    ]
    effort = {
        "id": "effort",
        "name": "Effort",
        "category": "thought_level",
        "type": "select",
        "currentValue": "medium",
        "options": efforts,
    }
    return [effort]


def say(text: str) -> None:
    update("agent_message_chunk", content={"type": "text", "text": text})


def ask_client(method: str, params: dict) -> dict:
    """Send a request to the client and wait for its answer, logging what comes in between."""
    state["next_id"] += 1
    request_id = state["next_id"]
    send({"id": request_id, "method": method, "params": params})
    while (message := receive()) is not None:
        if message.get("id") == request_id and "method" not in message:
            return message
    sys.exit(0)


def prompt_text(params: dict) -> str:
    blocks = params.get("prompt") or []
    texts = [
        b.get("text", "") for b in blocks if b.get("type") == "text" and not b.get("annotations")
    ]
    return "\n".join(texts)


def tool(call_id: str, kind: str, title: str, outcome: str = "completed", **fields) -> None:
    """Report a tool call as started, then as finished with `outcome` and the `rawOutput`."""
    raw_output = fields.pop("rawOutput", None)
    update("tool_call", toolCallId=call_id, title=title, kind=kind, status="in_progress", **fields)
    update("tool_call_update", toolCallId=call_id, status=outcome, rawOutput=raw_output)


def permission(call_id: str, title: str, command: str) -> str:
    """Ask the client to allow `command`; returns the option it picked."""
    answer = ask_client(
        "session/request_permission",
        {
            "sessionId": state["session"],
            "toolCall": {
                "toolCallId": call_id,
                "title": title,
                "kind": "execute",
                "rawInput": {"command": command},
            },
            "options": [
                {"optionId": "allow-it", "name": "Allow", "kind": "allow_once"},
                {"optionId": "deny-it", "name": "Reject", "kind": "reject_once"},
            ],
        },
    )
    outcome = (answer.get("result") or {}).get("outcome") or {}
    return outcome.get("optionId") or outcome.get("outcome")


def escalate() -> None:
    routine = SELF_APPROVED
    if not reviews_itself(sys.argv[1:]):
        routine = permission("shell-0", f"Run {ROUTINE}", ROUTINE)
    if routine in (SELF_APPROVED, "allow-it"):
        tool("shell-0", "execute", ROUTINE, rawInput={"command": ROUTINE}, rawOutput=ROUTINE_OUTPUT)
    risky = permission("shell-1", "Remove the build folder", RISKY)
    say(escalation_answer(routine, risky))


def work() -> None:
    folder = os.getcwd()
    for number, (command, output, exit_code) in enumerate(COMMANDS):
        outcome = "failed" if exit_code else "completed"
        tool(
            f"run-{number}",
            "execute",
            command,
            outcome,
            rawInput={"command": command},
            rawOutput=output,
        )
    for number, (name, content) in enumerate(READS.items()):
        path = f"{folder}/{name}"
        tool(
            f"read-{number}",
            "read",
            f"Read {name}",
            rawInput={"path": path},
            locations=[{"path": path}],
            rawOutput=content,
        )
    path = f"{folder}/{EDITED}"
    diff = {"type": "diff", "path": path, "oldText": EDITED_BEFORE, "newText": EDITED_AFTER}
    tool(
        "edit-0",
        "edit",
        f"Edit {EDITED}",
        rawInput={"path": path},
        locations=[{"path": path}],
        content=[diff],
    )
    say(WORK_DONE)


def run_turn(request_id, params: dict) -> None:
    text = prompt_text(params)
    if "[refuse]" in text:
        send({"id": request_id, "error": {"code": -32000, "message": REFUSAL}})
        return
    if "[crash]" in text:
        say("Starting the work... ")
        sys.stderr.write(CRASH_NOTE + "\n")
        sys.stderr.flush()
        os._exit(3)
    if "[slow]" in text:
        say("Working on it... ")
        # a second piece past Open WebUI's 50ms send throttle, so the first one is sent too
        time.sleep(0.2)
        say("still going")
        while (message := receive()) is not None:
            if message.get("method") == "session/cancel":
                send({"id": request_id, "result": {"stopReason": "cancelled"}})
                return
        sys.exit(0)
    steer = STEER.search(text)
    if steer:
        tool("read-1", "read", "Read notes.txt", rawInput={"path": "notes.txt"}, rawOutput="notes")
        wait_until_released(steer.group(1))
        say(UNSTEERED)
    elif "[tool]" in text:
        call = {"toolCallId": "read-1", "title": "Read notes.txt", "kind": "read"}
        update("tool_call", **call, status="in_progress", rawInput={"path": "notes.txt"})
        update(
            "tool_call_update",
            toolCallId="read-1",
            status="completed",
            rawOutput="first line of notes",
        )
        say("The notes start with: first line of notes")
    elif "[work]" in text:
        work()
    elif "[escalate]" in text:
        escalate()
    elif "[permission]" in text:
        outcome = permission("shell-1", "Remove the build folder", RISKY)
        say(f"Permission outcome: {outcome}")
    elif "[ask]" in text:
        answer = ask_client(
            "elicitation/create",
            {
                "sessionId": state["session"],
                "mode": "form",
                "message": "Which colour should the button be?",
                "requestedSchema": {
                    "type": "object",
                    "properties": {
                        "colour": {"type": "string", "title": "Colour", "enum": ["teal", "amber"]}
                    },
                    "required": ["colour"],
                },
            },
        )
        result = answer.get("result") or {}
        picked = (result.get("content") or {}).get("colour")
        say(
            f"Colour answer: {picked if result.get('action') == 'accept' else result.get('action')}"
        )
    else:
        update("agent_thought_chunk", content={"type": "text", "text": "Thinking it over."})
        for piece in ("Agent heard: ", text, f" [model {state['model']}, folder {os.getcwd()}]"):
            say(piece)
    send(
        {
            "id": request_id,
            "result": {
                "stopReason": "end_turn",
                "usage": {"inputTokens": 11, "outputTokens": 7, "totalTokens": 18},
            },
        }
    )


def main() -> None:
    # Open WebUI closes the session right after cancel, so drain buffered stdin on SIGTERM.
    state["stdin"] = StdinReader()
    log({"pid": os.getpid(), "started": sys.argv[1:], "cwd": os.getcwd()})
    while (message := receive()) is not None:
        method, params, request_id = (
            message.get("method"),
            message.get("params") or {},
            message.get("id"),
        )
        if request_id is None:
            continue
        if method == "initialize":
            result = {
                "protocolVersion": 1,
                "agentCapabilities": {"loadSession": True, "promptCapabilities": {"image": False}},
                "authMethods": [],
            }
        elif method == "session/new":
            state["session"] = f"fake-{uuid.uuid4().hex[:12]}"
            result = {
                "sessionId": state["session"],
                "models": {"currentModelId": state["model"], "availableModels": MODELS},
                "configOptions": config_options(),
            }
        elif method == "session/load":
            state["session"] = params.get("sessionId")
            result = {
                "models": {"currentModelId": state["model"], "availableModels": MODELS},
                "configOptions": config_options(),
            }
        elif method == "session/set_model":
            state["model"] = params.get("modelId")
            update("config_option_update", configOptions=config_options())
            result = {}
        elif method == "session/set_config_option":
            result = {"configOptions": config_options()}
        elif method == "session/prompt":
            run_turn(request_id, params)
            continue
        else:
            send({"id": request_id, "error": {"code": -32601, "message": f"no {method}"}})
            continue
        send({"id": request_id, "result": result})


if __name__ == "__main__":
    main()
