"""A stand-in for the three coding agents that speak a protocol of their own, over stdio.

Open Terminal starts it in place of the Claude Code, Codex and Pi CLIs (`harness.coding_agent`
points the terminal's command overrides at it), once to discover the models and once per chat
turn. The arguments Open Terminal starts it with decide which agent it is: `app-server` is Codex
(JSON-RPC threads and turns), `--mode rpc` is Pi (commands, events and dialogs), anything else is
Claude Code (stream-json with control requests). Every message it receives goes to the JSON-lines
file named by `FAKE_AGENT_LOG` with the agent's name, after a `started` line with the arguments;
each turn adds a `conversation` line with the id of the agent's own conversation it runs in.
What a turn does is chosen by a marker in the prompt, as in `harness/fake_acp_agent.py`:

- `[tool]` runs one tool that reads a file, then answers.
- `[work]` (Codex) runs two commands (the second fails), reads three files and edits one,
  then answers, with the steps of `harness/fake_acp_agent.py`.
- `[permission]` asks to be allowed a command and answers with the decision it got back.
- `[escalate]` (Claude Code, Codex) runs a routine command, then asks to be allowed a risky
  one, as in `harness/fake_acp_agent.py`. Its own review approves the routine one when
  started for Auto: Claude Code with `--permission-mode auto`, Codex with a thread whose
  approvals go to `auto_review`.
- `[ask]` asks the person which colour and answers with the value it got back.
- `[refuse]` fails the turn the way that agent reports a failed turn.
- `[slow]` starts answering, then waits to be interrupted.
- `[steer:<name>]` (Codex) reads a file and takes a `turn/steer` while it works on. Once a file
  `<name>` shows up in its folder it answers `steered_answer(...)` with the message it took, or
  `UNSTEERED` without one.
- anything else thinks once and streams back what it heard, with its model and folder.

A reasoning effort Open WebUI sets before the turn (Claude Code's `apply_flag_settings`, Pi's
`set_thinking_level`) is refused with `effort_refusal(...)` when the model does not offer it.
"""

import json
import os
import sys
import time
import uuid

try:
    from harness.fake_acp_agent import (
        COMMANDS,
        EDITED,
        EDITED_DIFF,
        READS,
        ROUTINE,
        ROUTINE_OUTPUT,
        SELF_APPROVED,
        STEER,
        STEER_WAIT,
        UNSTEERED,
        WORK_DONE,
        StdinReader,
        escalation_answer,
        released,
        reviews_itself,
        steered_answer,
        wait_until_released,
    )
except ImportError:  # run as a script by Open Terminal, from inside harness/
    from fake_acp_agent import (
        COMMANDS,
        EDITED,
        EDITED_DIFF,
        READS,
        ROUTINE,
        ROUTINE_OUTPUT,
        SELF_APPROVED,
        STEER,
        STEER_WAIT,
        UNSTEERED,
        WORK_DONE,
        StdinReader,
        escalation_answer,
        released,
        reviews_itself,
        steered_answer,
        wait_until_released,
    )

REFUSAL = "The fake agent refused the prompt"
QUESTION = "Which colour should the button be?"
COMMAND = "rm -rf build"
THOUGHT = "Thinking it over."
NOTES = "first line of notes"
CLAUDE_MODELS = [
    {"value": "sonnet", "displayName": "Fake Sonnet", "resolvedModel": "claude-fake-sonnet"},
    {"value": "default", "displayName": "Fake Sonnet", "resolvedModel": "claude-fake-sonnet"},
    {"value": "claude-fake-haiku", "displayName": "Fake Haiku"},
]
CODEX_MODELS = [
    {
        "model": "codex-fake",
        "displayName": "Fake Codex",
        "supportedReasoningEfforts": [
            {"reasoningEffort": "low"},
            {"reasoningEffort": "medium"},
            {"reasoningEffort": "high"},
        ],
        "defaultReasoningEffort": "medium",
        "serviceTiers": [{"id": "standard", "name": "Standard"}, {"id": "fast", "name": "Fast"}],
    },
    {"model": "codex-fake-mini"},
]
PI_MODELS = [
    {"provider": "acme", "id": "pi-fake", "name": "Fake Pi"},
    {"provider": "acme", "id": "pi-fake-1.5", "name": "Fake Pi 1.5"},
]
# the reasoning efforts each Claude Code and Pi model takes
EFFORTS = {
    "claude-fake-haiku": ("low", "medium", "high"),
    "claude-fake-sonnet": ("low", "medium", "high", "max"),
    "acme/pi-fake": ("low", "medium", "high"),
    "acme/pi-fake-1.5": ("low", "medium", "high", "xhigh"),
}


def effort_refusal(effort: str, model: str) -> str:
    return f"Effort {effort} is not available for {model}"


arguments = sys.argv[1:]
if arguments[:1] == ["app-server"]:
    AGENT = "codex"
elif arguments[:2] == ["--mode", "rpc"]:
    AGENT = "pi"
else:
    AGENT = "claude-code"


def argument(name: str) -> str | None:
    return arguments[arguments.index(name) + 1] if name in arguments else None


def log(entry: dict) -> None:
    path = os.environ.get("FAKE_AGENT_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"pid": os.getpid(), "agent": AGENT, **entry}) + "\n")


def send(message: dict) -> None:
    try:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        pass


stdin_reader: StdinReader | None = None


def receive(timeout: float | None = None) -> dict:
    """The next message; raises `TimeoutError` when none comes within `timeout`."""
    assert stdin_reader is not None
    line = stdin_reader.readline(timeout=timeout)
    if line is None:
        sys.exit(0)
    message = json.loads(line)
    log({"received": message})
    return message


def heard(text: str, model: str | None) -> list[str]:
    return [f"{AGENT} heard: ", text, f" [model {model}, folder {os.getcwd()}]"]


def claude() -> None:
    session = argument("--resume") or f"claude-{uuid.uuid4().hex[:12]}"

    def event(kind: str, **fields) -> None:
        send({"type": "stream_event", "event": {"type": kind, **fields}, "session_id": session})

    def say(text: str, thought: bool = False) -> None:
        delta = (
            {"type": "thinking_delta", "thinking": text}
            if thought
            else {"type": "text_delta", "text": text}
        )
        event("content_block_delta", index=0, delta=delta)

    def may_use(tool: str, tool_input: dict) -> dict:
        request_id = uuid.uuid4().hex
        request = {"subtype": "can_use_tool", "tool_name": tool, "input": tool_input}
        send({"type": "control_request", "request_id": request_id, "request": request})
        while True:
            answer = receive()
            response = answer.get("response") or {}
            if (
                answer.get("type") == "control_response"
                and response.get("request_id") == request_id
            ):
                return response.get("response") or {}

    def run_bash(command: str, output: str) -> None:
        use = {"type": "tool_use", "id": "toolu_2", "name": "Bash", "input": {"command": command}}
        done = {"type": "tool_result", "tool_use_id": "toolu_2", "content": output}
        send({"type": "assistant", "message": {"role": "assistant", "content": [use]}})
        send({"type": "user", "message": {"role": "user", "content": [done]}})

    def escalate() -> None:
        routine = SELF_APPROVED
        if not reviews_itself(arguments):
            routine = may_use("Bash", {"command": ROUTINE}).get("behavior")
        if routine in (SELF_APPROVED, "allow"):
            run_bash(ROUTINE, ROUTINE_OUTPUT)
        risky = may_use("Bash", {"command": COMMAND}).get("behavior")
        say(escalation_answer(routine, risky))

    def result(**fields) -> None:
        usage = {"input_tokens": 11, "output_tokens": 7}
        send({"type": "result", "session_id": session, "usage": usage, **fields})

    def turn(text: str) -> None:
        log({"conversation": session})
        send({"type": "system", "subtype": "init", "session_id": session})
        event("message_start")
        if "[refuse]" in text:
            return result(subtype="error_during_execution", is_error=True, result=REFUSAL)
        if "[slow]" in text:
            say("Working on it... ")
            time.sleep(0.2)
            say("still going")
            while (receive().get("request") or {}).get("subtype") != "interrupt":
                pass
            sys.exit(0)
        if "[tool]" in text:
            use = {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "Read",
                "input": {"path": "notes.txt"},
            }
            done = {"type": "tool_result", "tool_use_id": "toolu_1", "content": NOTES}
            send({"type": "assistant", "message": {"role": "assistant", "content": [use]}})
            send({"type": "user", "message": {"role": "user", "content": [done]}})
            say(f"The notes start with: {NOTES}")
        elif "[escalate]" in text:
            escalate()
        elif "[permission]" in text:
            answer = may_use("Bash", {"command": COMMAND})
            say(f"Permission outcome: {answer.get('behavior')}")
        elif "[ask]" in text:
            options = [{"label": "teal", "description": ""}, {"label": "amber", "description": ""}]
            questions = [{"question": QUESTION, "header": "Colour", "options": options}]
            answer = may_use("AskUserQuestion", {"questions": questions})
            picked = (answer.get("updatedInput") or {}).get("answers") or {}
            say(f"Colour answer: {picked.get(QUESTION) if picked else answer.get('behavior')}")
        else:
            say(THOUGHT, thought=True)
            for piece in heard(text, argument("--model")):
                say(piece)
        result(subtype="success", is_error=False)

    while True:
        message = receive()
        if message.get("type") == "control_request":
            answer = {"subtype": "success", "request_id": message["request_id"]}
            settings = (message.get("request") or {}).get("settings") or {}
            effort, model = settings.get("effortLevel"), argument("--model")
            if effort and effort not in EFFORTS.get(model, ()):
                answer = {**answer, "subtype": "error", "error": effort_refusal(effort, model)}
            send(
                {
                    "type": "control_response",
                    "response": {**answer, "response": {"models": CLAUDE_MODELS}},
                }
            )
        elif message.get("type") == "user":
            blocks = message["message"]["content"]
            turn("\n".join(b.get("text", "") for b in blocks if b.get("type") == "text"))


def codex() -> None:
    state = {
        "model": None,
        "thread": None,
        "turn": f"turn-{uuid.uuid4().hex[:8]}",
        "next": 500,
        "reviews_itself": False,
    }

    def notify(method: str, **params) -> None:
        send({"method": method, "params": {"turnId": state["turn"], **params}})

    def say(text: str, thought: bool = False) -> None:
        notify("item/reasoning/textDelta" if thought else "item/agentMessage/delta", delta=text)

    def ask(method: str, **params) -> dict:
        state["next"] += 1
        send({"id": state["next"], "method": method, "params": {"turnId": state["turn"], **params}})
        while True:
            answer = receive()
            if answer.get("id") == state["next"] and "method" not in answer:
                return answer.get("result") or {}

    def run_item(outcome: str = "completed", **fields) -> None:
        """Report an item as started, then as finished with its output and exit code."""
        started = {k: v for k, v in fields.items() if k not in ("aggregatedOutput", "exitCode")}
        notify("item/started", item={**started, "status": "inProgress"})
        notify("item/completed", item={**fields, "status": outcome})

    def work() -> None:
        for number, (command, output, exit_code) in enumerate(COMMANDS):
            action = {"type": "unknown", "command": command}
            run_item(
                "failed" if exit_code else "completed",
                id=f"run_{number}",
                type="commandExecution",
                command=command,
                commandActions=[action],
                aggregatedOutput=output,
                exitCode=exit_code,
            )
        for number, (name, content) in enumerate(READS.items()):
            command = f"cat {name}"
            action = {"type": "read", "command": command, "name": name, "path": name}
            run_item(
                id=f"read_{number}",
                type="commandExecution",
                command=command,
                commandActions=[action],
                aggregatedOutput=content,
                exitCode=0,
            )
        update = {"type": "update", "move_path": None}
        change = {"path": EDITED, "kind": update, "diff": EDITED_DIFF}
        run_item(id="edit_0", type="fileChange", changes=[change])
        say(WORK_DONE)

    def wait_for_steer(name: str) -> str | None:
        """The text of a `turn/steer` for this turn, or None once the test releases the turn."""
        deadline = time.monotonic() + STEER_WAIT
        while not released(name) and time.monotonic() < deadline:
            try:
                message = receive(timeout=0.05)
            except TimeoutError:
                continue
            if message.get("method") != "turn/steer":
                continue
            params = message.get("params") or {}
            if (params.get("threadId"), params.get("expectedTurnId")) != (
                state["thread"],
                state["turn"],
            ):
                send({"id": message["id"], "error": {"code": -32600, "message": "no active turn"}})
                continue
            send({"id": message["id"], "result": {"turnId": state["turn"]}})
            parts = params.get("input") or []
            return "\n".join(part.get("text", "") for part in parts if part.get("type") == "text")
        return None

    def escalate() -> None:
        routine = SELF_APPROVED
        if not state["reviews_itself"]:
            approval = ask("item/commandExecution/requestApproval", itemId="cmd_3", command=ROUTINE)
            routine = approval.get("decision")
        if routine in (SELF_APPROVED, "accept"):
            run_item(
                id="cmd_3",
                type="commandExecution",
                command=ROUTINE,
                commandActions=[{"type": "unknown", "command": ROUTINE}],
                aggregatedOutput=ROUTINE_OUTPUT,
                exitCode=0,
            )
        approval = ask("item/commandExecution/requestApproval", itemId="cmd_2", command=COMMAND)
        say(escalation_answer(routine, approval.get("decision")))

    def turn(text: str) -> None:
        log({"conversation": state["thread"]})
        if "[refuse]" in text:
            # Real Codex reports the error as an object, first on its own, then with the turn.
            error = {"message": REFUSAL, "codexErrorInfo": "other", "additionalDetails": None}
            notify("error", error=error, willRetry=False, threadId=state["thread"])
            failed = {"id": state["turn"], "status": "failed", "error": error}
            return notify("turn/completed", turn=failed)
        if "[slow]" in text:
            say("Working on it... ")
            time.sleep(0.2)
            say("still going")
            while True:
                message = receive()
                if message.get("method") == "turn/interrupt":
                    send({"id": message["id"], "result": {}})
                    sys.exit(0)
        steer = STEER.search(text)
        if steer:
            item = {"id": "cmd_1", "type": "commandExecution", "command": "cat notes.txt"}
            notify("item/started", item=item)
            notify("item/completed", item={**item, "aggregatedOutput": NOTES})
            steered = wait_for_steer(steer.group(1))
            # a real agent takes a model call to act on the message; the test decides when it has
            wait_until_released(steer.group(1))
            say(UNSTEERED if steered is None else steered_answer(steered))
        elif "[tool]" in text:
            item = {"id": "cmd_1", "type": "commandExecution", "command": "cat notes.txt"}
            notify("item/started", item=item)
            notify("item/completed", item={**item, "aggregatedOutput": NOTES})
            say(f"The notes start with: {NOTES}")
        elif "[work]" in text:
            work()
        elif "[escalate]" in text:
            escalate()
        elif "[permission]" in text:
            answer = ask("item/commandExecution/requestApproval", itemId="cmd_2", command=COMMAND)
            say(f"Permission outcome: {answer.get('decision')}")
        elif "[ask]" in text:
            options = [{"label": "teal", "description": ""}, {"label": "amber", "description": ""}]
            question = {
                "id": "colour",
                "header": "Colour",
                "question": QUESTION,
                "options": options,
            }
            answer = ask("item/tool/requestUserInput", questions=[question])
            picked = ((answer.get("answers") or {}).get("colour") or {}).get("answers") or []
            say(f"Colour answer: {', '.join(picked)}")
        else:
            say(THOUGHT, thought=True)
            for piece in heard(text, state["model"]):
                say(piece)
        last = {"inputTokens": 11, "outputTokens": 7, "totalTokens": 18}
        notify("thread/tokenUsage/updated", tokenUsage={"last": last})
        notify("turn/completed", turn={"id": state["turn"], "status": "completed"})

    while True:
        message = receive()
        method, params, request_id = (
            message.get("method"),
            message.get("params") or {},
            message.get("id"),
        )
        if request_id is None:
            continue
        if method == "model/list":
            send({"id": request_id, "result": {"data": CODEX_MODELS, "nextCursor": None}})
        elif method in ("thread/start", "thread/resume"):
            state["model"] = params.get("model")
            state["thread"] = params.get("threadId") or f"thread-{uuid.uuid4().hex[:12]}"
            state["reviews_itself"] = (
                params.get("approvalPolicy") == "on-request"
                and params.get("approvalsReviewer") == "auto_review"
            )
            send({"id": request_id, "result": {"thread": {"id": state["thread"]}}})
        elif method == "turn/start":
            send({"id": request_id, "result": {"turn": {"id": state["turn"]}}})
            texts = [part.get("text", "") for part in params["input"] if part.get("type") == "text"]
            turn("\n".join(texts))
        else:
            send({"id": request_id, "result": {}})


def pi() -> None:
    state = {"model": None, "session": argument("--session-id")}

    def say(text: str, thought: bool = False) -> None:
        delta = {"type": "thinking_delta" if thought else "text_delta", "delta": text}
        send({"type": "message_update", "assistantMessageEvent": delta})

    def dialog(method: str, **fields) -> dict:
        request_id = uuid.uuid4().hex
        send({"type": "extension_ui_request", "id": request_id, "method": method, **fields})
        while True:
            answer = receive()
            if answer.get("type") == "extension_ui_response" and answer.get("id") == request_id:
                return answer

    def end(**fields) -> None:
        usage = {"input": 9, "cacheRead": 2, "output": 7, "totalTokens": 18}
        send({"type": "message_end", "message": {"role": "assistant", "usage": usage, **fields}})
        send({"type": "agent_settled"})

    def turn(text: str) -> None:
        log({"conversation": state["session"]})
        send({"type": "message_start"})
        if "[refuse]" in text:
            return end(stopReason="error", errorMessage=REFUSAL)
        if "[slow]" in text:
            say("Working on it... ")
            time.sleep(0.2)
            say("still going")
            while receive().get("type") != "abort":
                pass
            sys.exit(0)
        if "[tool]" in text:
            call = {"toolCallId": "call_1", "toolName": "read", "args": {"path": "notes.txt"}}
            send({"type": "tool_execution_start", **call})
            send({"type": "tool_execution_end", "toolCallId": "call_1", "result": NOTES})
            say(f"The notes start with: {NOTES}")
        elif "[permission]" in text:
            answer = dialog("confirm", title="Remove the build folder", message=COMMAND)
            say(f"Permission outcome: {'confirmed' if answer.get('confirmed') else 'declined'}")
        elif "[ask]" in text:
            answer = dialog("select", title=QUESTION, options=["teal", "amber"])
            say(f"Colour answer: {answer.get('value', 'cancelled')}")
        else:
            say(THOUGHT, thought=True)
            for piece in heard(text, state["model"]):
                say(piece)
        end(stopReason="stop")

    while True:
        message = receive()
        kind, data = message.get("type"), {}
        if kind == "get_available_models":
            data = {"models": PI_MODELS}
        elif kind == "set_model":
            state["model"] = f"{message['provider']}/{message['modelId']}"
        elif kind == "get_state":
            data = {"sessionId": state["session"], "isStreaming": False}
        elif kind == "set_thinking_level" and message["level"] not in EFFORTS[state["model"]]:
            refusal = effort_refusal(message["level"], state["model"])
            send({"type": "response", "id": message.get("id"), "success": False, "error": refusal})
            continue
        send({"type": "response", "id": message.get("id"), "success": True, "data": data})
        if kind == "prompt":
            turn(message["message"])


if __name__ == "__main__":
    # Open WebUI closes the session right after interrupt or abort, so drain stdin on SIGTERM.
    stdin_reader = StdinReader()
    log({"started": arguments, "cwd": os.getcwd()})
    {"codex": codex, "pi": pi, "claude-code": claude}[AGENT]()
