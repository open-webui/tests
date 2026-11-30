"""Automation payloads the way the editor saves them, and readers for what the server stores.

An automation's `data` is `{triggers: [...], action: {...}}`: no trigger means it runs only
when started by hand, a schedule trigger carries an iCalendar `rrule`, a webhook trigger gets
its token from the server. The action is a prompt for a model or Python code run without one.
`data(prompt="...", rrule=...)` builds the common prompt automation in one call, and
`form(...)` wraps it with the name, folder and switch the Create dialog sends.
"""

from __future__ import annotations

import uuid
from typing import Any

import httpx

from harness.upstream import MOCK_MODEL_ID

# starts in 2099, so the scheduler never runs it on its own and only Run now does
FUTURE_DAILY = "DTSTART:20990101T090000\nRRULE:FREQ=DAILY;BYHOUR=9;BYMINUTE=0"


def schedule(rrule: str) -> dict:
    return {"type": "schedule", "rrule": rrule}


def webhook(allow_get: bool = False) -> dict:
    return {"type": "webhook", "allow_get": allow_get}


def prompt_action(
    prompt: str,
    model_id: str = MOCK_MODEL_ID,
    machine: dict | None = None,
    target: dict | None = None,
) -> dict:
    action: dict[str, Any] = {"type": "prompt", "prompt": prompt, "model_id": model_id}
    if machine is not None:
        action["machine"] = machine
    if target is not None:
        action["target"] = target
    return action


def code_action(
    code: str,
    model_id: str = MOCK_MODEL_ID,
    args: Any = None,
    machine: dict | None = None,
    target: dict | None = None,
) -> dict:
    action: dict[str, Any] = {"type": "code", "code": code, "model_id": model_id}
    if args is not None:
        action["args"] = args
    if machine is not None:
        action["machine"] = machine
    if target is not None:
        action["target"] = target
    return action


def data(
    prompt: str | None = None,
    *,
    rrule: str | None = None,
    model_id: str = MOCK_MODEL_ID,
    machine: dict | None = None,
    target: dict | None = None,
    hook: dict | None = None,
    action: dict | None = None,
    triggers: list[dict] | None = None,
) -> dict:
    """A prompt automation from `prompt`, or any `action`; `rrule` and `hook` add triggers."""
    if action is None:
        assert prompt is not None, "an automation needs a prompt or an action"
        action = prompt_action(prompt, model_id=model_id, machine=machine, target=target)
    triggers = list(triggers or [])
    if rrule:
        triggers.append(schedule(rrule))
    if hook is not None:
        triggers.append(hook)
    return {"triggers": triggers, "action": action}


def form(
    prompt: str | None = None,
    *,
    name: str | None = None,
    folder_id: str | None = None,
    is_active: bool = True,
    meta: dict | None = None,
    **data_fields: Any,
) -> dict:
    """What the Create dialog posts; `data_fields` go to `data(...)`."""
    body: dict[str, Any] = {
        "name": name or f"Automation {uuid.uuid4().hex[:6]}",
        "is_active": is_active,
        "data": data(prompt, **data_fields),
    }
    if folder_id is not None:
        body["folder_id"] = folder_id
    if meta is not None:
        body["meta"] = meta
    return body


def create_tool_arguments(name: str, prompt: str, rrule: str | None = None, **fields: Any) -> dict:
    """What the model passes to its builtin `create_automation` tool for a prompt automation."""
    return {
        "name": name,
        "action": {"type": "prompt", "prompt": prompt},
        "triggers": [schedule(rrule)] if rrule else [],
        **fields,
    }


def create(client: httpx.Client, body: dict) -> dict:
    created = client.post("/api/v1/automations/create", json=body)
    assert created.status_code == 200, created.text
    return created.json()


def action_of(automation: dict) -> dict:
    return automation["data"]["action"]


def rrules_of(automation: dict) -> list[str]:
    return [t["rrule"] for t in automation["data"]["triggers"] if t["type"] == "schedule"]


def rrule_of(automation: dict) -> str | None:
    """The one schedule an automation has, None for none."""
    rules = rrules_of(automation)
    assert len(rules) <= 1, f"expected at most one schedule, got {rules}"
    return rules[0] if rules else None


def webhook_of(automation: dict) -> dict | None:
    hooks = [t for t in automation["data"]["triggers"] if t["type"] == "webhook"]
    return hooks[0] if hooks else None
