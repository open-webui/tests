"""Journey: an automation is out of a stranger's reach, and it only files where the owner may write.

Since e72b31f01 an automation can be shared, and the admin reaches every automation. A stranger
without a grant gets 404 on every per-item route: their read, update, toggle, run, delete or run
history of someone else's automation is refused, and the owner still sees the same name,
schedule, state and runs afterwards. The admin's same requests answer 200. Saving an automation
into another user's folder answers 404 and saving it to post into a channel the user may only
read, or not even see, answers 403; the automation is then neither created nor moved.

Once an admin archives the owner (#36243, fixed by #36256), none of their automations runs or
resumes: the scheduler leaves a due one alone, its webhook answers 404, a writer's or the
admin's Run now, toggle or resume answers 403 and the writer's model cannot resume one either.
The model is never asked and no run is recorded. Restored, the owner's automations run on
schedule and from the webhook again, and the writer may resume the paused one.

Discriminates: in a backend copy, reducing `check_automation_access` to a None check turned the
stranger rows red (200, and the update, toggle and delete changed the owner's automation), and
dropping the write check from `check_automation_channel_access` turns the read-only channel rows
red (200). The archived-owner test fails on dev 812bb3864 (Run now, toggle and resume answer
200, the webhook 202) and passes with 055b028a1 (#36256); in copies of 055b028a1, dropping the
owner filter from `claim_due` turns it red (the scheduler records a run while archived), as does
dropping the archived check from the `manage_automation` tool (the writer's model resumes it).
"""

from __future__ import annotations

import json
import time
import uuid

import httpx
import pytest

from harness import automations
from harness import upstream as reply
from harness.actors import Actor
from harness.tool_calls import run_tool

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

OK, NOT_FOUND, REFUSED = 200, 404, 403
DAILY = "RRULE:FREQ=DAILY"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
RESCHEDULE_SOON = 'return {"next_run_at": "1s"}'
# the scheduler polls every 10 s plus up to 2 s of jitter
SCHEDULER_POLL_NS = 14 * 1_000_000_000


def _form(**changes) -> dict:
    return {
        **automations.form(
            "summarise the day", name=f"digest {uuid.uuid4().hex[:8]}", is_active=False, rrule=DAILY
        ),
        **changes,
    }


def _create(actor: Actor, **changes) -> httpx.Response:
    with actor.client() as client:
        return client.post("/api/v1/automations/create", json=_form(**changes))


def _owner_view(owner: Actor, automation_id: str) -> dict | None:
    with owner.client() as client:
        automation = client.get(f"/api/v1/automations/{automation_id}")
        if automation.status_code != 200:
            return None
        runs = client.get(f"/api/v1/automations/{automation_id}/runs")
    assert runs.status_code == 200, runs.text
    body = automation.json()
    return {
        "name": body["name"],
        "is_active": body["is_active"],
        "folder_id": body["folder_id"],
        "data": body["data"],
        "runs": len(runs.json()),
    }


def _automation_ids(actor: Actor) -> list[str]:
    with actor.client() as client:
        listed = client.get("/api/v1/automations/list")
    assert listed.status_code == 200, listed.text
    return [item["id"] for item in listed.json()["items"]]


@pytest.fixture
def automations_allowed(admin, preserve):
    preserve("permissions")
    with admin.client() as client:
        current = client.get("/api/v1/users/default/permissions")
        assert current.status_code == 200, current.text
        permissions = current.json()
        permissions["features"]["automations"] = True
        granted = client.post("/api/v1/users/default/permissions", json=permissions)
    assert granted.status_code == 200, granted.text


ROUTES = [
    ("GET", "/api/v1/automations/{id}", None),
    ("POST", "/api/v1/automations/{id}/update", _form(name="taken over", is_active=True)),
    ("POST", "/api/v1/automations/{id}/toggle", None),
    ("POST", "/api/v1/automations/{id}/run", None),
    ("DELETE", "/api/v1/automations/{id}/delete", None),
    ("GET", "/api/v1/automations/{id}/runs", None),
]


def _wait_for_run(owner: Actor, automation_id: str, before_runs: int) -> None:
    """Wait for a started automation run to record its result so no background call leaks out."""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        view = _owner_view(owner, automation_id)
        if view is not None and view["runs"] > before_runs:
            return
        time.sleep(0.2)
    raise AssertionError("the started automation run never recorded a result")


@pytest.mark.parametrize(
    "method, path, body",
    ROUTES,
    ids=[f"{row[0]} {row[1].split('{id}')[1] or '/'}" for row in ROUTES],
)
def test_only_the_owner_and_the_admin_reach_an_automation(
    method, path, body, automations_allowed, admin, make_user, upstream
):
    owner, stranger = make_user(), make_user()

    answered, unchanged = {}, {}
    for role, actor in (("owner", owner), ("stranger", stranger), ("admin", admin)):
        created = _create(owner)
        assert created.status_code == 200, created.text
        automation_id = created.json()["id"]
        before = _owner_view(owner, automation_id)
        with actor.client() as client:
            answered[role] = client.request(
                method, path.format(id=automation_id), json=body
            ).status_code
        if path.endswith("/run") and answered[role] == OK:
            _wait_for_run(owner, automation_id, before["runs"])
        unchanged[role] = _owner_view(owner, automation_id) == before

    assert answered == {"owner": OK, "stranger": NOT_FOUND, "admin": OK}
    assert unchanged["stranger"], "a refused request changed the automation"


def _folder_of(actor: Actor) -> str:
    with actor.client() as client:
        created = client.post("/api/v1/folders/", json={"name": f"folder {uuid.uuid4().hex[:8]}"})
    assert created.status_code == 200, created.text
    return created.json()["id"]


def test_an_automation_cannot_be_created_in_another_users_folder(automations_allowed, make_user):
    account, other = make_user(), make_user()

    refused = _create(account, folder_id=_folder_of(other))

    assert refused.status_code == NOT_FOUND, refused.text
    assert _automation_ids(account) == []


def test_an_automation_cannot_be_moved_into_another_users_folder(automations_allowed, make_user):
    account, other = make_user(), make_user()
    created = _create(account)
    assert created.status_code == OK, created.text
    automation_id = created.json()["id"]
    before = _owner_view(account, automation_id)

    with account.client() as client:
        refused = client.post(
            f"/api/v1/automations/{automation_id}/update",
            json=_form(folder_id=_folder_of(other)),
        )

    assert refused.status_code == NOT_FOUND, refused.text
    assert _owner_view(account, automation_id) == before


def test_an_automation_is_filed_into_the_users_own_folder(automations_allowed, make_user):
    account = make_user()
    folder_id = _folder_of(account)

    created = _create(account, folder_id=folder_id)

    assert created.status_code == OK, created.text
    assert created.json()["folder_id"] == folder_id


@pytest.fixture
def channels_on(admin, preserve):
    preserve("admin_config")
    with admin.client() as client:
        current = client.get("/api/v1/auths/admin/config")
        assert current.status_code == 200, current.text
        client.post(
            "/api/v1/auths/admin/config", json={**current.json(), "ENABLE_CHANNELS": True}
        ).raise_for_status()


def _channel_for(admin: Actor, account: Actor, permissions: tuple[str, ...]) -> str:
    grants = [
        {"principal_type": "user", "principal_id": account.id, "permission": permission}
        for permission in permissions
    ]
    with admin.client() as client:
        created = client.post(
            "/api/v1/channels/create",
            json={"name": f"room-{uuid.uuid4().hex[:8]}", "access_grants": grants},
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _posting_to(channel_id: str) -> dict:
    target = {"type": "channel", "channel_id": channel_id}
    return _form(data=automations.data("summarise the day", rrule=DAILY, target=target))


@pytest.mark.parametrize("permissions", [(), ("read",)], ids=["no grant", "read grant"])
def test_an_automation_cannot_post_into_a_channel_the_user_cannot_write(
    permissions, automations_allowed, channels_on, admin, make_user
):
    account = make_user()
    channel_id = _channel_for(admin, account, permissions)
    existing = _create(account)
    assert existing.status_code == OK, existing.text
    automation_id = existing.json()["id"]
    before = _owner_view(account, automation_id)

    with account.client() as client:
        created = client.post("/api/v1/automations/create", json=_posting_to(channel_id))
        updated = client.post(
            f"/api/v1/automations/{automation_id}/update", json=_posting_to(channel_id)
        )

    assert (created.status_code, updated.status_code) == (REFUSED, REFUSED)
    assert _automation_ids(account) == [automation_id]
    assert _owner_view(account, automation_id) == before


def test_an_automation_posts_into_a_channel_the_user_may_write(
    automations_allowed, channels_on, admin, make_user
):
    account = make_user()
    channel_id = _channel_for(admin, account, ("read", "write"))

    with account.client() as client:
        created = client.post("/api/v1/automations/create", json=_posting_to(channel_id))

    assert created.status_code == OK, created.text
    assert automations.action_of(created.json())["target"]["channel_id"] == channel_id


def _wait_for_runs(actor: Actor, automation_id: str, count: int) -> list[dict]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        runs = _runs_of(actor, automation_id)
        if len(runs) >= count and all(run["status"] for run in runs):
            return runs
        time.sleep(0.2)
    raise AssertionError(f"automation {automation_id} never recorded {count} run(s)")


def _runs_of(actor: Actor, automation_id: str) -> list[dict]:
    with actor.client() as client:
        listed = client.get(f"/api/v1/automations/{automation_id}/runs")
    assert listed.status_code == OK, listed.text
    return listed.json()


def _read(actor: Actor, automation_id: str) -> dict:
    with actor.client() as client:
        found = client.get(f"/api/v1/automations/{automation_id}")
    assert found.status_code == OK, found.text
    return found.json()


def _next_run_once_set(actor: Actor, automation_id: str) -> int:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        next_run_at = _read(actor, automation_id)["next_run_at"]
        if next_run_at:
            return next_run_at
        time.sleep(0.2)
    raise AssertionError("the run never scheduled the automation's next run")


def _model_asked(upstream, prompt: str) -> int:
    return len([body for body in upstream.chat_requests() if reply.answering(prompt)(body)])


def _share_for_writing(admin: Actor, automation_id: str, writer: Actor) -> None:
    # the share dialog grants a writer read and write
    grants = [
        {"principal_type": "user", "principal_id": writer.id, "permission": permission}
        for permission in ("read", "write")
    ]
    with admin.client() as client:
        shared = client.post(
            f"/api/v1/automations/{automation_id}/access/update", json={"access_grants": grants}
        )
    assert shared.status_code == OK, shared.text


def _set_archived(admin: Actor, account: Actor, archived: bool) -> None:
    with admin.client() as client:
        answered = client.post(f"/api/v1/users/{account.id}/{'archive' if archived else 'restore'}")
    assert answered.status_code == OK, answered.text
    assert bool(answered.json()["archived_at"]) is archived, answered.text


@pytest.fixture
def webhooks_on(admin, preserve):
    preserve("admin_config")
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        assert current.status_code == OK, current.text
        saved = client.post(
            ADMIN_CONFIG,
            json={**current.json(), "ENABLE_AUTOMATIONS": True, "ENABLE_AUTOMATION_WEBHOOKS": True},
        )
    assert saved.status_code == OK, saved.text


def test_an_archived_owners_automations_stop_for_the_scheduler_webhooks_and_collaborators(
    automations_allowed, webhooks_on, admin, make_user, upstream
):
    """Regression test for #36243, fixed by #36256."""
    owner, writer = make_user(), make_user()
    prompt = f"archive gate check {uuid.uuid4().hex[:8]}"
    responses = {
        "hooked": _create(
            owner, is_active=True, data=automations.data(prompt, hook=automations.webhook())
        ),
        "paused": _create(owner, data=automations.data(prompt)),
        "scheduled": _create(
            owner,
            is_active=True,
            data=automations.data(action=automations.code_action(RESCHEDULE_SOON)),
        ),
    }
    for kind, created in responses.items():
        assert created.status_code == OK, f"creating the {kind} automation: {created.text}"
    created_by_kind = {kind: response.json() for kind, response in responses.items()}
    hooked, paused, scheduled = created_by_kind.values()
    for shared in (hooked, paused):
        _share_for_writing(admin, shared["id"], writer)
    token = automations.webhook_of(hooked)["token"]
    hook_path = f"/api/v1/automations/hooks/{hooked['id']}/{token}"
    upstream.queue(reply.text("Restored run ok.", match=reply.answering(prompt)))

    try:
        # the owner's own run asks for the next one in a moment, so the scheduler takes it on
        with owner.client() as client:
            started = client.post(f"/api/v1/automations/{scheduled['id']}/run")
        assert started.status_code == OK, started.text
        assert _wait_for_runs(owner, scheduled["id"], 1)[0]["status"] == "success"
        due_at = _next_run_once_set(owner, scheduled["id"])

        _set_archived(admin, owner, True)
        with writer.client() as client:
            answered = {
                "writer run": client.post(f"/api/v1/automations/{hooked['id']}/run"),
                "writer toggle": client.post(f"/api/v1/automations/{paused['id']}/toggle"),
                "writer resume": client.post(
                    f"/api/v1/automations/{paused['id']}/update",
                    json=_form(name=paused["name"], is_active=True, data=paused["data"]),
                ),
            }
        with admin.client() as client:
            answered["admin run"] = client.post(f"/api/v1/automations/{hooked['id']}/run")
            answered["admin toggle"] = client.post(f"/api/v1/automations/{paused['id']}/toggle")
        with httpx.Client(base_url=admin.base_url, timeout=60.0) as client:
            answered["webhook call"] = client.post(hook_path, json={})
        statuses = {action: response.status_code for action, response in answered.items()}
        # Either refusal counts: the write check (#36282) can answer before #36256.
        refused = {action: status in (REFUSED, NOT_FOUND) for action, status in statuses.items()}
        assert all(refused.values()) and statuses["webhook call"] == NOT_FOUND, (
            f"an archived owner's automations could still be started or resumed: {statuses}"
        )
        with writer.client() as client:
            resumed_by_model = run_tool(
                client,
                upstream,
                "manage_automation",
                {"method": "update", "id": paused["id"], "automation": {"is_active": True}},
            )
        assert "error" in json.loads(resumed_by_model), (
            f"the writer's model resumed an archived owner's automation: {resumed_by_model}"
        )

        # one full scheduler poll after the next run fell due
        while time.time_ns() < due_at + SCHEDULER_POLL_NS:
            time.sleep(0.5)
        ran_while_archived = {
            kind: len(_runs_of(admin, automation["id"]))
            for kind, automation in created_by_kind.items()
        }
        assert ran_while_archived == {"hooked": 0, "paused": 0, "scheduled": 1}, (
            f"an archived owner's automations recorded runs: {ran_while_archived}"
        )
        assert _read(admin, paused["id"])["is_active"] is False, "the paused automation was resumed"
        asked = _model_asked(upstream, prompt)
        assert asked == 0, f"an archived owner's automation asked the model ({asked} call(s))"

        # Nearby: once restored, the scheduler, the webhook and the writer reach them again.
        _set_archived(admin, owner, False)
        assert _wait_for_runs(admin, scheduled["id"], 2)[0]["status"] == "success"
        with httpx.Client(base_url=admin.base_url, timeout=60.0) as client:
            called = client.post(hook_path, json={})
        assert called.status_code == 202, called.text
        assert _wait_for_runs(admin, hooked["id"], 1)[0]["status"] == "success"
        assert _model_asked(upstream, prompt) == 1
        with writer.client() as client:
            resumed = client.post(f"/api/v1/automations/{paused['id']}/toggle")
        assert resumed.status_code == OK and resumed.json()["is_active"] is True, resumed.text
    finally:
        with admin.client() as client:
            for automation in (hooked, paused, scheduled):
                client.delete(f"/api/v1/automations/{automation['id']}/delete")
