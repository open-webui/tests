"""Journey: an automation is out of a stranger's reach, and it only files where the owner may write.

Since e72b31f01 an automation can be shared, and the admin reaches every automation. A stranger
without a grant gets 404 on every per-item route: their read, update, toggle, run, delete or run
history of someone else's automation is refused, and the owner still sees the same name,
schedule, state and runs afterwards. The admin's same requests answer 200. Saving an automation
into another user's folder answers 404 and saving it to post into a channel the user may only
read, or not even see, answers 403; the automation is then neither created nor moved.

Discriminates: in a backend copy, reducing `check_automation_access` to a None check turned the
stranger rows red (200, and the update, toggle and delete changed the owner's automation), and
dropping the write check from `check_automation_channel_access` turns the read-only channel rows
red (200). Dropping `not user.archived_at` from `is_verified_user` (`f5909e2cf`) turns the
archived-owner automation test red (the run succeeds and invokes the model).
"""

from __future__ import annotations

import time
import uuid

import httpx
import pytest

from harness import automations
from harness import upstream as reply
from harness.actors import Actor

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

OK, NOT_FOUND, REFUSED = 200, 404, 403
DAILY = "RRULE:FREQ=DAILY"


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
        with actor.client() as client:
            resp = client.get(f"/api/v1/automations/{automation_id}/runs")
        assert resp.status_code == OK, resp.text
        runs = resp.json()
        if len(runs) >= count:
            return runs
        time.sleep(0.2)
    raise AssertionError(f"automation {automation_id} never recorded {count} run(s)")


def test_an_archived_owners_automation_records_an_error_and_does_not_call_the_model(
    automations_allowed, admin, make_user, upstream
):
    owner = make_user()
    prompt = f"archive gate check {uuid.uuid4().hex[:8]}"
    created = _create(owner, data=automations.data(prompt, rrule=DAILY))
    assert created.status_code == OK, created.text
    automation_id = created.json()["id"]
    upstream.queue(reply.text("Restored run ok.", match=reply.answering(prompt)))

    try:
        with admin.client() as client:
            archived = client.post(f"/api/v1/users/{owner.id}/archive")
            assert archived.status_code == OK and archived.json()["archived_at"], archived.text
            started = client.post(f"/api/v1/automations/{automation_id}/run")
            assert started.status_code == OK, started.text

        runs = _wait_for_runs(admin, automation_id, 1)
        assert runs[0]["status"] == "error", (
            f"an archived owner's automation did not record an error: {runs[0]}"
        )
        assert "Owner no longer permitted to run automations" in (runs[0].get("error") or ""), (
            f"unexpected error for an archived owner's automation: {runs[0]}"
        )
        sent = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
        assert sent == [], (
            f"an archived owner's automation still invoked the model provider ({len(sent)} call(s))"
        )

        # Nearby: restoring the owner allows the same automation to run normally.
        with admin.client() as client:
            restored = client.post(f"/api/v1/users/{owner.id}/restore")
            assert restored.status_code == OK and restored.json()["archived_at"] is None, (
                restored.text
            )
            retried = client.post(f"/api/v1/automations/{automation_id}/run")
            assert retried.status_code == OK, retried.text

        runs_after = _wait_for_runs(admin, automation_id, 2)
        assert runs_after[0]["status"] == "success", (
            f"restored owner's automation did not succeed: {runs_after[0]}"
        )
        sent_after = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
        assert len(sent_after) == 1
    finally:
        with admin.client() as client:
            client.delete(f"/api/v1/automations/{automation_id}/delete")
