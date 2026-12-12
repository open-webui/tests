"""Regression: deleting someone else's chat must not cancel its reply.

open-webui 0.11.0 fix `4f93c3e36` (#27006): `DELETE /api/v1/chats/{id}` cancelled the chat's
in-flight tasks as its very first statement, before checking that the caller was an admin,
held `chat.delete` and owned the chat. Anyone who knew a chat id could cut off another user's
streaming reply; the delete itself was refused afterwards. The fix authorizes first.

Twin of unit/security/test_chat_delete_task_cancellation.py.

Discriminates: passes on dev bbfa876af; with the task cancellation moved back in front of the
authorization the refused deletes still cut the reply short.

Regression open-webui/open-webui#35056: deleting a folder with its chats, or all chats, left the
chats' replies streaming, while deleting one chat stops them. Red on dev 893584700 for the folder
and all-chats cases until the fix merges; the one-chat case passes there.

Regression open-webui/open-webui#36245: archiving a user or setting them back to pending left
their streaming reply running, while deleting them stops it. The reply now stops at once, stays
stopped once the admin gives the access back, and a role change between user and admin or
archiving someone else leaves it running. The lockout test is red on dev 812bb3864 (the run is
still listed after the lockout) until the fix merges; the role change test passes there.
"""

from __future__ import annotations

import dataclasses
import threading
import time
import uuid

import httpx
import pytest

from harness import upstream as reply
from harness.actors import admin_of, give_access_back, lock_out, sign_in
from harness.backends import wait_until
from harness.chat import ask, send_message, wait_for_reply
from harness.inflight import LAST_PIECE, SLOW_PIECES, start_slow_reply, wait_until_streaming
from harness.socket_client import connected

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]


def _assert_finished_in_full(client, turn, what: str) -> None:
    message = wait_for_reply(client, turn, timeout=20)
    assert LAST_PIECE in message["content"], (
        f"{what} cut the chat's streaming reply short (#27006): {message['content']!r}"
    )


def test_a_strangers_delete_leaves_the_reply_running(admin, make_user, upstream):
    with admin.client() as owner_client, make_user().client() as stranger:
        turn = start_slow_reply(owner_client, upstream)

        refused = stranger.delete(f"/api/v1/chats/{turn.chat_id}")
        assert refused.status_code == 404, refused.text

        _assert_finished_in_full(owner_client, turn, "a stranger's refused delete")
        assert owner_client.get(f"/api/v1/chats/{turn.chat_id}").status_code == 200


def test_a_delete_without_the_delete_permission_leaves_the_reply_running(
    admin, make_user, upstream, preserve
):
    preserve("permissions")
    with admin.client() as admin_client:
        permissions = admin_client.get("/api/v1/users/default/permissions").json()
        permissions["chat"]["delete"] = False
        admin_client.post("/api/v1/users/default/permissions", json=permissions).raise_for_status()

    with make_user().client() as owner_client:
        turn = start_slow_reply(owner_client, upstream)

        refused = owner_client.delete(f"/api/v1/chats/{turn.chat_id}")
        assert refused.status_code == 401, refused.text

        _assert_finished_in_full(owner_client, turn, "a delete refused for lack of chat.delete")


def test_a_strangers_archive_leaves_the_reply_running(admin, make_user, upstream):
    with admin.client() as owner_client, make_user().client() as stranger:
        turn = start_slow_reply(owner_client, upstream)

        refused = stranger.post(f"/api/v1/chats/{turn.chat_id}/archive")
        assert refused.status_code == 401, refused.text

        _assert_finished_in_full(owner_client, turn, "a stranger's refused archive")


def test_a_bulk_delete_only_removes_the_callers_chats(make_user, upstream):
    owner, caller = make_user(), make_user()
    with owner.client() as owner_client, caller.client() as caller_client:
        owner_turn, _ = ask(owner_client, "keep me")
        caller_turn, _ = ask(caller_client, "delete me")

        assert caller_client.delete("/api/v1/chats/").json() is True

        assert caller_client.get(f"/api/v1/chats/{caller_turn.chat_id}").status_code != 200
        assert owner_client.get(f"/api/v1/chats/{owner_turn.chat_id}").status_code == 200


def delete_the_chat(client, chat_id: str):
    return client.delete(f"/api/v1/chats/{chat_id}")


def delete_its_folder(client, chat_id: str):
    created = client.post("/api/v1/folders/", json={"name": f"Folder {uuid.uuid4().hex[:6]}"})
    assert created.status_code == 200, created.text
    folder_id = created.json()["id"]
    moved = client.post(f"/api/v1/chats/{chat_id}/folder", json={"folder_id": folder_id})
    assert moved.status_code == 200, moved.text
    return client.delete(f"/api/v1/folders/{folder_id}", params={"delete_contents": True})


def delete_all_chats(client, chat_id: str):
    return client.delete("/api/v1/chats/")


OWNER_DELETIONS = pytest.mark.parametrize(
    "delete",
    [delete_the_chat, delete_its_folder, delete_all_chats],
    ids=["the chat", "its folder with its chats", "all chats"],
)


@OWNER_DELETIONS
def test_the_owners_delete_still_stops_their_reply(delete, admin, make_user, upstream):
    """The folder and all-chats cases are open-webui/open-webui#35056."""
    with make_user().client() as owner_client, admin.client() as admin_client:
        # streams for six seconds, so a reply left running is still listed after the delete
        turn = start_slow_reply(owner_client, upstream, chunk_delay=0.3)
        running = owner_client.get(f"/api/v1/chats/{turn.chat_id}/runs").json()["run_ids"]
        assert running, "the slow reply has no task to stop"

        deleted = delete(owner_client, turn.chat_id)
        assert deleted.status_code == 200 and deleted.json() is True, deleted.text
        assert owner_client.get(f"/api/v1/chats/{turn.chat_id}").status_code != 200

        still_running = set(admin_client.get("/api/v1/runs").json()["runs"]) & set(running)
        assert not still_running, (
            f"the deleted chat's reply kept running: tasks {sorted(still_running)} still listed"
        )


def test_deleting_a_user_stops_their_reply(admin, make_user, upstream):
    """Regression open-webui/open-webui#35060: deleting a user left their reply running."""
    owner = make_user()
    with owner.client() as owner_client, admin.client() as admin_client:
        # streams for six seconds, so a reply left running is still listed after the delete
        turn = start_slow_reply(owner_client, upstream, chunk_delay=0.3)
        running = owner_client.get(f"/api/v1/chats/{turn.chat_id}/runs").json()["run_ids"]
        assert running, "the slow reply has no task to stop"

        deleted = admin_client.delete(f"/api/v1/users/{owner.id}")
        assert deleted.status_code == 200 and deleted.json() is True, deleted.text
        assert admin_client.get(f"/api/v1/chats/{turn.chat_id}").status_code != 200

        still_running = set(admin_client.get("/api/v1/runs").json()["runs"]) & set(running)
        assert not still_running, (
            f"the deleted user's reply kept running: tasks {sorted(still_running)} still listed"
        )


def held_reply(upstream, prompt: str, resume: threading.Event) -> None:
    """A reply that streams its first pieces and then waits for `resume` before the rest."""
    upstream.queue(
        reply.text(SLOW_PIECES, hold=resume, hold_after=3, match=reply.answering(prompt))
    )


def listed_runs(admin_client) -> set[str]:
    return set(admin_client.get("/api/v1/runs").json()["runs"])


@pytest.mark.parametrize("how", ["archived", "pending"])
def test_locking_a_user_out_stops_their_streaming_reply_for_good(
    how, instance, admin, make_user, upstream
):
    """Regression test for #36245: archiving a user or setting them to pending stops their reply,
    and giving the access back does not start it again."""
    owner = make_user()
    prompt = f"tell me a long story {uuid.uuid4().hex[:8]}"
    resume = threading.Event()
    held_reply(upstream, prompt, resume)
    try:
        with owner.client() as owner_client, admin.client() as admin_client:
            with connected(owner) as tab:
                turn = send_message(owner_client, prompt)
                wait_until_streaming(tab, turn.chat_id)
            running = set(owner_client.get(f"/api/v1/chats/{turn.chat_id}/runs").json()["run_ids"])
            assert running, "the streaming reply has no run to stop"

            lock_out(admin_client, owner, how)
            stopped = wait_until(lambda: not listed_runs(admin_client) & running, timeout=10)
            assert stopped, (
                f"the {how} user's reply kept running: runs "
                f"{sorted(listed_runs(admin_client) & running)} still listed (#36245)"
            )
            resume.set()
            kept = wait_for_reply(admin_client, turn, timeout=20)["content"]
            assert LAST_PIECE not in kept, f"the {how} user's reply ran to its end: {kept!r}"

            give_access_back(admin_client, owner, how)
    finally:
        resume.set()

    owner = dataclasses.replace(owner, token=sign_in(instance, owner.email, owner.password))
    with owner.client() as owner_client:
        time.sleep(1.0)  # a reply started again would write within this time
        stored = wait_for_reply(owner_client, turn, timeout=5)
        assert stored["content"] == kept, (
            f"the reply grew after the access came back: {kept!r} became {stored['content']!r}"
        )
        runs = owner_client.get(f"/api/v1/chats/{turn.chat_id}/runs").json()["run_ids"]
        assert runs == [], f"the reply runs again after the access came back: {runs}"
        listed = owner_client.get("/api/v1/chats/list").json()
        [entry] = [chat for chat in listed if chat["id"] == turn.chat_id]
        assert not entry.get("active"), f"the chat is still marked as running: {entry}"
    asked = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
    assert len(asked) == 1, f"the model was asked {len(asked)} times for the stopped reply"


def promote_to_admin(admin_client, owner, bystander):
    return admin_client.post(f"/api/v1/users/{owner.id}/update", json={"role": "admin"})


def demote_to_user(admin_client, owner, bystander):
    return admin_client.post(f"/api/v1/users/{owner.id}/update", json={"role": "user"})


def archive_someone_else(admin_client, owner, bystander):
    return admin_client.post(f"/api/v1/users/{bystander.id}/archive")


@pytest.mark.parametrize(
    ("starts_as", "change"),
    [("user", promote_to_admin), ("admin", demote_to_user), ("user", archive_someone_else)],
    ids=["user made admin", "admin made user", "someone else archived"],
)
def test_a_role_change_or_archiving_someone_else_leaves_the_reply_running(
    starts_as, change, admin, make_user, upstream
):
    """Regression test for #36245: only a lockout of the reply's own user stops it."""
    owner, bystander = make_user(role=starts_as), make_user()
    prompt = f"tell me a long story {uuid.uuid4().hex[:8]}"
    resume = threading.Event()
    held_reply(upstream, prompt, resume)
    try:
        with owner.client() as owner_client, admin.client() as admin_client:
            with connected(owner) as tab:
                turn = send_message(owner_client, prompt)
                wait_until_streaming(tab, turn.chat_id)
            running = set(owner_client.get(f"/api/v1/chats/{turn.chat_id}/runs").json()["run_ids"])
            assert running, "the streaming reply has no run"

            changed = change(admin_client, owner, bystander)
            assert changed.status_code == 200, changed.text
            time.sleep(2.0)  # a lockout stops the reply well within this time
            assert running <= listed_runs(admin_client), (
                f"{change.__name__} stopped the reply: runs {sorted(running)} no longer listed"
            )
            resume.set()
            finished = wait_for_reply(admin_client, turn, timeout=20)["content"]
    finally:
        resume.set()

    assert LAST_PIECE in finished, f"{change.__name__} cut the reply short: {finished!r}"


SCIM_TOKEN = "scim-provisioning-token"


def test_deprovisioning_a_user_over_scim_stops_their_reply(instance_with):
    """Regression open-webui/open-webui#35060: a SCIM delete left the user's reply running."""
    launched = instance_with(
        {"ENABLE_SCIM": "true", "SCIM_TOKEN": SCIM_TOKEN, "SCIM_AUTH_PROVIDER": "oidc"}
    )
    scim_headers = {"Authorization": f"Bearer {SCIM_TOKEN}"}
    email = f"sso-{uuid.uuid4().hex[:8]}@example.com"
    provisioned = httpx.post(
        f"{launched.base_url}/api/v1/scim/v2/Users",
        headers=scim_headers,
        json={
            "userName": email,
            "displayName": "SSO User",
            "emails": [{"value": email, "primary": True}],
        },
        timeout=60.0,
    )
    assert provisioned.status_code == 201, provisioned.text
    account_id = provisioned.json()["id"]
    with admin_of(launched).client() as admin_client:
        password_set = admin_client.post(
            f"/api/v1/users/{account_id}/update", json={"password": "userpassword123"}
        )
        assert password_set.status_code == 200, password_set.text
        token = sign_in(launched, email, "userpassword123")
        with launched.client(token) as owner_client:
            turn = start_slow_reply(owner_client, launched.upstream, chunk_delay=0.3)
            running = owner_client.get(f"/api/v1/chats/{turn.chat_id}/runs").json()["run_ids"]
            assert running, "the slow reply has no task to stop"

        deprovisioned = httpx.delete(
            f"{launched.base_url}/api/v1/scim/v2/Users/{account_id}",
            headers=scim_headers,
            timeout=60.0,
        )
        assert deprovisioned.status_code == 204, deprovisioned.text
        assert admin_client.get(f"/api/v1/chats/{turn.chat_id}").status_code != 200

        still_running = set(admin_client.get("/api/v1/runs").json()["runs"]) & set(running)
        assert not still_running, (
            f"the removed user's reply kept running: tasks {sorted(still_running)} still listed"
        )


def test_an_admin_can_delete_another_users_chat(admin, make_user, upstream):
    with make_user().client() as owner_client, admin.client() as admin_client:
        turn, _ = ask(owner_client, "hello")

        deleted = admin_client.delete(f"/api/v1/chats/{turn.chat_id}")

        assert deleted.status_code == 200 and deleted.json() is True, deleted.text
        assert owner_client.get(f"/api/v1/chats/{turn.chat_id}").status_code != 200


def test_deleting_a_missing_chat_is_not_found(make_user):
    with make_user().client() as client:
        assert client.delete("/api/v1/chats/no-such-chat").status_code == 404
