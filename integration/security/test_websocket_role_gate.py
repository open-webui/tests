"""Regression: a deactivated account kept its live WebSocket access.

open-webui 0.11.0 fix `f517cc717` (PR #27537): the Socket.IO handlers (`connect`, `user-join`,
`join-channels`, `note:join`) and the terminal WebSocket each authenticated a raw token as
decode, revocation check and user lookup, without the role check `get_verified_user` applies on
every HTTP route. An account moved to `pending` got 401 over HTTP while its unexpired token still
opened a socket session, its channel and note rooms and a terminal. The fix resolves every
WebSocket token through `get_verified_user_by_token`, which applies the HTTP role set.

Each case runs twice, for a `pending` account and, as the positive control, a verified one. The
socket is opened without a token wherever a handler checks the token itself, so a failure names
that handler and not the handshake. Since 24e30d1cb a handler may drop a refused socket, or fail
on a deleted account's token, where it used to answer nothing; either counts as refused. Since
553b18a34 a note's edit reaches its followers inside the shared `events` message as `note:updated`,
before that as an `events:note` message of its own; the note case reads both through the
harness.

Issue #36276 (fix not yet merged): a socket opened without a token that joined channel or note
rooms through `join-channels` or `note:join` with an account's token was never signed in, so
archiving that account left it open and it kept getting channel messages, typing and note edits.
A socket signed in as one account could also join another account's rooms with that account's
token. The fix signs the socket in with the token these events carry, as `user-join` does, so
archiving closes it and a token of a second account drops the socket.

Since v0.14.2 (32476a1ca2 onward) a browser's socket signs in with its access cookie instead of
a token the page sends, but only when the handshake comes from the instance's own page. A handshake
from a page on another site, or one that names no page, gets a socket signed in as nobody, though
the browser sends the cookie along.

Twin of unit/security/test_websocket_role_gate.py.

Discriminates: passes on dev bbfa876af, fails with the role check removed from
`get_verified_user_by_token` (every pending case is admitted: the terminal gets past
authentication, `user-join` acks the account, the note and channel events arrive and the
handshake session serves the note's document); bypassing the check in one socket handler alone
fails only that handler's test. The #36276 tests fail on dev 812bb3864 (the archived account's
socket stays open and gets the updates, the signed-in socket gets the other account's updates)
and pass with the fix applied. On dev 0ef83a7345, in a backend copy, a same-site check that
always passes signs the other site's and the page-less handshakes in.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Iterator

import httpx
import pytest
import socketio
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from harness.channel_quotes import enable_channels, group_channel, post_message
from harness.mfa import new_address
from harness.socket_client import connected, note_edits, on_live

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

VERIFIED_ROLES = ("user", "admin")
VERIFIED_ONLY_ROUTE = "/api/v1/chats/"
TERMINAL_URL = "/api/v1/machines/no-such-server/api/terminals/session-1"
REFUSED = (4001, "Invalid token")
# Past authentication, stopped at the server lookup because none is configured.
PAST_AUTHENTICATION = (4004, "Machine not found")
ARRIVAL_TIMEOUT = 15.0
QUIET_PERIOD = 2.0


def _set_role(admin, account, role: str) -> None:
    with admin.client() as client:
        updated = client.post(f"/api/v1/users/{account.id}/update", json={"role": role})
    assert updated.status_code == 200, f"setting role {role!r} failed: {updated.text}"


def _create_note(owner) -> str:
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={"title": "private note", "data": {"content": {"md": "only mine"}}},
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _terminal_close(instance, first_message: dict) -> tuple[int, str]:
    url = instance.base_url.replace("http", "ws", 1) + TERMINAL_URL
    with connect(url, open_timeout=30) as terminal:
        terminal.send(json.dumps(first_message))
        with pytest.raises(ConnectionClosed) as closed:
            terminal.recv(timeout=30)
    return closed.value.rcvd.code, closed.value.rcvd.reason


@contextmanager
def _socket(
    instance, token: str | None = None, listen: tuple[str, ...] = ()
) -> Iterator[tuple[socketio.Client, dict[str, threading.Event]]]:
    """A Socket.IO connection like a browser tab's, flagging each `listen` event on arrival."""
    client = socketio.Client(reconnection=False)
    arrived = {event: threading.Event() for event in listen}
    for event, flag in arrived.items():
        client.on(event, lambda *_, flag=flag: flag.set())
    client.connect(
        instance.base_url,
        socketio_path="/ws/socket.io",
        transports=["websocket"],
        auth={"token": token} if token else None,
        wait_timeout=30,
    )
    try:
        yield client, arrived
    finally:
        client.disconnect()


def _answer(client: socketio.Client, event: str, data: dict, expected: bool):
    """The handler's answer; None once it drops a refused socket or fails on it (24e30d1cb)."""
    try:
        return client.call(event, data, timeout=30 if expected else ARRIVAL_TIMEOUT)
    except socketio.exceptions.TimeoutError:
        return None


def _arrives(flag: threading.Event, expected: bool) -> bool:
    # A refused account is given a bounded quiet period, an admitted one the full timeout.
    return flag.wait(ARRIVAL_TIMEOUT if expected else QUIET_PERIOD)


@pytest.mark.parametrize("role", ["pending", "user"])
def test_the_terminal_websocket_authenticates_only_verified_accounts(
    instance, admin, make_user, role
):
    account = make_user()
    _set_role(admin, account, role)

    closed = _terminal_close(instance, {"type": "auth", "token": account.token})

    expected = PAST_AUTHENTICATION if role in VERIFIED_ROLES else REFUSED
    assert closed == expected, (
        f"a {role} account's token closed the terminal socket with {closed}, expected "
        f"{expected}: a deactivated account still opens terminal sessions (#27537)"
    )


def test_the_terminal_websocket_wants_an_auth_message_first(instance):
    closed = _terminal_close(instance, {"type": "input", "data": "ls"})
    assert closed == (4001, "Expected auth message")


@pytest.mark.parametrize("role", ["pending", "user", "admin"])
def test_user_join_admits_exactly_the_roles_http_admits(instance, admin, make_user, role):
    account = make_user()
    _set_role(admin, account, role)
    verified = role in VERIFIED_ROLES

    with account.client() as client:
        http_status = client.get(VERIFIED_ONLY_ROUTE).status_code
    with _socket(instance) as (client, _):
        joined = client.call("user-join", {"auth": {"token": account.token}}, timeout=30)

    assert http_status == (200 if verified else 401)
    assert joined == ({"id": account.id, "name": account.name} if verified else None), (
        f"user-join answered {joined} for a {role} account that HTTP answers {http_status}: "
        "the socket and the API disagree on who is signed in (#27537)"
    )


@pytest.mark.parametrize("role", ["pending", "user"])
def test_the_handshake_gives_only_a_verified_account_a_session(instance, admin, make_user, role):
    """The collaborative document handlers serve whoever the handshake admitted."""
    owner = make_user()
    note_id = _create_note(owner)
    _set_role(admin, owner, role)
    verified = role in VERIFIED_ROLES

    with _socket(instance, owner.token, listen=("ydoc:document:state",)) as (client, arrived):
        _answer(client, "ydoc:document:join", {"document_id": f"note:{note_id}"}, verified)
        served = _arrives(arrived["ydoc:document:state"], verified)

    assert served == verified, (
        f"a socket opened with a {role} account's token was "
        f"{'served' if served else 'refused'} its note's document (#27537)"
    )


@pytest.mark.parametrize("role", ["pending", "user"])
def test_join_note_joins_only_a_verified_account(instance, admin, make_user, role):
    owner = make_user()
    note_id = _create_note(owner)
    _set_role(admin, owner, role)
    verified = role in VERIFIED_ROLES

    title = f"edited by the admin {uuid.uuid4().hex[:8]}"

    with _socket(instance) as (client, _):
        edit_arrived = note_edits(client, note_id, title)
        client.call("note:join", {"auth": {"token": owner.token}, "note_id": note_id}, timeout=30)
        with admin.client() as admin_client:
            edited = admin_client.post(f"/api/v1/notes/{note_id}/update", json={"title": title})
        assert edited.status_code == 200, edited.text
        received = _arrives(edit_arrived, verified)

    assert received == verified, (
        f"after note:join with a {role} account's token the live edits of its note "
        f"{'arrived' if received else 'did not arrive'} (#27537)"
    )


@pytest.mark.parametrize("role", ["pending", "user"])
def test_join_channels_joins_only_a_verified_account(instance, admin, make_user, preserve, role):
    preserve("admin_config")
    member = make_user()
    with admin.client() as admin_client:
        config = admin_client.get("/api/v1/auths/admin/config").json()
        admin_client.post(
            "/api/v1/auths/admin/config", json={**config, "ENABLE_CHANNELS": True}
        ).raise_for_status()
        channel = admin_client.post(
            "/api/v1/channels/create",
            json={"name": f"gate-{uuid.uuid4().hex[:8]}", "type": "group", "user_ids": [member.id]},
        )
    assert channel.status_code == 200, channel.text
    channel_id = channel.json()["id"]
    _set_role(admin, member, role)
    verified = role in VERIFIED_ROLES

    with _socket(instance, listen=("events:channel",)) as (client, arrived):
        client.call("join-channels", {"auth": {"token": member.token}}, timeout=30)
        with admin.client() as admin_client:
            posted = admin_client.post(
                f"/api/v1/channels/{channel_id}/messages/post",
                json={"content": "hello members"},
            )
        assert posted.status_code == 200, posted.text
        received = _arrives(arrived["events:channel"], verified)

    assert received == verified, (
        f"after join-channels with a {role} account's token its channel's messages "
        f"{'arrived' if received else 'did not arrive'} (#27537)"
    )


@pytest.mark.parametrize("credential", ["deleted account", "forged signature", "not a token"])
def test_a_token_of_no_live_account_opens_nothing(instance, admin, make_user, credential):
    account = make_user()
    token = account.token
    if credential == "deleted account":
        with admin.client() as client:
            client.delete(f"/api/v1/users/{account.id}").raise_for_status()
    elif credential == "forged signature":
        token = token.rsplit(".", 1)[0] + ".forged-signature"
    else:
        token = "not-a-jwt"

    with _socket(instance) as (client, _):
        joined = _answer(client, "user-join", {"auth": {"token": token}}, expected=False)

    assert joined is None
    assert _terminal_close(instance, {"type": "auth", "token": token}) == REFUSED


def _archive(admin, account) -> None:
    with admin.client() as client:
        archived = client.post(f"/api/v1/users/{account.id}/archive")
    assert archived.status_code == 200, archived.text


def _live_updates(client: socketio.Client) -> list[str]:
    """Every channel message, typing update and note edit the socket receives, by kind."""
    arrived: list[str] = []
    client.on("events:channel", lambda payload: arrived.append(payload["data"]["type"]))
    on_live(client, "note:updated", lambda _note: arrived.append("note edit"))
    return arrived


def _closed_flag(client: socketio.Client) -> threading.Event:
    closed = threading.Event()
    client.on("disconnect", lambda *_: closed.set())
    return closed


def _join(client: socketio.Client, closed: threading.Event, event: str, data: dict) -> None:
    """Send a join and wait until the server answers it or drops the socket."""
    settled = threading.Event()
    client.emit(event, data, callback=lambda *_: settled.set())
    deadline = time.monotonic() + ARRIVAL_TIMEOUT
    while not (settled.is_set() or closed.is_set()):
        assert time.monotonic() < deadline, f"{event} got no answer within {ARRIVAL_TIMEOUT}s"
        settled.wait(0.05)


def _join_with_token(client, closed, join_event: str, account, note_id: str) -> None:
    _join(client, closed, join_event, {"auth": {"token": account.token}, "note_id": note_id})


def _send_live_updates(admin, admins_tab, channel_id: str, note_id: str, *, post: bool) -> None:
    """Typing and a note edit, then a posted message last: posting re-checks the channel room."""
    admins_tab.call(
        "events:channel",
        {"channel_id": channel_id, "data": {"type": "typing", "data": {"typing": True}}},
    )
    with admin.client() as client:
        title = f"edited by the admin {uuid.uuid4().hex[:8]}"
        edited = client.post(f"/api/v1/notes/{note_id}/update", json={"title": title})
        assert edited.status_code == 200, edited.text
    if post:
        post_message(admin, channel_id, f"news {uuid.uuid4().hex[:6]}")


def _wait_for_kinds(arrived: list[str], kinds: set[str], who: str, since: int = 0) -> None:
    deadline = time.monotonic() + ARRIVAL_TIMEOUT
    while not kinds <= set(arrived[since:]):
        assert time.monotonic() < deadline, (
            f"{who} got only {arrived[since:]}, expected {sorted(kinds)}"
        )
        time.sleep(0.05)


@pytest.mark.parametrize("join_event", ["join-channels", "note:join"])
def test_archiving_an_account_closes_a_socket_that_joined_only_with_its_token(
    instance, admin, make_user, preserve, join_event
):
    """Regression test for #36276."""
    preserve("admin_config")
    enable_channels(admin)
    member = make_user()
    note_id = _create_note(member)
    channel_id = group_channel(admin, member)
    expected_before = {"typing"} if join_event == "join-channels" else {"note edit"}

    with connected(admin) as admins_tab, _socket(instance) as (client, _):
        admins_tab.call("note:join", {"auth": {"token": admin.token}, "note_id": note_id})
        to_admin = _live_updates(admins_tab.client)
        to_member = _live_updates(client)
        closed = _closed_flag(client)
        _join_with_token(client, closed, join_event, member, note_id)

        # No message yet: posting one drops a socket that never signed in, hiding the bug.
        _send_live_updates(admin, admins_tab, channel_id, note_id, post=False)
        _wait_for_kinds(to_member, expected_before, f"the socket joined through {join_event}")
        assert not closed.is_set(), (
            f"the socket joined through {join_event} closed before the archive"
        )

        _archive(admin, member)
        closed_by_archive = closed.wait(ARRIVAL_TIMEOUT)
        after_archive = len(to_member)
        sent_from = len(to_admin)
        _send_live_updates(admin, admins_tab, channel_id, note_id, post=True)
        _wait_for_kinds(to_admin, {"typing", "note edit", "message"}, "the admin", sent_from)
        # Bounded quiet period: the updates reached the admin, nothing more is on its way.
        time.sleep(QUIET_PERIOD)
        leaked = to_member[after_archive:]

    assert closed_by_archive and not leaked, (
        f"after the admin archived the account, the socket that joined through {join_event} "
        f"with its token was {'closed' if closed_by_archive else 'left open'} and "
        f"still got {leaked} (#36276)"
    )


@pytest.mark.parametrize("join_event", ["join-channels", "note:join"])
def test_a_socket_signed_in_as_one_account_gets_nothing_by_joining_with_another_accounts_token(
    instance, admin, make_user, preserve, join_event
):
    """Regression test for #36276."""
    preserve("admin_config")
    enable_channels(admin)
    signed_in, other = make_user(), make_user()
    note_id = _create_note(other)
    channel_id = group_channel(admin, other)

    with (
        connected(admin) as admins_tab,
        connected(other) as others_tab,
        connected(signed_in) as tab,
    ):
        others_tab.call("user-join", {"auth": {"token": other.token}})
        others_tab.call("note:join", {"auth": {"token": other.token}, "note_id": note_id})
        to_other = _live_updates(others_tab.client)
        tab.call("user-join", {"auth": {"token": signed_in.token}})
        to_signed_in = _live_updates(tab.client)
        _join_with_token(tab.client, _closed_flag(tab.client), join_event, other, note_id)

        _send_live_updates(admin, admins_tab, channel_id, note_id, post=True)
        _wait_for_kinds(to_other, {"typing", "note edit", "message"}, "the other account's own tab")
        # Bounded quiet period: the updates reached their owner, nothing more is on its way.
        time.sleep(QUIET_PERIOD)

    assert not to_signed_in, (
        f"a socket signed in as one account sent {join_event} with another account's token and "
        f"got that account's live updates {to_signed_in} (#36276)"
    )


def test_a_cookie_signs_a_socket_in_only_from_the_instances_own_page(instance, make_user):
    account = make_user()
    with httpx.Client(
        base_url=instance.base_url,
        headers={"Origin": instance.base_url, "X-Forwarded-For": new_address()},
        timeout=60.0,
    ) as browser:
        signed_in = browser.post(
            "/api/v1/auths/signin", json={"email": account.email, "password": account.password}
        )
        assert signed_in.status_code == 200, signed_in.text
        access = browser.cookies["token"]
    pages = {
        "the instance's own page": {"origin": instance.base_url},
        "a page on another site": {"origin": "https://elsewhere.example.com"},
        "no page": {"suppress_origin": True},
    }

    signed_in_as = {}
    for page, handshake in pages.items():
        client = socketio.Client(
            reconnection=False, websocket_extra_options={**handshake, "cookie": f"token={access}"}
        )
        client.connect(
            instance.base_url,
            socketio_path="/ws/socket.io",
            transports=["websocket"],
            wait_timeout=30,
        )
        try:
            joined = client.call("user-join", {}, timeout=30)
        finally:
            client.disconnect()
        signed_in_as[page] = (joined or {}).get("id")

    assert signed_in_as == {
        "the instance's own page": account.id,
        "a page on another site": None,
        "no page": None,
    }, signed_in_as
