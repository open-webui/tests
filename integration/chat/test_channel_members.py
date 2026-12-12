"""Journey: who is in a channel over the API, who may change that, and the direct message list.

The owner of a group channel adds a member, who then reads the channel and lists it, and removes
one, who then loses both. A plain member cannot add or remove anyone and changes nothing. An
admin who is not in the channel may manage its members. A direct message is listed for both
people with the other person's account, counts what the other wrote as unread for the reader only
and refuses a third person. A member who mutes a channel sees it as muted in the channel list
and in the channel itself until they unmute it, while the other members' setting stays as it
was; someone outside a group channel or a direct message cannot mute it.

Fixes b63c19d95 (#36241, PR #36257), 61dd13b30 (#36241, PR #36250) and e6b2a82c0 (#36271, PR #36285)
keep archived and pending accounts out of new group channels, channel additions and new direct
messages, hide archived accounts from the channel mention picker (`?archived=false`) while keeping
them visible and labelled with `archived_at` (and offline/blank status) in member lists, make an
existing direct message read-only once every other participant is archived and stop new posts in a
group channel from unhiding it for an archived member.

Discriminates: in a backend copy, skipping the owner check in `add_members_by_id` turns the plain
member add row red (HTTP 200 and a new member), leaving the membership row in place in
`remove_members_by_id` turns the removal test red (the person still reads the channel), counting
no unread messages in `get_channels` turns the unread test red, and dropping the membership check
from the `dm` branch of `get_channel_by_id` or of `get_channel_messages` turns the third person
test red; on dev b704d0613, `get_channels` reporting every channel unmuted turns the mute test
red and dropping the membership check from `update_member_mute_status` turns the outsider mute
test red (HTTP 200). The archived and pending channel tests fail on dev 812bb3864 (archived and
pending users are added to group channels and new DMs succeed, `?archived=false` still returns
archived members, archived DMs still accept writes and omit `archived_at`, and posting unhides a
group channel for an archived member) and pass with b63c19d95, 61dd13b30 and e6b2a82c0 applied.
"""

from __future__ import annotations

import uuid

import pytest

from harness.access import make_group
from harness.actors import sign_in
from harness.channel_quotes import enable_channels, group_channel, post_message

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

REFUSED = 403


@pytest.fixture
def channels_on(admin, preserve):
    preserve("admin_config")
    enable_channels(admin)


def _channel_path(channel_id: str, tail: str = "") -> str:
    return f"/api/v1/channels/{channel_id}{tail}"


def _status_of_reading(actor, channel_id: str) -> int:
    with actor.client() as client:
        return client.get(_channel_path(channel_id, "/messages")).status_code


def _listed_ids(actor) -> set[str]:
    with actor.client() as client:
        listed = client.get("/api/v1/channels/")
    listed.raise_for_status()
    return {channel["id"] for channel in listed.json()}


def _member_ids(actor, channel_id: str) -> set[str]:
    with actor.client() as client:
        listed = client.get(_channel_path(channel_id, "/members"))
    listed.raise_for_status()
    return {member["id"] for member in listed.json()["users"]}


def _change_members(actor, channel_id: str, action: str, user_ids: list[str]):
    with actor.client() as client:
        return client.post(
            _channel_path(channel_id, f"/update/members/{action}"), json={"user_ids": user_ids}
        )


def _direct_message(actor, other) -> str:
    with actor.client() as client:
        opened = client.get(f"/api/v1/channels/users/{other.id}")
    opened.raise_for_status()
    return opened.json()["id"]


def test_an_added_member_reads_and_lists_the_channel(channels_on, make_user):
    owner, newcomer = make_user(), make_user()
    channel_id = group_channel(owner)
    post_message(owner, channel_id, "before you arrived")
    assert _status_of_reading(newcomer, channel_id) == REFUSED
    assert channel_id not in _listed_ids(newcomer)

    added = _change_members(owner, channel_id, "add", [newcomer.id])

    assert added.status_code == 200, added.text
    assert _status_of_reading(newcomer, channel_id) == 200
    assert channel_id in _listed_ids(newcomer)
    assert newcomer.id in _member_ids(owner, channel_id)


def test_a_removed_member_no_longer_reads_or_lists_the_channel(channels_on, make_user):
    owner, leaving, staying = make_user(), make_user(), make_user()
    channel_id = group_channel(owner, leaving, staying)
    assert _status_of_reading(leaving, channel_id) == 200

    removed = _change_members(owner, channel_id, "remove", [leaving.id])

    assert removed.status_code == 200, removed.text
    assert _status_of_reading(leaving, channel_id) == REFUSED
    assert channel_id not in _listed_ids(leaving)
    assert _status_of_reading(staying, channel_id) == 200
    assert _member_ids(owner, channel_id) == {owner.id, staying.id}


@pytest.mark.parametrize("action", ["add", "remove"])
def test_a_plain_member_cannot_change_the_members(action, channels_on, make_user):
    owner, member, other = make_user(), make_user(), make_user()
    channel_id = group_channel(owner, member, other)
    before = _member_ids(owner, channel_id)
    target = other if action == "remove" else make_user()

    answered = _change_members(member, channel_id, action, [target.id])

    assert answered.status_code == REFUSED, answered.text
    assert _member_ids(owner, channel_id) == before


def test_an_admin_outside_the_channel_can_change_its_members(channels_on, admin, make_user):
    owner, newcomer = make_user(), make_user()
    channel_id = group_channel(owner)

    added = _change_members(admin, channel_id, "add", [newcomer.id])

    assert added.status_code == 200, added.text
    assert _status_of_reading(newcomer, channel_id) == 200


def test_a_direct_message_lists_for_both_people_and_counts_unread_for_the_reader(
    channels_on, make_user
):
    sender, reader = make_user(), make_user()
    channel_id = _direct_message(sender, reader)
    post_message(sender, channel_id, "are you coming?")
    post_message(sender, channel_id, "we leave at nine")

    listings = {}
    for actor in (sender, reader):
        with actor.client() as client:
            listings[actor.id] = {c["id"]: c for c in client.get("/api/v1/channels/").json()}

    assert listings[reader.id][channel_id]["unread_count"] == 2
    assert listings[sender.id][channel_id]["unread_count"] == 0
    for listing in listings.values():
        assert {user["id"] for user in listing[channel_id]["users"]} == {sender.id, reader.id}


def test_a_third_person_cannot_open_a_direct_message(channels_on, make_user):
    sender, reader, outsider = make_user(), make_user(), make_user()
    channel_id = _direct_message(sender, reader)
    post_message(sender, channel_id, "for your eyes only")

    with outsider.client() as client:
        opened = client.get(_channel_path(channel_id))

    assert opened.status_code == REFUSED, opened.text
    assert _status_of_reading(outsider, channel_id) == REFUSED
    assert _member_ids(sender, channel_id) == {sender.id, reader.id}
    assert channel_id not in _listed_ids(outsider)


def _mute(actor, channel_id: str, muted: bool):
    with actor.client() as client:
        return client.post(
            _channel_path(channel_id, "/members/mute"), json={"is_channel_muted": muted}
        )


def _muted_flags(actor, channel_id: str) -> tuple[bool, bool]:
    """The flag as the channel list and the channel itself report it to `actor`."""
    with actor.client() as client:
        listed = client.get("/api/v1/channels/").json()
        opened = client.get(_channel_path(channel_id)).json()
    [entry] = [channel for channel in listed if channel["id"] == channel_id]
    return entry["is_channel_muted"], opened["is_channel_muted"]


def test_a_member_mutes_and_unmutes_a_channel_for_themselves_only(channels_on, make_user):
    owner, member = make_user(), make_user()
    channel_id = group_channel(owner, member)
    assert _muted_flags(member, channel_id) == (False, False)

    muted = _mute(member, channel_id, True)

    assert muted.status_code == 200 and muted.json() == {"is_channel_muted": True}, muted.text
    assert _muted_flags(member, channel_id) == (True, True)
    assert _muted_flags(owner, channel_id) == (False, False)

    unmuted = _mute(member, channel_id, False)

    assert unmuted.status_code == 200 and unmuted.json() == {"is_channel_muted": False}
    assert _muted_flags(member, channel_id) == (False, False)


def test_someone_outside_a_channel_cannot_mute_it(channels_on, make_user):
    owner, member, outsider = make_user(), make_user(), make_user()
    group_id = group_channel(owner, member)
    direct_id = _direct_message(owner, member)

    for channel_id in (group_id, direct_id):
        answered = _mute(outsider, channel_id, True)
        assert answered.status_code == REFUSED, answered.text
        assert channel_id not in _listed_ids(outsider)
        assert _muted_flags(member, channel_id) == (False, False)


def _archive(admin, user_id: str) -> dict:
    with admin.client() as client:
        archived = client.post(f"/api/v1/users/{user_id}/archive")
    assert archived.status_code == 200, archived.text
    return archived.json()


def _restore(admin, user_id: str) -> None:
    with admin.client() as client:
        restored = client.post(f"/api/v1/users/{user_id}/restore")
    assert restored.status_code == 200, restored.text


def _members_by_id(actor, channel_id: str, **params) -> dict[str, dict]:
    with actor.client() as client:
        listed = client.get(_channel_path(channel_id, "/members"), params=params)
    assert listed.status_code == 200, listed.text
    return {member["id"]: member for member in listed.json()["users"]}


def test_channels_skip_archived_and_pending_users_and_refuse_new_dms_with_them(
    channels_on, admin, make_user
):
    owner = make_user()
    active_direct = make_user()
    active_in_group = make_user()
    archived_peer = make_user()
    pending_peer = make_user(role="pending")
    existing_dm_peer = make_user()

    existing_dm_id = _direct_message(owner, existing_dm_peer)
    group_id = make_group(admin, [active_in_group, archived_peer, pending_peer])
    _archive(admin, archived_peer.id)
    _archive(admin, existing_dm_peer.id)

    # Creating a group channel skips archived and pending accounts from both user_ids and group_ids.
    with owner.client() as client:
        created = client.post(
            "/api/v1/channels/create",
            json={
                "name": f"channel-{uuid.uuid4().hex[:8]}",
                "type": "group",
                "user_ids": [active_direct.id, archived_peer.id, pending_peer.id],
                "group_ids": [group_id],
            },
        )
    assert created.status_code == 200, created.text
    created_id = created.json()["id"]
    assert _member_ids(owner, created_id) == {
        owner.id,
        active_direct.id,
        active_in_group.id,
    }, f"group creation kept inactive accounts: {_member_ids(owner, created_id)}"

    # Adding only archived or pending users adds no one; mixing in an active user adds only them.
    empty_group_id = group_channel(owner)
    only_inactive = _change_members(
        owner, empty_group_id, "add", [archived_peer.id, pending_peer.id]
    )
    assert only_inactive.status_code == 200, only_inactive.text
    assert only_inactive.json() == [], f"inactive accounts were added: {only_inactive.json()}"
    assert _member_ids(owner, empty_group_id) == {owner.id}

    mixed_add = _change_members(
        owner, empty_group_id, "add", [archived_peer.id, pending_peer.id, active_direct.id]
    )
    assert mixed_add.status_code == 200, mixed_add.text
    assert _member_ids(owner, empty_group_id) == {owner.id, active_direct.id}

    # Starting a new DM with an archived or pending account is refused on both DM entrypoints.
    with owner.client() as client:
        for target_label, target in (("archived", archived_peer), ("pending", pending_peer)):
            by_user = client.get(f"/api/v1/channels/users/{target.id}")
            assert by_user.status_code == 404, (
                f"GET /channels/users/{target_label} did not refuse: "
                f"{by_user.status_code} {by_user.text}"
            )
            by_create = client.post(
                "/api/v1/channels/create",
                json={"name": "", "type": "dm", "user_ids": [target.id]},
            )
            assert by_create.status_code == 404, (
                f"POST /channels/create DM for {target_label} did not refuse: "
                f"{by_create.status_code} {by_create.text}"
            )

        # An existing DM with a now-archived user still opens so its history remains readable.
        reopened_by_user = client.get(f"/api/v1/channels/users/{existing_dm_peer.id}")
        reopened_by_create = client.post(
            "/api/v1/channels/create",
            json={"name": "", "type": "dm", "user_ids": [existing_dm_peer.id]},
        )
    assert reopened_by_user.status_code == 200, reopened_by_user.text
    assert reopened_by_user.json()["id"] == existing_dm_id
    assert reopened_by_create.status_code == 200, reopened_by_create.text
    assert reopened_by_create.json()["id"] == existing_dm_id


def test_channel_mention_picker_hides_archived_users_while_member_list_keeps_them(
    channels_on, admin, make_user
):
    owner, active_member, leaving = make_user(), make_user(), make_user()
    group_id = group_channel(owner, active_member, leaving)
    dm_id = _direct_message(owner, leaving)

    # Before archiving, the mention picker (`archived=false`) offers the leaving user.
    assert leaving.id in _members_by_id(owner, group_id, archived="false")
    assert leaving.id in _members_by_id(owner, dm_id, archived="false")

    _archive(admin, leaving.id)

    for label, channel_id, expected_active in (
        ("group", group_id, {owner.id, active_member.id}),
        ("dm", dm_id, {owner.id}),
    ):
        picker = _members_by_id(owner, channel_id, archived="false")
        full_list = _members_by_id(owner, channel_id)
        archived_only = _members_by_id(owner, channel_id, archived="true")

        assert set(picker) == expected_active, (
            f"{label} mention picker still offered archived user: {set(picker)}"
        )
        assert leaving.id in full_list, (
            f"{label} full member list dropped archived user: {set(full_list)}"
        )
        assert set(archived_only) == {leaving.id}, (
            f"{label} archived=true filter returned {set(archived_only)}"
        )


def test_archived_dm_is_read_only_and_archived_channel_members_carry_archived_state(
    instance, channels_on, admin, make_user
):
    owner, active_member, leaving = make_user(), make_user(), make_user()
    dm_id = _direct_message(owner, leaving)
    group_id = group_channel(owner, active_member, leaving)

    # Give the leaving user a visible status and hide the group channel before archiving.
    with leaving.client() as client:
        status_set = client.post(
            "/api/v1/users/user/status/update",
            json={"status_emoji": "☕", "status_message": "online now"},
        )
        assert status_set.status_code == 200, status_set.text
        hidden = client.post(_channel_path(group_id, "/members/active"), json={"is_active": False})
        assert hidden.status_code == 200, hidden.text

    msg_id = post_message(owner, dm_id, "keep this history")
    with owner.client() as client:
        reacted = client.post(
            _channel_path(dm_id, f"/messages/{msg_id}/reactions/add"), json={"name": "👍"}
        )
        assert reacted.status_code == 200, reacted.text

    archived_user = _archive(admin, leaving.id)
    archived_at = archived_user["archived_at"]

    # Channel metadata and channel list report the archived DM read-only and the peer offline.
    with owner.client() as client:
        dm_detail = client.get(_channel_path(dm_id))
        assert dm_detail.status_code == 200, dm_detail.text
        dm_body = dm_detail.json()
        assert dm_body["write_access"] is False, (
            f"archived DM still reported write_access=True: {dm_body}"
        )
        dm_peers = {u["id"]: u for u in dm_body["users"]}
        assert dm_peers[leaving.id]["archived_at"] == archived_at, dm_peers[leaving.id]
        assert dm_peers[leaving.id]["is_active"] is False, dm_peers[leaving.id]
        assert dm_peers[leaving.id]["status_emoji"] is None, dm_peers[leaving.id]
        assert dm_peers[leaving.id]["status_message"] is None, dm_peers[leaving.id]

        listed = {c["id"]: c for c in client.get("/api/v1/channels/").json()}
        listed_peers = {u["id"]: u for u in listed[dm_id]["users"]}
        assert listed_peers[leaving.id]["archived_at"] == archived_at, listed_peers[leaving.id]
        assert listed_peers[leaving.id]["is_active"] is False, listed_peers[leaving.id]

        # Historical messages stay readable while every write action on the DM is refused with 403.
        history = client.get(_channel_path(dm_id, "/messages"))
        assert history.status_code == 200, history.text
        assert [m["content"] for m in history.json()] == ["keep this history"]

        refused = {
            "post": client.post(
                _channel_path(dm_id, "/messages/post"), json={"content": "after archive"}
            ).status_code,
            "edit": client.post(
                _channel_path(dm_id, f"/messages/{msg_id}/update"),
                json={"content": "rewritten"},
            ).status_code,
            "pin": client.post(
                _channel_path(dm_id, f"/messages/{msg_id}/pin"), json={"is_pinned": True}
            ).status_code,
            "react": client.post(
                _channel_path(dm_id, f"/messages/{msg_id}/reactions/add"), json={"name": "🎉"}
            ).status_code,
            "unreact": client.post(
                _channel_path(dm_id, f"/messages/{msg_id}/reactions/remove"), json={"name": "👍"}
            ).status_code,
            "delete": client.delete(_channel_path(dm_id, f"/messages/{msg_id}/delete")).status_code,
        }
        assert refused == dict.fromkeys(refused, REFUSED), (
            f"an archived DM allowed a write action: {refused}"
        )

        # The original message, pin state and reactions stayed untouched.
        kept = client.get(_channel_path(dm_id, "/messages")).json()
        assert len(kept) == 1 and kept[0]["content"] == "keep this history", kept
        assert not kept[0].get("is_pinned"), kept[0]
        assert [r["name"] for r in kept[0]["reactions"]] == ["👍"], kept[0]["reactions"]

        # Group channel stays writable and its member list exposes archived_at with offline status.
        group_detail = client.get(_channel_path(group_id))
        assert group_detail.status_code == 200, group_detail.text
        assert group_detail.json()["write_access"] is True
        group_members = _members_by_id(owner, group_id)
        assert group_members[leaving.id]["archived_at"] == archived_at, group_members[leaving.id]
        assert group_members[leaving.id]["is_active"] is False, group_members[leaving.id]
        assert group_members[leaving.id]["presence_state"] is None, group_members[leaving.id]
        assert group_members[leaving.id]["status_emoji"] is None, group_members[leaving.id]
        assert group_members[leaving.id]["status_message"] is None, group_members[leaving.id]
        assert group_members[active_member.id]["archived_at"] is None

    # Posting in the group channel must not unhide it for the archived member.
    post_message(owner, group_id, "group update while leaving is archived")

    # Restoring the user makes the DM writable again while keeping the hidden group channel hidden.
    _restore(admin, leaving.id)
    with owner.client() as client:
        assert client.get(_channel_path(dm_id)).json()["write_access"] is True
    post_message(owner, dm_id, "welcome back")

    fresh_token = sign_in(instance, leaving.email, leaving.password)
    with instance.client(fresh_token) as client:
        restored_channels = {c["id"] for c in client.get("/api/v1/channels/").json()}
    assert group_id not in restored_channels, (
        "posting in a group channel unhid it for an archived member"
    )
