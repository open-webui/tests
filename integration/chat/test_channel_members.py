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
them visible and labelled with `archived_at` (and offline/blank status) in member lists.

Opening a direct message from a profile or starting one from Create Channel returns the one that
already exists for exactly those people, from either side, and nothing else: never a group
channel of the same two people, never a group direct message with someone more in it. d706235d60
(PR #36638) rewrote that lookup to read only direct messages.

Fix 90a4086f3b (PR #37376): removing the creator of a group channel revokes their right to manage
it (adding or removing members, updating or deleting the channel) until an admin adds them back.

Discriminates: in a backend copy, skipping the owner check in `add_members_by_id` turns the plain
member add row red (HTTP 200 and a new member), leaving the membership row in place in
`remove_members_by_id` turns the removal test red (the person still reads the channel), counting
no unread messages in `get_channels` turns the unread test red, and dropping the membership check
from the `dm` branch of `get_channel_by_id` or of `get_channel_messages` turns the third person
test red; on dev b704d0613, `get_channels` reporting every channel unmuted turns the mute test
red and dropping the membership check from `update_member_mute_status` turns the outsider mute
test red (HTTP 200). The archived and pending channel tests fail on dev 812bb3864 (archived and
pending users are added to group channels and new DMs succeed, `?archived=false` still returns
archived members) and pass with b63c19d95, 61dd13b30 and e6b2a82c0 applied. The direct message
lookup test passes on dev 0ef83a734; in a backend copy of it, dropping `Channel.type == 'dm'` or
the exact member count from `get_dm_channel_by_user_ids` turns it red (the group channel or the
group direct message comes back), and so does a lookup that never finds the existing one. The
removed creator management test passes on dev 6d6b9a4720 and fails on 90a4086f3b^ (a removed
group channel creator can still add themselves back, remove members, update or delete the channel).
"""

from __future__ import annotations

import uuid

import pytest

from harness.access import make_group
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


def _start_direct_message(actor, *others) -> str:
    """A direct message started from Create Channel, as the people picker sends it."""
    with actor.client() as client:
        started = client.post(
            "/api/v1/channels/create",
            json={"name": "", "type": "dm", "user_ids": [other.id for other in others]},
        )
    assert started.status_code == 200, started.text
    return started.json()["id"]


def test_starting_a_direct_message_finds_the_existing_one_and_nothing_else(channels_on, make_user):
    starter, partner, third = make_user(), make_user(), make_user()
    shared_group = group_channel(starter, partner)
    group_direct = _start_direct_message(starter, partner, third)

    direct = _direct_message(starter, partner)

    assert direct not in (shared_group, group_direct), (
        "opening a direct message landed in an existing group channel or a direct message with "
        "someone else in it"
    )
    assert _member_ids(starter, direct) == {starter.id, partner.id}
    reopened = {
        "the starter again": _direct_message(starter, partner),
        "the partner": _direct_message(partner, starter),
        "Create Channel": _start_direct_message(starter, partner),
    }
    assert reopened == dict.fromkeys(reopened, direct), (
        f"opening the direct message again did not return the existing one {direct}: {reopened}"
    )
    assert _start_direct_message(third, partner, starter) == group_direct, (
        "starting the group direct message again made a new one"
    )
    with_third = _direct_message(starter, third)
    assert with_third not in (direct, group_direct)
    assert _member_ids(starter, with_third) == {starter.id, third.id}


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


@pytest.mark.regression
def test_a_removed_group_channel_creator_loses_management_until_added_back(
    channels_on, admin, make_user
):
    """PR #37376 (90a4086f3b): a removed group channel creator cannot manage it until re-added."""
    creator, member, other, newcomer = make_user(), make_user(), make_user(), make_user()
    channel_id = group_channel(creator, member, other)

    with creator.client() as client:
        before_rename = client.post(
            _channel_path(channel_id, "/update"),
            json={"name": "team-room", "type": "group"},
        )
    assert before_rename.status_code == 200, before_rename.text

    removed = _change_members(admin, channel_id, "remove", [creator.id])
    assert removed.status_code == 200, removed.text
    assert _status_of_reading(creator, channel_id) == REFUSED
    assert channel_id not in _listed_ids(creator)

    # Once removed, the creator cannot re-add themselves, change members, edit or delete.
    readd_self = _change_members(creator, channel_id, "add", [creator.id])
    add_other = _change_members(creator, channel_id, "add", [newcomer.id])
    remove_member = _change_members(creator, channel_id, "remove", [member.id])
    with creator.client() as client:
        edited = client.post(
            _channel_path(channel_id, "/update"),
            json={"name": "hijacked-room", "type": "group"},
        )
        deleted = client.delete(_channel_path(channel_id, "/delete"))

    assert (
        readd_self.status_code,
        add_other.status_code,
        remove_member.status_code,
        edited.status_code,
        deleted.status_code,
    ) == (REFUSED, REFUSED, REFUSED, REFUSED, REFUSED), (
        f"removed group channel creator kept management access (#37376): "
        f"readd={readd_self.status_code} add={add_other.status_code} "
        f"remove={remove_member.status_code} edit={edited.status_code} delete={deleted.status_code}"
    )
    assert _member_ids(member, channel_id) == {member.id, other.id}
    with member.client() as client:
        current = client.get(_channel_path(channel_id))
    assert current.status_code == 200 and current.json()["name"] == "team-room"

    # When an admin adds the creator back, they can manage the channel again.
    restored = _change_members(admin, channel_id, "add", [creator.id])
    assert restored.status_code == 200, restored.text
    assert _change_members(creator, channel_id, "add", [newcomer.id]).status_code == 200
    assert _change_members(creator, channel_id, "remove", [newcomer.id]).status_code == 200
    with creator.client() as client:
        renamed = client.post(
            _channel_path(channel_id, "/update"),
            json={"name": "team-room-v2", "type": "group"},
        )
        deleted_after = client.delete(_channel_path(channel_id, "/delete"))
    assert renamed.status_code == 200 and renamed.json()["name"] == "team-room-v2", renamed.text
    assert deleted_after.status_code == 200 and deleted_after.json() is True, deleted_after.text
