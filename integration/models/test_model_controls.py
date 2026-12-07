"""Journey: model controls, the parameter presets an admin approves and people pick in chat.

An admin stores controls on a model (`params.model_controls`); every option carries the
parameters it sends. A chat request names the account's picks by model id and control key, and
the server merges each picked option, or the control's default when nothing is picked, into the
custom parameters the provider gets: they are sent as plain top-level fields, string values read
as JSON. A pick is sent for its parameters even over the chat's or the model's own value, picks
for one model never reach another, and a pick of an option that is gone is refused; the chat
input still offers that control, so the user can pick again. A pick of a removed control is
pinned in the browser suite, where it leaves the user stuck.
Anyone who can use the model picks its controls: without the Chat Controls or Advanced Params
permission the pick is still saved to the account and sent, while a user without access to the
model is refused and the provider gets nothing.
On the model routes, people see the labels of the controls and options but never what an option
sends. Anyone with write access to the model reads and changes its controls, a reader gets no
parameters and cannot save, a user with the Models permission creates a model with controls, a
writer's save without them keeps the stored ones, malformed controls are refused and a model on a
pipe cannot carry any.

Discriminates: passes on dev ebc6add67. In a backend copy whose chat route checks the picks but
never merges them, every payload test and the permission test fail; in one that sends each
control's default whatever was picked, with no permission check and no keeping of omitted
controls, the picked-option, per-model, permission and writer's save tests fail; in one that
gives every model the first model's picks and returns the full controls to everyone, the per-model
and the labels test fail; in one without the pick, key, label, option and default validation and
the pipe check, every refusal test fails.
Retargeted for 3e0e760ce, which lets anyone with write access read and change the controls: passes
on dev b40891e0a (3 of 3). In a backend copy of it with the admin-only rules back and the
parameters no longer withheld from readers, the writer, reader and Models permission tests fail; in
one whose update skips the write check, the test of the reader's save fails.
Retargeted for db5b87494 (#32860), which lets everyone who can use a model pick its controls:
passes on dev a915df8ce. In a backend copy with its permission checks back, the permissions test
fails on the skipped pick or on the dropped saved pick (one copy each); in one whose model access
check lets everyone through, it fails on the user without access reaching the model.
"""

from __future__ import annotations

import copy
import uuid

import pytest

from harness.chat import wait_for_reply
from harness.model_controls import LENGTH, THINKING, ask_with_picks, pick, preset_with_controls
from harness.plugins import installed_function
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

PIPE_SOURCE = """class Pipe:
    async def pipe(self, body: dict) -> str:
        return "piped"
"""


def _sent(client, upstream, model_id: str, selections: dict, **options) -> dict:
    """The provider request for one message on `model_id` carrying `selections`."""
    question = f"how warm is the lagoon? {uuid.uuid4().hex[:6]}"
    turn = ask_with_picks(client, question, selections, model=model_id, **options)
    reply = wait_for_reply(client, turn)
    assert not reply.get("error"), reply.get("error")
    return [body for body in upstream.chat_requests() if question in str(body["messages"])][-1]


def _set_chat_permissions(admin, **flags: bool) -> None:
    with admin.client() as client:
        perm_resp = client.get("/api/v1/users/default/permissions")
        assert perm_resp.status_code == 200, perm_resp.text
        permissions = perm_resp.json()
        permissions["chat"].update(flags)
        saved = client.post("/api/v1/users/default/permissions", json=permissions)
    assert saved.status_code == 200, saved.text


def _stored_controls(admin, model_id: str) -> dict:
    with admin.client() as client:
        stored = client.get("/api/v1/models/model", params={"id": model_id})
    assert stored.status_code == 200, stored.text
    return stored.json()["params"].get("model_controls")


def _writer_grants(account) -> list[dict]:
    return [
        {"principal_type": "user", "principal_id": account.id, "permission": permission}
        for permission in ("read", "write")
    ]


def _reader_grant(account) -> dict:
    return {"principal_type": "user", "principal_id": account.id, "permission": "read"}


# --------------------------------------------------------------------------- what is sent


def test_a_controls_default_is_sent_when_nothing_is_picked(admin, make_user, upstream):
    with preset_with_controls(admin, {"thinking": THINKING}) as model:
        with make_user().client() as client:
            sent = _sent(client, upstream, model["id"], {})

    assert sent.get("reasoning_effort") == "medium"
    assert "max_tokens" not in sent


def test_a_picked_option_is_sent_in_place_of_the_default(admin, make_user, upstream):
    with preset_with_controls(admin, {"thinking": THINKING}) as model:
        with make_user().client() as client:
            sent = _sent(client, upstream, model["id"], {model["id"]: {"thinking": "high"}})

    assert (sent.get("reasoning_effort"), sent.get("max_tokens")) == ("high", 4096)
    assert "model_controls" not in sent


def test_a_control_without_a_default_sends_nothing_until_picked(admin, make_user, upstream):
    with preset_with_controls(admin, {"length": LENGTH}) as model:
        with make_user().client() as client:
            unpicked = _sent(client, upstream, model["id"], {})
            picked = _sent(client, upstream, model["id"], {model["id"]: {"length": "thorough"}})

    assert "verbosity" not in unpicked and "text" not in unpicked
    assert picked.get("verbosity") == "high"
    assert picked.get("text") == {"format": {"type": "text"}}


def test_every_control_of_the_model_applies_at_once(admin, make_user, upstream):
    controls = {"thinking": THINKING, "length": LENGTH}
    with preset_with_controls(admin, controls) as model:
        with make_user().client() as client:
            picks = {model["id"]: {"thinking": "low", "length": "brief"}}
            sent = _sent(client, upstream, model["id"], picks)

    assert (sent.get("reasoning_effort"), sent.get("verbosity")) == ("low", "low")


def test_a_pick_wins_for_its_parameter_and_the_rest_still_apply(admin, make_user, upstream):
    model_params = {"reasoning_effort": "minimal", "top_p": 0.5, "custom_params": {"x_model": "1"}}
    chat_params = {"temperature": 0.2, "reasoning_effort": "none"}
    with preset_with_controls(admin, {"thinking": THINKING}, params=model_params) as model:
        with make_user().client() as client:
            by_default = _sent(client, upstream, model["id"], {}, params=chat_params)
            picks = {model["id"]: {"thinking": "low"}}
            picked = _sent(client, upstream, model["id"], picks, params=chat_params)

    for sent, effort in ((by_default, "medium"), (picked, "low")):
        assert sent.get("reasoning_effort") == effort
        assert (sent.get("temperature"), sent.get("top_p"), sent.get("x_model")) == (0.2, 0.5, 1)


def test_picks_apply_only_to_the_model_they_were_made_for(admin, make_user, upstream):
    with (
        preset_with_controls(admin, {"thinking": THINKING}, name="Harbour pilot") as picked_model,
        preset_with_controls(admin, {"thinking": THINKING}, name="Lighthouse keeper") as other,
    ):
        picks = {picked_model["id"]: {"thinking": "high"}}
        with make_user().client() as client:
            on_picked = _sent(client, upstream, picked_model["id"], picks)
            on_other = _sent(client, upstream, other["id"], picks)
            on_plain = _sent(client, upstream, MOCK_MODEL_ID, picks)

    assert on_picked.get("reasoning_effort") == "high"
    assert on_other.get("reasoning_effort") == "medium"
    assert "reasoning_effort" not in on_plain


# --------------------------------------------------------------------------- refused picks


def _refused(client, model_id: str, selections: dict):
    """A message carrying `selections`, sent the way an API client does (answered inline)."""
    return client.post(
        "/api/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "params": {"model_controls": selections},
        },
    )


def test_a_pick_of_an_option_that_is_gone_is_refused(admin, make_user, upstream):
    with preset_with_controls(admin, {"thinking": THINKING}) as model:
        with make_user().client() as client:
            refused = _refused(client, model["id"], {model["id"]: {"thinking": "extreme"}})

    assert refused.status_code == 400
    expected = "Model control thinking: the selected option is no longer available."
    assert refused.json()["detail"] == expected
    assert upstream.chat_requests() == []


def test_picks_not_keyed_by_model_are_refused(make_user, upstream):
    with make_user().client() as client:
        refused = _refused(client, MOCK_MODEL_ID, ["thinking"])

    assert refused.status_code == 400
    assert refused.json()["detail"] == "Model control options must be keyed by model."
    assert upstream.chat_requests() == [], "refused picks still reached the provider"


@pytest.mark.parametrize("withheld", ["controls", "params"])
def test_without_the_chat_parameter_permissions_a_pick_is_kept_and_sent_for_a_usable_model(
    admin, make_user, upstream, preserve, withheld
):
    preserve("permissions")
    _set_chat_permissions(admin, **{withheld: False})
    picker, stranger = make_user(), make_user()
    with preset_with_controls(
        admin, {"thinking": THINKING}, access_grants=[_reader_grant(picker)]
    ) as model:
        picks = {model["id"]: {"thinking": "high"}}
        with stranger.client() as client:
            refused = _refused(client, model["id"], picks)
        assert upstream.chat_requests() == [], "a user without access to the model reached it"
        pick(picker, picks)
        with picker.client() as client:
            auth_resp = client.get("/api/v1/auths/")
            assert auth_resp.status_code == 200, auth_resp.text
            permissions = auth_resp.json()["permissions"]
            settings_resp = client.get("/api/v1/users/user/settings")
            assert settings_resp.status_code == 200, settings_resp.text
            stored = settings_resp.json()
            sent = _sent(client, upstream, model["id"], picks)

    assert permissions["chat"][withheld] is False, permissions["chat"]
    assert (refused.status_code, refused.json()) == (400, {"detail": "Model not found"})
    assert stored["ui"]["params"]["model_controls"] == picks, "the saved pick was dropped"
    assert sent.get("reasoning_effort") == "high", (
        "the pick of a user who can use the model was skipped"
    )


# --------------------------------------------------------------------------- model routes


def test_people_see_the_labels_and_never_what_an_option_sends(admin, make_user):
    with preset_with_controls(admin, {"thinking": THINKING, "length": LENGTH}) as model:
        with make_user().client() as client:
            listed_resp = client.get("/api/models")
            assert listed_resp.status_code == 200, listed_resp.text
            listed = listed_resp.json()["data"]
    offered = next(entry for entry in listed if entry["id"] == model["id"])

    assert offered["info"]["params"] == {
        "model_controls": {
            "thinking": {
                "label": "Thinking",
                "description": "How long the model thinks before it answers",
                "default": "medium",
                "options": {
                    "low": {"label": "Low"},
                    "medium": {"label": "Medium"},
                    "high": {"label": "High"},
                },
            },
            "length": {
                "label": "Answer length",
                "options": {"brief": {"label": "Brief"}, "thorough": {"label": "Thorough"}},
            },
        }
    }


def test_writers_read_the_controls_from_the_model_routes_and_readers_do_not(admin, make_user):
    writer, reader = make_user(), make_user()
    model_params = {"temperature": 0.4}
    grants = [*_writer_grants(writer), _reader_grant(reader)]
    with preset_with_controls(
        admin, {"thinking": THINKING}, params=model_params, access_grants=grants
    ) as model:
        seen = {}
        for name, account in (("writer", writer), ("reader", reader)):
            with account.client() as client:
                loaded_resp = client.get("/api/v1/models/model", params={"id": model["id"]})
                assert loaded_resp.status_code == 200, loaded_resp.text
                listed_resp = client.get("/api/v1/models/list")
                assert listed_resp.status_code == 200, listed_resp.text
                loaded = loaded_resp.json()
                listed = listed_resp.json()["items"]
            entry = next(entry for entry in listed if entry["id"] == model["id"])
            seen[name] = (loaded["params"], entry["params"])

    with_controls = {**model_params, "model_controls": {"thinking": THINKING}}
    assert seen["writer"] == (with_controls, with_controls)
    assert seen["reader"] == ({}, {})


def test_a_writer_saving_without_controls_keeps_the_admins(admin, make_user):
    writer = make_user()
    with preset_with_controls(
        admin, {"thinking": THINKING}, access_grants=_writer_grants(writer)
    ) as model:
        with writer.client() as client:
            loaded_resp = client.get("/api/v1/models/model", params={"id": model["id"]})
            assert loaded_resp.status_code == 200, loaded_resp.text
            loaded = loaded_resp.json()
            saved = client.post(
                "/api/v1/models/model/update", json={**loaded, "name": "Renamed by the writer"}
            )
        assert saved.status_code == 200, saved.text
        kept = _stored_controls(admin, model["id"])

    assert kept == {"thinking": THINKING}


def test_a_writer_changes_the_controls_and_a_reader_cannot(admin, make_user):
    writer, reader = make_user(), make_user()
    changed = copy.deepcopy(THINKING)
    changed["options"]["high"]["params"] = {"reasoning_effort": "high", "max_tokens": "999999"}
    grants = [*_writer_grants(writer), _reader_grant(reader)]
    with preset_with_controls(admin, {"thinking": THINKING}, access_grants=grants) as model:
        with writer.client() as client:
            loaded_resp = client.get("/api/v1/models/model", params={"id": model["id"]})
            assert loaded_resp.status_code == 200, loaded_resp.text
            loaded = loaded_resp.json()
        with reader.client() as client:
            params = {**loaded["params"], "model_controls": {}}
            refused = client.post("/api/v1/models/model/update", json={**loaded, "params": params})
        assert refused.status_code == 400, refused.text
        assert _stored_controls(admin, model["id"]) == {"thinking": THINKING}

        stored_after = []
        with writer.client() as client:
            for controls in ({"thinking": changed}, {}):
                params = {**loaded["params"], "model_controls": controls}
                saved = client.post(
                    "/api/v1/models/model/update", json={**loaded, "params": params}
                )
                assert saved.status_code == 200, saved.text
                stored_after.append(_stored_controls(admin, model["id"]) or {})

    assert stored_after == [{"thinking": changed}, {}]


def test_a_user_with_the_models_permission_creates_a_model_with_controls(
    make_user, preserve, admin
):
    preserve("permissions")
    with admin.client() as client:
        perm_resp = client.get("/api/v1/users/default/permissions")
        assert perm_resp.status_code == 200, perm_resp.text
        permissions = perm_resp.json()
        permissions["workspace"]["models"] = True
        client.post("/api/v1/users/default/permissions", json=permissions).raise_for_status()

    model_id = f"self-tuned-{uuid.uuid4().hex[:8]}"
    with make_user().client() as client:
        created = client.post(
            "/api/v1/models/create",
            json={
                "id": model_id,
                "name": "Self tuned",
                "base_model_id": MOCK_MODEL_ID,
                "meta": {},
                "params": {"model_controls": {"thinking": THINKING}},
            },
        )
        try:
            assert created.status_code == 200, created.text
            assert _stored_controls(admin, model_id) == {"thinking": THINKING}
        finally:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


def _with(control: dict, **changes) -> dict:
    return {**copy.deepcopy(control), **changes}


@pytest.mark.parametrize(
    "controls",
    [
        {"thinking": _with(THINKING, default="extreme")},
        {"thinking": _with(THINKING, options={})},
        {"thinking": _with(THINKING, label="  ")},
        {"thinking": _with(THINKING, options={"low": {"label": "", "params": {}}})},
        {"constructor": THINKING},
        {"1st": THINKING},
        {"thinking": _with(THINKING, options={"Bad key!": {"label": "Low", "params": {}}})},
    ],
    ids=[
        "default-not-an-option",
        "no-options",
        "blank-label",
        "blank-option-label",
        "reserved-key",
        "key-starting-with-a-digit",
        "option-key-with-spaces",
    ],
)
def test_malformed_controls_are_refused(admin, controls):
    model_id = f"malformed-{uuid.uuid4().hex[:8]}"
    with admin.client() as client:
        refused = client.post(
            "/api/v1/models/create",
            json={
                "id": model_id,
                "name": "Malformed",
                "base_model_id": MOCK_MODEL_ID,
                "meta": {},
                "params": {"model_controls": controls},
            },
        )
        stored = client.get("/api/v1/models/model", params={"id": model_id})

    assert refused.status_code == 422, refused.text
    assert stored.status_code != 200


def test_a_model_on_a_pipe_cannot_carry_controls(admin):
    with installed_function(admin, PIPE_SOURCE) as pipe_id, admin.client() as client:
        client.get("/api/models").raise_for_status()  # registers the pipe as a model
        refused = client.post(
            "/api/v1/models/create",
            json={
                "id": f"piped-{uuid.uuid4().hex[:8]}",
                "name": "Piped",
                "base_model_id": pipe_id,
                "meta": {},
                "params": {"model_controls": {"thinking": THINKING}},
            },
        )

    assert refused.status_code == 400
    assert refused.json()["detail"] == "Model controls require a server-managed provider model."
