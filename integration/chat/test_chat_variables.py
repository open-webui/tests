"""Regression: a chat variable with an empty `default=` put "True" into the system prompt.

Issue open-webui/open-webui#36532, fix adbc83f923 (PR open-webui/open-webui#36538). An admin who
writes `{{chat.variables.tone | text:default=}}` in a model's system prompt means a blank default.
Open WebUI read the empty value as a bare flag, so the model list offered the field with the
default `true` and a chat that left it unfilled sent the model "True". A value ending in `=`, as in
`default=v1=`, also lost that last `=`. Now the default stays blank, `v1=` stays whole, and a bare
`required` still marks its field required.

Discriminates: passes on dev 929085ab46; with adbc83f923's change to the backend's chat variable
parser reverted both tests fail (the list shows the default true and v1, the model is sent
"True" and "v1").
"""

from __future__ import annotations

import uuid

import pytest

from harness import upstream as reply
from harness.actors import Actor
from harness.chat import ask
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

SYSTEM = (
    "Tone: [{{chat.variables.tone | text:default=}}] "
    "Release: [{{chat.variables.release | text:default=v1=}}] "
    "Topic: [{{chat.variables.topic | text:required}}]"
)


@pytest.fixture
def model_id(admin: Actor):
    """A model everyone can read whose system prompt declares the three variables."""
    created_id = f"vars-{uuid.uuid4().hex[:8]}"
    form = {
        "id": created_id,
        "name": f"Release notes {created_id}",
        "base_model_id": MOCK_MODEL_ID,
        "meta": {},
        "params": {"system": SYSTEM},
        "access_grants": [{"principal_type": "user", "principal_id": "*", "permission": "read"}],
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
    assert created.status_code == 200, created.text
    yield created_id
    with admin.client() as client:
        client.post("/api/v1/models/model/delete", json={"id": created_id})


def _system_sent(upstream, question: str) -> str:
    [request] = [body for body in upstream.chat_requests() if reply.answering(question)(body)]
    return next(entry["content"] for entry in request["messages"] if entry["role"] == "system")


def test_the_model_list_offers_an_empty_default_blank_and_keeps_a_trailing_equals(
    make_user, model_id
):
    with make_user().client() as client:
        listed = client.get("/api/models")
    assert listed.status_code == 200, listed.text
    model = next((entry for entry in listed.json()["data"] if entry["id"] == model_id), None)
    assert model is not None, f"the model {model_id} is not offered to the user"
    fields = {
        field["key"]: field
        for field in model["info"]["meta"].get("chat_variables_schema", {}).get("fields", [])
    }

    assert set(fields) == {"tone", "release", "topic"}, f"the form offers {fields}"
    assert fields["tone"].get("default") == "", (
        f"`default=` is offered as the default {fields['tone'].get('default')!r}, not blank"
    )
    assert fields["release"].get("default") == "v1=", (
        f"`default=v1=` is offered as {fields['release'].get('default')!r}"
    )
    assert fields["topic"]["required"] is True, f"`required` no longer marks a field: {fields}"
    assert fields["tone"]["required"] is False and fields["release"]["required"] is False


def test_an_unfilled_empty_default_reaches_the_model_blank(make_user, upstream, model_id):
    person = make_user()
    first, second = f"Draft the notes {uuid.uuid4().hex[:8]}", f"Again {uuid.uuid4().hex[:8]}"
    upstream.queue(
        reply.text("Drafted.", match=reply.answering(first)),
        reply.text("Drafted again.", match=reply.answering(second)),
    )

    with person.client() as client:
        client.get("/api/models").raise_for_status()  # as the model selector loads
        turn, _ = ask(client, first, model=model_id)
        ask(
            client,
            second,
            model=model_id,
            chat_id=turn.chat_id,
            parent_id=turn.assistant_message_id,
            chat_variables={"tone": "warm", "topic": "harbour"},
        )

    unfilled = _system_sent(upstream, first)
    assert unfilled == "Tone: [] Release: [v1=] Topic: []", (
        f"a chat that filled no variable sent the model {unfilled!r}"
    )
    filled = _system_sent(upstream, second)
    assert filled == "Tone: [warm] Release: [v1=] Topic: [harbour]", (
        f"a chat that filled tone and topic sent the model {filled!r}"
    )
