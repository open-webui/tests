"""Journey: narrowing a workspace list by owner, access and tag, seen through the API.

The Models, Prompts, Knowledge, Skills, Notes and Automations pages share one Filter menu. Its
Owner picker comes from `GET /owners` of each resource (the account itself first, then the others
by name, and only people whose items the account can see), and the list routes take `owner_ids`
(repeated). The lists of models, prompts, knowledge, skills and notes take `permission` too, where
`write` keeps the account's own items and the ones shared for editing and `read_only` keeps the
ones it may only read, a public read grant included. Models and prompts also take `tag`
(repeated): an item with any of the tags is listed, an empty tag stands for the untagged items,
and a tag matches tags only. More than 50 owners or tags is refused with 422. The Notes list shows
the notes the account can write until it is asked for `read_only`.

Discriminates: passes on dev 55b4ea435; in a backend copy, each list ignoring `owner_ids` turns
the owner test red for that kind, the owner routes without the account first or listing the owners
of private items turn the owners test red, `permission` ignored or the public read grant left out
of `read_only` turns the access test red, the tag filter ignoring the empty tag or matching any
quoted text in the item turns the tag test red, and a missing size limit turns the limit test red.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Callable

import httpx
import pytest

from harness import automations as auto
from harness.access import grant, make_group
from harness.actors import Actor, create_user
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

EVERYONE_READS = grant("user", "*", "read")
MAKERS = {
    "workspace": {"models": True, "prompts": True, "knowledge": True, "skills": True},
    "sharing": {
        "automations": True,
        "public_models": True,
        "public_prompts": True,
        "public_knowledge": True,
        "public_skills": True,
        "public_notes": True,
    },
    "features": {"automations": True, "notes": True},
}


def _suffix() -> str:
    return uuid.uuid4().hex[:8]


def _created(response: httpx.Response) -> str:
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _model(client: httpx.Client, name: str, tags: list[str], note: str) -> str:
    return _created(
        client.post(
            "/api/v1/models/create",
            json={
                "id": f"filters-{_suffix()}",
                "base_model_id": MOCK_MODEL_ID,
                "name": name,
                "meta": {"description": note, "tags": [{"name": tag} for tag in tags]},
                "params": {},
            },
        )
    )


def _prompt(client: httpx.Client, name: str, tags: list[str], note: str) -> str:
    return _created(
        client.post(
            "/api/v1/prompts/create",
            json={"command": f"filters-{_suffix()}", "name": name, "content": note, "tags": tags},
        )
    )


def _knowledge(client: httpx.Client, name: str, tags: list[str], note: str) -> str:
    return _created(
        client.post("/api/v1/knowledge/create", json={"name": name, "description": note})
    )


def _skill(client: httpx.Client, name: str, tags: list[str], note: str) -> str:
    return _created(
        client.post(
            "/api/v1/skills/create",
            json={
                "id": f"filters-{_suffix()}",
                "name": name,
                "description": note,
                "content": "Say hello.",
            },
        )
    )


def _automation(client: httpx.Client, name: str, tags: list[str], note: str) -> str:
    return _created(client.post("/api/v1/automations/create", json=auto.form(note, name=name)))


def _note(client: httpx.Client, name: str, tags: list[str], note: str) -> str:
    return _created(
        client.post("/api/v1/notes/create", json={"title": name, "data": {"content": {"md": note}}})
    )


@dataclass(frozen=True)
class Kind:
    name: str
    create: Callable[[httpx.Client, str, list[str], str], str]
    list_path: str
    owners_path: str
    share_path: str  # with `{id}`
    share_id_in_body: bool = False
    access_filter: bool = True  # takes `permission` and lists public read grants
    tag_param: str | None = None
    # the permission the list shows when none is asked for
    default_permission: str | None = None


MODELS = Kind(
    "models",
    _model,
    "/api/v1/models/list",
    "/api/v1/models/owners",
    "/api/v1/models/model/access/update",
    share_id_in_body=True,
    tag_param="tag",
)
PROMPTS = Kind(
    "prompts",
    _prompt,
    "/api/v1/prompts/list",
    "/api/v1/prompts/owners",
    "/api/v1/prompts/id/{id}/access/update",
    tag_param="tag",
)
KNOWLEDGE = Kind(
    "knowledge",
    _knowledge,
    "/api/v1/knowledge/search",
    "/api/v1/knowledge/owners",
    "/api/v1/knowledge/{id}/access/update",
)
SKILLS = Kind(
    "skills",
    _skill,
    "/api/v1/skills/list",
    "/api/v1/skills/owners",
    "/api/v1/skills/id/{id}/access/update",
)
NOTES = Kind(
    "notes",
    _note,
    "/api/v1/notes/search",
    "/api/v1/notes/owners",
    "/api/v1/notes/{id}/access/update",
    default_permission="write",
)
AUTOMATIONS = Kind(
    "automations",
    _automation,
    "/api/v1/automations/list",
    "/api/v1/automations/owners",
    "/api/v1/automations/{id}/access/update",
    access_filter=False,
)

ALL_KINDS = [MODELS, PROMPTS, KNOWLEDGE, SKILLS, NOTES, AUTOMATIONS]
ACCESS_KINDS = [kind for kind in ALL_KINDS if kind.access_filter]
TAG_KINDS = [kind for kind in ALL_KINDS if kind.tag_param]


def _ids(kinds: list[Kind]) -> list[str]:
    return [kind.name for kind in kinds]


@dataclass
class Scene:
    """Who sees what: `viewer` is the account under test, `items` maps a label to an item id."""

    kind: Kind
    viewer: Actor
    people: dict[str, Actor]
    items: dict[str, str]
    tags: tuple[str, str]
    # what the viewer sees with each access level
    readable: frozenset[str]
    writable: frozenset[str]
    read_only: frozenset[str]

    def labels(self, ids: set[str]) -> set[str]:
        names = {item_id: label for label, item_id in self.items.items()}
        return {names[item_id] for item_id in ids if item_id in names}


def _share(client: httpx.Client, kind: Kind, item_id: str, grants: list[dict]) -> None:
    body = {"access_grants": grants}
    if kind.share_id_in_body:
        body["id"] = item_id
    shared = client.post(kind.share_path.format(id=item_id), json=body)
    assert shared.status_code == 200, shared.text


def _build_scene(instance, admin: Actor, kind: Kind) -> Scene:
    suffix = _suffix()
    viewer = create_user(instance, name=f"Zed viewer {suffix}")
    alice = create_user(instance, name=f"Alice {suffix}")
    bob = create_user(instance, name=f"Bob {suffix}")
    carol = create_user(instance, name=f"Carol {suffix}")
    people = {"viewer": viewer, "alice": alice, "bob": bob, "carol": carol}
    make_group(admin, [viewer, alice, bob, carol], MAKERS)
    team = make_group(admin, [viewer])
    first, second = f"first-{suffix}", f"second-{suffix}"
    read_write = lambda principal: [  # noqa: E731
        grant(*principal, "read"),
        grant(*principal, "write"),
    ]

    # label: (owner, tags, grants)
    plan: dict[str, tuple[Actor, list[str], list[dict]]] = {
        "own": (viewer, [first], []),
        "alice edits": (alice, [second], read_write(("user", viewer.id))),
        "alice reads": (alice, [], [grant("user", viewer.id, "read")]),
        "bob team edits": (bob, [first, second], read_write(("group", team))),
        "bob team reads": (bob, [f"other-{suffix}"], [grant("group", team, "read")]),
        "bob private": (bob, [first], []),
        "carol private": (carol, [first], []),
    }
    if kind.access_filter:
        plan["alice public"] = (alice, [first], [EVERYONE_READS])
    if kind.tag_param:
        # untagged, with the tag's words in its text, so only a filter matching text lists it
        plan["decoy"] = (viewer, [], [])

    items: dict[str, str] = {}
    for label, (owner, tags, grants) in plan.items():
        note = first if label == "decoy" else f"about {label}"
        with owner.client() as client:
            item_id = kind.create(client, f"{label} {suffix}", tags, note)
            if grants:
                _share(client, kind, item_id, grants)
        items[label] = item_id

    own = {"own", "decoy"} & set(plan)
    edits = {"alice edits", "bob team edits"}
    reads = {"alice reads", "bob team reads", "alice public"} & set(plan)
    readable = own | edits | reads
    writable = own | edits
    if kind.default_permission == "write":
        readable = writable
    return Scene(
        kind,
        viewer,
        people,
        items,
        (first, second),
        frozenset(readable),
        frozenset(writable),
        frozenset(reads),
    )


@pytest.fixture(scope="module")
def scene_of(instance, admin):
    built: dict[str, Scene] = {}

    def get(kind: Kind) -> Scene:
        if kind.name not in built:
            built[kind.name] = _build_scene(instance, admin, kind)
        return built[kind.name]

    yield get
    # a public skill left on the shared instance adds a context round to every later chat
    for scene in built.values():
        if "alice public" in scene.items:
            with scene.people["alice"].client() as client:
                _share(client, scene.kind, scene.items["alice public"], [])


def _listed(scene: Scene, **params) -> set[str]:
    """The labels of the scene's items on every page of the viewer's list under `params`."""
    found: set[str] = set()
    with scene.viewer.client() as client:
        for page in range(1, 40):
            answered = client.get(scene.kind.list_path, params={**params, "page": page})
            assert answered.status_code == 200, answered.text
            body = answered.json()
            found |= {item["id"] for item in body["items"]}
            if not body["items"] or len(found) >= body["total"]:
                break
    return scene.labels(found)


def _ask(scene: Scene, path: str, **params) -> httpx.Response:
    with scene.viewer.client() as client:
        return client.get(path, params=params)


# ------------------------------------------------------------------ owner


@pytest.mark.parametrize("kind", ALL_KINDS, ids=_ids(ALL_KINDS))
def test_the_owner_filter_lists_only_what_the_picked_people_own(scene_of, kind):
    scene = scene_of(kind)
    alice, bob, carol, viewer = (
        scene.people[name].id for name in ("alice", "bob", "carol", "viewer")
    )
    shown = scene.readable

    def owned_by(*prefixes: str) -> set[str]:
        return {label for label in shown if label.split()[0] in prefixes}

    everything = _listed(scene)
    assert everything == shown, (
        f"the unfiltered {kind.name} list shows {sorted(everything)}, expected {sorted(shown)}"
    )
    cases = {
        "one other person": ([alice], owned_by("alice")),
        "two people": ([alice, bob], owned_by("alice", "bob")),
        "the account itself": ([viewer], owned_by("own", "decoy")),
        "a person with private items only": ([carol], set()),
        "the account and another": ([viewer, bob], owned_by("own", "decoy", "bob")),
    }
    for case, (owner_ids, expected) in cases.items():
        got = _listed(scene, owner_ids=owner_ids)
        assert got == expected, (
            f"{kind.name} list with owner_ids for {case} shows {sorted(got)}, "
            f"expected {sorted(expected)}"
        )


@pytest.mark.parametrize("kind", ALL_KINDS, ids=_ids(ALL_KINDS))
def test_the_owner_picker_lists_you_first_and_only_people_whose_items_you_see(scene_of, kind):
    scene = scene_of(kind)
    answered = _ask(scene, kind.owners_path)
    assert answered.status_code == 200, answered.text
    owners = answered.json()
    ours = [owner for owner in owners if owner["id"] in {p.id for p in scene.people.values()}]
    ids = [owner["id"] for owner in owners]

    assert ids[0] == scene.viewer.id, (
        f"the {kind.name} owner picker does not put the account first: "
        f"{[owner['name'] for owner in owners][:5]}"
    )
    assert [owner["id"] for owner in ours] == [
        scene.viewer.id,
        scene.people["alice"].id,
        scene.people["bob"].id,
    ], f"the {kind.name} owner picker shows {[owner['name'] for owner in ours]}"
    assert scene.people["carol"].id not in ids, (
        f"the {kind.name} owner picker names a person who owns only private items"
    )
    assert {owner["id"]: owner["name"] for owner in ours} == {
        person.id: person.name
        for person in (scene.viewer, scene.people["alice"], scene.people["bob"])
    }


def test_the_notes_owner_picker_names_the_owners_of_read_only_notes_when_asked(scene_of):
    scene = scene_of(NOTES)
    answered = _ask(scene, NOTES.owners_path, permission="read_only")
    assert answered.status_code == 200, answered.text
    ids = [owner["id"] for owner in answered.json()]

    assert scene.people["alice"].id in ids and scene.people["bob"].id in ids
    assert scene.people["carol"].id not in ids


# ------------------------------------------------------------------ access


@pytest.mark.parametrize("kind", ACCESS_KINDS, ids=_ids(ACCESS_KINDS))
def test_write_lists_your_items_and_the_ones_shared_for_editing(scene_of, kind):
    scene = scene_of(kind)

    got = _listed(scene, permission="write")

    assert got == scene.writable, (
        f"the {kind.name} list under Write shows {sorted(got)}, expected {sorted(scene.writable)}"
    )


@pytest.mark.parametrize("kind", ACCESS_KINDS, ids=_ids(ACCESS_KINDS))
def test_read_only_lists_what_is_shared_for_reading_and_never_your_own(scene_of, kind):
    scene = scene_of(kind)

    got = _listed(scene, permission="read_only")

    assert got == scene.read_only, (
        f"the {kind.name} list under Read Only shows {sorted(got)}, "
        f"expected {sorted(scene.read_only)}"
    )


@pytest.mark.parametrize("kind", ACCESS_KINDS, ids=_ids(ACCESS_KINDS))
def test_access_and_owner_filters_work_together(scene_of, kind):
    scene = scene_of(kind)
    alice = scene.people["alice"].id

    read_only = _listed(scene, permission="read_only", owner_ids=[alice])
    write = _listed(scene, permission="write", owner_ids=[alice])

    assert read_only == {"alice reads", "alice public"} & scene.read_only
    assert write == {"alice edits"}


# ------------------------------------------------------------------ tags


@pytest.mark.parametrize("kind", TAG_KINDS, ids=_ids(TAG_KINDS))
def test_the_tag_filter_lists_items_with_any_picked_tag_and_an_empty_tag_the_untagged(
    scene_of, kind
):
    scene = scene_of(kind)
    first, second = scene.tags
    tagged_first = {"own", "bob team edits", "alice public"}
    tagged_second = {"alice edits", "bob team edits"}
    untagged = {"alice reads"}
    param = kind.tag_param

    cases = {
        "the first tag": ({param: [first]}, tagged_first),
        "the second tag": ({param: [second]}, tagged_second),
        "both tags": ({param: [first, second]}, tagged_first | tagged_second),
        "the empty tag": ({param: [""]}, untagged),
        "a tag and the empty tag": ({param: [second, ""]}, tagged_second | untagged),
        "a tag nobody uses": ({param: [f"unused-{_suffix()}"]}, set()),
    }
    for case, (params, expected) in cases.items():
        got = _listed(scene, **params) - {"decoy"}
        assert got == expected, (
            f"{kind.name} list filtered by {case} shows {sorted(got)}, expected {sorted(expected)}"
        )


@pytest.mark.parametrize("kind", TAG_KINDS, ids=_ids(TAG_KINDS))
def test_an_untagged_item_that_mentions_the_tag_in_its_text_is_not_listed_under_it(scene_of, kind):
    """Red for models on dev and v0.14.0, reported as open-webui/open-webui#36383."""
    scene = scene_of(kind)

    under_tag = _listed(scene, **{kind.tag_param: [scene.tags[0]]})
    untagged = _listed(scene, **{kind.tag_param: [""]})

    assert "decoy" not in under_tag, (
        f"the {kind.name} list filtered by a tag also lists an untagged item whose text "
        "only says the same word"
    )
    assert "decoy" in untagged


@pytest.mark.parametrize("kind", TAG_KINDS, ids=_ids(TAG_KINDS))
def test_tag_owner_and_access_filters_narrow_together(scene_of, kind):
    scene = scene_of(kind)
    first, second = scene.tags
    alice = scene.people["alice"].id

    assert _listed(scene, **{kind.tag_param: [first]}, owner_ids=[alice]) == {"alice public"}
    assert _listed(scene, **{kind.tag_param: [first, second]}, permission="read_only") == {
        "alice public"
    }
    assert _listed(scene, **{kind.tag_param: [""]}, permission="read_only") == {"alice reads"}


# ------------------------------------------------------------------ limits


@pytest.mark.parametrize("kind", ALL_KINDS, ids=_ids(ALL_KINDS))
def test_more_than_fifty_owners_are_refused_and_fifty_are_not(scene_of, kind):
    scene = scene_of(kind)

    fifty = _ask(scene, kind.list_path, owner_ids=[f"nobody-{n}" for n in range(50)])
    fifty_one = _ask(scene, kind.list_path, owner_ids=[f"nobody-{n}" for n in range(51)])

    assert fifty.status_code == 200, fifty.text
    assert fifty.json()["items"] == []
    assert fifty_one.status_code == 422, (
        f"{kind.name} answered {fifty_one.status_code} to 51 owners, not 422"
    )


@pytest.mark.parametrize("kind", TAG_KINDS, ids=_ids(TAG_KINDS))
def test_more_than_fifty_tags_are_refused_and_fifty_are_not(scene_of, kind):
    scene = scene_of(kind)
    param = kind.tag_param

    fifty = _ask(scene, kind.list_path, **{param: [f"tag-{n}" for n in range(50)]})
    fifty_one = _ask(scene, kind.list_path, **{param: [f"tag-{n}" for n in range(51)]})

    assert fifty.status_code == 200, fifty.text
    assert fifty_one.status_code == 422, (
        f"{kind.name} answered {fifty_one.status_code} to 51 tags, not 422"
    )
