"""Regression: Chat Overview split linear chats into extra columns and crossed branch lines.

Chat Overview previously laid out nodes in `history.messages` key order with per-depth counters.
When stored messages had children before parents (as happens on Postgres JSONB), linear chats
jumped nodes back to row 0 and split into extra columns. In branched chats with edits and
regenerations, descendants of separate branches interleaved on the same depth row with crossing
edges. Fix 487e2e763 (open-webui/open-webui#35895, PR open-webui/open-webui#35904) traverses the
tree from its roots and assigns each branch its own contiguous span.

Discriminates: passes on dev 487e2e763, fails on dev 222785d71 (out-of-order linear messages jump
to row 0 into multiple columns, and branched subtrees interleave with crossing edges).
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.upstream import MOCK_MODEL_ID
from utils.chat_ui import conversation

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

AXIS_TOLERANCE_PX = 2.0
OVERLAP_TOLERANCE_PX = 1.0


@dataclass(frozen=True)
class _NodeSpec:
    rank: int
    key: str
    role: str
    content: str
    parent_key: str | None


def _message_id(prefix: str, rank: int) -> str:
    # equal-length UUIDs with a shared prefix sort strictly by rank on Postgres JSONB too
    return f"{prefix}-0000-4000-8000-0000000000{rank:02d}"


def _seed_tree_chat(
    account,
    title: str,
    specs: list[_NodeSpec],
    current_key: str,
    model: str = MOCK_MODEL_ID,
) -> str:
    prefix = uuid.uuid4().hex[:8]
    ids = {spec.key: _message_id(prefix, spec.rank) for spec in specs}
    children_by_key: dict[str, list[str]] = {spec.key: [] for spec in specs}
    for spec in specs:
        if spec.parent_key is not None:
            children_by_key[spec.parent_key].append(ids[spec.key])

    base_ts = int(time.time()) - len(specs)
    messages: dict[str, dict] = {}
    for index, spec in enumerate(sorted(specs, key=lambda item: item.rank)):
        message_id = ids[spec.key]
        messages[message_id] = {
            "id": message_id,
            "parentId": ids[spec.parent_key] if spec.parent_key is not None else None,
            "childrenIds": children_by_key[spec.key],
            "role": spec.role,
            "content": spec.content,
            "model": model,
            "timestamp": base_ts + index,
            "done": True,
        }

    chat = {
        "title": title,
        "models": [model],
        "history": {"currentId": ids[current_key], "messages": messages},
    }
    with account.client() as client:
        created = client.post("/api/v1/chats/new", json={"chat": chat})
    assert created.status_code == 200, f"seeding chat {title!r} failed: {created.text}"
    return created.json()["id"]


def _open_overview(page: Page) -> Locator:
    page.get_by_role("button", name="New tab", exact=True).click()
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem").first).to_be_visible()
    menu.get_by_role("menuitem", name=re.compile(r"^Overview\b")).click()
    expect(page.get_by_role("tab", name="Overview", exact=True)).to_have_attribute(
        "aria-selected", "true"
    )
    return page.get_by_role("tabpanel", name="Overview", exact=True)


READ_NODE_BOXES_JS = """(panel, labels) => {
    const elements = Array.from(panel.querySelectorAll('*'));
    const result = {};
    for (const label of labels) {
        let match = null;
        for (const el of elements) {
            if (el.children.length === 0 && (el.textContent || '').trim() === label) {
                match = el;
                break;
            }
        }
        if (!match) {
            continue;
        }
        const card = match.closest('[data-id]') || match;
        const rect = card.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) {
            continue;
        }
        result[label] = {
            left: rect.left,
            top: rect.top,
            right: rect.right,
            bottom: rect.bottom,
            width: rect.width,
            height: rect.height,
            cx: rect.left + rect.width / 2,
            cy: rect.top + rect.height / 2,
        };
    }
    return result;
}"""


def _read_node_boxes(overview: Locator, labels: list[str]) -> dict[str, dict[str, float]]:
    return overview.evaluate(READ_NODE_BOXES_JS, labels)


def _wait_for_all_nodes(overview: Locator, labels: list[str]) -> dict[str, dict[str, float]]:
    expect(overview).to_be_visible()
    handle = overview.element_handle()
    assert handle is not None, "Overview tabpanel handle is missing"
    overview.page.wait_for_function(
        f"""([panel, labels]) => {{
            const read = {READ_NODE_BOXES_JS};
            const boxes = read(panel, labels);
            return labels.every((label) => Boolean(boxes[label]));
        }}""",
        arg=[handle, labels],
    )
    return _read_node_boxes(overview, labels)


def _switch_layout(
    overview: Locator,
    direction: str,
    labels: list[str],
) -> dict[str, dict[str, float]]:
    button_name = "Horizontal Layout" if direction == "horizontal" else "Vertical Layout"
    expected_handle = "left" if direction == "horizontal" else "top"
    overview.get_by_role("button", name=button_name, exact=True).click()
    handle = overview.element_handle()
    assert handle is not None, "Overview tabpanel handle is missing"
    overview.page.wait_for_function(
        f"""([panel, labels, handlePos]) => {{
            const handles = panel.querySelectorAll(`[data-handlepos="${{handlePos}}"]`);
            if (handles.length < labels.length) {{
                return false;
            }}
            const read = {READ_NODE_BOXES_JS};
            const current = read(panel, labels);
            return labels.every((label) => Boolean(current[label]));
        }}""",
        arg=[handle, labels, expected_handle],
    )
    return _read_node_boxes(overview, labels)


def _assert_no_overlap(boxes: dict[str, dict[str, float]], context: str) -> None:
    labels = list(boxes.keys())
    assert labels, f"{context}: no nodes measured"
    for idx, first in enumerate(labels):
        a = boxes[first]
        for second in labels[idx + 1 :]:
            b = boxes[second]
            separated = (
                a["right"] <= b["left"] + OVERLAP_TOLERANCE_PX
                or b["right"] <= a["left"] + OVERLAP_TOLERANCE_PX
                or a["bottom"] <= b["top"] + OVERLAP_TOLERANCE_PX
                or b["bottom"] <= a["top"] + OVERLAP_TOLERANCE_PX
            )
            assert separated, (
                f"{context}: nodes {first!r} and {second!r} overlap on screen ({a} vs {b})"
            )


def _assert_linear_layout(
    boxes: dict[str, dict[str, float]],
    ordered_labels: list[str],
    direction: str,
) -> None:
    assert ordered_labels, "expected at least one message"
    _assert_no_overlap(boxes, f"linear {direction}")
    aligned_axis = "cx" if direction == "vertical" else "cy"
    depth_axis = "cy" if direction == "vertical" else "cx"

    aligned_coords = {label: round(boxes[label][aligned_axis], 1) for label in ordered_labels}
    spread = max(aligned_coords.values()) - min(aligned_coords.values())
    assert spread <= AXIS_TOLERANCE_PX, (
        f"linear chat in {direction} layout split across multiple lines "
        f"({aligned_axis} spread {spread:.1f}px): {aligned_coords}"
    )

    for prev_label, next_label in zip(ordered_labels, ordered_labels[1:]):
        prev_pos = boxes[prev_label][depth_axis]
        next_pos = boxes[next_label][depth_axis]
        assert next_pos > prev_pos, (
            f"linear chat in {direction} layout placed {next_label!r} "
            f"({depth_axis}={next_pos:.1f}) before or on the same level as its parent "
            f"{prev_label!r} ({depth_axis}={prev_pos:.1f})"
        )


def _depths_by_key(specs: list[_NodeSpec]) -> dict[str, int]:
    by_key = {spec.key: spec for spec in specs}
    depths: dict[str, int] = {}

    def depth_of(key: str) -> int:
        if key not in depths:
            parent_key = by_key[key].parent_key
            depths[key] = 0 if parent_key is None else depth_of(parent_key) + 1
        return depths[key]

    for spec in specs:
        depth_of(spec.key)
    return depths


def _assert_tidy_tree_layout(
    boxes: dict[str, dict[str, float]],
    specs: list[_NodeSpec],
    direction: str,
) -> None:
    assert specs, "expected at least one node"
    _assert_no_overlap(boxes, f"branched {direction}")

    depth_axis = "cy" if direction == "vertical" else "cx"
    spread_axis = "cx" if direction == "vertical" else "cy"
    by_key = {spec.key: spec for spec in specs}
    depths = _depths_by_key(specs)

    nodes_by_depth: dict[int, list[_NodeSpec]] = {}
    for spec in specs:
        nodes_by_depth.setdefault(depths[spec.key], []).append(spec)

    sorted_depths = sorted(nodes_by_depth)
    assert len(sorted_depths) >= 2, "tree needs multiple depths"
    depth_positions: dict[int, float] = {}
    for depth in sorted_depths:
        coords = {
            spec.content: round(boxes[spec.content][depth_axis], 1)
            for spec in nodes_by_depth[depth]
        }
        spread = max(coords.values()) - min(coords.values())
        assert spread <= AXIS_TOLERANCE_PX, (
            f"branched {direction}: depth {depth} nodes are not aligned on {depth_axis}: {coords}"
        )
        depth_positions[depth] = sum(coords.values()) / len(coords)

    for prev_depth, next_depth in zip(sorted_depths, sorted_depths[1:]):
        assert depth_positions[next_depth] > depth_positions[prev_depth], (
            f"branched {direction}: depth {next_depth} ({depth_positions[next_depth]:.1f}) "
            f"is not strictly past depth {prev_depth} ({depth_positions[prev_depth]:.1f})"
        )

    edges_by_parent_depth: dict[int, list[tuple[_NodeSpec, _NodeSpec]]] = {}
    for spec in specs:
        if spec.parent_key is not None:
            parent = by_key[spec.parent_key]
            edges_by_parent_depth.setdefault(depths[parent.key], []).append((parent, spec))

    for depth, edges in edges_by_parent_depth.items():
        for idx, (p1, c1) in enumerate(edges):
            for p2, c2 in edges[idx + 1 :]:
                if p1.key == p2.key:
                    continue
                p1_pos = boxes[p1.content][spread_axis]
                p2_pos = boxes[p2.content][spread_axis]
                c1_pos = boxes[c1.content][spread_axis]
                c2_pos = boxes[c2.content][spread_axis]
                if p1_pos < p2_pos:
                    assert c1_pos < c2_pos, (
                        f"branched {direction}: crossing edges at depth {depth}->{depth + 1}: "
                        f"{p1.content!r} ({p1_pos:.1f}) -> {c1.content!r} ({c1_pos:.1f}) crosses "
                        f"{p2.content!r} ({p2_pos:.1f}) -> {c2.content!r} ({c2_pos:.1f})"
                    )
                elif p2_pos < p1_pos:
                    assert c2_pos < c1_pos, (
                        f"branched {direction}: crossing edges at depth {depth}->{depth + 1}: "
                        f"{p2.content!r} ({p2_pos:.1f}) -> {c2.content!r} ({c2_pos:.1f}) crosses "
                        f"{p1.content!r} ({p1_pos:.1f}) -> {c1.content!r} ({c1_pos:.1f})"
                    )

    children_by_parent: dict[str | None, list[_NodeSpec]] = {}
    for spec in specs:
        children_by_parent.setdefault(spec.parent_key, []).append(spec)

    def subtree_span(key: str) -> tuple[float, float]:
        pos = boxes[by_key[key].content][spread_axis]
        low, high = pos, pos
        for child in children_by_parent.get(key, []):
            child_low, child_high = subtree_span(child.key)
            low = min(low, child_low)
            high = max(high, child_high)
        return low, high

    for parent_key, siblings in children_by_parent.items():
        if parent_key is not None:
            parent = by_key[parent_key]
            child_coords = [boxes[child.content][spread_axis] for child in siblings]
            parent_pos = boxes[parent.content][spread_axis]
            assert (
                min(child_coords) - AXIS_TOLERANCE_PX
                <= parent_pos
                <= max(child_coords) + AXIS_TOLERANCE_PX
            ), (
                f"branched {direction}: parent {parent.content!r} ({parent_pos:.1f}) sits outside "
                f"its children's span [{min(child_coords):.1f}, {max(child_coords):.1f}]"
            )

        spans = [(sibling, subtree_span(sibling.key)) for sibling in siblings]
        for idx, (first, (low_a, high_a)) in enumerate(spans):
            for second, (low_b, high_b) in spans[idx + 1 :]:
                assert high_a < low_b or high_b < low_a, (
                    f"branched {direction}: sibling subtrees under {parent_key or 'roots'} "
                    f"interleave on {spread_axis}: {first.content!r} [{low_a:.1f}, {high_a:.1f}] "
                    f"overlaps {second.content!r} [{low_b:.1f}, {high_b:.1f}]"
                )


def test_linear_chat_with_out_of_order_messages_renders_as_a_single_column(make_user, page_for):
    account = make_user()
    # Children carry lower ranks than parents, matching Postgres JSONB key order.
    specs = [
        _NodeSpec(rank=60, key="u1", role="user", content="Turn one prompt", parent_key=None),
        _NodeSpec(rank=50, key="a1", role="assistant", content="Turn one reply", parent_key="u1"),
        _NodeSpec(rank=40, key="u2", role="user", content="Turn two prompt", parent_key="a1"),
        _NodeSpec(rank=30, key="a2", role="assistant", content="Turn two reply", parent_key="u2"),
        _NodeSpec(rank=20, key="u3", role="user", content="Turn three prompt", parent_key="a2"),
        _NodeSpec(rank=10, key="a3", role="assistant", content="Turn three reply", parent_key="u3"),
    ]
    ordered_labels = [spec.content for spec in specs]
    chat_id = _seed_tree_chat(account, "Linear out-of-order chat", specs, current_key="a3")

    page = page_for(account, path=f"/c/{chat_id}")
    expect(conversation(page).get_by_text("Turn three reply")).to_be_visible()

    overview = _open_overview(page)
    vertical_boxes = _wait_for_all_nodes(overview, ordered_labels)
    _assert_linear_layout(vertical_boxes, ordered_labels, "vertical")

    horizontal_boxes = _switch_layout(overview, "horizontal", ordered_labels)
    _assert_linear_layout(horizontal_boxes, ordered_labels, "horizontal")

    restored_boxes = _switch_layout(overview, "vertical", ordered_labels)
    _assert_linear_layout(restored_boxes, ordered_labels, "vertical")


def test_branched_chat_groups_subtrees_without_crossing_edges(make_user, page_for):
    account = make_user()
    # Interleaved ranks across sibling parents at depth 2 and 3 match edits and regenerations.
    specs = [
        _NodeSpec(rank=10, key="u1", role="user", content="First topic question", parent_key=None),
        _NodeSpec(
            rank=11, key="u1_edit", role="user", content="Edited root question", parent_key=None
        ),
        _NodeSpec(
            rank=20,
            key="a1_orig",
            role="assistant",
            content="Original first reply",
            parent_key="u1",
        ),
        _NodeSpec(
            rank=21,
            key="a1_regen",
            role="assistant",
            content="Regenerated first reply",
            parent_key="u1",
        ),
        _NodeSpec(
            rank=22,
            key="a1_edit",
            role="assistant",
            content="Reply to edited root",
            parent_key="u1_edit",
        ),
        _NodeSpec(
            rank=30,
            key="u2_regen",
            role="user",
            content="Regenerated branch follow-up",
            parent_key="a1_regen",
        ),
        _NodeSpec(
            rank=31,
            key="u2_orig",
            role="user",
            content="Original branch follow-up",
            parent_key="a1_orig",
        ),
        _NodeSpec(
            rank=32,
            key="u2_edit",
            role="user",
            content="Follow-up on edited root",
            parent_key="a1_edit",
        ),
        _NodeSpec(
            rank=33,
            key="u2_orig_edit",
            role="user",
            content="Edited original follow-up",
            parent_key="a1_orig",
        ),
        _NodeSpec(
            rank=40,
            key="a2_regen",
            role="assistant",
            content="Regenerated branch answer",
            parent_key="u2_regen",
        ),
        _NodeSpec(
            rank=41,
            key="a2_orig",
            role="assistant",
            content="Original branch answer",
            parent_key="u2_orig",
        ),
        _NodeSpec(
            rank=42,
            key="a2_edit",
            role="assistant",
            content="Answer on edited root",
            parent_key="u2_edit",
        ),
        _NodeSpec(
            rank=43,
            key="a2_orig_edit",
            role="assistant",
            content="Edited branch answer",
            parent_key="u2_orig_edit",
        ),
    ]
    labels = [spec.content for spec in specs]
    chat_id = _seed_tree_chat(account, "Branched overview chat", specs, current_key="a2_edit")

    page = page_for(account, path=f"/c/{chat_id}")
    expect(conversation(page).get_by_text("Answer on edited root")).to_be_visible()

    overview = _open_overview(page)
    vertical_boxes = _wait_for_all_nodes(overview, labels)
    _assert_tidy_tree_layout(vertical_boxes, specs, "vertical")

    horizontal_boxes = _switch_layout(overview, "horizontal", labels)
    _assert_tidy_tree_layout(horizontal_boxes, specs, "horizontal")

    overview.get_by_role("button", name="fit view").click()
    handle = overview.element_handle()
    assert handle is not None, "Overview tabpanel handle is missing"
    overview.page.wait_for_function(
        f"""([panel, label]) => {{
            const read = {READ_NODE_BOXES_JS};
            const box = read(panel, [label])[label];
            if (!box) return false;
            return (
                box.left >= 0 && box.top >= 0
                && box.right <= window.innerWidth && box.bottom <= window.innerHeight
            );
        }}""",
        arg=[handle, "Original branch answer"],
    )
    fitted_boxes = _read_node_boxes(overview, labels)
    target_box = fitted_boxes["Original branch answer"]
    # xyflow places nodes inside a CSS-scaled viewport where locator.click reports not visible
    page.mouse.click(target_box["cx"], target_box["cy"])
    expect(conversation(page).get_by_text("Original branch answer")).to_be_visible()
    expect(conversation(page).get_by_text("Original branch follow-up")).to_be_visible()
    expect(conversation(page).get_by_text("Answer on edited root")).to_have_count(0)
