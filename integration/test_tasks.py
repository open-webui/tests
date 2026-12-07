"""API integration tests for /api/v1/system_model/*.

Targets known regressions in the task-orchestration endpoints — title
generation, follow-ups, tags, etc.
"""

import pytest


@pytest.fixture
def title_generation_on(admin, preserve) -> None:
    """The shared instance keeps title generation off; this test needs the endpoint live."""
    preserve("tasks")
    with admin.client() as client:
        current_resp = client.get("/api/v1/system_model/config")
        assert current_resp.status_code == 200, current_resp.text
        enabled = {**current_resp.json(), "ENABLE_TITLE_GENERATION": True}
        client.post("/api/v1/system_model/config/update", json=enabled).raise_for_status()


@pytest.mark.api
@pytest.mark.auth_required
@pytest.mark.regression
@pytest.mark.requires_source
def test_generate_title_does_not_404_on_empty_model(make_user, title_generation_on: None):
    """Regression for open-webui/open-webui#24604.

    In v0.9.4-v0.9.5 (before e5c8f8110), the Sidebar's title-regenerate
    button could send an empty `model` to /api/v1/system_model/title/completions
    when the active branch of an edited chat referenced a model the
    sidebar couldn't resolve. The backend then fell through to the
    `if model_id not in models:` check and returned

        404 Not Found  {"detail": "Model '' was not found"}

    which surfaced as an unhelpful toast in the UI.

    Fixed in e5c8f8110 by gating the empty-model case earlier with a
    400 + a specific message ("No model specified for title generation
    ...").
    """
    with make_user().client() as client:
        resp = client.post(
            "/api/v1/system_model/title/completions",
            json={
                "model": "",
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

    try:
        body = resp.json()
    except ValueError:
        body = {}
    detail = body.get("detail", "") if isinstance(body, dict) else ""

    assert "Model '' was not found" not in detail, (
        f"Regression of open-webui/open-webui#24604: empty model_id still "
        f"falls through to the model-not-found check.\n"
        f"HTTP {resp.status_code}: {detail!r}"
    )
    assert resp.status_code == 400, (
        f"Expected HTTP 400 for empty model on title generation, got HTTP {resp.status_code}: "
        f"{resp.text}"
    )
    assert "No model specified" in detail or "model" in detail.lower(), (
        f"400 response detail should explain the missing-model case, got: {detail!r}"
    )
