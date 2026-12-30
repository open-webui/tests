"""Journey: every route refuses the accounts below the role its source asks for.

Each route in the live `/openapi.json` gets its required role from the backend source: the
route's `Depends(...)` chain, read with `ast` and followed through dependency functions its
module defines. A plain user is then refused on every admin-only route, and a pending account
and a signed-out client on every route that wants a verified user. The request carries a body
that fails validation, so a route that skipped its check answers 422 or better, never 401.
Saving a chat's view checked its body first and answered both with 422
(open-webui/open-webui#33883). Teams, off by default, answer every request 404 before any role
check, so the sweeps switch them on to reach the team routes' own checks. The runtimes router is
only mounted outside OFFLINE_MODE, which the harness sets, so the sweeps run on an instance of
their own that switches it on.

A route declared with `include_in_schema=False`, an old path kept for existing API clients, is
swept like the rest; only its absence from the schema is excused.

A route the classifier cannot read, and a route with no auth dependency at all, fail unless
the short tables below name them with a reason, and must still refuse a signed-out client.

Discriminates: in a backend copy, removing `user=Depends(get_admin_user)` from
`/api/v1/configs/export` turns `test_every_route_has_a_known_role` (the route reads as public)
and `test_a_signed_out_client_is_refused_every_signed_in_route` (HTTP 200) red; swapping it for
a module-local dependency that checks nothing turns the same two red (no role the sweep knows),
and so does dropping `get_human_user` from `GET /api/v1/auths/sessions`, a router auths mounts;
letting `get_admin_user` pass a user and `get_verified_user` pass a pending account turns the
user and pending sweeps red; switching `/api/v1/models/base` to `get_verified_user` leaves the
user sweep green and turns `test_no_pinned_admin_route_was_opened_to_users` red, as it does for
`/api/v1/teams/all`; importing `get_verified_user` as `get_admin_user` in the teams router turns
the user sweep red (HTTP 200 for `/api/v1/teams/all`). On dev
d22c4449c, a browser ticket check that takes any token the instance signed turns the session case
of `test_a_terminal_browser_frame_wants_a_browser_ticket` red, and no ticket check turns both red.
On dev 40dfd56cc, booting the sweep's instance without `ENABLE_RUNTIMES` turns
`test_every_declared_route_is_served` red (the runtimes routes are missing), and importing
`get_verified_user` as `get_admin_user` in the runtimes router turns the user sweep red.
On dev 5168c0b61, dropping the `artifact_view` type check in `get_artifact_page` turns the session
case of `test_an_artifact_frame_wants_an_artifact_ticket` red, and removing the token check turns
both red.
On dev cbfec02ec, which reads a body before it checks the login, the broken body turns
`test_a_signed_out_client_is_refused_every_signed_in_route` red (HTTP 422).
On dev cc030a8f62~1, signed-out `/api/version` and `/api/config` return `version` and
`deployment_id` without `Cache-Control: private, no-store`, turning
`test_version_and_config_redact_deployment_details_when_signed_out` red.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import httpx
import pytest

from harness.actors import admin_of, create_user
from harness.instance import LaunchedInstance, resolve_backend
from harness.teams import enable_teams

pytestmark = [pytest.mark.journey, pytest.mark.slow, pytest.mark.api, pytest.mark.requires_source]

ROLE_OF_DEPENDENCY = {
    "get_admin_user": "admin",
    "get_verified_user": "verified",
    "get_current_user": "signed_in",
    # a session token, not an API key, on top of get_current_user (24e30d1cb)
    "get_human_user": "signed_in",
    # an external app's signed token, never a user's session
    "get_verified_app": "app",
}
ROLE_STRENGTH = ["public", "signed_in", "app", "verified", "admin"]
# dependencies that neither grant nor check a role
NEUTRAL_DEPENDENCIES = {"get_async_session", "get_session"}
HTTP_METHODS = {"get", "post", "put", "patch", "delete"}
PATH_CONVERTER = re.compile(r"\{([^}:]+):[^}]+\}")
# a JSON string where handlers want an object, a form or nothing: validation fails if reached
INVALID_BODY = b'"not the body this route wants"'
# cut off in the middle: only a server that reads the body before the login check answers 422
BROKEN_BODY = b'{"cut": "of'
REFUSED = {401, 403}

BROWSER_VIEW = "/api/v1/machines/{server_id}/browser/view/{sid}/{browser_token}/{path}"
ARTIFACT_VIEW = "/api/v1/artifacts/view/{token}/{path}"

# Routes that need no account, by (method, path): why.
PUBLIC_ROUTES = {
    ("GET", "/health"): "the load balancer's probe",
    ("GET", "/health/db"): "the load balancer's probe",
    ("GET", "/ready"): "the load balancer's probe",
    ("GET", "/ollama/"): "a static status probe",
    ("GET", "/api/version"): "the sign-in page reads it",
    ("GET", "/api/changelog"): "the sign-in page reads it",
    ("GET", "/api/config"): "the sign-in page reads it; it adds more for a valid token",
    ("GET", "/manifest.json"): "the browser fetches it before sign-in",
    ("GET", "/opensearch.xml"): "the browser fetches it before sign-in",
    ("POST", "/api/v1/auths/signin"): "signs in",
    ("POST", "/api/v1/auths/signup"): "signs up, gated by the signup setting",
    ("POST", "/api/v1/auths/ldap"): "signs in",
    ("POST", "/api/v1/auths/signout"): "signs out whatever cookie it gets",
    ("POST", "/api/v1/auths/oauth/{provider}/token/exchange"): "signs in, off by default",
    ("POST", "/api/v1/auths/mfa/challenge"): "resumes a sign-in from its challenge cookie",
    ("POST", "/api/v1/auths/mfa/enroll/start"): "a sign-in's challenge token authorizes it",
    ("POST", "/api/v1/auths/mfa/enroll/confirm"): "a sign-in's challenge token authorizes it",
    ("POST", "/api/v1/auths/mfa/verify"): "a sign-in's challenge token authorizes it",
    ("POST", "/api/v1/auths/mfa/recover"): "a challenge and an admin's reset token authorize it",
    ("POST", "/api/v1/auths/sessions/requests"): "a native app opens a sign-in to approve",
    ("POST", "/api/v1/auths/sessions/exchange"): "an approved login code and its verifier",
    ("POST", "/api/v1/auths/sessions/refresh"): "a native app's refresh token",
    ("POST", "/api/v1/auths/sessions/refresh/browser"): "a browser's refresh cookie",
    ("POST", "/api/v1/auths/sessions/{session_id}/login"): "marks the device to approve after SSO",
    ("GET", "/oauth/{provider}/login"): "starts an OAuth sign-in",
    ("GET", "/oauth/{provider}/reauth"): "an SSO identity check a signed-in page started",
    ("GET", "/oauth/{provider}/login/callback"): "the provider redirects here",
    ("GET", "/oauth/{provider}/callback"): "the provider redirects here",
    ("GET", "/oauth/clients/{client_id}/metadata"): "an OAuth server fetches client metadata",
    ("GET", "/oauth/clients/{client_id}/callback"): "a tool server's provider redirects here",
    ("POST", "/oauth/backchannel-logout"): "the provider calls it with a signed token",
    ("POST", "/api/v1/channels/webhooks/{webhook_id}/{token}"): "the path carries the secret",
    ("GET", "/api/v1/automations/hooks/{id}/{token}"): "the path carries the secret",
    ("POST", "/api/v1/automations/hooks/{id}/{token}"): "the path carries the secret",
    ("GET", "/api/v1/calendars/{calendar_id}/publish/{token}.ics"): "the path carries the secret",
    **{
        (method, BROWSER_VIEW): "a terminal browser frame; the path carries a signed ticket"
        for method in ("GET", "POST", "PUT", "PATCH", "DELETE")
    },
    ("GET", ARTIFACT_VIEW): "a sandboxed artifact frame, the path carries a signed ticket",
}

# Routes whose role the dependency chain does not tell, by (method, path): how they check.
CHECKED_IN_HANDLER = {
    ("GET", "/api/v1/chats/share/{share_id}"): "a share open to anyone needs no account",
    ("POST", "/api/v1/channels/webhooks/{webhook_id}/{token}"): "the path carries the secret",
}

# the harness runs in OFFLINE_MODE, which turns runtimes off unless they are asked for
SWEEP_ENV = {"ENABLE_RUNTIMES": "true"}

# Router modules the sweep's instance does not mount: why.
UNMOUNTED_ROUTERS = {
    "scim": "ENABLE_SCIM is off on the sweep's instance",
    "saml": "SAML_IDP_METADATA_URL is unset on the sweep's instance",
}

PINNED_ADMIN_ROUTES = Path(__file__).with_name("admin_routes.txt")


def _dependency_name(default: ast.expr) -> str | None:
    """`name` for a `Depends(name)` default, else None."""
    if not isinstance(default, ast.Call):
        return None
    callee = default.func
    callee_name = callee.id if isinstance(callee, ast.Name) else getattr(callee, "attr", None)
    if callee_name != "Depends" or not default.args:
        return None
    target = default.args[0]
    return target.id if isinstance(target, ast.Name) else ast.unparse(target)


def _dependencies_of(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    arguments = function.args
    defaults = [*arguments.defaults, *(d for d in arguments.kw_defaults if d is not None)]
    return [name for default in defaults if (name := _dependency_name(default))]


def _role_of(function, module_functions: dict, seen: frozenset = frozenset()) -> str | None:
    """The strongest role the function's dependencies demand, None when one cannot be read."""
    roles = []
    unreadable = False
    for name in _dependencies_of(function):
        if name in ROLE_OF_DEPENDENCY:
            roles.append(ROLE_OF_DEPENDENCY[name])
        elif name in NEUTRAL_DEPENDENCIES:
            continue
        elif name in module_functions and name not in seen:
            role = _role_of(module_functions[name], module_functions, seen | {name})
            # a dependency of the module's own that demands no known role may check anything
            if role in (None, "public"):
                unreadable = True
            else:
                roles.append(role)
        else:
            unreadable = True
    if roles:
        return max(roles, key=ROLE_STRENGTH.index)
    return None if unreadable else "public"


def _module_constants(tree: ast.Module) -> dict[str, ast.expr]:
    return {
        target.id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def _methods_of(decorator: ast.Call, constants: dict[str, ast.expr]) -> list[str]:
    """`@<router>.get(...)` gives GET; `@<router>.api_route(..., methods=...)` its list."""
    if decorator.func.attr in HTTP_METHODS:
        return [decorator.func.attr.upper()]
    if decorator.func.attr != "api_route":
        return []
    methods = next(k.value for k in decorator.keywords if k.arg == "methods")
    if isinstance(methods, ast.Name):
        methods = constants[methods.id]
    # HEAD and OPTIONS reach the same handler and are left out of the schema
    listed = ast.literal_eval(methods)
    return [method.upper() for method in listed if method.lower() in HTTP_METHODS]


def _is_hidden(decorator: ast.Call) -> bool:
    """A route kept out of the schema on purpose, such as an old path still answered."""
    return any(
        keyword.arg == "include_in_schema"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is False
        for keyword in decorator.keywords
    )


def _declared_routes(tree: ast.Module):
    """Every (METHOD, path, handler, hidden) a module declares with a router or app decorator."""
    constants = _module_constants(tree)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
                continue
            path = decorator.args[0] if decorator.args else None
            if not isinstance(path, ast.Constant):
                continue
            for method in _methods_of(decorator, constants):
                yield method, path.value, node, _is_hidden(decorator)


def _router_module(tree: ast.Module, router: ast.expr) -> str:
    """The dotted module behind `<module>.router`, or behind a router imported under a name."""
    if isinstance(router, ast.Attribute):
        name, from_its_module = router.value.id, False
    else:
        # `from <module> import router as <name>` (terminals mounts templates, 6f2fc7bc7)
        name, from_its_module = router.id, True
    return next(
        node.module if from_its_module else f"{node.module}.{alias.name}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if (alias.asname or alias.name) == name
    )


def _included_routers(tree: ast.Module) -> dict[str, str]:
    """`{dotted module: prefix}` from every `<app or router>.include_router(<router>, ...)`."""
    prefixes = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or getattr(node.func, "attr", None) != "include_router":
            continue
        prefix = next((k.value.value for k in node.keywords if k.arg == "prefix"), "")
        prefixes[_router_module(tree, node.args[0])] = prefix
    return prefixes


def _router_source(backend: Path, dotted_module: str) -> Path:
    """The module's file, or its package's `__init__.py` (audio, 093bfce2b)."""
    module_path = backend.joinpath(*dotted_module.split("."))
    module_file = module_path.with_suffix(".py")
    return module_file if module_file.exists() else module_path / "__init__.py"


@pytest.fixture(scope="module")
def classified() -> tuple[dict[tuple[str, str], tuple[str, str | None]], set[tuple[str, str]]]:
    backend = resolve_backend()
    if backend is None:
        pytest.skip("open-webui backend source not found (set OPEN_WEBUI_SOURCE_DIR)")
    return classify_source_routes(backend)


@pytest.fixture(scope="module")
def source_routes(classified) -> dict[tuple[str, str], tuple[str, str | None]]:
    return classified[0]


@pytest.fixture(scope="module")
def hidden_routes(classified) -> set[tuple[str, str]]:
    return classified[1]


def classify_source_routes(backend: Path):
    """Return `({(METHOD, path): (router module, role)}, hidden routes)` from the backend source.

    Hidden routes are the ones declared with `include_in_schema=False`."""
    main_tree = ast.parse((backend / "open_webui" / "main.py").read_text(encoding="utf-8"))
    modules = {"main": ("", main_tree)}
    # a router can mount another under its own prefix (auths mounts sessions, 404d27a36)
    including = [("", main_tree)]
    while including:
        parent_prefix, parent_tree = including.pop()
        for dotted_module, prefix in _included_routers(parent_tree).items():
            source = _router_source(backend, dotted_module).read_text(encoding="utf-8")
            module = dotted_module.rsplit(".", 1)[-1]
            modules[module] = (parent_prefix + prefix, ast.parse(source))
            including.append(modules[module])

    routes = {}
    hidden_routes = set()
    for module, (prefix, tree) in modules.items():
        module_functions = {
            node.name: node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for method, path, handler, hidden in _declared_routes(tree):
            full_path = PATH_CONVERTER.sub(r"{\1}", prefix + path)
            routes[(method, full_path)] = (module, _role_of(handler, module_functions))
            if hidden:
                hidden_routes.add((method, full_path))
    assert len(routes) > 300, f"retarget this sweep: only {len(routes)} routes parsed"
    assert hidden_routes, "retarget this sweep: no hidden route parsed"
    return routes, hidden_routes


@pytest.fixture(scope="module")
def sweep_instance(instance_with) -> LaunchedInstance:
    """An instance of the sweep's own, with the routers the shared instance leaves off mounted."""
    return instance_with(SWEEP_ENV)


@pytest.fixture(scope="module")
def live_routes(sweep_instance, hidden_routes) -> dict[tuple[str, str], dict]:
    """`{(METHOD, path): operation}` from the instance's own OpenAPI schema.

    Hidden routes, which the schema leaves out, are added without an operation so the sweeps
    check their roles too; `test_hidden_routes_are_routed` checks the server answers them."""
    with sweep_instance.client() as client:
        schema = client.get("/openapi.json")
    assert schema.status_code == 200, f"no /openapi.json to sweep: HTTP {schema.status_code}"
    routes = {
        (method.upper(), path): operation
        for path, operations in schema.json()["paths"].items()
        for method, operation in operations.items()
        if method in HTTP_METHODS
    }
    return {**dict.fromkeys(hidden_routes, {}), **routes}


@pytest.fixture
def teams_on(sweep_instance, preserve) -> None:
    preserve("admin_config", on=sweep_instance)
    enable_teams(admin_of(sweep_instance))


def _placeholder_path(path: str, operation: dict) -> str:
    """The path with every parameter filled; the role check runs before any lookup."""
    for parameter in operation.get("parameters", []):
        if parameter["in"] != "path":
            continue
        is_integer = parameter.get("schema", {}).get("type") == "integer"
        path = path.replace(f"{{{parameter['name']}}}", "0" if is_integer else "sweep-missing-id")
    return re.sub(r"\{[^}]+\}", "sweep-missing-id", path)


def _expected_role(route: tuple[str, str], source_routes) -> str:
    """The route's role; one no table excuses must at least want an account."""
    _, role = source_routes.get(route, (None, None))
    if route in PUBLIC_ROUTES or route in CHECKED_IN_HANDLER:
        return "public"
    return "signed_in" if role in (None, "public") else role


def _not_refused(
    client: httpx.Client,
    live_routes: dict,
    roles: set[str],
    source_routes,
    body: bytes = INVALID_BODY,
) -> list:
    """Every route demanding one of `roles` that `client` was not refused on, with its status."""
    reached = []
    for (method, path), operation in sorted(live_routes.items()):
        if _expected_role((method, path), source_routes) not in roles:
            continue
        response = client.request(
            method,
            _placeholder_path(path, operation),
            content=body,
            headers={"Content-Type": "application/json"},
        )
        if response.status_code not in REFUSED:
            reached.append((method, path, response.status_code))
    return reached


def test_every_route_has_a_known_role(source_routes, live_routes):
    unknown = []
    for route in sorted(live_routes):
        if route not in source_routes:
            unknown.append((*route, "not declared anywhere the sweep reads"))
            continue
        _, role = source_routes[route]
        if role is None and route not in CHECKED_IN_HANDLER:
            unknown.append((*route, "its dependencies name no role the sweep knows"))
        if role == "public" and route not in PUBLIC_ROUTES:
            unknown.append((*route, "it has no auth dependency"))
    assert not unknown, f"routes with no role the sweep can check: {unknown}"


@pytest.mark.parametrize("ticket", ["forged", "session"])
def test_a_terminal_browser_frame_wants_a_browser_ticket(sweep_instance, ticket):
    """Neither a made-up ticket nor an admin's own session token opens a terminal browser frame."""
    admin = admin_of(sweep_instance)
    path = BROWSER_VIEW.format(
        server_id="sweep-missing-id",
        sid="sweep-session",
        browser_token=admin.token if ticket == "session" else "not-a-ticket",
        path="index.html",
    )
    with admin.client() as client:
        statuses = {
            method: client.request(method, path).status_code
            for method in ("GET", "POST", "PUT", "PATCH", "DELETE")
        }

    assert set(statuses.values()) <= REFUSED, f"a {ticket} ticket was let through: {statuses}"


@pytest.mark.parametrize("ticket", ["forged", "session"])
def test_an_artifact_frame_wants_an_artifact_ticket(sweep_instance, ticket):
    """Neither a made-up ticket nor an admin's own session token opens an artifact frame."""
    admin = admin_of(sweep_instance)
    path = ARTIFACT_VIEW.format(
        token=admin.token if ticket == "session" else "not-a-ticket",
        path="index.html",
    )
    with admin.client() as client:
        status = client.get(path).status_code

    assert status in REFUSED, f"a {ticket} ticket was let through: HTTP {status}"


def test_every_declared_route_is_served(source_routes, live_routes):
    """A route the schema lacks would drop out of the sweep unseen."""
    unserved = [
        route
        for route, (module, _) in sorted(source_routes.items())
        if module not in UNMOUNTED_ROUTERS and route not in live_routes
    ]
    assert not unserved, f"declared routes missing from /openapi.json: {unserved}"


def test_hidden_routes_are_routed(hidden_routes, sweep_instance):
    """A hidden route is not in the schema, so a signed-out request shows it is still routed."""
    with httpx.Client(base_url=sweep_instance.base_url, timeout=60.0) as client:
        unrouted = [
            (method, path)
            for method, path in sorted(hidden_routes)
            if client.request(method, _placeholder_path(path, {})).status_code in (404, 405)
        ]
    assert not unrouted, f"hidden routes the server does not answer: {unrouted}"


def test_the_exception_tables_name_live_routes(source_routes, live_routes):
    stale = [route for route in [*PUBLIC_ROUTES, *CHECKED_IN_HANDLER] if route not in live_routes]
    declared_modules = {module for module, _ in source_routes.values()}
    stale += [module for module in UNMOUNTED_ROUTERS if module not in declared_modules]
    assert not stale, f"exception entries naming nothing the instance serves: {stale}"


def test_a_user_is_refused_every_admin_route(source_routes, live_routes, sweep_instance, teams_on):
    with create_user(sweep_instance).client() as client:
        reached = _not_refused(client, live_routes, {"admin"}, source_routes)

    assert not reached, f"admin-only routes a plain user was not refused on: {reached}"


def test_a_pending_account_is_refused_every_verified_route(
    source_routes, live_routes, sweep_instance, teams_on
):
    with create_user(sweep_instance, role="pending").client() as client:
        reached = _not_refused(client, live_routes, {"verified", "admin"}, source_routes)

    assert not reached, f"routes a pending account was not refused on: {reached}"


@pytest.mark.parametrize("body", [INVALID_BODY, BROKEN_BODY], ids=["invalid", "broken"])
def test_a_signed_out_client_is_refused_every_signed_in_route(
    source_routes, live_routes, sweep_instance, teams_on, body
):
    with httpx.Client(base_url=sweep_instance.base_url, timeout=60.0) as client:
        reached = _not_refused(
            client, live_routes, {"signed_in", "verified", "admin"}, source_routes, body
        )

    assert not reached, f"routes a signed-out client was not refused on: {reached}"


def test_the_sweep_covers_the_route_table(source_routes, live_routes):
    """A classifier that lost the auth dependencies would pass every sweep above."""
    served_roles = [source_routes[route][1] for route in live_routes if route in source_routes]
    assert served_roles.count("admin") > 100, served_roles.count("admin")
    assert served_roles.count("verified") > 200, served_roles.count("verified")


def test_no_pinned_admin_route_was_opened_to_users(source_routes):
    """The sweeps follow each route's current dependency, so a downgraded route just moves.

    `admin_routes.txt` lists what dev ac00d40e3 reads as admin-only, one `METHOD path` a line.
    A listed route still declared must still want an admin; one that is gone, or an admin route
    not yet listed, passes. Append a new admin route to the file to pin it too.
    """
    pinned = [tuple(line.split(" ", 1)) for line in PINNED_ADMIN_ROUTES.read_text().splitlines()]
    assert len(pinned) > 100, f"retarget this check: only {len(pinned)} pinned routes read"

    downgraded = [
        f"{method} {path} now wants {source_routes[(method, path)][1]}"
        for method, path in pinned
        if (method, path) in source_routes and source_routes[(method, path)][1] != "admin"
    ]

    assert not downgraded, f"admin-only routes that no longer require an admin: {downgraded}"


def test_version_and_config_redact_deployment_details_when_signed_out(sweep_instance):
    """Signed-out /api/version and /api/config hide version and deployment_id (cc030a8f62)."""
    with httpx.Client(base_url=sweep_instance.base_url, timeout=30.0) as anonymous:
        anon_version = anonymous.get("/api/version")
        anon_config = anonymous.get("/api/config")
        bad_token_version = anonymous.get(
            "/api/version", headers={"Authorization": "Bearer not-a-valid-token"}
        )

    assert anon_version.status_code == 200, anon_version.text
    assert anon_version.headers.get("cache-control") == "private, no-store"
    anon_version_body = anon_version.json()
    revision = anon_version_body.get("revision")
    assert isinstance(revision, str) and revision, (
        f"signed-out /api/version omitted revision: {anon_version_body}"
    )
    assert "version" not in anon_version_body, (
        f"signed-out /api/version leaked version: {anon_version_body}"
    )
    assert "deployment_id" not in anon_version_body, (
        f"signed-out /api/version leaked deployment_id: {anon_version_body}"
    )

    assert anon_config.status_code == 200, anon_config.text
    assert anon_config.headers.get("cache-control") == "private, no-store"
    assert "version" not in anon_config.json(), (
        f"signed-out /api/config leaked version: {anon_config.json().get('version')!r}"
    )

    assert bad_token_version.status_code == 200, bad_token_version.text
    assert bad_token_version.headers.get("cache-control") == "private, no-store"
    assert bad_token_version.json() == {"revision": revision}, bad_token_version.json()

    with create_user(sweep_instance, role="pending").client() as pending_client:
        pending_version = pending_client.get("/api/version")
    assert pending_version.status_code == 200, pending_version.text
    assert pending_version.headers.get("cache-control") == "private, no-store"
    assert pending_version.json() == {"revision": revision}, (
        f"pending /api/version leaked deployment details: {pending_version.json()}"
    )

    verified = create_user(sweep_instance)
    admin = admin_of(sweep_instance)
    for actor in (verified, admin):
        with actor.client() as client:
            auth_version = client.get("/api/version")
            auth_config = client.get("/api/config")
        assert auth_version.status_code == 200, auth_version.text
        assert auth_version.headers.get("cache-control") == "private, no-store"
        version_body = auth_version.json()
        assert version_body.get("revision") == revision, version_body
        assert isinstance(version_body.get("version"), str) and version_body["version"], (
            f"authenticated /api/version omitted version: {version_body}"
        )
        assert isinstance(version_body.get("deployment_id"), str), (
            f"authenticated /api/version omitted deployment_id: {version_body}"
        )
        assert revision != version_body["version"], (
            f"signed-out revision exposed raw version string: {revision!r}"
        )

        assert auth_config.status_code == 200, auth_config.text
        assert auth_config.headers.get("cache-control") == "private, no-store"
        assert auth_config.json().get("version") == version_body["version"], (
            f"authenticated /api/config version did not match /api/version: "
            f"{auth_config.json().get('version')!r} != {version_body['version']!r}"
        )

    # Cookie-authenticated browser requests to /api/version receive the same full payload.
    with httpx.Client(
        base_url=sweep_instance.base_url, cookies={"token": verified.token}, timeout=30.0
    ) as cookie_client:
        cookie_version = cookie_client.get("/api/version")
    assert cookie_version.status_code == 200, cookie_version.text
    assert cookie_version.headers.get("cache-control") == "private, no-store"
    cookie_body = cookie_version.json()
    assert cookie_body["revision"] == revision
    assert isinstance(cookie_body.get("version"), str) and cookie_body["version"]
    assert isinstance(cookie_body.get("deployment_id"), str)
