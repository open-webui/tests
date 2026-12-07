"""Local iCalendar (.ics) builders and a stateful CalDAV server mounted on `harness.listener`.

`vcalendar` and `vevent` build RFC 5545 feeds using the standard library alone, so the suite does
not depend on `icalendar` being installed in the test runner. `serve_caldav(listener, ...)` mounts
an RFC 6764 / RFC 4791 CalDAV service supporting Basic auth, principal/home discovery, CTag and
sync-token polling, `calendar-query` and `calendar-multiget` REPORTs, and conditional `PUT` and
`DELETE` with ETag precondition checks.
"""

from __future__ import annotations

import base64
import threading
from dataclasses import dataclass, field
from typing import Iterable
from urllib.parse import unquote
from xml.etree import ElementTree
from xml.sax.saxutils import escape

from harness.listener import Answer, Listener, ReceivedRequest

DAV_NS = "DAV:"
CALDAV_NS = "urn:ietf:params:xml:ns:caldav"
CS_NS = "http://calendarserver.org/ns/"
APPLE_NS = "http://apple.com/ns/ical/"
XML_NS = f'xmlns:d="{DAV_NS}" xmlns:c="{CALDAV_NS}" xmlns:cs="{CS_NS}" xmlns:a="{APPLE_NS}"'


def vevent(
    uid: str,
    summary: str,
    dtstart: str,
    dtend: str | None = None,
    *,
    all_day: bool = False,
    description: str | None = None,
    location: str | None = None,
    rrule: str | None = None,
    exdate: str | None = None,
    recurrence_id: str | None = None,
    alarm_minutes: int | None = None,
    status: str | None = None,
    extra_lines: Iterable[str] = (),
) -> str:
    """One RFC 5545 VEVENT block."""
    lines = ["BEGIN:VEVENT", f"UID:{uid}", f"SUMMARY:{summary}"]
    if all_day:
        lines.append(f"DTSTART;VALUE=DATE:{dtstart}")
        if dtend:
            lines.append(f"DTEND;VALUE=DATE:{dtend}")
    else:
        lines.append(f"DTSTART:{dtstart}")
        if dtend:
            lines.append(f"DTEND:{dtend}")
    if description is not None:
        lines.append(f"DESCRIPTION:{description}")
    if location is not None:
        lines.append(f"LOCATION:{location}")
    if rrule is not None:
        lines.append(f"RRULE:{rrule}")
    if exdate is not None:
        lines.append(f"EXDATE:{exdate}")
    if recurrence_id is not None:
        lines.append(f"RECURRENCE-ID:{recurrence_id}")
    if status is not None:
        lines.append(f"STATUS:{status}")
    lines.extend(extra_lines)
    if alarm_minutes is not None:
        lines.extend(
            [
                "BEGIN:VALARM",
                "ACTION:DISPLAY",
                "DESCRIPTION:Reminder",
                f"TRIGGER:-PT{alarm_minutes}M",
                "END:VALARM",
            ]
        )
    lines.append("END:VEVENT")
    return "\r\n".join(lines)


def vcalendar(
    events: Iterable[str],
    *,
    name: str | None = None,
    refresh_interval: str | None = None,
    timezone: str | None = None,
) -> bytes:
    """One RFC 5545 VCALENDAR document encoded as UTF-8 bytes."""
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Example//Test Calendar//EN"]
    if name is not None:
        lines.append(f"X-WR-CALNAME:{name}")
    if refresh_interval is not None:
        lines.append(f"REFRESH-INTERVAL;VALUE=DURATION:{refresh_interval}")
    if timezone is not None:
        lines.append(f"X-WR-TIMEZONE:{timezone}")
    lines.extend(events)
    lines.append("END:VCALENDAR")
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


@dataclass
class CalDAVItem:
    etag: str
    content: bytes


@dataclass
class CalDAVCollection:
    slug: str
    name: str
    color: str | None = None
    components: tuple[str, ...] = ("VEVENT",)
    is_calendar: bool = True
    version: int = 1
    etag_seq: int = 0
    items: dict[str, CalDAVItem] = field(default_factory=dict)

    @property
    def path(self) -> str:
        return f"/calendars/{self.slug}/"

    @property
    def ctag(self) -> str:
        return f"ctag-{self.slug}-{self.version}"

    @property
    def sync_token(self) -> str:
        return f"http://example.com/sync/{self.slug}/{self.version}"

    def next_etag(self) -> str:
        self.etag_seq += 1
        return f'"{self.slug}-etag-{self.etag_seq}"'


def _header(request: ReceivedRequest, name: str) -> str | None:
    target = name.lower()
    for key, value in request.headers.items():
        if key.lower() == target:
            return value
    return None


def _multistatus(responses: Iterable[str]) -> Answer:
    body = (
        f'<?xml version="1.0" encoding="utf-8"?>'
        f"<d:multistatus {XML_NS}>{''.join(responses)}</d:multistatus>"
    ).encode("utf-8")
    return 207, {"Content-Type": "application/xml; charset=utf-8"}, body


def _prop_response(href: str, props_xml: str) -> str:
    return (
        f"<d:response><d:href>{escape(href)}</d:href>"
        f"<d:propstat><d:prop>{props_xml}</d:prop>"
        f"<d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>"
    )


def _collection_props(collection: CalDAVCollection) -> str:
    resource_type = "<d:collection/><c:calendar/>" if collection.is_calendar else "<d:collection/>"
    parts = [
        f"<d:resourcetype>{resource_type}</d:resourcetype>",
        f"<d:displayname>{escape(collection.name)}</d:displayname>",
        f"<cs:getctag>{escape(collection.ctag)}</cs:getctag>",
        f"<d:sync-token>{escape(collection.sync_token)}</d:sync-token>",
    ]
    if collection.color:
        parts.append(f"<a:calendar-color>{escape(collection.color)}</a:calendar-color>")
    if collection.is_calendar and collection.components:
        comps = "".join(f'<c:comp name="{escape(comp)}"/>' for comp in collection.components)
        parts.append(
            f"<c:supported-calendar-component-set>{comps}</c:supported-calendar-component-set>"
        )
    return "".join(parts)


class FakeCalDAVServer:
    """In-memory CalDAV server mounted on a `Listener` with mutable auth and collections."""

    def __init__(
        self,
        listener: Listener,
        *,
        username: str,
        password: str,
        collections: Iterable[CalDAVCollection],
    ) -> None:
        self.listener = listener
        self.username = username
        self.password = password
        self.collections = {col.slug: col for col in collections}
        self._lock = threading.Lock()
        self._mount()

    @property
    def base_url(self) -> str:
        return self.listener.base_url

    def calendar_url(self, slug: str) -> str:
        return f"{self.listener.base_url}/calendars/{slug}/"

    def put_remote(self, slug: str, filename: str, content: bytes) -> str:
        """Create or replace one remote .ics resource and bump the collection's CTag."""
        with self._lock:
            col = self.collections[slug]
            etag = col.next_etag()
            col.items[filename] = CalDAVItem(etag=etag, content=content)
            col.version += 1
            return etag

    def delete_remote(self, slug: str, filename: str) -> None:
        with self._lock:
            col = self.collections[slug]
            col.items.pop(filename, None)
            col.version += 1

    def stored_items(self, slug: str) -> dict[str, CalDAVItem]:
        with self._lock:
            return dict(self.collections[slug].items)

    def requests_by_method(self, method: str) -> list[ReceivedRequest]:
        target = method.upper()
        with self.listener.lock:
            return [req for req in self.listener.received if req.method == target]

    def _authorized(self, request: ReceivedRequest) -> bool:
        auth = _header(request, "Authorization") or ""
        if not auth.startswith("Basic "):
            return False
        expected = base64.b64encode(f"{self.username}:{self.password}".encode()).decode()
        return auth[6:].strip() == expected

    def _guard(self, handler):
        def wrapped(request: ReceivedRequest) -> Answer:
            with self._lock:
                if not self._authorized(request):
                    return 401, {"WWW-Authenticate": 'Basic realm="CalDAV"'}, b"Unauthorized"
                return handler(request)

        return wrapped

    def _mount(self) -> None:
        for path in ("/", "/.well-known/caldav"):
            self.listener.route("PROPFIND", path, self._guard(self._propfind_root))
        self.listener.route("PROPFIND", "/principals/user/", self._guard(self._propfind_principal))
        self.listener.route("PROPFIND", "/calendars/", self._guard(self._propfind_home))
        self.listener.route("PROPFIND", "/calendars/*", self._guard(self._propfind_collection))
        self.listener.route("REPORT", "/calendars/*", self._guard(self._report_collection))
        self.listener.route("GET", "/calendars/*", self._guard(self._get_item))
        self.listener.route("PUT", "/calendars/*", self._guard(self._put_item))
        self.listener.route("DELETE", "/calendars/*", self._guard(self._delete_item))

    def _propfind_root(self, request: ReceivedRequest) -> Answer:
        return _multistatus(
            [
                _prop_response(
                    request.path,
                    "<d:current-user-principal><d:href>/principals/user/</d:href></d:current-user-principal>",
                )
            ]
        )

    def _propfind_principal(self, _request: ReceivedRequest) -> Answer:
        return _multistatus(
            [
                _prop_response(
                    "/principals/user/",
                    "<c:calendar-home-set><d:href>/calendars/</d:href></c:calendar-home-set>",
                )
            ]
        )

    def _propfind_home(self, request: ReceivedRequest) -> Answer:
        responses = [
            _prop_response("/calendars/", "<d:resourcetype><d:collection/></d:resourcetype>")
        ]
        if (_header(request, "Depth") or "0") != "0":
            for col in self.collections.values():
                responses.append(_prop_response(col.path, _collection_props(col)))
        return _multistatus(responses)

    def _split_calendar_path(self, path: str) -> tuple[CalDAVCollection | None, str]:
        clean = unquote(path.split("?", 1)[0])
        if not clean.startswith("/calendars/"):
            return None, ""
        rest = clean[len("/calendars/") :]
        slug, _, filename = rest.partition("/")
        return self.collections.get(slug), filename

    def _propfind_collection(self, request: ReceivedRequest) -> Answer:
        col, filename = self._split_calendar_path(request.path)
        if not col or filename:
            return 404, {"Content-Type": "text/plain"}, b"Not found"
        return _multistatus([_prop_response(col.path, _collection_props(col))])

    def _report_collection(self, request: ReceivedRequest) -> Answer:
        col, filename = self._split_calendar_path(request.path)
        if not col or filename:
            return 404, {"Content-Type": "text/plain"}, b"Not found"
        root = ElementTree.fromstring(request.body)
        if root.tag == f"{{{CALDAV_NS}}}calendar-query":
            responses = [
                _prop_response(f"{col.path}{name}", f"<d:getetag>{escape(item.etag)}</d:getetag>")
                for name, item in col.items.items()
            ]
            return _multistatus(responses)
        if root.tag == f"{{{CALDAV_NS}}}calendar-multiget":
            responses = []
            for href_el in root.findall(f"{{{DAV_NS}}}href"):
                href = (href_el.text or "").strip()
                item_col, item_name = self._split_calendar_path(href)
                if item_col is col and item_name in col.items:
                    item = col.items[item_name]
                    text = item.content.decode("utf-8")
                    responses.append(
                        _prop_response(
                            f"{col.path}{item_name}",
                            f"<d:getetag>{escape(item.etag)}</d:getetag>"
                            f"<c:calendar-data>{escape(text)}</c:calendar-data>",
                        )
                    )
            return _multistatus(responses)
        return 400, {"Content-Type": "text/plain"}, b"Unsupported REPORT"

    def _get_item(self, request: ReceivedRequest) -> Answer:
        col, filename = self._split_calendar_path(request.path)
        if not col or not filename or filename not in col.items:
            return 404, {"Content-Type": "text/plain"}, b"Not found"
        item = col.items[filename]
        return (
            200,
            {"Content-Type": "text/calendar; charset=utf-8", "ETag": item.etag},
            item.content,
        )

    def _put_item(self, request: ReceivedRequest) -> Answer:
        col, filename = self._split_calendar_path(request.path)
        if not col or not filename:
            return 404, {"Content-Type": "text/plain"}, b"Not found"
        existing = col.items.get(filename)
        if _header(request, "If-None-Match") == "*" and existing is not None:
            return 412, {"Content-Type": "text/plain"}, b"Precondition Failed"
        if_match = _header(request, "If-Match")
        if if_match is not None and (existing is None or existing.etag != if_match):
            return 412, {"Content-Type": "text/plain"}, b"Precondition Failed"
        etag = col.next_etag()
        col.items[filename] = CalDAVItem(etag=etag, content=request.body)
        col.version += 1
        return (204 if existing else 201), {"ETag": etag}, b""

    def _delete_item(self, request: ReceivedRequest) -> Answer:
        col, filename = self._split_calendar_path(request.path)
        if not col or not filename or filename not in col.items:
            return 404, {"Content-Type": "text/plain"}, b"Not found"
        if_match = _header(request, "If-Match")
        if if_match is not None and col.items[filename].etag != if_match:
            return 412, {"Content-Type": "text/plain"}, b"Precondition Failed"
        del col.items[filename]
        col.version += 1
        return 204, {}, b""


def serve_caldav(
    listener: Listener,
    *,
    username: str = "caluser",
    password: str = "cal-secret-v1",
    collections: Iterable[CalDAVCollection] | None = None,
) -> FakeCalDAVServer:
    """Mount a stateful CalDAV server on `listener` and return its controller."""
    default_collections = (
        CalDAVCollection(slug="work", name="Work", color="#0ea5e9", components=("VEVENT",)),
        CalDAVCollection(slug="tasks", name="Tasks", color="#f59e0b", components=("VTODO",)),
        CalDAVCollection(slug="notes", name="Notes", is_calendar=False),
    )
    return FakeCalDAVServer(
        listener,
        username=username,
        password=password,
        collections=collections if collections is not None else default_collections,
    )
