"""Web service and page for the saree preview. Standard library plus this package.

    python -m saree_preview.server --port 8000

Site answers the requests and knows nothing about sockets. Handler connects it to Python's own web
server for the command above; app.py connects the same Site to WSGI hosts such as Vercel.

The page and the service are separate: web/ can be hosted anywhere (set the service address in
web/config.js) and any other site can call the service. Endpoints:

GET    /api/categories                 [{"id": "banarasi", "title": "Banarasi Saree"}, ...]
GET    /api/templates                  [{"id": "standing", "title": "...", "view": "front"}, ...]
GET    /api/templates/<id>/photo       the white template (JPG)
POST   /api/sarees                     body: photo bytes -> {"id", "notes", "has_pallu"}
GET    /api/sarees/<id>                {"id", "notes", "has_pallu"}   (?pallu_side= to re-read)
PUT    /api/sarees/<id>                body: photo bytes; puts back a saree the server no longer has
GET    /api/sarees/<id>/photo          small copy of the uploaded photo (JPG)
DELETE /api/sarees/<id>
GET    /api/render?saree=&category=&template=&width=1000&format=jpg|png&download=1&pallu_side=
POST   /api/render?saree=...           the same, with the photo as body in case the server lost it
GET    /api/limits                     {"upload": largest photo in bytes}
POST   /preview?category=&template=    one-step form: photo in, picture out, nothing stored

Errors are {"error": "sentence for the user"}. A saree id is a long random code and is the only key to
that saree; there is no list of ids and no login.
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2

from .draping import FULL_W, HERE, categories, compose, templates
from .fabric import SIDES, read_fabric, read_image
from .png import with_dpi

MAX_UPLOAD = 40 * 1024 * 1024
ID = re.compile(r"[A-Za-z0-9_-]{22}")
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".woff2": "font/woff2", ".svg": "image/svg+xml"}


class Problem(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Kept:
    """Most recently used items."""
    def __init__(self, size):
        self.size, self.items, self.lock = size, OrderedDict(), threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]

    def put(self, key, value):
        with self.lock:
            self.items[key] = value
            self.items.move_to_end(key)
            while len(self.items) > self.size:
                self.items.popitem(last=False)

    def drop(self, saree):
        with self.lock:
            for k in [k for k in self.items if k[0] == saree]:
                del self.items[k]


class Studio:
    """Uploaded sarees on disk, and pictures made from them."""

    def __init__(self, folder: Path, keep_days: float, most: int | None = None, ready=4):
        self.folder, self.keep_days, self.most = folder, keep_days, most   # ready: fabrics kept in memory
        folder.mkdir(parents=True, exist_ok=True)
        self.fabrics, self.pictures = Kept(ready), Kept(80)
        self.busy = threading.Lock()                       # a print file needs about 1.5 GB while it renders

    def _dir(self, saree) -> Path:
        d = self.folder / saree if ID.fullmatch(saree or "") else None
        if d is None or not (d / "photo").is_file():
            raise Problem(404, "This saree is no longer saved. Upload its photo again.")
        return d

    def tidy(self):
        """Delete what is too old, and the oldest beyond `most` sarees."""
        saved = sorted(((d / "photo").stat().st_mtime, d.name) for d in self.folder.iterdir() if ID.fullmatch(d.name) and (d / "photo").is_file())
        extra = len(saved) - self.most + 1 if self.most else 0
        for i, (added, saree) in enumerate(saved):
            if i < extra or self.keep_days and time.time() - added > self.keep_days * 86400:
                self.remove(saree)

    def add(self, data: bytes) -> dict:
        saree = secrets.token_urlsafe(16)
        self.keep(saree, data)
        return self.about(saree)

    def keep(self, saree, data: bytes, side=None):
        """Store a photo under this id. A saree that is still here is left as it is."""
        if not ID.fullmatch(saree or ""):
            raise Problem(404, "Not found")
        side = side or None
        d = self.folder / saree
        if (d / "photo").is_file():
            return
        with self.busy:
            fab = read_fabric(data, pallu_side=side)       # refused photos are never stored
        self.tidy()
        d.mkdir(exist_ok=True)
        im = read_image(data)
        k = min(1, 480 / max(im.shape[:2]))
        (d / "small.jpg").write_bytes(cv2.imencode(".jpg", cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))[1].tobytes())
        part = d / secrets.token_hex(4)
        part.write_bytes(data)
        part.replace(d / "photo")                          # appears only when complete
        self.fabrics.put((saree, side), fab)

    def fabric(self, saree, side=None):
        side = side or None
        d = self._dir(saree)
        fab = self.fabrics.get((saree, side))
        if fab is None:
            with self.busy:
                fab = self.fabrics.get((saree, side)) or read_fabric((d / "photo").read_bytes(), pallu_side=side)
            self.fabrics.put((saree, side), fab)
        return fab

    def about(self, saree, side=None) -> dict:
        fab = self.fabric(saree, side)
        return {"id": saree, "notes": fab.notes, "has_pallu": fab.pallu > 0}

    def small(self, saree) -> bytes:
        return (self._dir(saree) / "small.jpg").read_bytes()

    def remove(self, saree):
        d = self._dir(saree)
        for n in ("photo", "small.jpg"):
            (d / n).unlink(missing_ok=True)
        d.rmdir()
        self.fabrics.drop(saree)
        self.pictures.drop(saree)

    def picture(self, saree, category, template, width, png, side=None) -> bytes:
        self._dir(saree)
        key = (saree, side or None, category, template, width, png)
        data = self.pictures.get(key)
        if data is None:
            fab = self.fabric(saree, side)
            with self.busy:
                data = self.pictures.get(key) or encode(compose(fab, category, template, width), png)
            if width <= 1200:
                self.pictures.put(key, data)
        return data


def encode(image, png) -> bytes:
    data = cv2.imencode(".png" if png else ".jpg", image, [] if png else [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()
    return with_dpi(data, 300) if png and image.shape[1] == FULL_W else data


class Site:
    """The page and the service, without a web server around them."""

    def __init__(self, studio: Studio, web: Path | None = None, origin=None, max_upload=MAX_UPLOAD):
        self.studio, self.origin, self.max_upload = studio, origin, max_upload
        self.web = Path(web).resolve() if web else None

    def answer(self, method, target, size, read):
        """-> (status, headers, body). read() returns the request body of size bytes; it is only called when wanted."""
        url = urlsplit(target)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        endpoint = {"GET": self._get, "POST": self._post, "PUT": self._put, "DELETE": self._delete}.get(method)

        def body() -> bytes:
            if not 0 < size <= self.max_upload:
                raise Problem(413 if size else 400, f"Send one saree photo, up to {self.max_upload / 2 ** 20:.0f} MB.")
            return read()

        if method == "OPTIONS":
            return self._reply(204)
        try:
            if endpoint is None:
                raise Problem(405, "Not allowed")
            if q.get("pallu_side") not in (None, "", "none", *SIDES):
                raise Problem(400, "pallu_side must be bottom, top, left, right or none.")
            return endpoint(url.path, q, body)
        except Problem as e:
            return self._reply(e.status, {"error": str(e)})
        except ValueError as e:                            # bad choices and unusable photos
            return self._reply(400, {"error": str(e)})

    def _reply(self, status, body=b"", kind="application/json", extra=()):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        head = [("Content-Type", kind)] if body else []
        head.append(("X-Content-Type-Options", "nosniff"))
        if self.origin:
            head += [("Access-Control-Allow-Origin", self.origin),
                     ("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE"),
                     ("Access-Control-Allow-Headers", "Content-Type"),
                     ("Access-Control-Expose-Headers", "X-Saree-Notes")]
        return status, head + list(extra), body

    # ---- endpoints
    def _get(self, path, q, body):
        p = path.strip("/").split("/")
        if path in ("/api/categories", "/categories"):
            return self._reply(200, categories())
        if path in ("/api/templates", "/templates"):
            return self._reply(200, templates())
        if p[:2] == ["api", "templates"] and len(p) == 4 and p[3] == "photo" and p[2] in {t["id"] for t in templates()}:
            return self._reply(200, (HERE / "templates" / f"{p[2]}-white.jpg").read_bytes(), "image/jpeg", [("Cache-Control", "max-age=86400")])
        if p[:2] == ["api", "sarees"] and len(p) == 3:
            return self._reply(200, self.studio.about(p[2], q.get("pallu_side")))
        if p[:2] == ["api", "sarees"] and len(p) == 4 and p[3] == "photo":
            return self._reply(200, self.studio.small(p[2]), "image/jpeg", [("Cache-Control", "private, max-age=3600")])
        if path == "/api/limits":
            return self._reply(200, {"upload": self.max_upload})
        if path == "/api/render":
            return self._render(q)
        if self.web and p[0] != "api":
            f = (self.web / (path.lstrip("/") or "index.html")).resolve()
            if f.is_relative_to(self.web) and f.is_file() and f.suffix in TYPES:
                return self._reply(200, f.read_bytes(), TYPES[f.suffix], [("Cache-Control", "no-cache")])
        raise Problem(404, "Not found")

    def _render(self, q):
        png = q.get("format") == "png"
        category, template = q.get("category", "regular"), q.get("template", "standing")
        data = self.studio.picture(q.get("saree"), category, template, int(q.get("width", 1000)), png, q.get("pallu_side"))
        extra = [("Cache-Control", "private, max-age=3600")]
        if q.get("download"):
            extra.append(("Content-Disposition", f'attachment; filename="saree-{category}-{template}.{"png" if png else "jpg"}"'))
        return self._reply(200, data, "image/png" if png else "image/jpeg", extra)

    def _post(self, path, q, body):
        if path == "/api/sarees":
            return self._reply(201, self.studio.add(body()))
        if path == "/api/render":
            self.studio.keep(q.get("saree"), body(), q.get("pallu_side"))
            return self._render(q)
        if path == "/preview":
            data = body()
            fraction = float(q["pallu_fraction"]) if "pallu_fraction" in q else None
            if fraction is not None and not 0 < fraction < .9:
                raise Problem(400, "pallu_fraction must be between 0 and 0.9.")
            with self.studio.busy:
                fab = read_fabric(data, pallu_side=q.get("pallu_side") or None, pallu_fraction=fraction)
                out = compose(fab, q.get("category", "regular"), q.get("template", "standing"), int(q.get("width", 1000)))
            png = q.get("format") == "png"
            return self._reply(200, encode(out, png), "image/png" if png else "image/jpeg", [("X-Saree-Notes", json.dumps(fab.notes))])
        raise Problem(404, "Not found")

    def _put(self, path, q, body):
        p = path.strip("/").split("/")
        if p[:2] != ["api", "sarees"] or len(p) != 3:
            raise Problem(404, "Not found")
        self.studio.keep(p[2], body(), q.get("pallu_side"))
        return self._reply(200, self.studio.about(p[2], q.get("pallu_side")))

    def _delete(self, path, q, body):
        p = path.strip("/").split("/")
        if p[:2] != ["api", "sarees"] or len(p) != 3:
            raise Problem(404, "Not found")
        self.studio.remove(p[2])
        return self._reply(204)


class Handler(BaseHTTPRequestHandler):
    """Connects Site to Python's own web server. It speaks to a socket, so it is not a WSGI or ASGI application."""
    site: Site
    timeout = 60

    def _handle(self):
        size = int(self.headers.get("Content-Length") or 0)
        waiting = [size > 0]

        def read():
            waiting.clear()
            return self.rfile.read(size)

        try:
            status, head, body = self.site.answer(self.command, self.path, size, read)
            if any(waiting):
                self.close_connection = True               # a refused upload is still on the line
            self.send_response(status)
            for k, v in [*head, ("Content-Length", str(len(body)))]:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True                   # the visitor left

    do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = _handle

    def log_message(self, *a):                             # addresses hold saree ids, so they stay out of logs
        pass


def make_server(host, port, data, web=None, origin=None, keep_days=30):
    h = type("SareeHandler", (Handler,), dict(site=Site(Studio(Path(data), keep_days), web, origin)))
    return ThreadingHTTPServer((host, port), h)


def main():
    a = argparse.ArgumentParser(description="Saree preview website and service")
    a.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept other computers")
    a.add_argument("--port", type=int, default=8000)
    a.add_argument("--data", default="saree_data", help="folder for uploaded sarees")
    a.add_argument("--web", default=str(HERE.parent / "web"), help="folder with the page; empty to run the service alone")
    a.add_argument("--allow-origin", help="address of the page when it is hosted elsewhere")
    a.add_argument("--keep-days", type=int, default=30, help="uploads older than this are deleted; 0 keeps them")
    o = a.parse_args()
    s = make_server(o.host, o.port, o.data, o.web or None, o.allow_origin, o.keep_days)
    print(f"Saree preview is open at http://{'localhost' if o.host in ('127.0.0.1', '0.0.0.0') else o.host}:{o.port}  (Ctrl+C to stop)", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
