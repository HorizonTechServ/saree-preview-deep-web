"""The saree preview as a WSGI application, for Vercel and other WSGI hosts.

Vercel loads the variable `app` from this file. Requests are answered by the same Site as on a computer
(saree_preview/server.py); this file only connects it and adapts it to Vercel:

- A request may be 4.5 MB at most, so the page is told to shrink larger photos before sending them.
- A response may be larger only when it is streamed, so pictures are sent in pieces.
- The disk is small and temporary, and each running copy has its own. The page keeps every photo in the visitor's
  browser and sends it again when the copy that answers does not have it.
- A copy has 2 GB of memory unless the project is set to more, so few sarees stay in memory.
"""
import os
import tempfile
from http import HTTPStatus
from pathlib import Path

from saree_preview.server import Site, Studio

PIECE = 256 * 1024
site = Site(
    Studio(Path(os.environ.get("SAREE_DATA") or Path(tempfile.gettempdir()) / "saree_data"), keep_days=1 / 24, most=25, ready=2),
    web=Path(__file__).resolve().parent / "web",
    max_upload=int(4.25 * 2 ** 20),
)


def app(environ, start_response):
    size = int(environ.get("CONTENT_LENGTH") or 0)
    path, query = environ.get("PATH_INFO", "/"), environ.get("QUERY_STRING", "")
    status, headers, body = site.answer(environ["REQUEST_METHOD"], path + ("?" + query if query else ""), size,
                                        lambda: environ["wsgi.input"].read(size))
    if status == 200 and not path.startswith(("/api/sarees", "/api/render", "/preview")):
        # the same for every visitor: Vercel's network keeps it until the next deployment
        headers.append(("Vercel-CDN-Cache-Control", "max-age=31536000"))
    if 0 < len(body) <= PIECE:
        headers.append(("Content-Length", str(len(body))))
    start_response(f"{status} {HTTPStatus(status).phrase}", headers)
    return (body[i:i + PIECE] for i in range(0, len(body), PIECE))
