"""python -m pytest test_app.py: the WSGI application that Vercel runs"""
import io
import json
import runpy
from wsgiref.util import setup_testing_defaults
from wsgiref.validate import validator

import cv2
import numpy as np
import pytest

from test_saree_preview import cloth


@pytest.fixture
def copies(tmp_path, monkeypatch):
    """Two running copies that share nothing, as on Vercel."""
    out = []
    for name in "ab":
        monkeypatch.setenv("SAREE_DATA", str(tmp_path / name))
        out.append(runpy.run_path("app.py")["app"])
    return out


def ask(app, method, target, body=b""):
    path, _, query = target.partition("?")
    env = {"REQUEST_METHOD": method, "PATH_INFO": path, "QUERY_STRING": query, "CONTENT_LENGTH": str(len(body)), "wsgi.input": io.BytesIO(body), "SCRIPT_NAME": ""}
    setup_testing_defaults(env)
    got = {}
    reply = validator(app)(env, lambda s, h, e=None: got.update(status=int(s[:3]), head=dict(h)) or (lambda b: None))
    pieces = list(reply)
    reply.close()
    return got["status"], got["head"], pieces


def test_another_copy_answers_when_the_photo_is_sent_again(copies):
    a, b = copies
    photo = cv2.imencode(".jpg", cloth())[1].tobytes()
    status, _, body = ask(a, "POST", "/api/sarees", photo)
    saree = json.loads(b"".join(body))["id"]
    address = f"/api/render?saree={saree}&category=silk&template=back&width=400"
    assert status == 201 and ask(b, "GET", address)[0] == 404
    status, head, sent_again = ask(b, "POST", address, photo)
    assert status == 200 and head["Content-Type"] == "image/jpeg"
    assert b"".join(sent_again) == b"".join(ask(a, "GET", address)[2]) == b"".join(ask(b, "GET", address)[2])
    assert ask(b, "DELETE", f"/api/sarees/{saree}")[0] == 204
    status, _, body = ask(b, "PUT", f"/api/sarees/{saree}?pallu_side=none", photo)
    assert status == 200 and not json.loads(b"".join(body))["has_pallu"]


def test_print_file_is_streamed(copies):
    photo = cv2.imencode(".jpg", cloth())[1].tobytes()
    status, head, pieces = ask(copies[0], "POST", "/preview?width=2400&format=png&template=back", photo)
    assert status == 200 and "Content-Length" not in head and len(pieces) > 1
    assert cv2.imdecode(np.frombuffer(b"".join(pieces), np.uint8), 1).shape == (3600, 2400, 3)


def test_limits(copies):
    limit = json.loads(b"".join(ask(copies[0], "GET", "/api/limits")[2]))["upload"]
    assert limit < 4.5e6
    assert ask(copies[0], "POST", "/api/sarees", b"x" * (limit + 1))[0] == 413
    assert ask(copies[0], "PUT", "/api/sarees/../x", b"x")[0] == 404


def test_only_shared_answers_are_cached_by_vercel(copies):
    assert "Vercel-CDN-Cache-Control" in ask(copies[0], "GET", "/")[1]
    assert "Vercel-CDN-Cache-Control" not in ask(copies[0], "GET", "/api/sarees/x")[1]
    assert "Vercel-CDN-Cache-Control" not in ask(copies[0], "GET", "/nothing")[1]
