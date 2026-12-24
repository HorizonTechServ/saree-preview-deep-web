"""Drapes a saree fabric on a stored template in the way its category falls.

    from saree_preview import drape
    image = drape("saree.jpg", category="kanjivaram", template="standing")   # BGR, 2400 x 3600

No generative model is involved. Every cloth pixel is looked up in the uploaded photo through the
template's traced cloth coordinates; skin, blouse and outline come from the template photo.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .fabric import WIDTH, Fabric, read_fabric

HERE = Path(__file__).parent
FULL_W, FULL_H = 2400, 3600
STRIP, SPARE = 480, 40


@lru_cache(1)
def _category_file():
    d = json.loads((HERE / "categories.json").read_text("utf-8"))
    d.pop("_about", None)
    return d


def categories() -> list[dict]:
    return [{"id": k, "title": v["title"]} for k, v in _category_file().items()]


def templates() -> list[dict]:
    return json.loads((HERE / "templates" / "index.json").read_text("utf-8"))


def category(name: str) -> dict:
    """Settings for a category; accepts "Kanjivaram Saree", "kanjivaram" and so on."""
    key = name.strip().lower().removesuffix("saree").strip()
    if key not in _category_file():
        raise ValueError(f"Unknown saree category {name!r}. Use one of: {', '.join(_category_file())}.")
    return _category_file()[key]


# ---------------------------------------------------------------- templates
def _undelta(q, scale):
    q = q.astype(np.int64)
    q[:, 0] = np.cumsum(q[:, 0])
    return (np.cumsum(q, 1) / scale).astype(np.float32)


class Template:
    def __init__(self, template_id: str):
        if template_id not in {t["id"] for t in templates()}:
            raise ValueError(f"Unknown template {template_id!r}. Use one of: {', '.join(t['id'] for t in templates())}.")
        z = np.load(HERE / "templates" / f"{template_id}.npz")
        self.id = template_id
        self.kx, self.ky, self.tx, self.ty, self.soft, n, self.pallu = z["geo"]
        self.panels = []
        for i in range(int(n)):
            info = z[f"info{i}"]
            y0, y1, x0, x1 = info[3:7].astype(int)
            self.panels.append(dict(
                x0=info[0], y0=info[1], step=info[2], box=(y0, y1, x0, x1),
                cut=(info[8], info[9]) if info[7] else None, endpad=info[10], role=str(z[f"role{i}"]),
                u=_undelta(z[f"u{i}"], 16), v=_undelta(z[f"v{i}"], 16),
                s=_undelta(z[f"s{i}"], 256) if f"s{i}" in z else None,
                mask=np.unpackbits(z[f"mask{i}"], axis=1)[:, :x1 - x0]))
        self.shade = cv2.imdecode(z["shade"], cv2.IMREAD_UNCHANGED).astype(np.float32) / 40000
        self.photo = cv2.imdecode(z["photo"], cv2.IMREAD_COLOR)
        self.spec = z["spec"].astype(np.float32) / 25
        self.sheer = z["sheer"].astype(np.float32) / 500
        self.cover, self.matte, self.floor = z["a"], z["mat"], z["floor"]


@lru_cache(3)
def load_template(template_id: str) -> Template:
    return Template(template_id)


# ---------------------------------------------------------------- cloth
def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _prepared_cloth(fab: Fabric, relief, detail):
    """The last shaded cloth stays with its fabric, so trying other poses in one category is quick."""
    kept = getattr(fab, "_prepared", None)
    if kept is None or kept[0] != (relief, detail):
        kept = fab._prepared = ((relief, detail), _raise_threads(fab.cloth, relief, detail))
    return kept[1]


def _raise_threads(cloth, relief, detail):
    """Shades the stitches and weave that are already in the photo, as if lit from the upper left."""
    if not relief and not detail:
        return cloth
    g = cv2.cvtColor(cloth, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gain = np.ones_like(g)
    if relief:
        h = g - cv2.GaussianBlur(g, (0, 0), 14)
        h = np.clip(np.abs(cv2.GaussianBlur(h, (0, 0), 1.6)), 0, 40)      # thread stands proud of the ground
        gain += relief * np.clip((h - np.roll(h, (3, 3), (0, 1))) / 40, -.28, .28)
    if detail:
        gain += detail * np.clip((g - cv2.GaussianBlur(g, (0, 0), 1.8)) / 90, -.2, .2)
    return np.clip(cloth * gain[..., None], 0, 255).astype(np.uint8)


def _knife(phase, edge):
    """Light across one pressed pleat: bright on its leading fold, dark where it slips under the next."""
    w = .34 - .22 * edge
    return .45 * np.exp(-((phase - .16) / (.16 - .06 * edge)) ** 2) - np.exp(-((1 - phase) / w) ** 1.3) \
        - .35 * edge * np.exp(-(phase / .035) ** 2)


def _round(phase, edge):
    """Light across one soft fold, sharpening towards a pressed one as `edge` rises."""
    soft = np.sin(2 * np.pi * phase) * .55 - .12 * np.cos(4 * np.pi * phase)
    return (1 - edge) * soft + edge * _knife(phase, edge)


def _pleat_direction(t: Template, p, X, m, y0, f):
    """+1 or -1: whether the cloth runs along the pleats in the direction they are numbered."""
    products = []
    gx = ((X - p["x0"]) / p["step"]).astype(np.float32)
    for a0 in range(0, len(m), STRIP):
        part = m[a0:a0 + STRIP]
        Y = ((np.arange(y0 + a0, y0 + a0 + len(part), dtype=np.float32) + .5) * f - t.ty) / t.ky - .5
        gy = np.broadcast_to(((Y - p["y0"]) / p["step"]).astype(np.float32)[:, None], part.shape).copy()
        look = lambda a: cv2.remap(a, np.broadcast_to(gx, part.shape).copy(), gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        products.append((np.gradient(look(p["v"]), axis=1) * np.gradient(look(p["s"]), axis=1))[part])
    return np.sign(np.median(np.concatenate(products))) or 1


def _sample(t: Template, fab: Fabric, cloth, c, w, h, ss):
    """Looks every cloth pixel up in the photo. Returns colour, added fold light (log) and border map."""
    W, H, f = w * ss, h * ss, FULL_W / w
    colour = np.zeros((H, W, 3), np.uint8)
    light, border = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    body, bl, br = fab.body_rows, *fab.border
    pleats, pallu, folds = c["pleats"], c["pallu"], c["folds"]
    # height of the cloth surface from the template's light, used to slide the pattern over folds
    hill = np.log(np.maximum(t.shade, .1))
    hill = cv2.GaussianBlur(hill, (0, 0), 4) - cv2.GaussianBlur(hill, (0, 0), 24)

    for p in t.panels:
        y0, y1, x0, x1 = (np.array(p["box"]) / (2 * FULL_W) * W).round().astype(int)
        y1, x1 = min(max(y1, y0 + 1), H), min(max(x1, x0 + 1), W)
        if y1 <= y0 or x1 <= x0:
            continue
        m = p["mask"]
        if m.shape != (y1 - y0, x1 - x0):
            m = cv2.resize(m * 255, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) > 127
        whole_m = m > 0
        X = ((np.arange(x0, x1, dtype=np.float32) + .5) / ss * f - t.tx) / t.kx - .5
        along = _pleat_direction(t, p, X, whole_m, y0, f / ss) if p["role"] == "pleats" and pleats["per_fold"] > 1 and pleats["tuck"] else 1

        # A strip at a time keeps a print file within 2 GB. Each strip is worked out with SPARE rows on
        # both sides, more than the blurs reach, so the picture is the same as in one piece.
        for a0 in range(y0, y1, STRIP):
            a1 = min(a0 + STRIP, y1)
            r0, r1 = max(a0 - SPARE, y0), min(a1 + SPARE, y1)
            Y = ((np.arange(r0, r1, dtype=np.float32) + .5) / ss * f - t.ty) / t.ky - .5
            m = whole_m[r0 - y0:r1 - y0]
            gx = np.broadcast_to(((X - p["x0"]) / p["step"]).astype(np.float32), m.shape).copy()
            gy = np.broadcast_to(((Y - p["y0"]) / p["step"]).astype(np.float32)[:, None], m.shape).copy()
            look = lambda a: cv2.remap(a, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            u, v = look(p["u"]), look(p["v"])
            add = np.zeros(m.shape, np.float32)

            if folds["drop"]:
                hx = np.broadcast_to(((np.arange(x0, x1) + .5) * 1200 / W - .5).astype(np.float32), m.shape).copy()
                hy = np.broadcast_to(((np.arange(r0, r1) + .5) * 1800 / H - .5).astype(np.float32)[:, None], m.shape).copy()
                u = u + folds["drop"] * 3 * np.clip(cv2.remap(hill, hx, hy, cv2.INTER_LINEAR), -.5, .5) * _smooth(np.minimum(u, WIDTH - u), 20, 160)

            if p["role"] == "pleats" and pleats["depth"]:
                s = look(p["s"])
                n = pleats["per_fold"]
                k = s * n
                whole = np.floor(k)
                phase = k - whole
                # a pleat too narrow to see keeps only the template's own light
                wide = 1 / np.maximum(np.abs(np.gradient(look(p["s"]), axis=1)) * n * W / 930, 1e-4)
                seen = _smooth(cv2.GaussianBlur(np.clip(wide, 0, 200), (0, 0), 3 * ss), 9, 30)
                hang = .6 + .4 * _smooth(u, 60, 900)                     # pressed at the waist, opening at the hem
                add += pleats["depth"] * .5 * _round(phase, pleats["edge"]) * seen * hang
                if n > 1 and pleats["tuck"]:
                    # the next pleat starts further along the cloth, so nothing is shown twice
                    v = v + along * (whole - np.floor(s)) * pleats["tuck"]

            if p["role"] == "pallu":
                wave = _smooth(np.minimum(u, WIDTH - u), 0, 420)
                if pallu["folds"]:
                    q = u / WIDTH * pallu["folds"] + .12 * np.sin(v / 610.)
                    phase = q - np.floor(q)
                    across = np.hypot(np.gradient(u, axis=1), np.gradient(u, axis=0)) * W / 930
                    wide = WIDTH / pallu["folds"] / np.maximum(across, 1e-3)
                    wide = cv2.GaussianBlur(np.clip(wide, 0, 300), (0, 0), 3 * ss)
                    add += pallu["depth"] * .5 * _round(phase, pallu["edge"]) * _smooth(wide, 12, 40) * (.35 + .65 * wave)
                if pallu["flow"]:
                    a = v / 330. + u / 900.
                    u = u + pallu["flow"] * np.sin(a) * wave
                    add += pallu["flow"] / 260 * np.cos(a) * wave

            if p["cut"]:
                # cloth hidden inside a gathered pallu is taken from beside the border, never from it
                at, hidden = p["cut"]
                shown = WIDTH - hidden
                at = min(max(at, bl + 24), max(at, shown - br))
                u = np.where(u > at, u + hidden, u)

            row = body + fab.pallu - t.pallu + v
            inside = row < body - fab.period                         # further up the saree: loop the joined repeat
            row = np.where(inside, np.mod(row - body, fab.period) + body - 2 * fab.period, row)
            u = np.clip(u, 12, WIDTH - 14)
            row = np.clip(row, 0, len(cloth) - 3 - p["endpad"])
            px = cv2.remap(cloth, u.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            own = slice(a0 - r0, a1 - r0)
            m = m[own]
            colour[a0:a1, x0:x1][m] = px[own][m]
            light[a0:a1, x0:x1][m] = add[own][m]

            b = np.zeros(u.shape, np.float32)
            crease = np.zeros(u.shape, np.float32)
            for bw, d in ((bl, u), (br, WIDTH - u)):
                if bw:
                    b = np.maximum(b, 1 - _smooth(d, bw - 6, bw + 10))
                    crease = np.maximum(crease, np.exp(-((d - bw - 5) / 7) ** 2) * (d > bw - 4))
            if fab.pallu:
                b = np.maximum(b, .35 * _smooth(row, body - 8, body + 8))
            border[a0:a1, x0:x1][m] = b[own][m]
            if c["border"]["edge"]:
                light[a0:a1, x0:x1][m] -= (.4 * c["border"]["edge"] * crease)[own][m]
    return colour, light, border


# ---------------------------------------------------------------- light
def _folds(t: Template, c, on):
    """The template's own fold light, re-weighted for the cloth: log brightness at half size."""
    f = c["folds"]
    L = np.log(np.maximum(t.shade, .05))
    if all(f[k] == 1 for k in ("fine", "medium", "broad")) and not f["crisp"]:
        return L
    wt = on + 1e-4
    blur = lambda a, s: cv2.GaussianBlur(a * wt, (0, 0), s) / cv2.GaussianBlur(wt, (0, 0), s)
    a, b = blur(L, 3), blur(L, 15)
    fine, medium, broad = L - a, a - b, b
    mid = np.median(broad[on > .9])
    if f["crisp"] > 0:
        medium = medium + f["crisp"] * 1.1 * (medium - blur(medium, 5))
    elif f["crisp"] < 0:
        medium = medium + f["crisp"] * (medium - blur(medium, 6))
        fine = fine * (1 + .6 * f["crisp"])
    out = f["fine"] * fine + f["medium"] * medium + f["broad"] * (broad - mid) + mid
    return np.where(out < -.9, -.9 + (out + .9) * .5, out).astype(np.float32)      # deep folds stay readable


def compose(fab: Fabric, category_name: str = "regular", template: str = "standing", width: int = FULL_W) -> np.ndarray:
    """Fabric already read from a photo -> finished picture (BGR, `width` x 1.5 `width`)."""
    if not 300 <= width <= FULL_W:
        raise ValueError(f"width must be between 300 and {FULL_W}.")
    c, t = category(category_name), load_template(template)
    w, h, ss = width, round(width * FULL_H / FULL_W), 2
    surf = c["surface"]
    size = lambda a: a if a.shape[:2] == (h, w) else cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if w < a.shape[1] else cv2.INTER_CUBIC)

    cloth = _prepared_cloth(fab, surf["relief"], surf["detail"])
    colour, light, border = _sample(t, fab, cloth, c, w, h, ss)
    shrink = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    fo, light, border = shrink(colour).astype(np.float32), shrink(light), shrink(border)
    del colour
    if t.soft:
        fo = cv2.GaussianBlur(fo, (0, 0), max(.3, t.soft * w / FULL_W))

    cover = size(t.cover).astype(np.float32) / 255
    on = cv2.resize(t.cover, (1200, 1800), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    base = size(_folds(t, c, on))
    seen = cover > .9
    L = base + light
    clear = c["border"]["clarity"]
    if clear:
        low = np.median(L[seen][::20])
        L = L - clear * .6 * border * (L - low)
    if any(c["folds"][k] != 1 for k in ("fine", "medium", "broad")) or c["pleats"]["depth"] or c["pallu"]["depth"]:
        L = L - np.median(L[seen][::20]) + np.median(size(np.log(np.maximum(t.shade, .05)))[seen][::20])   # same overall colour
    matte = surf["matte"]
    L = np.where(L > 0, L * (1 - .65 * matte), L)
    fo = fo * np.exp(np.clip(L, -1.7, .34))[..., None]
    fo += (size(t.spec) * (1 - matte) * (1 + surf["sheen"]))[..., None] * np.array([.75, .88, 1.], np.float32)
    if surf["sheen"]:                                              # silk: ridges glow in the cloth's own colour
        top = np.percentile(L[seen][::20], [62, 97])
        ridge = _smooth(L, top[0], top[1] + 1e-3)[..., None]
        glow = .55 * fo + .45 * fo.max(2, keepdims=True) * np.array([.86, .95, 1.], np.float32)
        fo += surf["sheen"] * .34 * ridge * glow
    veil = np.clip(size(t.sheer) * surf["sheer"], 0, .4)[..., None] * (1 - .6 * clear * border)[..., None]
    fo = fo * (1 - veil) + np.array([232., 238., 246.], np.float32) * veil

    a, m = cover[..., None], size(t.matte).astype(np.float32)[..., None] / 255
    out = size(t.photo).astype(np.float32) * (1 - a) + fo * a
    out = out * m + size(t.floor).astype(np.float32)[..., None] * (1 - m)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def drape(saree, category: str = "regular", template: str = "standing", width: int = FULL_W, **reading) -> np.ndarray:
    """Uploaded saree photo (path, bytes, array or Fabric) + category + template -> finished picture.
    Extra keyword arguments (pallu_side, pallu_fraction, border) are passed to read_fabric."""
    fab = saree if isinstance(saree, Fabric) else read_fabric(saree, **reading)
    return compose(fab, category, template, width)
