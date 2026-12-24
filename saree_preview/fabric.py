"""Reads an uploaded saree photo and lays its cloth out flat for the draping step.

The photo is the only source of colour and pattern: cloth is cropped, turned, straightened and
repeated along its length, but nothing is drawn, recoloured or synthesised.

Cloth layout used by every template: 2400 px across the saree (selvage to selvage) and, along the
length, one body repeat that can be looped, the photographed repeat next to the pallu, then the pallu.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(120_000_000))   # refuses oversized uploads; read when cv2 loads
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.signal import medfilt2d

from .repair import alike as pattern_match, level_cast, remove_glare, remove_lettering, upright, weft_from_motifs

WIDTH = 2400
MARGIN = 8            # replicated selvage pixels, so sampling never leaves the cloth
SIDES = ("bottom", "top", "left", "right")


class FabricError(ValueError):
    """The photo cannot be used as a flat saree image."""


@dataclass
class Fabric:
    cloth: np.ndarray             # rows x 2400 x 3, BGR
    period: int                   # rows in one body repeat
    pallu: int                    # rows of pallu at the end, 0 when the photo shows none
    border: tuple[int, int]       # border width at the two selvages, px
    ground: np.ndarray            # main cloth colour, BGR
    notes: list[str] = field(default_factory=list)

    @property
    def body_rows(self) -> int:
        return len(self.cloth) - self.pallu

    def save(self, path):
        np.savez_compressed(path, cloth=self.cloth, period=self.period, pallu=self.pallu,
                            border=self.border, ground=self.ground, notes=np.array(self.notes, dtype=str))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["cloth"], int(z["period"]), int(z["pallu"]), tuple(int(b) for b in z["border"]),
                   z["ground"], [str(n) for n in z["notes"]])


def read_image(source) -> np.ndarray:
    """Path, bytes or BGR(A) array -> BGR on white."""
    if isinstance(source, np.ndarray):
        im = source
    else:
        raw = np.frombuffer(source, np.uint8) if isinstance(source, (bytes, bytearray)) else np.fromfile(str(source), np.uint8)
        try:
            im = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if len(raw) else None
            if im is not None and (im.ndim == 2 or im.shape[2] == 3):
                im = cv2.imdecode(raw, cv2.IMREAD_COLOR)  # applies the camera's rotation tag
        except cv2.error:
            raise FabricError("This photo is too large. Use one under 120 megapixels.") from None
    if im is None:
        raise FabricError("This file is not an image that can be read. Use a JPG, PNG or WebP photo.")
    if im.dtype != np.uint8:
        im = (im / 257).astype(np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        a = im[..., 3:].astype(np.float32) / 255
        im = np.uint8(im[..., :3] * a + 255 * (1 - a))
    if min(im.shape[:2]) < 300:
        raise FabricError("This photo is too small. Use one at least 300 pixels wide; 2000 or more gives a sharp result.")
    return im


# ---------------------------------------------------------------- finding the cloth
def crop_to_cloth(im: np.ndarray) -> np.ndarray:
    """Cuts a plain studio background away and squares up a tilted cloth."""
    k = 700 / max(im.shape[:2])
    s = cv2.GaussianBlur(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), 1)
    h, w = s.shape[:2]
    lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
    n = max(4, min(h, w) // 40)
    corners = [lab[:n, :n], lab[:n, -n:], lab[-n:, :n], lab[-n:, -n:]]
    means = np.array([c.reshape(-1, 3).mean(0) for c in corners])
    flat = max(c.reshape(-1, 3).std(0).max() for c in corners) < 4
    if not flat or np.ptp(means, axis=0).max() > 14:
        return im                                         # cloth fills the frame
    bg = (np.linalg.norm(lab - np.median(means, 0), axis=2) < 11).astype(np.uint8)
    around = min(bg[0].mean(), bg[-1].mean(), bg[:, 0].mean(), bg[:, -1].mean())
    L, a_, b_ = np.median(means, 0)
    paper = L > 212 and abs(a_ - 128) < 6 and abs(b_ - 128) < 8
    if around < .6 and not paper:
        return im                                         # an even selvage border, not a background
    _, lb = cv2.connectedComponents(bg)
    touching = np.unique(np.r_[lb[0], lb[-1], lb[:, 0], lb[:, -1]])
    cloth = (~np.isin(lb, touching[touching > 0])).astype(np.uint8)
    cloth = cv2.morphologyEx(cloth, cv2.MORPH_OPEN, np.ones((5, 5)))
    _, lb, st, _ = cv2.connectedComponentsWithStats(cloth)
    if len(st) < 2:
        return im
    i = 1 + int(np.argmax(st[1:, 4]))
    if st[i, 4] < .15 * h * w or st[i, 4] > .985 * h * w:
        return im
    c = max(cv2.findContours((lb == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    hull = cv2.convexHull(c)
    quad = cv2.approxPolyDP(hull, .03 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float32)
    if len(quad) != 4 or cv2.contourArea(quad) < .9 * cv2.contourArea(hull):
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    if cv2.contourArea(c) < .8 * cv2.contourArea(quad):
        raise FabricError("The saree in this photo is folded or worn. Use a photo of the saree laid out flat.")
    quad = quad + (quad.mean(0) - quad) * .006            # stay just inside the cloth edge
    tl, br = quad[np.argmin(quad.sum(1))], quad[np.argmax(quad.sum(1))]
    tr, bl = quad[np.argmax(quad[:, 0] - quad[:, 1])], quad[np.argmin(quad[:, 0] - quad[:, 1])]
    q = np.array([tl, tr, br, bl], np.float32) / k
    W = int(max(np.hypot(*(q[1] - q[0])), np.hypot(*(q[2] - q[3]))))
    H = int(max(np.hypot(*(q[3] - q[0])), np.hypot(*(q[2] - q[1]))))
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    return cv2.warpPerspective(im, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _lines(lab: np.ndarray) -> np.ndarray:
    """One appearance vector per row: colour, contrast and fine detail."""
    mid = lab[:, int(lab.shape[1] * .12):int(lab.shape[1] * .88)]
    detail = np.abs(np.diff(mid, axis=1)).mean(1)
    return np.concatenate([mid.mean(1), mid.std(1), detail * 2], 1)


def _strip(rows: np.ndarray, lo: float, hi: float):
    """Length of a differently patterned strip at the end of `rows`, and how clearly it differs (0..1)."""
    n = len(rows)
    x = rows + np.random.default_rng(0).normal(0, .6, rows.shape)
    f = x[::-1]
    c, c2 = np.cumsum(f, 0), np.cumsum(f * f, 0)
    cand = np.arange(max(4, int(n * lo)), int(n * hi))
    if not len(cand):
        return 0, 0.
    m = cand[:, None].astype(float)
    a, a2 = c[cand - 1], c2[cand - 1]
    b, b2 = c[-1] - a, c2[-1] - a2
    var = lambda s, s2, k: np.maximum(s2 / k - (s / k) ** 2, .3)
    va, vb = var(a, a2, m), var(b, b2, n - m)
    gap = np.sqrt(((a / m - b / (n - m)) ** 2 / (vb + 2)).mean(1))
    whole = var(c[-1], c2[-1], n)
    gain = (np.log(whole) - (m * np.log(va) + (n - m) * np.log(vb)) / n).mean(1)
    i = int(np.argmax(gain * np.sqrt(m[:, 0] / n)))
    return int(cand[i]), float(np.clip(gap[i] / 1.6, 0, 1))


def _borders(lab: np.ndarray):
    """Widths of the two selvage borders (columns) and how well they agree."""
    n = lab.shape[1]
    cols = _lines(lab.transpose(1, 0, 2))
    out = []
    for side in (cols[::-1], cols):
        body = np.median(cols[int(n * .3):int(n * .7)], 0)
        spread = np.percentile(np.abs(cols[int(n * .3):int(n * .7)] - body), 85, axis=0) + 2.5
        edge = side[::-1]                                  # edge[0] = selvage
        d = gaussian_filter1d((np.abs(edge - body) / spread).max(1), max(.6, n / 700))
        lim = int(n * .24)
        far = np.where(d[:lim] > 1.7)[0]
        w = 0
        if len(far) and far[0] <= n * .03:
            w = far[0]
            for j in far:
                if j - w > n * .022:
                    break
                w = j
            w = int(w + 1)
        out.append(0 if w >= lim - 1 else w)
    l, r = out
    pl = cols[:max(l, 3)].mean(0)
    pr = cols[-max(r, 3):].mean(0)
    agree = 0.
    if l and r:
        agree = float(np.exp(-np.abs(pl - pr).mean() / 12) * min(l, r) / max(l, r))
    return (l, r), agree


def _same_design(lab, l, r) -> bool:
    """Whether the two selvage borders mirror each other, whatever the light on them. Many sarees have a wide
    border at the hem and a narrow one at the waist, and those must stay as they are."""
    n = min(l, r)
    if not n:
        return False
    cols = lab.mean(0)
    a, b = cols[:n], cols[::-1][:n]
    if n < 4 or max(a[:, 0].std(), b[:, 0].std()) < 4:     # plain borders: compare the colour
        return bool(np.abs(a[:, 1:].mean(0) - b[:, 1:].mean(0)).max() < 14)
    best = -1.
    for s in range(-(n // 5), n // 5 + 1):                 # they may be cut a little differently
        p, q = a[max(0, s):n + min(0, s), 0], b[max(0, -s):n + min(0, -s), 0]
        best = max(best, pattern_match(p, q))
    return best > .6


def find_layout(im: np.ndarray, pallu_side: str | None = None):
    """Which edge holds the pallu. Returns (side, pallu fraction, clarity)."""
    k = 640 / max(im.shape[:2])
    lab = cv2.cvtColor(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    best = None
    for side in ([pallu_side] if pallu_side else SIDES):
        v = turn(lab, side)
        n, clear = _strip(_lines(v), .06, .62)
        _, other = _strip(_lines(v)[::-1], .06, .62)
        _, agree = _borders(v[:max(20, len(v) - n)])
        shape = np.clip(np.log2(v.shape[0] / v.shape[1]), -1, 1)
        score = clear - .35 * other + 1.1 * agree + .35 * shape
        if best is None or score > best[0]:
            best = (score, side, n / len(v), clear)
    return best[1], best[2], best[3]


def turn(a: np.ndarray, pallu_side: str) -> np.ndarray:
    """Turns the cloth so that the pallu is at the bottom."""
    k = {"bottom": 0, "right": 3, "top": 2, "left": 1}[pallu_side]
    return np.ascontiguousarray(np.rot90(a, k))


# ---------------------------------------------------------------- straightening and repeating
def straighten(im: np.ndarray, again=True) -> np.ndarray:
    """Takes out the wave of the weft in a cloth that was not lying perfectly flat."""
    H, W = im.shape[:2]
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 40)
    xs, ys = np.arange(140, W - 100, 40), np.arange(150, max(H - 80, 151), 120)
    if len(ys) < 2:
        return im
    prof = [cv2.GaussianBlur(hp[:, x - 20:x + 20].mean(1)[:, None], (1, 9), 2)[:, 0] for x in xs]
    D, sure = np.zeros((len(ys), len(xs))), np.zeros((len(ys), len(xs)))
    R = 24
    for i in range(1, len(xs)):
        for j, y in enumerate(ys):
            a0, a1 = max(R, y - 330), min(H - R, y + 330)
            if a1 - a0 < 120:
                continue
            p = prof[i - 1][a0:a1]
            p = (p - p.mean()) / (p.std() + 1e-3)
            q = np.lib.stride_tricks.sliding_window_view(prof[i][a0 - R:a1 + R], a1 - a0)
            q = (q - q.mean(1, keepdims=True)) / (q.std(1, keepdims=True) + 1e-3)
            c = q @ p / len(p)
            m = int(np.argmax(c))
            if 0 < m < 2 * R and c[m] > .55 and prof[i][a0:a1].std() > 2:
                l, t, r = c[m - 1:m + 2]
                D[j, i] = m - R + .5 * (l - r) / (l - 2 * t + r - 1e-9)
                sure[j, i] = 1
    if sure[:, 1:].mean() >= .55:
        seen = gaussian_filter(sure, (.8, .5))             # fill unclear spots from their neighbours
        curve = np.where(sure > 0, D, gaussian_filter(D, (.8, .5)) / np.maximum(seen, 1e-3) * (seen > .05))
        curve = gaussian_filter(np.cumsum(medfilt2d(curve, (min(5, len(ys) // 2 * 2 - 1), 3)), 1), (1.2, .7))
        curve -= curve.mean(1, keepdims=True)
        if np.abs(curve).max() <= .12 * W:
            return _shift_rows(im, curve, xs, ys)
        sure[:] = 0                                        # slanted motifs were taken for lines
    out = _straighten_by_motifs(im, D, sure, xs, ys)
    if again and out is not im:
        out = straighten(upright(out), again=False)        # a strong curve needs a second look
    return out


def _straighten_by_motifs(im, D, sure, xs, ys):
    """For a pattern without lines across: follows the repeating motifs, and the lines of the pallu where it has them."""
    H = np.full(D.shape, np.nan)
    lined = np.flatnonzero(sure[:, 1:].mean(1) > .6)
    if len(lined):
        seen = gaussian_filter(sure, (.8, .5))
        steps = np.where(sure > 0, D, gaussian_filter(D, (.8, .5)) / np.maximum(seen, 1e-3) * (seen > .05))
        H[lined] = np.cumsum(medfilt2d(steps, (1, 3)), 1)[lined]
    motifs = weft_from_motifs(im, ys, xs)
    use = np.isfinite(motifs[:, 0]) & np.isnan(H[:, 0])
    H[use] = motifs[use]
    known = np.flatnonzero(np.isfinite(H[:, 0]))
    if len(known) < max(3, .5 * len(ys)):
        return im
    H = H - H.mean(1, keepdims=True)
    H = np.stack([np.interp(np.arange(len(ys)), known, medfilt2d(H[known], (3, 1))[:, i]) for i in range(len(xs))], 1)
    return _shift_rows(im, gaussian_filter(H, (1., .7)), xs, ys)


def _shift_rows(im, D, xs, ys):
    H, W = im.shape[:2]
    if np.abs(D).max() < 2 or np.abs(D).max() > .12 * W:
        return im
    gx, gy = np.interp(np.arange(W), xs, np.arange(len(xs))), np.interp(np.arange(H), ys, np.arange(len(ys)))
    full = map_coordinates(D, np.meshgrid(gy, gx, indexing="ij"), order=1).astype(np.float32)
    full = cv2.GaussianBlur(full, (0, 0), 25)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    out = cv2.remap(im, X, Y + full, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    top, end = int(np.ceil(max(0, -full[0].min()))), int(np.ceil(max(0, full[-1].max())))
    return out[top:H - end]                                # rows the photo really shows from side to side


def _exact_pallu(im: np.ndarray, n: int) -> int:
    """Moves a roughly known pallu line to the row where the cloth stops looking like body and starts like pallu."""
    H, step = len(im), 4
    s = cv2.resize(im, (48, H // step), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)[:, 6:-6].reshape(len(s), -1)
    fine = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (im.shape[1] // 2, H // step), interpolation=cv2.INTER_AREA)
    detail = np.abs(np.diff(fine.astype(np.float32), axis=1)).mean(1)[:, None]
    f = gaussian_filter1d(np.concatenate([lab / np.sqrt(lab.shape[1] / 3), detail * 2], 1), 1.5, axis=0)
    c, r = (H - n) // step, max(12, int(len(s) * .09))
    r = min(r, (len(s) - c) * 2 // 3)
    near = lambda ref: np.sqrt(((f[c - r:c + r, None] - ref[None]) ** 2).sum(2)).min(1)
    to_body, to_pallu = near(f[:c - r][::2]), near(f[c + r:])
    vote = np.cumsum(np.clip(to_pallu - to_body, -8, 8))   # body-like rows add, pallu-like rows subtract
    y = (c - r + int(np.argmax(vote)) + 1) * step
    edge = np.abs(np.diff(cv2.GaussianBlur(im, (0, 0), 1.5)[max(1, y - 14):y + 15].astype(np.float32).mean(1), axis=0)).sum(1)
    return H - (max(1, y - 14) + int(np.argmax(edge)) + 1)


def level_light(body: np.ndarray) -> np.ndarray:
    """Evens out broad photo lighting along the length. Brightness only: hue and pattern are untouched."""
    L = body.astype(np.float32).mean(2)
    rows = np.array([np.median(r) for r in L[:, 200:-200]])
    sg = max(60, len(rows) / 5)
    broad = gaussian_filter1d(gaussian_filter1d(rows, 60, mode="reflect"), sg, mode="reflect")
    gain = np.clip(np.median(broad) / np.maximum(broad, 1), .85, 1.18)
    return np.clip(body * gain[:, None, None], 0, 255).astype(np.uint8)


def _level_borders(im: np.ndarray, body_rows: int, widths) -> None:
    """Metallic borders catch the photo's light in patches; evens their brightness along the length."""
    lab = lambda a: cv2.cvtColor(np.uint8([[np.median(a.reshape(-1, 3), 0)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    for w, cols in ((widths[0], slice(0, widths[0])), (widths[1], slice(-widths[1], None))):
        if not w:
            continue
        rows = len(im)
        if rows > body_rows and np.abs(lab(im[body_rows:, cols]) - lab(im[:body_rows, cols])).max() > 25:
            rows = body_rows                               # the border does not run on beside the pallu
        s = im[:rows, cols].astype(np.float32)
        lum = gaussian_filter1d(s.mean(2), 45, axis=0, mode="reflect")
        lum = gaussian_filter1d(lum, 6, axis=1, mode="nearest")
        gain = np.clip((np.median(lum, 0, keepdims=True) + 3) / (lum + 3), .6, 1.6)
        fade = np.clip(np.arange(w) / 8, 0, 1)             # no step where border meets body
        fade = fade[::-1] if cols.start == 0 else fade
        im[:rows, cols] = np.uint8(np.clip(s * (1 + (gain - 1) * fade[None])[..., None], 0, 255))


def _meet_pallu(body, pallu, widths) -> None:
    """Brings the border beside the pallu to the tone it has beside the body, where it is the same cloth."""
    rows, reach = min(120, len(pallu)), np.arange(len(pallu), dtype=np.float32) / len(pallu)
    tone = lambda a: gaussian_filter1d(np.median(a.astype(np.float32), 0), 4, axis=0, mode="nearest")
    step = tone(body[-rows:]) - tone(pallu[:rows])
    same = (np.abs(step).max(1) < 40).astype(np.float32)
    w = np.arange(len(step))
    same *= (w < widths[0]) | (w >= len(step) - widths[1])
    step *= gaussian_filter1d(cv2.erode(same[None], np.ones((1, 9)))[0], 3)[:, None]
    pallu[:] = np.uint8(np.clip(np.rint(pallu + (1 - .5 * reach)[:, None, None] * step), 0, 255))


def _running_on(im, body_rows, widths):
    """The part of each border, from the selvage inwards, that is the same beside body and pallu."""
    tone = lambda a: cv2.GaussianBlur(cv2.cvtColor(cv2.resize(a, (a.shape[1], 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32).mean(0)[None], (0, 0), 3)[0]
    change = np.abs(tone(im[:body_rows]) - tone(im[body_rows:])).max(1) > 14
    out = []
    for w, c in zip(widths, (change, change[::-1])):
        first = np.flatnonzero(c[:w])
        out.append(int(first[0]) if len(first) else w)
    return [w if w > 24 else 0 for w in out]


def find_repeat(body: np.ndarray):
    """Rows in one repeat of the body pattern, and the correlation that supports it."""
    k = .25
    s = cv2.resize(body[:, 200:-200], None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
    s -= cv2.GaussianBlur(s, (0, 0), 14)
    n = len(s)
    best = (0, 0.)
    lags = range(max(30, int(.08 * n)), int(n * .62))
    cs = []
    for lag in lags:
        a, b = s[lag:], s[:-lag]
        cs.append(float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-6)))
    cs = np.array(cs)
    if len(cs) < 5:
        return best
    peaks = [i for i in range(1, len(cs) - 1) if cs[i] >= cs[i - 1] and cs[i] >= cs[i + 1]]
    if not peaks:
        return best
    top = max(cs[i] for i in peaks)
    i = next(i for i in peaks if cs[i] > .93 * top)        # shortest repeat that is as good as the best
    lag = lags[i] / k
    g = cv2.cvtColor(body[:, 200:-200], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g -= cv2.GaussianBlur(g, (0, 0), 40)
    fine = []
    for q in range(int(lag) - 6, int(lag) + 7):
        a, b = g[q:], g[:-q]
        fine.append(float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-6)))
    return int(lag) - 6 + int(np.argmax(fine)), top


def join(body: np.ndarray, period: int, overlap: int, one: int = 0) -> np.ndarray:
    """Last `period` rows of the body, made to follow on from themselves along a least-visible seam."""
    tile = body[-period:].copy()
    ov = min(overlap, len(body) - period)
    if ov < 8:
        return tile
    if one:
        # one motif repeat at each end of the tile: the design is the same, so any difference is the photo's light
        tone = lambda a: gaussian_filter1d(a.astype(np.float32).mean(0), 25, axis=0, mode="nearest")
        step = tone(tile[:one]) - tone(tile[-one:])
        if np.percentile(np.abs(step), 90) > 6:
            t = np.clip((np.linspace(0, 1, period, dtype=np.float32) - .3) / .6, 0, 1)
            tile = np.uint8(np.clip(np.rint(tile + (t * t * (3 - 2 * t))[:, None, None] * step), 0, 255))
    before = body[-period - ov:-period]                    # what really came before the tile
    tail = tile[-ov:]
    e = cv2.GaussianBlur(np.abs(before.astype(np.float32) - tail).sum(2), (0, 0), 1.5)[:, ::4]
    cost = e.copy()                                        # least-cost path from left to right
    for x in range(1, cost.shape[1]):
        p = np.pad(cost[:, x - 1], 1, constant_values=1e9)
        cost[:, x] += np.minimum(np.minimum(p[:-2], p[1:-1]), p[2:])
    y = int(np.argmin(cost[:, -1]))
    path = [y]
    for x in range(cost.shape[1] - 2, -1, -1):
        lo = max(0, y - 1)
        y = lo + int(np.argmin(cost[lo:y + 2, x]))
        path.append(y)
    path = np.interp(np.arange(tile.shape[1]), np.arange(len(path)) * 4, path[::-1])
    al = np.clip((np.arange(ov)[:, None] - path[None]) / 6 + .5, 0, 1)[..., None]
    tile[-ov:] = np.uint8(tail * (1 - al) + before * al)
    return tile


def _match_borders(cloth: np.ndarray, widths) -> bool:
    """When both borders are the same design but one lies in shadow, shows the clean one on both sides."""
    if not min(widths):
        return False
    w = min(widths) + MARGIN
    left, right = cloth[:, :w], cloth[:, :-w - 1:-1]
    a, b = [cv2.cvtColor(np.uint8([[np.median(s.reshape(-1, 3), 0)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float) for s in (left, right)]
    if np.abs(a[1:] - b[1:]).max() > 14 or min(a[0], b[0]) > .8 * max(a[0], b[0]):
        return False                                       # equally lit, or two different borders
    src, dst = (right, left) if b[0] > a[0] else (left, right)
    fade = np.clip((w - np.arange(w)) / 8, 0, 1)[None, :, None]
    dst[:] = np.uint8(src * fade + dst * (1 - fade))
    return True


def read_fabric(source, pallu_side: str | None = None, pallu_fraction: float | None = None,
                border: tuple[float, float] | None = None) -> Fabric:
    """Uploaded photo -> Fabric. The keyword arguments override what is detected:
    pallu_side is an edge of the photo or "none"; fractions are of the cloth's length and width."""
    if pallu_side not in (None, "none", *SIDES):
        raise FabricError("pallu_side must be bottom, top, left, right or none.")
    im = crop_to_cloth(read_image(source))
    notes = []
    side, frac, clear = find_layout(im, None if pallu_side == "none" else pallu_side)
    im = turn(im, side)
    has_pallu = pallu_side != "none" and (pallu_side is not None or pallu_fraction is not None or clear > .45)
    if im.shape[1] < 1200:
        notes.append(f"The photo is only {im.shape[1]} px across the saree, so fine detail will look soft.")
    inner = WIDTH - 2 * MARGIN
    k = inner / im.shape[1]
    im = cv2.resize(im, (inner, max(1, round(im.shape[0] * k))), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    if len(im) < 700:
        raise FabricError("The photo shows too little of the saree's length. Include the body as well as the pallu.")
    im = straighten(im)
    im, spots = remove_glare(level_cast(im))
    if spots:
        notes.append("Reflected light on the cloth was covered with the same motif from beside it.")
    im = remove_lettering(im)

    if has_pallu:
        n = round(len(im) * (pallu_fraction if pallu_fraction else frac))
        if not pallu_fraction:
            n = _exact_pallu(im, n)
        n = int(np.clip(n, 60, len(im) - 400))
    else:
        n = 0
        if pallu_side != "none":
            notes.append("No separate pallu was found in the photo, so the pallu shows the body design.")
    body, pallu = im[:len(im) - n], im[len(im) - n:]

    if border is None:
        s = cv2.resize(body, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
        (l, r), agree = _borders(lab)
        alike = _same_design(lab, l, r)
        if alike and min(l, r) < .7 * max(l, r):
            l = r = min(l, r)                              # a motif touching one border made it look wider
        widths = (l * 4, r * 4)
    else:
        widths, alike = tuple(int(b * inner) for b in border), False
    if max(widths) == 0:
        notes.append("No side border was found in the photo, so none is shown.")

    if alike or not n:
        _level_borders(im, len(body), widths)
    else:                                                  # a wide border may run on beside the pallu only in part
        _level_borders(im, len(im), _running_on(im, len(body), widths))
        _level_borders(body, len(body), widths)
    body = level_light(body)
    if n and not alike:
        _meet_pallu(body, pallu, widths)
    period, corr = find_repeat(body)
    if corr < .3 or period <= 0:
        period = len(body) - min(160, len(body) // 5)
        if body.std(axis=(0, 1)).max() > 6:
            notes.append("The body pattern does not repeat inside the photo, so the visible length is reused end to end.")
        tile = join(body, period, 160)
    else:
        # use the largest whole number of repeats, so the drape reuses as little as possible
        one = 0 if alike or not max(widths) else period    # a wide plain border shows any step in the light
        period *= max(1, (len(body) - 24) // period)
        tile = join(body, period, 24, one)
    # one repeat to loop over, then the photographed cloth that runs into the pallu
    cloth = np.concatenate([tile, body[-period:], pallu])
    cloth = cv2.copyMakeBorder(cloth, 0, 0, MARGIN, MARGIN, cv2.BORDER_REPLICATE)

    if alike and _match_borders(cloth, widths):
        notes.append("One side border was in shadow in the photo, so the clean one is used on both sides.")

    px = body[::7, 200:-200:7].reshape(-1, 3).astype(np.float32)
    _, lb, cen = cv2.kmeans(px, 3, None, (3, 20, 1.), 2, cv2.KMEANS_PP_CENTERS)
    ground = cen[np.argmax(np.bincount(lb.ravel()))]
    return Fabric(cloth, int(period), int(n), tuple(int(w + MARGIN) if w else 0 for w in widths), ground, notes)
