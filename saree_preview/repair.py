"""Repairs for photos of cloth that was curved, or lit unevenly. Each one measures the fault first and
returns the photo untouched when it is not there, so a good photo is never altered."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def _pattern(im, blur=1.5):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(g - cv2.GaussianBlur(g, (0, 0), 40), (0, 0), blur)


# ---------------------------------------------------------------- curved cloth
def _repeat_across(g) -> int:
    """Distance between neighbouring motifs across the cloth, 0 when the pattern does not repeat that way."""
    s = cv2.resize(g, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    H, W = s.shape
    h, w, reach = 75, 42, 10
    scores = []
    for y in np.linspace(reach, H - h - reach - 1, 6).astype(int):
        for x in (int(W * .28), int(W * .36)):
            r = cv2.matchTemplate(s[y - reach:y + h + reach, x + 25:x + 25 + w + int(W * .3)], s[y:y + h, x:x + w], cv2.TM_CCOEFF_NORMED)
            scores.append(r.max(0))
    c = np.median(scores, 0)
    peaks = [i for i in range(1, len(c) - 1) if c[i] >= c[i - 1] and c[i] >= c[i + 1]]
    top = max((c[i] for i in peaks), default=0)
    return 4 * (25 + next(i for i in peaks if c[i] > .93 * top)) if top > .5 else 0


def weft_from_motifs(im, ys, xs):
    """Height of the weft at the grid (ys, xs), read from how far each motif sits above or below the same
    motif further across. Rows without a clear answer are NaN."""
    g = _pattern(im)
    H, W = g.shape
    out = np.full((len(ys), len(xs)), np.nan)
    lag = _repeat_across(g)
    if not lag:
        return out
    w, h, rx, ry = 170, 300, 12, 34
    places = np.arange(int(W * .04), W - w - lag - rx - 20, 60)
    for j, y in enumerate(ys):
        top = int(np.clip(y - h // 2, ry, H - h - ry))
        rows, drop = [], []
        for x in places:
            r = cv2.matchTemplate(g[top - ry:top + h + ry, x + lag - rx:x + lag + w + rx], g[top:top + h, x:x + w], cv2.TM_CCOEFF_NORMED)
            _, c, _, (px, py) = cv2.minMaxLoc(r)
            if c > .5 and 0 < py < 2 * ry:
                a, b = (x + w / 2) / 1000, (x + w / 2 + lag + px - rx) / 1000
                rows.append(np.array([b - a, b * b - a * a, b ** 3 - a ** 3]) * c)
                drop.append((py - ry) * c)
        if len(rows) >= max(6, .3 * len(places)):
            fit = np.linalg.lstsq(np.r_[np.array(rows), np.diag([0, .06, .15])], np.r_[drop, 0, 0, 0], rcond=None)[0]
            t = np.clip(xs, places[0], W - 100) / 1000
            out[j] = np.stack([t, t ** 2, t ** 3], 1) @ fit
    return out


def alike(a, b) -> float:
    """Correlation, 0 for something without any pattern."""
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-3))


def upright(im: np.ndarray) -> np.ndarray:
    """Makes the long lines of the borders run straight along the cloth when it was lying skewed or bent."""
    H, W = im.shape[:2]
    step, reach, z = 48, 30, int(W * .24)
    g = _pattern(im, 1)
    rows = np.arange(step // 2, H, step)
    strips = np.stack([g[max(0, y - 40):y + 40].mean(0) for y in rows])
    drift = []
    for part in (strips[:, :z], strips[:, W - z:]):
        d = np.zeros(len(rows))
        for _ in range(4):
            moved = np.stack([np.interp(np.arange(z) + s, np.arange(z), p) for s, p in zip(d, part)])
            ref = np.median(moved, 0)[reach:-reach]
            c = np.stack([[alike(ref, p[reach + s:z - reach + s]) for s in range(-reach, reach + 1)] for p in part])
            d = c.argmax(1) - float(reach)
        sure = c.max(1)
        clear = float(np.median(sure))
        if clear > .55:
            good = sure > .5
            d = gaussian_filter1d(np.interp(rows, rows[good], d[good]), 2)
        drift.append((clear, d))
    sides = sorted(drift, key=lambda e: -e[0])
    if sides[0][0] < .8 or np.ptp(sides[0][1]) < 5:
        return im                                          # already straight, or no line long enough to judge by
    left, right = [d if clear > .55 else sides[0][1] for clear, d in drift]
    left, right = [np.interp(np.arange(H), rows, d - np.median(d)).astype(np.float32)[:, None] for d in (left, right)]
    x = np.arange(W, dtype=np.float32)[None]
    t = np.clip((x / W - .12) / .76, 0, 1)
    X = x + left * (1 - t) + right * t
    Y = np.repeat(np.arange(H, dtype=np.float32)[:, None], W, 1)
    return cv2.remap(im, X, Y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- light
def remove_glare(im: np.ndarray) -> tuple[np.ndarray, int]:
    """Covers spots of reflected light with the same motif from elsewhere in the cloth. Returns (photo, spots).

    Glare whitens the dark ground between the motifs, so it shows as a pale area wider than any motif. A pale
    motif is told from it by the copy: under glare the same design is still faintly there."""
    H, W = im.shape[:2]
    small = cv2.resize(im, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    pale = cv2.morphologyEx(small.min(2), cv2.MORPH_OPEN, np.ones((13, 13)))
    if np.percentile(pale[:, 40:-40], 98) > 105:
        return im, 0                                       # on light cloth a spot cannot be told from the cloth
    pale = pale - np.median(pale, axis=0, keepdims=True)   # a pale border runs the whole length
    bad = cv2.dilate((pale > np.percentile(pale[:, 40:-40], 98) + 22).astype(np.uint8), np.ones((9, 9)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(bad)
    spots = [st for st in stats[1:] if max(st[2:4]) < .15 * small.shape[1] and 10 <= st[0] and st[0] + st[2] <= small.shape[1] - 10]
    if not spots or len(spots) > 6:
        return im, 0                                       # so many are part of the design
    g, gs, done = _pattern(im), cv2.resize(_pattern(im), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), 0
    for x, y, w, h, _ in spots:
        cx, cy, rx, ry, m = x + w / 2, y + h / 2, w / 2 + 16, h / 2 + 16, 32
        x0, x1 = int(max(cx - rx - m, 0)), int(min(cx + rx + m, W // 4))
        y0, y1 = int(max(cy - ry - m, 0)), int(min(cy + ry + m, H // 4))
        far = lambda f: np.sqrt(((np.arange(x0 * f, x1 * f) / f - cx) / rx) ** 2 + ((np.arange(y0 * f, y1 * f)[:, None] / f - cy) / ry) ** 2)
        around = (far(1) > 1).astype(np.float32)
        score = np.nan_to_num(cv2.matchTemplate(gs, gs[y0:y1, x0:x1], cv2.TM_CCORR_NORMED, mask=around), nan=-1, posinf=-1, neginf=-1)
        dirty = cv2.filter2D(bad.astype(np.float32), -1, np.ones((y1 - y0, x1 - x0), np.float32), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
        score[dirty[:score.shape[0], :score.shape[1]] > .5] = -1       # neither itself nor another spot
        _, c, _, (dx, dy) = cv2.minMaxLoc(score)
        if c < .6:
            continue                                       # nothing alike to copy: leave the photo as it is
        r = far(4)
        x0, x1, y0, y1 = 4 * x0, 4 * x1, 4 * y0, 4 * y1
        X, Y = int(np.clip(4 * dx, 8, W - (x1 - x0) - 8)), int(np.clip(4 * dy, 8, H - (y1 - y0) - 8))
        fine = cv2.matchTemplate(g[Y - 8:Y + y1 - y0 + 8, X - 8:X + x1 - x0 + 8], g[y0:y1, x0:x1], cv2.TM_CCORR_NORMED, mask=(r > 1).astype(np.float32))
        _, _, _, (dx, dy) = cv2.minMaxLoc(np.nan_to_num(fine, nan=-1, posinf=-1, neginf=-1))
        X, Y = X + dx - 8, Y + dy - 8
        inside = r < .7
        same = alike(g[y0:y1, x0:x1][inside], g[Y:Y + y1 - y0, X:X + x1 - x0][inside])
        paler = np.median(im[y0:y1, x0:x1][inside].min(1).astype(int) - im[Y:Y + y1 - y0, X:X + x1 - x0][inside].min(1))
        if same < .3 or paler < 15:
            continue                                       # a different motif, or a clean one
        here, there = im[y0:y1, x0:x1].astype(np.float32), im[Y:Y + y1 - y0, X:X + x1 - x0].astype(np.float32)
        rim = (r > 1) & (r < 1.4)
        there += np.clip(np.median(here[rim], 0) - np.median(there[rim], 0), -12, 12)
        al = np.clip((1 - r) * 5, 0, 1)[..., None]
        im = im if done else im.copy()
        im[y0:y1, x0:x1] = np.uint8(np.clip(np.rint(here * (1 - al) + there * al), 0, 255))
        done += 1
    return im, done


def level_cast(im: np.ndarray) -> np.ndarray:
    """Takes out a band of tinted light, judged on the dark ground of the cloth only."""
    s = cv2.resize(im, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
    x = int(s.shape[1] * .15)
    mid = lab[:, x:-x].reshape(-1, 3)
    if np.percentile(mid[:, 0], 25) > 95:
        return im
    ground = np.median(mid[mid[:, 0] < np.percentile(mid[:, 0], 25)], 0)
    on = ((np.abs(lab - ground) < (30, 14, 26)).all(2)).astype(np.float32)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 12)
    weight = blur(on)
    tint = blur((lab[..., 1:] - ground[1:]) * on[..., None]) / np.maximum(weight, 1e-3)[..., None]
    tint *= np.clip(weight / .1, 0, 1)[..., None]
    lo, hi = np.percentile(tint[:, x:-x].reshape(-1, 2), [2, 98], axis=0)
    if (hi - lo).max() < 7:
        return im                                          # the cloth's own slight variation
    H, W = im.shape[:2]
    out = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    far = np.abs(out - (ground - (0, 128, 128)) * (100 / 255, 1, 1)).astype(np.float32)
    # full strength on the ground, fading out towards the motifs, whose own colours stay
    share = np.clip(2 - np.maximum(far[..., 0] / 14, np.maximum(far[..., 1], far[..., 2]) / 13), 0, 1)
    out[..., 1:] -= cv2.resize(tint, (W, H), interpolation=cv2.INTER_CUBIC) * share[..., None]
    return np.uint8(np.clip(np.rint(cv2.cvtColor(out, cv2.COLOR_LAB2BGR) * 255), 0, 255))


def remove_lettering(im: np.ndarray) -> np.ndarray:
    """Covers printed letters that the photo cuts off at the very end of the pallu."""
    H, W = im.shape[:2]
    x = int(W * .16)
    lab = cv2.cvtColor(im[-160:, x:-x], cv2.COLOR_BGR2LAB).astype(np.float32)
    plain = np.median(lab, axis=1, keepdims=True)          # one colour per row
    odd = np.abs(lab - plain).max(2) > 22
    rows = 0
    while rows < len(odd) and odd[-1 - rows].mean() < .12:
        rows += 1                                          # the plain strip at the end
    if rows < 8 or rows == len(odd):
        return im
    n, lb, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(odd[-rows:].astype(np.uint8), np.ones((5, 9))))
    ends = [i for i in range(1, n) if st[i, 1] + st[i, 3] >= rows - 1 and st[i, 4] > 60]
    if not ends or len(ends) > 6:
        return im
    mask = np.zeros((H, W), np.uint8)
    mask[H - rows:, x:W - x] = np.isin(lb, ends)
    top = max(0, H - rows - 20)
    out = im.copy()
    out[top:] = cv2.inpaint(im[top:], cv2.dilate(mask[top:], np.ones((7, 7))), 5, cv2.INPAINT_TELEA)
    return out
