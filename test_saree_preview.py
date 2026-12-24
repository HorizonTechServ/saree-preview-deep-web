"""python -m pytest test_saree_preview.py"""
import numpy as np
import cv2
import pytest

from saree_preview import FabricError, categories, compose, read_fabric, templates
from saree_preview.draping import load_template
from saree_preview.fabric import straighten
from saree_preview.repair import remove_glare, weft_from_motifs

W = 480


def cloth(pallu="bottom", border=110):
    """Drawn test saree with a known border, pallu and 200 px repeat."""
    im = np.full((2400, 1500, 3), (60, 40, 150), np.uint8)
    for y in range(0, 2400, 100):
        for x in range(200 + (y // 100 % 2) * 60, 1350, 120):
            cv2.circle(im, (x, y + 50), 16, (90, 190, 230), -1)
    im[:, :border] = im[:, -border:] = (70, 170, 215)
    im[-600:] = (70, 170, 215)
    for y in range(1830, 2400, 90):
        im[y:y + 18] = (60, 40, 150)
    return np.ascontiguousarray(np.rot90(im, {"bottom": 0, "right": 1, "top": 2, "left": 3}[pallu]))


@pytest.fixture(scope="module")
def fab():
    return read_fabric(cloth())


@pytest.mark.parametrize("side", ["bottom", "top", "left", "right"])
def test_photo_is_read_whichever_way_it_was_taken(side):
    f = read_fabric(cloth(side))
    assert abs(f.pallu - 600 * 2384 / 1500) < 40
    assert all(abs(b - 110 * 2384 / 1500) < 40 for b in f.border)
    assert abs(f.period / (200 * 2384 / 1500) % 1 - .5) > .46          # a whole number of repeats
    assert np.abs(f.ground - (60, 40, 150)).max() < 12


def test_photo_without_pallu_says_so():
    f = read_fabric(cloth()[:1700])
    assert f.pallu == 0 and any("pallu" in n for n in f.notes)


@pytest.mark.parametrize("t", [t["id"] for t in templates()])
def test_body_blouse_and_outline_never_change(fab, t):
    tp = load_template(t)
    small = lambda a: cv2.resize(a, (W, W * 3 // 2), interpolation=cv2.INTER_AREA)
    outside = small(tp.cover) == 0
    a, b = compose(fab, "regular", t, W), compose(fab, "kanjivaram", t, W)
    assert np.array_equal(a[outside], b[outside])
    body = outside & (small(tp.matte) == 255)
    assert np.abs(a[body].astype(int) - small(tp.photo)[body]).max(initial=0) <= 1


def test_every_category_drapes_differently_and_keeps_the_colour(fab):
    out = {c["id"]: compose(fab, c["id"], "standing", W) for c in categories()}
    on = cv2.resize(load_template("standing").cover, (W, W * 3 // 2), interpolation=cv2.INTER_AREA) == 255
    lab = {k: cv2.cvtColor(v, cv2.COLOR_BGR2LAB).astype(float)[on] for k, v in out.items()}
    names = list(out)
    assert len(names) == 10
    for i, a in enumerate(names):
        assert np.abs(lab[a].mean(0) - lab["regular"].mean(0)).max() < 14, a
        for b in names[i + 1:]:
            assert np.abs(lab[a] - lab[b]).mean() > 1, (a, b)


def test_names_and_bad_input(fab):
    assert np.array_equal(compose(fab, "Silk Saree", "back", 300), compose(fab, "silk", "back", 300))
    for args in (("velvet", "back"), ("silk", "nowhere")):
        with pytest.raises(ValueError):
            compose(fab, *args, 300)
    with pytest.raises(FabricError):
        read_fabric(b"not a picture")


# ---- faults in the photo
def patola(narrow=(40, 120, 200), bend=0, glare=False):
    """A dark cloth of repeating flowers: a wide striped border on the left, a narrow plain one on the right."""
    im = np.full((2400, 1600, 3), (60, 45, 25), np.uint8)
    for j, y in enumerate(range(60, 2400, 120)):
        for x in range(350 + 60 * (j % 2), 1500, 120):
            cv2.circle(im, (x, y), 24, (90, 70, 210), -1)
            cv2.circle(im, (x, y), 9, (80, 190, 230), -1)
            cv2.line(im, (x + 34, y + 20), (x + 84, y + 44), (225, 235, 235), 7)
    for y in range(1900, 2400, 100):
        im[y:y + 40, 310:] = (80, 190, 230)
    im[:, :60] = im[:, 250:310] = (90, 150, 170)
    im[:, -70:] = narrow
    if glare:
        yy, xx = np.mgrid[:2400, :1600]
        im = np.uint8(im + (240. - im) * (.85 * np.exp(-(((xx - 900) / 55) ** 2 + ((yy - 1200) / 55) ** 2) ** 2))[..., None])
    if bend:
        yy, xx = np.mgrid[:2400, :1600].astype(np.float32)
        im = cv2.remap(im, xx, yy + bend * np.sin((xx - 330) / 1270 * np.pi), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return im


def test_two_different_borders_stay_different():
    fab = read_fabric(patola())
    left, right = fab.cloth[:, 20:80].mean((0, 1)), fab.cloth[:, -80:-20].mean((0, 1))
    assert np.abs(left - (90, 150, 170)).max() < 15 and np.abs(right - (40, 120, 200)).max() < 15


def test_curved_cloth_is_straightened():
    im = cv2.resize(patola(bend=30), None, fx=1.49, fy=1.49)
    wave = lambda a: np.ptp(np.nanmedian(weft_from_motifs(a, np.arange(150, int(len(a) * .7), 120), np.arange(140, a.shape[1] - 100, 40)), 0)[10:-4])
    assert wave(im) > 25 and wave(straighten(im)) < 6


def test_glare_is_covered_and_clean_cloth_is_not_touched():
    clean, shiny = [cv2.resize(patola(glare=g), None, fx=1.49, fy=1.49) for g in (False, True)]
    same, spots = remove_glare(clean)
    assert spots == 0 and same is clean
    out, spots = remove_glare(shiny)
    spot = np.s_[1700:1876, 1250:1430]
    error = lambda a: np.abs(a[spot].astype(int) - clean[spot]).mean()
    assert spots == 1 and error(out) < .2 * error(shiny)
