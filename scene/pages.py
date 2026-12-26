"""Typeset the open book (Thoreau, Walden, 1854 - public domain) on foxed paper."""
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from layout import *
from textures import vnoise, fbm, smooth

PW, PH, D = 125, 195, 16                      # page size mm, texels per mm
FONTS = ROOT / "scene" / "fonts"
L_TXT = """was a cheerful invitation to make my life of equal simplicity, and I may say innocence, with Nature herself. I have been as sincere a worshipper of Aurora as the Greeks. I got up early and bathed in the pond; that was a religious exercise, and one of the best things which I did. They say that characters were engraven on the bathing tub of king Tching-thang to this effect: “Renew thyself completely each day; do it again, and again, and forever again.” I can understand that. Morning brings back the heroic ages. I was as much affected by the faint hum of a mosquito making its invisible and unimaginable tour through my apartment at earliest dawn, when I was sitting with door and windows open, as I could be by any trumpet that ever sang of fame. It was Homer’s requiem; itself an Iliad and Odyssey in the air, singing its own wrath and wanderings. There was something cosmical about it; a standing advertisement, till forbidden, of the everlasting vigor and fertility of the world. The morning, which is the most memorable season of the day, is the awakening hour. Then there is least somnolence in us; and for an hour, at least, some part of us awakes which slumbers all the rest of the day and night. Little is to be expected of that day, if it can be called a day, to which we are not awakened by our Genius, but by the mechanical nudgings of some servitor."""
R_TXT = """To him whose elastic and vigorous thought keeps pace with the sun, the day is a perpetual morning. It matters not what the clocks say or the attitudes and labors of men. Morning is when I am awake and there is a dawn in me. Moral reform is the effort to throw off sleep.|We must learn to reawaken and keep ourselves awake, not by mechanical aids, but by an infinite expectation of the dawn, which does not forsake us in our soundest sleep. I know of no more encouraging fact than the unquestionable ability of man to elevate his life by a conscious endeavor. It is something to be able to paint a particular picture, or to carve a statue, and so to make a few objects beautiful; but it is far more glorious to carve and paint the very atmosphere and medium through which we look, which morally we can do. To affect the quality of the day, that is the highest of arts. Every man is tasked to make his life, even in its details, worthy of the contemplation of his most elevated and critical hour.|I went to the woods because I wished to live deliberately, to front only the essential facts of life, and see if I could not learn what it had to teach, and not, when I came to die, discover that I had not lived."""


def page(text, head, folio, left, rng):
    w, h = PW * D, PH * D
    im = Image.new("L", (w, h), 0); dr = ImageDraw.Draw(im)
    f = ImageFont.truetype(str(FONTS / "EBGaramond-normal.ttf"), int(4.45 * D))
    fh = ImageFont.truetype(str(FONTS / "EBGaramond-italic.ttf"), int(3.5 * D))
    x0, x1 = (15 * D, w - 18 * D) if left else (18 * D, w - 15 * D)
    y, lead, sp = 25 * D, 6.05 * D, dr.textlength(" ", f)
    dr.text(((x0 + x1) / 2, 17 * D), head, 255, fh, anchor="ms")
    dr.text((x0 if left else x1, 17 * D), folio, 255, f, anchor="ls" if left else "rs")
    for pi, para in enumerate(text.split("|")):
        words, line, ind = para.split(), [], (5 * D if pi or not left else 0)
        def flush(line, last, ind):
            nonlocal y
            ws = [dr.textlength(t, f) for t in line]; gap = sp if last else (x1 - x0 - ind - sum(ws)) / max(len(line) - 1, 1)
            x = x0 + ind
            for t, wt in zip(line, ws):
                dr.text((x, y + rng.normal(0, .25)), t, int(rng.uniform(215, 255)), f, anchor="ls"); x += wt + gap
            y += lead
        for t in words:
            if line and sum(dr.textlength(q, f) for q in line + [t]) + sp * .82 * len(line) > x1 - x0 - ind:
                flush(line, False, ind); line, ind = [], 0
                if y > h - 18 * D: break
            line.append(t)
        if line and y <= h - 18 * D: flush(line, True, ind)
    ink = np.asarray(im, np.float32) / 255
    ink = cv2.GaussianBlur(ink, (0, 0), .9) * np.clip(.90 + .10 * vnoise(h, w, 5, 5, rng), .6, 1)
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32) / D
    e = np.minimum(np.minimum(Y, PH - Y), PW - X if not left else X)
    tan = .36 * np.exp(-e / 6) + .20 * np.exp(-e / 28) + .06 * fbm(h, w, 30 * D, 30 * D, rng, 4)
    spots = smooth(2.5, 3.6, fbm(h, w, 1.6 * D, 1.6 * D, rng, 3, .6)) * .30
    paper = np.array([226, 215, 191], np.float32) / 255
    col = paper * (1 - np.clip(tan, 0, 1)[..., None] * np.array([.14, .24, .42], np.float32))
    col = col * (1 - np.clip(spots, 0, 1)[..., None] * np.array([.12, .26, .42], np.float32))
    col *= 1 + .012 * vnoise(h, w, 3, 9, rng)[..., None]
    ghost = cv2.GaussianBlur(ink[:, ::-1], (0, 0), 5) * .05                       # show-through
    col *= 1 - ghost[..., None]
    col = col * (1 - ink[..., None] * .90) + np.array([30, 25, 22], np.float32) / 255 * ink[..., None] * .90
    return (np.clip(col, 0, 1)[..., ::-1] * 255).astype(np.uint8)


if __name__ == "__main__":
    rng = np.random.default_rng(1854)
    cv2.imwrite(str(BUILD / "page_l.png"), page(L_TXT, "Walden", "88", True, rng))
    cv2.imwrite(str(BUILD / "page_r.png"), page(R_TXT, "Where I Lived, and What I Lived For", "89", False, rng))
