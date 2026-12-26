"""Procedural PBR maps for the desk: aged oak, micro scratches, fingerprints, dust.

  python scene/textures.py            -> build/oak_*.png, build/hero_*.png, build/print_*.png
"""
import sys
import numpy as np, cv2
from layout import *

f32 = np.float32
W, H = 8192, 4096                       # desk top: 0.177 mm / texel
PX = DESK_LEN / W


def vnoise(h, w, cy, cx, rng):
    """Smooth value noise with cell size (cy, cx) texels, ~unit variance."""
    gh, gw = int(np.ceil(h / cy)) + 4, int(np.ceil(w / cx)) + 4
    g = rng.standard_normal((gh, gw)).astype(f32)
    M = np.array([[1 / cx, 0, 1 + rng.random()], [0, 1 / cy, 1 + rng.random()]], f32)
    return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT) * 1.45


def fbm(h, w, cy, cx, rng, octaves=4, gain=0.5):
    out, a, n = np.zeros((h, w), f32), 1.0, 0.0
    for _ in range(octaves):
        out += a * vnoise(h, w, max(cy, 1), max(cx, 1), rng)
        n += a * a
        a *= gain; cy /= 2; cx /= 2
    return out / np.sqrt(n)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def strokes(img, x, y, length, slope, levels, curve=None, rng=None):
    """Rasterise many short anti-aliased strokes, grouped by intensity level (0..255)."""
    S = 4; k = 1 << S
    n = 2 if curve is None else 6
    t = np.linspace(-.5, .5, n, dtype=f32)[None]
    px = x[:, None] + t * (length * np.cos(slope))[:, None]
    py = y[:, None] + t * (length * np.sin(slope))[:, None]
    if curve is not None:
        bend = (t * t - .08) * (curve * length)[:, None]
        px -= bend * np.sin(slope)[:, None]; py += bend * np.cos(slope)[:, None]
    pts = np.stack([px, py], -1)
    pts = np.round(pts * k).astype(np.int32)
    q = np.clip((levels // 16) * 16 + 15, 0, 255).astype(int)
    for lv in np.unique(q):                     # ascending: strongest stroke wins
        cv2.polylines(img, list(pts[q == lv]), False, int(lv), 1, cv2.LINE_AA, S)


def plank(h, w, rng, width_m, tone, quarter=False):
    """One flat-sawn oak board: a slice through a log with ring-porous growth rings."""
    y = (np.arange(h, dtype=f32) * PX)[:, None]
    x = (np.arange(w, dtype=f32) * PX)[None]
    wander = vnoise(h, w, .30 / PX, .55 / PX, rng) * .006 + vnoise(h, w, .06 / PX, .20 / PX, rng) * .0012
    cy = width_m * rng.uniform(.25, .75) if not quarter else -width_m * rng.uniform(1.2, 1.8)
    depth = rng.uniform(.030, .060) if not quarter else .02
    tilt = rng.choice([-1, 1]) * rng.uniform(.030, .055)
    yy = y - cy + wander
    zz = depth + tilt * (x - rng.uniform(0, 1.4)) + vnoise(h, w, .25 / PX, .45 / PX, rng) * .0034 \
        + vnoise(h, w, .03 / PX, .10 / PX, rng) * .0007
    r = np.sqrt(yy * yy + zz * zz) + vnoise(h, w, .0025 / PX, .05 / PX, rng) * .00022 \
        + vnoise(h, w, .012 / PX, .09 / PX, rng) * .0005
    widths = np.clip(rng.lognormal(np.log(.0031), .33, 400), .0013, .0065)
    edges = np.concatenate([[0], np.cumsum(widths)]).astype(f32)
    ph = np.interp(r, edges, np.arange(edges.size)).astype(f32)
    k = np.floor(ph); f = ph - k
    ringtone = rng.normal(0, 1, 500).astype(f32)[np.clip(k.astype(int), 0, 499)]
    early = smooth(0, .07, f) * (1 - smooth(.14, .46, f))
    late = smooth(.45, .97, f)

    # Vessels: open pores crowd into the earlywood, stretched along the fibre
    slope = cv2.Sobel(wander, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dens = np.clip(.75 + .35 * vnoise(h, w, .02 / PX, .05 / PX, rng), .15, 1.3)
    n = int(h * w * PX * PX * 1e6 * 3.1)
    px, py = rng.uniform(0, w, n), rng.uniform(0, h, n)
    ix, iy = px.astype(int), py.astype(int)
    keep = rng.random(n) < (.10 + .75 * early[iy, ix] ** 1.4 * dens[iy, ix])
    px, py, ix, iy = px[keep], py[keep], ix[keep], iy[keep]
    m = px.size
    pores = np.zeros((h, w), np.uint8)
    strokes(pores, px, py, np.clip(rng.lognormal(np.log(.0019), .62, m), .0004, .010) / PX,
            -slope[iy, ix] + rng.normal(0, .010, m), rng.uniform(70, 255, m) * (.55 + .45 * early[iy, ix]))
    # Ray ends: fine, long, low-contrast ticks everywhere
    m = int(h * w * PX * PX * 1e6 * .22)
    px, py = rng.uniform(0, w, m), rng.uniform(0, h, m)
    rays = np.zeros((h, w), np.uint8)
    strokes(rays, px, py, np.clip(rng.lognormal(np.log(.006), .5, m), .002, .024) / PX,
            -slope[py.astype(int), px.astype(int)] + rng.normal(0, .008, m), rng.uniform(40, 230, m))
    pores = cv2.GaussianBlur(pores, (0, 0), .55).astype(f32) / 255
    rays = cv2.GaussianBlur(rays, (0, 0), .6).astype(f32) / 255

    fibre = .6 * vnoise(h, w, 1.6, .012 / PX, rng) + .6 * vnoise(h, w, 4, .03 / PX, rng)
    cloud = fbm(h, w, .05 / PX, .22 / PX, rng, 3)
    v = .62 + tone + .030 * ringtone - .055 * early * dens + .030 * late + .034 * fibre + .060 * cloud \
        + .035 * vnoise(h, w, .004 / PX, .10 / PX, rng)
    if quarter:                                   # medullary ray fleck on the rift/quarter board
        fl = vnoise(h, w, .0070 / PX, .0085 / PX, rng) + .55 * vnoise(h, w, .0020 / PX, .010 / PX, rng)
        fl = smooth(1.25, 1.60, fl + .45 * vnoise(h, w, .03 / PX, .1 / PX, rng)) * np.clip(.7 + .3 * vnoise(h, w, 3, 40, rng), 0, 1.2)
        v += .085 * fl; pores *= 1 - .5 * np.clip(fl, 0, 1)
    else:
        fl = np.zeros_like(v)
    height = -.075 * pores - .020 * early - .010 * rays + .004 * fibre      # mm
    return v, pores, rays, early, fl, height


def oak(rng):
    v = np.zeros((H, W), f32); pores = v.copy(); rays = v.copy(); fleck = v.copy()
    height = v.copy(); hue = v.copy(); seam = np.zeros((H, W), f32)
    wid = np.array([.128, .112, .137, .104, .131, .113]); wid *= DESK_DEP / wid.sum()
    y0 = 0
    for i, wm in enumerate(wid):
        y1 = H if i == len(wid) - 1 else y0 + int(round(wm / PX))
        a = plank(y1 - y0, W, rng, wm, [.02, -.05, .035, -.015, .045, -.03][i], quarter=(i == 3))
        v[y0:y1], pores[y0:y1], rays[y0:y1], fleck[y0:y1] = a[0], a[1], a[2], a[4]
        # boards sit a hair proud of each other and are very slightly cupped
        c = np.linspace(-1, 1, y1 - y0, dtype=f32)[:, None]
        height[y0:y1] = a[5] - .10 * c * c + rng.uniform(-.04, .04)
        hue[y0:y1] = rng.uniform(-1, 1)
        if i:
            g = np.abs(np.arange(H, dtype=f32)[:, None] - y0 - .5) * PX * 1000      # mm from joint
            open_ = np.clip(.26 + .20 * vnoise(1, W, 1, .10 / PX, rng), .04, .75)
            seam = np.maximum(seam, 1 - smooth(open_ * .45, open_ + .16, g))
        y0 = y1
    return v, pores, rays, fleck, height, hue, seam


def disc(cu, cv):
    u = (np.arange(W, dtype=f32) * PX)[None] - cu
    vv = (np.arange(H, dtype=f32) * PX)[:, None] - cv
    return u, vv


def desk_maps():
    rng = np.random.default_rng(1871)
    v, pores, rays, fleck, height, hue, seam = oak(rng)
    print("oak boards done", flush=True)

    # --- wear -------------------------------------------------------------
    big = fbm(H, W, .10 / PX, .16 / PX, rng, 5, .55)
    edge_v = np.minimum(np.arange(H, dtype=f32), H - 1 - np.arange(H, dtype=f32))[:, None] * PX
    edge_u = np.minimum(np.arange(W, dtype=f32), W - 1 - np.arange(W, dtype=f32))[None] * PX
    edge = np.minimum(edge_v, edge_u)
    worn = smooth(.55, 1.7, big + 1.5 * np.exp(-edge / .012) + .35 * vnoise(H, W, .004 / PX, .03 / PX, rng))
    grime = smooth(.2, 2.0, fbm(H, W, .07 / PX, .09 / PX, rng, 5, .6) + .5 * np.exp(-edge / .05))

    # scratches: many shallow hairlines, a few that cut through the finish
    fine = np.zeros((H, W), np.uint8)
    n = 26000
    ang = np.where(rng.random(n) < .55, rng.normal(0, .28, n), rng.uniform(-np.pi / 2, np.pi / 2, n))
    strokes(fine, rng.uniform(0, W, n), rng.uniform(0, H, n),
            np.clip(rng.lognormal(np.log(.014), .75, n), .002, .12) / PX, ang,
            rng.uniform(0, 1, n) ** 2.5 * 200 + 20, curve=rng.normal(0, .10, n))
    fine = cv2.GaussianBlur(fine, (0, 0), .5).astype(f32) / 255
    deep = np.zeros((H, W), np.uint8)
    n = 150
    strokes(deep, rng.uniform(0, W, n), rng.uniform(0, H, n),
            np.clip(rng.lognormal(np.log(.028), .7, n), .006, .20) / PX, rng.uniform(-1.4, 1.4, n),
            rng.uniform(90, 255, n), curve=rng.normal(0, .16, n))
    deep = cv2.GaussianBlur(deep, (0, 0), .8).astype(f32) / 255
    deep *= np.clip(.75 + .5 * vnoise(H, W, 14, 14, rng), .1, 1.2)
    # dents
    dents = np.zeros((H, W), f32)
    for _ in range(190):
        cx, cy = rng.integers(20, W - 20), rng.integers(20, H - 20)
        a, b = rng.uniform(.0006, .0030) / PX, rng.uniform(.0004, .0016) / PX
        R = int(3 * a) + 2; x0, x1, yy0, yy1 = max(cx - R, 0), min(cx + R, W), max(cy - R, 0), min(cy + R, H)
        X, Y = np.meshgrid(np.arange(x0, x1) - cx, np.arange(yy0, yy1) - cy)
        t = rng.uniform(0, np.pi); X, Y = X * np.cos(t) + Y * np.sin(t), -X * np.sin(t) + Y * np.cos(t)
        dents[yy0:yy1, x0:x1] = np.maximum(dents[yy0:yy1, x0:x1], rng.uniform(.3, 1) * np.exp(-(X / a) ** 2 - (Y / b) ** 2))

    # cup rings: two dark tannin rings, one pale heat ring, one ink spot
    ring_d, ring_w = np.zeros((H, W), f32), np.zeros((H, W), f32)
    for cu, cvv, rad, kind, wgt in [(.475, .245, .0385, 0, .85), (.452, .292, .0385, 0, .45), (.86, .47, .043, 1, .8)]:
        U, V = disc(cu, cvv)
        d = np.sqrt(U * U + V * V); th = np.arctan2(V, U)
        wob = .0004 * np.sin(3 * th + cu * 40) + .0003 * vnoise(H, W, 30, 30, rng)
        gate = np.clip(.62 + .45 * np.sin(th + cu * 17) + .28 * np.sin(2 * th + 1) + .22 * vnoise(H, W, 60, 60, rng), 0, 1)
        e = np.abs(d - rad + wob)
        if kind == 0:
            q = np.exp(-(e / .0011) ** 2) + .35 * np.exp(-(e / .0034) ** 2)
            ring_d = np.maximum(ring_d, wgt * gate * q)
        else:
            ring_w = np.maximum(ring_w, wgt * gate * np.exp(-(e / .0042) ** 2))
    ink = np.zeros((H, W), f32)
    for cu, cvv, rad in [(.61, .60, .0042), (.6185, .6065, .0012), (.603, .612, .0008), (.96, .20, .0026)]:
        U, V = disc(cu, cvv)
        ink = np.maximum(ink, 1 - smooth(rad * .82, rad * 1.12, np.sqrt(U * U + V * V) + .0004 * vnoise(H, W, 8, 8, rng)))

    # --- base colour (built in sRGB, aged and oiled) -------------------------
    v = v + .10 * worn - .085 * grime
    stops = np.array([.20, .42, .60, .78, 1.0], f32)
    pal = np.array([[58, 35, 20], [104, 67, 38], [146, 99, 58], [181, 131, 82], [208, 164, 112]], f32) / 255
    col = np.stack([np.interp(v, stops, pal[:, c]) for c in range(3)], -1).astype(f32)
    col[..., 0] *= 1 + .020 * hue; col[..., 2] *= 1 - .055 * hue
    def mix(col, c, a):
        a = np.clip(a, 0, 1)[..., None]
        return col * (1 - a) + np.array(c, f32) / 255 * a
    col = mix(col, (50, 31, 18), pores * .74)
    col = mix(col, (74, 46, 27), rays * .40)
    col = mix(col, (40, 24, 14), ring_d * .62)
    col = mix(col, (214, 196, 170), ring_w * .30)
    col = mix(col, (196, 158, 114), fine * .30 + deep * .66 * (1 - .4 * pores))
    col = mix(col, (52, 33, 20), dents * .35)
    col = mix(col, (24, 26, 40), ink * .86)
    col = mix(col, (24, 15, 9), seam * .93)

    # --- roughness of the old wax/shellac film -------------------------------
    rough = .335 + .030 * big + .17 * worn + .055 * grime + .20 * pores + .07 * rays + .10 * fine + .26 * deep \
        + .08 * ring_d + .12 * ring_w + .45 * seam + .012 * vnoise(H, W, 3, 9, rng)
    rough = np.clip(rough, .16, .95)

    # --- height in mm -> tangent-space normal -------------------------------
    height = height + .16 * vnoise(H, W, .055 / PX, .16 / PX, rng) + .020 * vnoise(H, W, .012 / PX, .03 / PX, rng) \
        - .022 * fine - .10 * deep - .20 * dents - .55 * seam - .012 * worn + .004 * vnoise(H, W, 2, 5, rng)
    height = height.astype(f32); s = 1.0 / (PX * 1000)
    gx = cv2.Scharr(height, cv2.CV_32F, 1, 0) / 32 * s
    gy = cv2.Scharr(height, cv2.CV_32F, 0, 1) / 32 * s
    nz = 1 / np.sqrt(1 + gx * gx + gy * gy)
    # image row 0 is v = 1 in Blender, and rows here run with +v, so maps are flipped on save
    nrm = np.stack([-gx * nz, -gy * nz, nz], -1) * .5 + .5

    def save(name, a, bits=8):
        a = np.clip(a, 0, 1)[::-1]
        a = (a * (255 if bits == 8 else 65535) + .5).astype(np.uint8 if bits == 8 else np.uint16)
        cv2.imwrite(str(BUILD / name), a if a.ndim == 2 else a[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
    save("oak_basecolor.png", col); save("oak_roughness.png", rough); save("oak_normal.png", nrm, 16)
    h01 = (height - height.min()) / (height.max() - height.min())
    save("oak_height.png", h01, 16)
    print("desk maps done; height range mm", float(height.min()), float(height.max()), flush=True)


# ---------------------------------------------------------------- fingerprints
def fingerprint(rng, kind, n=720, mm=26.0):
    """Ridge pattern grown from noise with oriented Gabor filters over a loop/whorl field."""
    px = mm / n
    Y, X = np.mgrid[0:n, 0:n].astype(f32)
    X = (X - n / 2) * px; Y = (Y - n / 2) * px                     # mm, y down
    z = X + 1j * -Y
    if kind == "whorl":
        cores, deltas = [0 + 2.2j, .3 - .4j], [-8.5 - 8j, 8.8 - 7.5j]
    elif kind == "left":
        cores, deltas = [0 + 1.5j], [7.5 - 7.5j]
    else:
        cores, deltas = [.4 + 1.5j], [-7.5 - 7.0j]
    th = np.zeros((n, n), f32)
    for d in deltas: th += np.angle(z - d) * .5
    for c in cores: th -= np.angle(z - c) * .5
    th = -(th) + (np.pi / 2 if len(cores) == 1 else 0)
    th = np.mod(-th if len(cores) == 2 else -th, np.pi)
    c2, s2 = np.cos(2 * th), np.sin(2 * th)
    img = rng.standard_normal((n, n)).astype(f32)
    K, period = 32, .47 / px
    R = int(period * 1.4); gy, gx = np.mgrid[-R:R + 1, -R:R + 1].astype(f32)
    idx = np.round(th / np.pi * K).astype(int) % K
    sig = period * .46
    bank = []
    for i in range(K):
        a = i * np.pi / K                                         # ridge direction (image coords, y down)
        across = -gx * np.sin(a) + gy * np.cos(a)
        g = np.exp(-(gx * gx + gy * gy) / (2 * sig * sig)) * np.cos(2 * np.pi * across / period)
        g -= g.mean(); bank.append(g / np.abs(g).sum())
    for _ in range(11):
        out = np.empty_like(img)
        for i in range(K):
            m = idx == i
            if m.any(): out[m] = cv2.filter2D(img, -1, bank[i], borderType=cv2.BORDER_REFLECT)[m]
        img = np.tanh(out / (out.std() + 1e-6) * 1.6)
    ridge = smooth(-.35, .55, img)
    # sweat pores, pressure and dry patches
    pore = (rng.random((n, n)) < .0028).astype(f32); pore = cv2.GaussianBlur(pore, (0, 0), 2.0) * 22
    ridge *= 1 - np.clip(pore, 0, .85)
    e = np.sqrt((X / 7.6) ** 2 + ((Y + .3) / 10.6) ** 2) + .055 * vnoise(n, n, 60, 60, rng)
    press = 1 - smooth(.72, 1.02, e)
    patch = np.clip(.78 + .30 * vnoise(n, n, 90, 90, rng) + .22 * vnoise(n, n, 22, 22, rng), .08, 1)
    return np.clip((ridge * .93 + .10) * press * patch, 0, 1)


def hero_maps(prints):
    """0.06 mm/texel overlay for the in-focus area: R skin oil, G micro scratches, B dust film."""
    rng = np.random.default_rng(77)
    N = 8192; u0, v0, du, dv = HERO; px = du / N
    oil = np.zeros((N, N), f32)

    def stamp(u, v, ang, idx, amt, smear=0.0, scale=1.0):
        p = prints[idx]; n = p.shape[0]; mm = 26.0 * scale
        if smear:
            L = int(smear / (mm / n)); k = np.zeros((L, L), f32); k[L // 2] = np.linspace(1, .2, L); k /= k.sum()
            p = .75 * cv2.filter2D(p, -1, k) + .25 * p
        s = mm / 1000 / n / px                                    # print texels -> hero texels
        c, sn = np.cos(ang) * s, np.sin(ang) * s
        cx, cy = (u - u0) / px, (v - v0) / px
        M = np.array([[c, -sn, cx - (c - sn) * n / 2], [sn, c, cy - (sn + c) * n / 2]], f32)
        oil[:] = np.maximum(oil, amt * cv2.warpAffine(p, M, (N, N), flags=cv2.INTER_AREA))

    for a in PRINTS: stamp(*a)
    # palm-heel and sleeve smears
    for cu, cvv, a, b, t, amt in SMEARS:
        Y, X = np.mgrid[0:N, 0:N].astype(f32)
        X = X * px + u0 - cu; Y = Y * px + v0 - cvv
        X, Y = X * np.cos(t) + Y * np.sin(t), -X * np.sin(t) + Y * np.cos(t)
        m = np.exp(-(X / a) ** 2 - (Y / b) ** 2)
        streak = np.clip(.55 + .35 * vnoise(N, N, 40, 40, rng) + .30 * vnoise(N, N, 9, 9, rng), 0, 1)
        oil = np.maximum(oil, amt * m * streak); del X, Y, m, streak

    scr = np.zeros((N, N), np.uint8)
    n = 15000
    ang = np.where(rng.random(n) < .5, rng.normal(.1, .35, n), rng.uniform(-np.pi / 2, np.pi / 2, n))
    strokes(scr, rng.uniform(0, N, n), rng.uniform(0, N, n),
            np.clip(rng.lognormal(np.log(.0085), .8, n), .001, .09) / px, ang,
            rng.uniform(0, 1, n) ** 2.2 * 225 + 25, curve=rng.normal(0, .14, n))
    scr = cv2.GaussianBlur(scr, (0, 0), .7).astype(f32) / 255

    dust = .50 + .20 * fbm(N, N, .06 / px, .08 / px, rng, 5, .6)
    specks = (rng.random((N, N), dtype=f32) < 7e-4).astype(f32) * (.3 + .7 * rng.random((N, N), dtype=f32))
    specks = np.clip(cv2.GaussianBlur(specks, (0, 0), 1.1) * 7, 0, 1)
    # the last half-hearted wipe with a cloth
    Y, X = np.mgrid[0:N, 0:N].astype(f32); X = X * px + u0; Y = Y * px + v0
    rad = np.hypot(X - .62, Y - 1.02)
    arc = np.exp(-((rad - .56) / .050) ** 2)
    lines = np.interp(rad, np.linspace(0, 2, 9000), .5 + .5 * np.tanh(rng.standard_normal(9000))).astype(f32)
    dust = dust * (1 - .72 * arc * (.55 + .45 * lines))
    dust = np.clip(dust * (1 - .92 * np.clip(oil * 1.1, 0, 1)), 0, 1)
    dust = np.clip(dust * .75 + specks * .8, 0, 1)
    fade = np.minimum(np.minimum(np.arange(N), N - 1 - np.arange(N)) / (N * .06), 1).astype(f32)
    fade = fade[:, None] * fade[None]
    rgb = np.stack([oil * fade, scr * fade, dust * fade], -1)
    cv2.imwrite(str(BUILD / "hero_masks.png"), (np.clip(rgb, 0, 1)[::-1, :, ::-1] * 255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 2])
    h = (-scr * .0075 * fade + oil * .0016 * fade).astype(f32)    # mm
    s = 1 / (px * 1000)
    gx = cv2.Scharr(h, cv2.CV_32F, 1, 0) / 32 * s; gy = cv2.Scharr(h, cv2.CV_32F, 0, 1) / 32 * s
    nrm = np.stack([.5 - .5 * gx, .5 - .5 * gy, np.ones_like(gx)], -1)
    cv2.imwrite(str(BUILD / "hero_normal.png"), (np.clip(nrm, 0, 1)[::-1, :, ::-1] * 65535 + .5).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 2])
    print("hero maps done", flush=True)


# (ahead of camera m, right of camera m, angle, print index, amount, smear mm, scale): placed around the plane of focus
PRINTS = [
    (.553, -.082, 1.62, 1, 1.0, 0, 1.0), (.575, -.060, 1.52, 4, 1.0, 0, 1.04), (.580, -.036, 1.40, 0, .92, 0, 1.0),
    (.566, -.014, 1.22, 3, .75, 2.5, .86), (.500, -.066, 2.35, 4, .95, 0, 1.18), (.520, .012, 1.9, 1, .70, 4.0, 1.0),
    (.512, -.205, 1.1, 4, .95, 0, 1.0), (.535, -.232, 1.0, 1, .90, 0, 1.0), (.632, -.255, .7, 4, 1.0, 0, 1.05),
    (.655, -.232, .6, 1, .95, 0, 1.0), (.672, -.206, .5, 2, .85, 0, .98), (.700, -.115, 2.0, 1, .85, 0, 1.0),
    (.725, -.090, 1.9, 4, .8, 3.0, 1.0), (.487, -.150, 2.8, 2, .75, 5.0, 1.0), (.610, -.330, .3, 1, .9, 0, 1.0),
]
PRINTS = [(*desk_at(f, r), *rest) for f, r, *rest in PRINTS]
SMEARS = [(*desk_at(.53, -.13), .050, .018, .75, .42), (*desk_at(.67, -.17), .060, .022, .35, .40), (*desk_at(.50, .03), .045, .015, -.3, .34)]

if __name__ == "__main__":
    what = sys.argv[1:] or ["desk", "hero"]
    if "desk" in what: desk_maps()
    if "hero" in what or "prints" in what:
        kinds = ["right", "whorl", "left", "right", "whorl"]
        P = [fingerprint(np.random.default_rng(100 + i), k) for i, k in enumerate(kinds)]
        for i, p in enumerate(P): cv2.imwrite(str(BUILD / f"print_{i}.png"), (p * 255).astype(np.uint8))
        print("prints done", flush=True)
        if "hero" in what: hero_maps(P)
