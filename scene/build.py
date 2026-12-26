"""Assemble the morning-desk interior at real-world scale and save build/scene.blend.

  python scene/build.py
"""
import json, sys
from kit import *

R = np.random.default_rng(2024)
SUN = json.loads((BUILD / "sun.json").read_text())
TOP = DESK_H                                    # desk surface height

# ---------------------------------------------------------------- camera frame
CAM = Vector(CAM_XYZ); YAW, PITCH = CAM_YAW, CAM_PITCH
FOCUS = .625                                    # metres from the sensor-side node to the plane of focus
_f = Vector((-math.sin(math.radians(YAW)), math.cos(math.radians(YAW)), 0)); _r = Vector((_f.y, -_f.x, 0))
def at(fwd, right, z=0.0):
    """Point on the desk given as metres ahead of / to the right of the camera."""
    p = CAM + _f * fwd + _r * right; return Vector((p.x, p.y, TOP + z))
CAMROT = math.radians(YAW)


# ==================================================================== materials
def m_desk():
    m = Mat("Oak desk (aged, waxed)"); uv = m.uv("UVMap")
    col, rough = m.image("oak_basecolor.png", uv), m.image("oak_roughness.png", uv, True)
    N0 = m.nmap(m.image("oak_normal.png", uv, True), "UVMap", 1.0)
    u0, v0, du, dv = HERO
    h = m.mapping(uv, loc=(-u0 / du, -v0 / dv, 0), scale=(DESK_LEN / du, DESK_DEP / dv, 1))
    oil, scr, dust = m.split(m.image("hero_masks.png", h, True, "CLIP"))[:3]
    inside = m.image("hero_normal.png", h, True, "CLIP")
    # outside the overlay CLIP returns black: fall back to a flat normal there
    xy = m.split(inside); flat = m.math("GREATER_THAN", xy[2], .5)
    N1 = m.nmap(m.mix(flat, (.5, .5, 1), inside), "UVMap", 1.0)
    geo = m.N("ShaderNodeNewGeometry").outputs["Normal"]
    def blend(k): return m.vmath("NORMALIZE", m.vmath("ADD", m.vmath("SUBTRACT", N0 if k else Ns, geo), N1))
    Ns = m.nmap(m.image("oak_normal.png", uv, True), "UVMap", .55)
    facing = m.N("ShaderNodeLayerWeight"); facing.inputs[0].default_value = .35
    film = m.mul(m.add(m.mul(dust, .30), .012), m.mad(facing.outputs[1], 1.1, .35))     # dust reads stronger at grazing angles
    col = m.mix(1.0, col, (.70, .615, .47), "MULTIPLY")                              # decades of oil and light
    c = m.mix(m.mul(scr, .42), col, srgb("c9a57a")); c = m.mix(m.mul(oil, .30), c, srgb("33200f"))
    c = m.mix(film, c, srgb("b9ad9b"))
    rb = m.add(m.add(m.mad(rough, 1.0, .06), m.mul(dust, .10)), m.mul(oil, .06))
    rc = m.math("ADD", m.mad(rough, .80, -.045), m.add(m.mul(oil, .24), m.add(m.mul(scr, .12), m.mul(dust, .13))), clamp=True)
    coat = m.math("SUBTRACT", .72, m.add(m.mul(film, 1.6), m.rng(rough, .45, .85, 0, .5)), clamp=True)
    return m.done(m.principled(Base_Color=c, Roughness=rb, Normal=blend(1), IOR=1.46, Specular_IOR_Level=.42,
                               Coat_Weight=coat, Coat_Roughness=rc, Coat_IOR=1.50, Coat_Tint=(1, .965, .90), Coat_Normal=blend(0)))


def m_oak(name, tint, value=1.0, rough=0.0, coat=.35, sat=1.0):
    m = Mat(name); uv = m.uv("UVMap")
    h = m.N("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = sat; h.inputs["Value"].default_value = value
    m.put(h.inputs["Color"], m.image("oak_basecolor.png", uv))
    r = m.mad(m.image("oak_roughness.png", uv, True), .9, .08 + rough)
    return m.done(m.principled(Base_Color=m.mix(1.0, h.outputs[0], tint, "MULTIPLY"), Roughness=r, Coat_Weight=coat, Coat_Roughness=.25,
                               Normal=m.nmap(m.image("oak_normal.png", uv, True), "UVMap", .8)))


def m_plaster():
    m = Mat("Lime plaster"); p = m.coord("Object")
    a = m.noise(p, 2.2, 6, .6); b = m.noise(p, 38, 5, .6)
    c = m.mix(a, srgb("cfc6b4"), srgb("ddd6c8"))
    return m.done(m.principled(Base_Color=c, Roughness=.88, Specular_IOR_Level=.25, Normal=m.bump(m.add(m.mul(a, 3), b), .0012)))


def m_paint(name, hexc, rough=.42, wear=True):
    m = Mat(name); p = m.coord("Object"); c = srgb(hexc)
    n = m.noise(p, 9, 7, .65)
    col = m.mix(m.rng(n, .62, .70, 0, .8 if wear else 0), m.mix(m.noise(p, 3, 4), c, tuple(x * .86 for x in c)), srgb("8a7255"))
    return m.done(m.principled(Base_Color=col, Roughness=m.mad(n, .25, rough - .1), Normal=m.bump(m.noise(p, 160, 3), .0002)))


def m_brass():
    m = Mat("Aged brass"); p = m.coord("Object")
    n = m.noise(p, 28, 7, .65); t = m.noise(p, 240, 4, .6)
    tar = m.rng(n, .46, .72, 0, .75)
    c = m.mix(tar, (.83, .60, .27), (.30, .185, .080))
    s = m.noise(m.mapping(p, scale=(30, 900, 900)), 1, 2)
    return m.done(m.principled(Base_Color=c, Metallic=1.0, Roughness=m.add(m.mad(tar, .26, .17), m.mul(t, .08)),
                               Normal=m.bump(m.add(m.mul(s, .4), t), .00006)))


def m_glass(name, prints=None, tint=(1, 1, 1), thin=False, scale=1.0):
    """Clear glass; skin-oil prints roughen it and leave a faint diffuse film."""
    m = Mat(name); lp = m.N("ShaderNodeLightPath")
    if thin:
        fr = m.N("ShaderNodeFresnel"); fr.inputs[0].default_value = 1.5
        sm = m.rng(m.noise(m.coord("Object"), 3.5, 7, .7), .45, .85, 0, .05)
        g = m.mixs(m.mul(fr.outputs[0], 1.6), m.bsdf("Transparent", Color=tint), m.bsdf("Glossy", Roughness=.015))
        return m.done(m.mixs(sm, g, m.bsdf("Translucent", Color=(.9, .88, .84))))
    rough, film = .0, None
    if prints:
        uv = m.uv("UVMap"); film = None
        for name_, loc, rot in prints:                      # each print is a 21 x 21 mm stamp in lens-planar UVs (metres)
            v = m.mapping(uv, loc=loc, rot=(0, 0, rot), scale=(1 / .021, 1 / .021, 1))
            q = m.image(name_, v, True, "CLIP"); film = q if film is None else m.math("MAXIMUM", film, q)
        haze = m.rng(m.noise(uv, 60, 6, .65), .5, .8, 0, .22)
        film = m.math("MAXIMUM", film, haze); rough = m.mul(film, .22)
    g = m.principled(Base_Color=tint, Transmission_Weight=1.0, Roughness=rough, IOR=1.50, Specular_IOR_Level=.5)
    if film is not None: g = m.mixs(m.mul(film, .20), g, m.bsdf("Diffuse", Color=(.86, .84, .80)))
    shadow = m.bsdf("Transparent", Color=tuple(.90 * t for t in tint))      # light passes; caustics are not traced
    return m.done(m.mixs(lp.outputs["Is Shadow Ray"], g, shadow))


def m_paper(name, image=None, col=(.77, .70, .57)):
    m = Mat(name)
    c = m.image(image, m.uv("UVMap"), ext="EXTEND") if image else m.mix(m.noise(m.coord("Object"), 40, 4), col, tuple(.86 * x for x in col))
    n = m.bump(m.noise(m.coord("Object"), 1400, 3, .7), .00005)
    d = m.principled(Base_Color=c, Roughness=.78, Specular_IOR_Level=.28, Normal=n)
    return m.done(m.mixs(.14, d, m.bsdf("Translucent", Color=c)))


def m_page_edge():
    m = Mat("Page block edge"); p = m.coord("Object")
    l = m.noise(m.mapping(p, scale=(12, 12, 5200)), 1, 3, .7); s = m.noise(p, 45, 5)
    c = m.mix(m.rng(l, .35, .65, 0, 1), srgb("8f7850"), srgb("d8c69d")); c = m.mix(m.rng(s, .45, .8, 0, .5), c, srgb("7a6138"))
    return m.done(m.principled(Base_Color=c, Roughness=.85, Normal=m.bump(l, .0003)))


def m_cloth(name, hexc, gilt=None):
    m = Mat(name); p = m.coord("Object"); c = srgb(hexc)
    w1 = m.N("ShaderNodeTexWave"); w1.inputs["Scale"].default_value = 420; m.put(w1.inputs[0], p)
    w2 = m.N("ShaderNodeTexWave", bands_direction="Y"); w2.inputs["Scale"].default_value = 420; m.put(w2.inputs[0], p)
    weave = m.math("MAXIMUM", w1.outputs[1], w2.outputs[1]); f = m.noise(p, 22, 6, .65)
    pt = m.N("ShaderNodeNewGeometry").outputs["Pointiness"]
    col = m.mix(m.rng(f, .4, .8, 0, .5), c, tuple(min(1, x * 1.7 + .02) for x in c))
    col = m.mix(m.mul(weave, .22), col, tuple(x * .55 for x in c)); col = m.mix(m.rng(pt, .53, .62, 0, .6), col, srgb("a08d70"))
    return m.done(m.principled(Base_Color=col, Roughness=.82, Sheen_Weight=.25, Sheen_Roughness=.4, Normal=m.bump(weave, .00012)))


def m_simple(name, col, rough=.5, metal=0.0, coat=0.0, **kw):
    m = Mat(name); return m.done(m.principled(Base_Color=col, Roughness=rough, Metallic=metal, Coat_Weight=coat, Coat_Roughness=.08, **kw))


def m_leaf(name, a, b, tr=.35):
    m = Mat(name); g = m.N("ShaderNodeNewGeometry").outputs["Random Per Island"]
    c = m.mix(g, a, b); uv = m.uv("UVMap"); x = m.N("ShaderNodeSeparateXYZ"); m.put(x.inputs[0], uv)
    vein = m.rng(m.math("ABSOLUTE", m.add(x.outputs[0], -.5)), 0, .07, .35, 0); c = m.mix(vein, c, tuple(min(1, 1.7 * q) for q in a))
    d = m.principled(Base_Color=c, Roughness=.48, Normal=m.bump(m.noise(m.coord("Object"), 500, 3), .0001))
    return m.done(m.mixs(tr, d, m.bsdf("Translucent", Color=m.mix(.6, c, (.45, .50, .16)))))


def m_linen():
    m = Mat("Sheer linen"); p = m.coord("Object")
    a = m.noise(m.mapping(p, scale=(900, 900, 40)), 1, 3); b = m.noise(m.mapping(p, scale=(60, 60, 1300)), 1, 3)
    w = m.math("MAXIMUM", a, b); c = m.mix(w, srgb("d9cfbd"), srgb("f1ebdf"))
    s = m.mixs(.55, m.bsdf("Diffuse", Color=c), m.bsdf("Translucent", Color=c))
    return m.done(m.mixs(m.rng(w, .40, .62, .42, .04), s, m.bsdf("Transparent")))


# ==================================================================== the room
WALL_T = .24
WINDOWS = [(.36, 1.92, .80, 2.18), (2.24, 3.08, .80, 2.18)]            # y0, y1, z0, z1
ROOM = (3.6, -2.2, 3.45, 2.72)                                         # x1, y0, y1, height

def room():
    X1, Y0, Y1, Z1 = ROOM; pl = m_plaster(); white = m_paint("Old window paint", "d9d3c4")
    # window wall in strips around the openings
    ys = [Y0] + [v for w in WINDOWS for v in w[:2]] + [Y1]
    for i in range(0, len(ys), 2): box("wall_w", (-WALL_T, ys[i], 0), (0, ys[i + 1], Z1), pl, bevel=0)
    for y0, y1, z0, z1 in WINDOWS:
        box("wall_w_lo", (-WALL_T, y0, 0), (0, y1, z0 - .02), pl, bevel=0); box("wall_w_hi", (-WALL_T, y0, z1), (0, y1, Z1), pl, bevel=0)
    box("wall_n", (-WALL_T, Y1, 0), (X1 + .1, Y1 + .1, Z1), pl, bevel=0); box("wall_s", (-WALL_T, Y0 - .1, 0), (X1 + .1, Y0, Z1), pl, bevel=0)
    box("wall_e", (X1, Y0, 0), (X1 + .1, Y1, Z1), pl, bevel=0); box("ceiling", (-WALL_T, Y0, Z1), (X1 + .1, Y1, Z1 + .1), m_simple("Ceiling", srgb("e6e1d6"), .9), bevel=0)
    fl = m_oak("Oak floor", (.80, .70, .60), .80, .04, .25)
    x, k = 0.0, 0
    while x < X1:
        y = Y0 - R.uniform(0, 1.5)
        while y < Y1:
            L = R.uniform(1.1, 2.1); box("board", (x + .0006, max(y, Y0) + .0006, -.02), (min(x + .148, X1) - .0006, min(y + L, Y1) - .0006, R.uniform(-.0004, .0004)), fl, bevel=.0012, grain=1, seed=k, seg=2); y += L; k += 1
        x += .148
    box("sub", (0, Y0, -.06), (X1, Y1, -.021), m_simple("Gap", (.01, .008, .006), .9), bevel=0)
    box("skirt_n", (0, Y1 - .018, 0), (X1, Y1, .16), white, bevel=.004); box("skirt_w", (0, 1.8, 0), (.018, Y1, .16), white, bevel=.004)
    glass = m_glass("Old window pane", thin=True, tint=(.97, .985, .97)); iron = m_simple("Iron", (.05, .045, .04), .45, 1.0)
    for y0, y1, z0, z1 in WINDOWS:
        fx0, fx1, f = -.165, -.105, .045
        box("sill", (-WALL_T, y0 - .05, z0 - .032), (.028, y1 + .05, z0), white, bevel=.006)
        for a, b in (((fx0, y0, z0), (fx1, y0 + f, z1)), ((fx0, y1 - f, z0), (fx1, y1, z1)), ((fx0, y0, z1 - f), (fx1, y1, z1)), ((fx0, y0, z0), (fx1, y1, z0 + .03))):
            box("frame", a, b, white, bevel=.003, grain=2)
        n = 2; w = (y1 - y0 - 2 * f) / n; sx0, sx1, st = -.150, -.108, .046
        for i in range(n):
            a, b = y0 + f + i * w + .002, y0 + f + (i + 1) * w - .002; c, d = z0 + .034, z1 - f - .003
            box("stile", (sx0, a, c), (sx1, a + st, d), white, bevel=.004); box("stile", (sx0, b - st, c), (sx1, b, d), white, bevel=.004)
            box("rail", (sx0, a, c), (sx1, b, c + .065), white, bevel=.004); box("rail", (sx0, a, d - st), (sx1, b, d), white, bevel=.004)
            for q in (1, 2):
                z = c + .065 + (d - st - c - .065) * q / 3; box("bar", (sx0 + .008, a + st, z - .010), (sx1 - .004, b - st, z + .010), white, bevel=.004)
            me = mesh("pane", [(-.129, a, c), (-.129, b, c), (-.129, b, d), (-.129, a, d)], [(0, 1, 2, 3)]); add("pane", me, glass, smooth=False)
        ym = (y0 + y1) / 2; box("latch", (-.108, ym - .008, z0 + .42), (-.098, ym + .008, z0 + .56), iron, bevel=.003)
        tube("latch_arm", [(-.098, ym, z0 + .49), (-.075, ym, z0 + .49), (-.068, ym + .012, z0 + .485), (-.066, ym + .085, z0 + .47)], [.005, .005, .005, .0035], iron, sub=5)
    # curtains
    lin = m_linen()
    for y0, y1, z0, seed in ((1.50, 1.98, .02, 1), (2.90, 3.32, .02, 2), (.08, .335, .79, 3)):
        r = np.random.default_rng(seed); nu, nv = 260, 60; V, uv = [], []; ph = r.uniform(0, 6, 4)
        for j in range(nv):
            t = j / (nv - 1); z = 2.32 + (z0 - 2.32) * t; g = .45 + .55 * t
            for i in range(nu):
                s = i / (nu - 1); w = s * (y1 - y0) * 26
                f_ = math.sin(w + ph[0] + .5 * math.sin(2.1 * t + ph[1])) + .45 * math.sin(2.3 * w + ph[2] + 1.3 * t)
                V.append((.052 + .021 * g * f_, y0 + (y1 - y0) * s + .010 * g * math.cos(w + ph[0]), z)); uv.append((s, t))
        add("curtain", mesh("curtain", V, grid_faces(nu, nv), uv), lin)
    tube("rod", [(.052, -.1, 2.335), (.052, 3.4, 2.335)], .009, m_brass())


def bookshelf():
    wd = m_oak("Bookcase oak", (.50, .36, .26), .75, .05, .3); Y1 = ROOM[2]; x0, x1, d = .42, 2.95, .30
    for x in (x0, 1.24, 2.08, x1 - .025): box("upright", (x, Y1 - d, 0), (x + .025, Y1, 2.32), wd, grain=2, seed=int(x * 99))
    box("back", (x0, Y1 - .012, 0), (x1, Y1 - .002, 2.32), wd, bevel=0, grain=2, seed=5)
    zs = [.09, .47, .82, 1.14, 1.46, 1.78, 2.295]
    for i, z in enumerate(zs): box("shelf", (x0, Y1 - d, z), (x1, Y1, z + .024), wd, grain=0, seed=i)
    pal = ["5b1f1a", "23303f", "2f3b2c", "7b5a2c", "b7a684", "1e1c1b", "6b4a35", "803b22", "8d8674", "3d2a35", "49595c", "a4814a", "c9bda3", "4a1713"]
    V, F, C = [], [], []
    def bk(x, w, z, h, dep, lean, col):
        b = len(V); y0 = Y1 - d + .028 + R.uniform(0, .025)
        for X, Yq, Z in [(a, q, c) for a in (0, w) for q in (0, dep) for c in (0, h)]:
            V.append((x + X * math.cos(lean) + Z * math.sin(lean), y0 + Yq, z + Z * math.cos(lean) - X * math.sin(lean) + max(0, w * math.sin(lean))))
        F.extend([tuple(b + i for i in f) for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]); C.extend([(*col, 1)] * 24)
    for i, z in enumerate(zs[:-1]):
        H = zs[i + 1] - z - .024
        for a, b in ((x0 + .03, 1.235), (1.27, 2.075), (2.11, x1 - .03)):
            x = a + R.uniform(0, .03)
            while x < b - .05:
                if R.random() < .035: x += R.uniform(.05, .16); continue
                w = float(np.clip(R.lognormal(math.log(.028), .38), .012, .062)); h = min(R.uniform(.62, .93) * H, .31)
                lean = R.uniform(.10, .22) if R.random() < .05 else 0; col = srgb(pal[R.integers(len(pal))]); k = R.uniform(.6, 1.2)
                if x + w + h * math.sin(lean) > b: break
                bk(x, w, z + .024, h, R.uniform(.13, .20), lean, tuple(k * c for c in col))
                if R.random() < .45:                                    # gilt / paper label bands on the spine
                    for q in (R.uniform(.68, .82), R.uniform(.12, .2)):
                        bb = len(V); yy = V[-8][1] - .0006; s_, c_ = math.sin(lean), math.cos(lean)
                        for X, Z in ((0, q * h), (w, q * h), (w, q * h + .012), (0, q * h + .012)): V.append((x + X * c_ + Z * s_, yy, z + .024 + Z * c_ - X * s_ + w * s_))
                        F.append((bb, bb + 1, bb + 2, bb + 3)); C.extend([(.55, .38, .14, 1)] * 4)
                x += w + h * math.sin(lean) + R.uniform(.0004, .002)
    me = mesh("books", V, F); a = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER"); a.data.foreach_set("color", np.array(C, np.float32).ravel())
    m = Mat("Shelf books"); at_ = m.N("ShaderNodeAttribute", attribute_name="Col").outputs[0]
    add("books", me, m.done(m.principled(Base_Color=at_, Roughness=.58, Normal=m.bump(m.noise(m.coord("Object"), 300, 3), .0004))), smooth=False)


def chair(x, y, rot):
    """Spindle-back side chair."""
    wd = m_oak("Chair, dark oak", (.42, .28, .19), .72, .02, .5); e = bpy.data.objects.new("chair", None); COL().objects.link(e); e.location = (x, y, 0); e.rotation_euler[2] = rot
    P = []
    P.append(box("seat", (-.215, -.21, .435), (.215, .21, .465), wd, bevel=.013, grain=1))
    for sx in (-1, 1):
        P.append(tube("rear", [(sx * .185, .195, 0), (sx * .185, .20, .45), (sx * .19, .235, .70), (sx * .195, .285, .93)], [.014, .018, .016, .012], wd, sub=6))
        P.append(tube("front", [(sx * .20, -.205, 0), (sx * .19, -.19, .22), (sx * .185, -.18, .44)], [.012, .019, .015], wd, sub=6))
        P.append(tube("side", [(sx * .195, -.19, .20), (sx * .187, .197, .20)], .010, wd))
    P.append(tube("stretch", [(-.19, 0, .20), (.19, 0, .20)], .010, wd))
    P.append(tube("crest", [(-.225, .275, .905), (-.10, .305, .925), (.10, .305, .925), (.225, .275, .905)], [.030, .038, .038, .030], wd, sub=8, sx=.30))
    for i in range(7):
        t = -.13 + i * .26 / 6; P.append(tube("spindle", [(t * .93, .19, .46), (t, .235, .68), (t * 1.06, .298, .91)], [.006, .0085, .006], wd, sub=6, seg=10))
    for o in P: o.parent = e


# ==================================================================== the desk
def desk():
    top = m_desk(); L, D, n = DESK_LEN, DESK_DEP, 420
    # worn, slightly uneven rounded section extruded along the length
    sec = fillet([(0, -TOP_THICK), (0, 0, .0045), (D, 0, .0065), (D, -TOP_THICK, .003), (0, -TOP_THICK)], .004, 7); k = len(sec)
    from textures import vnoise
    nz = vnoise(k, n, 3, 9, R) * .00028 + vnoise(k, n, 3, 40, R) * .0004; V, uv = [], []
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(sec), axis=0).T))] - TOP_THICK
    for i in range(n):
        y = L * i / (n - 1)
        for j, (x, z) in enumerate(sec):
            edge = 1.0 if min(x, D - x) < .009 and z > -.03 else 0.0
            V.append((x + (nz[j, i] * edge if x > D / 2 else 0), y, z - abs(nz[j, i]) * edge * .6)); uv.append((y / L, s[j] / D))
    F = grid_faces(k, n); F += [tuple(range(k))[::-1], tuple(range((n - 1) * k, n * k))]
    add("desk_top", mesh("desk_top", V, F, uv), top, loc=(DESK_X0, DESK_Y0, TOP))
    wd = m_oak("Desk carcass oak", (.78, .68, .58), .85, .03, .4); x0, x1, y0, y1, zt = DESK_X0 + .03, DESK_X0 + D - .035, .04, L - .04, TOP - TOP_THICK
    for x in (x0, x1 - .055):
        for y in (y0, y1 - .055): box("leg", (x, y, 0), (x + .055, y + .055, zt), wd, bevel=.004, grain=2, seed=int(100 * (x + y)))
    box("apron", (x0, y0 + .055, zt - .13), (x0 + .02, y1 - .055, zt), wd, grain=1); box("apron", (x0 + .055, y0 + .005, zt - .13), (x1 - .055, y0 + .025, zt), wd, grain=0, seed=3); box("apron", (x0 + .055, y1 - .025, zt - .13), (x1 - .055, y1 - .005, zt), wd, grain=0, seed=4)
    br = m_brass(); w = (y1 - y0 - .11) / 2
    for i in range(2):
        a = y0 + .055 + i * w; box("drawer", (x1 - .024, a + .003, zt - .125), (x1 - .004, a + w - .003, zt - .004), wd, bevel=.003, grain=1, seed=20 + i)
        lathe("knob", [(0, .030), (.011, .029, .004), (.014, .021, .004), (.006, .012, .003), (.007, 0), (0, 0)], br, seg=48, loc=(x1 - .004, a + w / 2, zt - .065), rot=(0, math.pi / 2, 0))


# =============================================================== things on the desk
BOOK_F, BOOK_R, BOOK_ROT = .665, .135, math.radians(25)

def page_z(x, y, T, w=.125, seed=0):
    """Height of an open page x metres from the gutter."""
    q = x / w; return T * (1 - math.exp(-x / .0065)) + .0052 * math.sin(math.pi * min(1, q * 1.02)) - .0022 * q * q + .00035 * math.sin(31 * q + 4 * y / .195 + seed) * q


def open_book():
    e = bpy.data.objects.new("open_book", None); COL().objects.link(e); e.location = at(BOOK_F, BOOK_R); e.rotation_euler[2] = BOOK_ROT
    W_, H_ = .125, .195; cl = m_cloth("Book cloth, oxblood", "5e2420"); ed = m_page_edge(); board = .0026
    for sgn, img, T in ((-1, "page_l.png", .0125), (1, "page_r.png", .0145)):
        pg = m_paper("Printed page", img); pl = m_paper("Loose leaf")
        c = box("cover", (min(0, sgn * (W_ + .004)) + (0 if sgn < 0 else .003), -H_ / 2 - .0035, 0), (max(0, sgn * (W_ + .004)) - (0 if sgn > 0 else .003), H_ / 2 + .0035, board), cl, bevel=.0009, parent=None); c.parent = e
        nu, nv = 70, 40; xs = W_ * np.linspace(0, 1, nu) ** 1.6
        def sheet(lift, curl, name, mat, trim=0.0, seed=0):
            V, uv = [], []
            for j in range(nv):
                y = -H_ / 2 + H_ * j / (nv - 1)
                for x in xs:
                    q = x / W_; cr = curl * max(0, q - .55) ** 2 * (1 + .8 * (1 if j < nv / 2 else -1) * (abs(j / nv - .5) * 2) ** 3)
                    V.append((sgn * (x - trim * q), y, board + page_z(x, y, T, seed=seed) + lift * q + cr)); uv.append((q if sgn > 0 else 1 - q, j / (nv - 1)))
            o = add(name, mesh(name, V, grid_faces(nu, nv, flip=sgn < 0), uv), mat); o.parent = e; return V
        V = sheet(.0009, .013 if sgn > 0 else .008, "page", pg)
        for q, (l, c_) in enumerate(((.00055, .007), (.0003, .004), (.0001, .0015))): sheet(l, c_, "leaf", pl, trim=.0006 * (q + 1), seed=q * 2)
        # page block under the top leaf: fore-edge, head and tail
        for y, fl in ((-H_ / 2 + .0002, False), (H_ / 2 - .0002, True)):
            top = [(sgn * x * .992, y, board + page_z(x, y, T) - .00015) for x in xs]; bot = [(sgn * x * .992, y, board) for x in xs]
            o = add("block", mesh("block", bot + top, grid_faces(nu, 2, flip=fl ^ (sgn < 0))), ed, smooth=False); o.parent = e
        yy = np.linspace(-H_ / 2, H_ / 2, 24); zt = [board + page_z(W_, y, T) - .00015 for y in yy]
        o = add("fore", mesh("fore", [(sgn * W_ * .992, y, board) for y in yy] + [(sgn * W_ * .992, y, z) for y, z in zip(yy, zt)], grid_faces(24, 2)), ed, smooth=False); o.parent = e
    s = box("spine", (-.0045, -H_ / 2 - .0035, 0), (.0045, H_ / 2 + .0035, .0018), cl, bevel=.0006); s.parent = e
    rb = m_simple("Ribbon", srgb("6d1d1c"), .55, Sheen_Weight=.5)
    V = []; path = [(.002, .06, .0075), (.004, -.03, .0105), (.007, -.085, .0125), (.010, -.103, .010), (.016, -.118, .0012), (.030, -.140, .0008), (.052, -.150, .0008)]
    for p in path: V += [(p[0] - .0022, p[1] - .0008, p[2]), (p[0] + .0022, p[1] + .0008, p[2])]
    o = add("ribbon", mesh("ribbon", V, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(path) - 1)]), rb); o.parent = e
    sb = o.modifiers.new("s", "SUBSURF"); sb.render_levels = sb.levels = 3
    return e


def loupe(e):
    """Brass reading glass resting on the right-hand page; the lens really refracts the print."""
    g = bpy.data.objects.new("loupe", None); COL().objects.link(g); g.parent = e
    g.location = (.050, -.050, .0305); g.rotation_euler = (math.radians(-2.0), math.radians(1.0), math.radians(-52))
    br = m_brass(); r = .0355
    o = lathe("loupe_ring", [(r - .0006, -.0040), (r + .0032, -.0046), (r + .0046, -.0030), (r + .0046, .0030), (r + .0032, .0046), (r - .0006, .0040), (r + .0004, .0016), (r + .0004, -.0016), (r - .0006, -.0040)], br, seg=160, r=.0007); o.parent = g
    # biconvex crown-glass lens, R = 70 mm each side
    Rc = .070; sag = lambda x: math.sqrt(Rc * Rc - x * x) - math.sqrt(Rc * Rc - r * r); n = 40; xs = [r * i / n for i in range(n + 1)]
    prof = [(x, .0007 + sag(x)) for x in xs] + [(x, -.0007 - sag(x)) for x in reversed(xs)]
    P = [("print_1.png", (.62, .30, 0), .35), ("print_4.png", (-.05, .95, 0), -.5), ("print_0.png", (.95, 1.02, 0), .9)]
    L = lathe("loupe_lens", prof, m_glass("Loupe lens (fingerprints)", P, (.985, 1, .99)), seg=160, r=0); L.parent = g
    me = L.data; co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3); idx = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", idx)
    uv = co[idx][:, :2]; uv = np.where(co[idx][:, 2:3] > 0, uv, uv + 9); me.uv_layers[0].data.foreach_set("uv", uv.ravel().astype(np.float32))      # prints on the top face only
    ax = (0, math.pi / 2, 0)
    f = lathe("loupe_ferrule", [(0, .0375), (.0036, .0378), (.0036, .046), (.0058, .049), (.0062, .064), (.0050, .066), (0, .066)], br, seg=64, r=.0008, rot=ax); f.parent = g
    wood = m_simple("Ebonised handle", (.018, .012, .009), .32, coat=.6)
    h = lathe("loupe_handle", [(0, .066), (.0056, .0662), (.0052, .074, .006), (.0078, .098, .03), (.0086, .125, .03), (.0066, .150, .02), (.0074, .158, .003), (.0050, .1635, .003), (0, .1642)], wood, seg=64, r=.004, rot=ax); h.parent = g
    return g


def mug(p, rot):
    m = Mat("Stoneware glaze"); q = m.coord("Object"); z = m.N("ShaderNodeSeparateXYZ"); m.put(z.inputs[0], q)
    line = m.rng(m.add(z.outputs[2], m.mul(m.noise(q, 30, 4), .010)), .0215, .0225, 0, 1)
    sp = m.N("ShaderNodeTexVoronoi"); sp.inputs["Scale"].default_value = 330; m.put(sp.inputs[0], q); sc = m.split(sp.outputs["Color"])
    dots = m.mul(m.math("LESS_THAN", sp.outputs[0], m.mul(sc[1], .55)), m.math("GREATER_THAN", sc[0], .86))
    gl = m.mix(m.noise(q, 14, 4), srgb("d8cfbd"), srgb("c7bba3")); gl = m.mix(m.mul(dots, .85), gl, srgb("4d3520"))
    clay = m.mix(m.noise(q, 260, 4), srgb("8a6546"), srgb("6d4c33")); col = m.mix(line, clay, gl)
    n = m.bump(m.add(m.mul(m.noise(q, 26, 3), 1.0), m.mul(m.noise(m.mapping(q, scale=(1, 1, 9)), 40, 2), .4)), .0010)
    mt = m.done(m.principled(Base_Color=col, Roughness=m.rng(line, 0, 1, .80, .30), Coat_Weight=m.mul(line, .9), Coat_Roughness=.07, Normal=n, Coat_Normal=n))
    e = bpy.data.objects.new("mug", None); COL().objects.link(e); e.location = p; e.rotation_euler[2] = rot
    prof = [(0, .0035), (.0315, .0035, .002), (.0335, 0, .001), (.0370, 0, .002), (.0405, .010, .012), (.0412, .050, .03), (.0400, .0925, .0019), (.0366, .0925, .0019), (.0372, .050, .03), (.0360, .013, .012), (0, .0095)]
    lathe("mug_body", prof, mt, seg=128, r=.001).parent = e
    tube("mug_handle", [(.0385, 0, .074), (.052, 0, .0795), (.0655, 0, .071), (.0690, 0, .053), (.0610, 0, .034), (.0480, 0, .0245), (.0385, 0, .0225)], [.0066, .0056, .0050, .0049, .0050, .0055, .0070], mt, sub=9, seg=24, sx=1.55).parent = e
    c = Mat("Coffee"); r = c.coord("Object"); foam = c.rng(c.noise(r, 90, 6, .7), .60, .72, 0, .35)
    lathe("coffee", [(0, .0745), (.0350, .0745), (.0366, .0752), (.0371, .0765)], c.done(c.principled(Base_Color=c.mix(foam, (.012, .0045, .0015), (.16, .075, .030)), Roughness=.03, IOR=1.34, Normal=c.bump(c.noise(r, 25, 2), .0002))), seg=96, r=.001).parent = e


def pen(p, rot):
    e = bpy.data.objects.new("pen", None); COL().objects.link(e); e.location = p + Vector((0, 0, .0063)); e.rotation_euler = (0, math.radians(90.4), rot)
    blk = Mat("Black celluloid"); q = blk.coord("Object"); n = blk.noise(blk.mapping(q, scale=(260, 260, 14)), 1, 3)
    blk = blk.done(blk.principled(Base_Color=(.008, .008, .009), Roughness=blk.mad(n, .16, .07), Coat_Weight=.6, Coat_Roughness=.05))
    gold = m_simple("Gold plate", (.88, .62, .27), .16, 1.0)
    def L(n_, pr, mt, r=.0004): lathe(n_, pr, mt, seg=72, r=r).parent = e
    L("pen_section", [(0, .0265), (.0036, .0265), (.0043, .0275, .0006), (.0036, .034, .01), (.0046, .0455), (0, .0455)], blk)
    L("pen_ring", [(0, .0455), (.0050, .0455), (.0053, .0462), (.0053, .0472), (.0050, .0479), (0, .0479)], gold)
    L("pen_barrel", [(0, .0479), (.0053, .0480), (.0062, .068, .03), (.0060, .098, .03), (.0058, .102), (0, .102)], blk)
    L("pen_cap", [(0, .094), (.0066, .094), (.0067, .0965), (.0067, .137, .02), (.0052, .150, .008), (.0030, .1545, .003), (0, .155)], blk)
    L("pen_band", [(.0066, .0950), (.0069, .0951), (.0069, .0985), (.0066, .0986)], gold, .0001); L("pen_band2", [(.0066, .1000), (.0068, .1001), (.0068, .1009), (.0066, .1010)], gold, .0001)
    tube("pen_clip", [(-.0050, 0, .148), (-.0086, 0, .1455), (-.0089, 0, .130), (-.0082, 0, .1125), (-.0073, 0, .1085), (-.0080, 0, .1065)], [.0011, .0013, .0011, .0009, .0010, .0009], gold, sub=6, seg=12, sx=1.0).parent = e
    V, nu, nv = [], 9, 22                                                     # nib: a folded, tapering leaf of gold
    for j in range(nv):
        t = j / (nv - 1); z = .0285 - .0245 * t; w = .0034 * (1 - t ** 1.7) + .00025
        for i in range(nu):
            a = (i / (nu - 1) - .5) * 2; V.append((-.0030 * math.cos(a * 1.1) * (1 - .62 * t) - .0004, math.sin(a * 1.1) * w * 1.1, z))
    o = add("pen_nib", mesh("nib", V, grid_faces(nu, nv)), gold); o.parent = e; s = o.modifiers.new("t", "SOLIDIFY"); s.thickness = .00035
    tube("pen_feed", [(-.0004, 0, .029), (-.0008, 0, .016), (-.0014, 0, .0085)], [.0026, .0018, .0006], blk).parent = e


def closed_book(p, w, h, t, rot, cl, gold, z):
    e = bpy.data.objects.new("book", None); COL().objects.link(e); e.location = (p.x, p.y, z); e.rotation_euler[2] = rot; b = .0028
    ed = bpy.data.materials.get("Page block edge") or m_page_edge()
    def B(n, a, c, m, bv): o = box(n, a, c, m, bevel=bv); o.parent = e
    B("block", (.004, -h / 2 + .004, b), (w - .005, h / 2 - .004, t - b), ed, .0006)
    B("bd", (.006, -h / 2, 0), (w, h / 2, b), cl, .0011); B("bd", (.006, -h / 2, t - b), (w, h / 2, t), cl, .0011)
    a = np.linspace(-1, 1, 25); V = []                                          # rounded spine with a soft hinge groove
    for y in (-h / 2, h / 2):
        for s, off in ((1, 0), (-1, .0022)):
            for q in (a if s > 0 else a[::-1]): V.append((.010 - (.0150 - off) * math.sqrt(max(0, 1 - (.93 * q) ** 2)) , y, t / 2 + q * (t / 2 - off * .5)))
    n = 50; add("spine", mesh("spine", V, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))]), cl).parent = e
    for y in (-h * .36, -h * .30, h * .22, h * .40):
        V = [(.0098 - .0152 * math.sqrt(max(0, 1 - (.93 * q) ** 2)), y + dy, t / 2 + q * t / 2 * .97) for dy in (0, .0022) for q in a]
        add("gilt", mesh("gilt", V, grid_faces(25, 2)), gold).parent = e


def sprig_vase(p):
    e = bpy.data.objects.new("vase", None); COL().objects.link(e); e.location = p
    g = m_glass("Bottle glass", None, (.80, .93, .86))
    lathe("bottle", [(0, .003), (.026, .002, .003), (.0315, .0035, .005), (.0318, .072, .016), (.0125, .098, .012), (.0115, .125, .004), (.0145, .127, .0015), (.0145, .134, .0015), (.0100, .134, .0012), (.0092, .098, .012), (.0292, .071, .016), (.0290, .008, .005), (0, .0065)], g, seg=96, r=.002).parent = e
    w = Mat("Water"); lp = w.N("ShaderNodeLightPath")
    lathe("water", [(0, .0068), (.0288, .0082, .004), (.0290, .052), (0, .0515)], w.done(w.mixs(lp.outputs["Is Shadow Ray"], w.principled(Base_Color=(.96, 1, .98), Transmission_Weight=1.0, Roughness=0.0, IOR=1.33), w.bsdf("Transparent", Color=(.95, .97, .96)))), seg=96, r=.001).parent = e
    st = m_simple("Stem", srgb("6b5a3c"), .6); lf = m_leaf("Eucalyptus", srgb("6f8268"), srgb("93a084")); r = np.random.default_rng(12); P, D, N, L, W_ = [], [], [], [], []
    for k in range(5):
        a = 2 * math.pi * k / 5 + .5; out = r.uniform(.07, .15); H = r.uniform(.27, .40); d = np.array((math.cos(a), math.sin(a), 0))
        path = [d * -.018 + (0, 0, .012), d * .004 + (0, 0, .12), d * out * .35 + (0, 0, .12 + H * .42), d * out + (0, 0, .11 + H * .85), d * out * 1.55 + (0, 0, .10 + H)]
        o = tube("stem", path, [.0017, .0016, .0014, .0010, .0005], st, sub=10, seg=8); o.parent = e
        Q = np.array([v.co[:] for v in o.data.vertices]).reshape(-1, 8, 3).mean(1); n = len(Q)
        for i in range(int(n * .36), n, 2):
            t = Q[min(i + 1, n - 1)] - Q[i - 1]; t /= np.linalg.norm(t); s = np.cross(t, r.normal(size=3)); s /= np.linalg.norm(s); sc = .6 + .6 * math.sin(math.pi * (i / n - .30) / .75)
            for sg in (-1, 1): P.append(Q[i]); D.append(s * sg + t * .55 + r.normal(0, .15, 3)); N.append(t + r.normal(0, .25, 3)); l = r.uniform(.024, .033) * sc; L.append(l); W_.append(l * r.uniform(.72, .9))
    leaves("euc", P, D, N, L, W_, lf, cup=.16).parent = e


def lamp(p, rot):
    e = bpy.data.objects.new("lamp", None); COL().objects.link(e); e.location = p; e.rotation_euler[2] = rot; br = m_brass(); g = m_simple("Green enamel", srgb("1f3a2c"), .22, coat=.8)
    lathe("lamp_base", [(0, .024), (.018, .023, .004), (.030, .016, .01), (.078, .012, .004), (.085, .006, .003), (.085, 0, .001), (0, 0)], br, seg=96).parent = e
    tube("lamp_stem", [(0, 0, .02), (0, 0, .16), (0, 0, .30), (.03, 0, .375), (.085, 0, .395), (.125, 0, .372)], .0058, br, sub=8).parent = e
    s = [(.014, .0), (.020, -.004), (.024, -.022, .006), (.060, -.052, .03), (.092, -.098, .01), (.0945, -.099, .0006), (.0935, -.101, .0006), (.058, -.055, .03), (.020, -.026, .006), (.012, -.006)]
    o = lathe("lamp_shade", s, g, seg=96, r=.001, loc=(.125, 0, .378), rot=(0, math.radians(14), 0)); o.parent = e
    lathe("lamp_cap", [(0, .012), (.008, .011, .002), (.015, .002, .002), (.015, -.003), (0, -.003)], br, seg=48, r=.001, loc=(.126, 0, .378), rot=(0, math.radians(14), 0)).parent = e


def letter(p, rot):
    m = m_paper("Letter paper", None, (.74, .69, .58)); V, nu, nv = [], 40, 50
    for j in range(nv):
        for i in range(nu):
            u, v = i / (nu - 1), j / (nv - 1); f = abs(v - .5) * 2
            V.append(((u - .5) * .148, (v - .5) * .21, .0006 + .0055 * (1 - f) ** 3 * (1 + .3 * math.sin(3 * u)) + .010 * max(0, u + v - 1.45) ** 2 * 3))
    add("letter", mesh("letter", V, grid_faces(nu, nv)), m, loc=p, rot=(0, 0, rot))


# ================================================================ dust and lint
def dust():
    """Settled specks and textile lint as real geometry, 60 um - 0.4 mm across."""
    r = np.random.default_rng(5); n = 11000; V, F = [], []
    f = r.uniform(.33, 1.6, n * 2) ** 1.0; s = r.uniform(-.62, .5, n * 2) * f; P = np.array([at(a, b)[:] for a, b in zip(f, s)])
    ok = (P[:, 0] > DESK_X0 + .012) & (P[:, 0] < DESK_X0 + DESK_DEP - .012) & (P[:, 1] > .012) & (P[:, 1] < DESK_LEN - .012); P = P[ok][:n]
    o8 = np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float); f8 = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (1, 0, 5), (2, 1, 5), (3, 2, 5), (0, 3, 5)]
    for p in P:
        a = np.clip(r.lognormal(math.log(.000098), .50), .00004, .00036); q = o8 * a * r.uniform(.5, 1.4, (6, 1)) * (1, 1, .7); q[:, 2] += a * .5; b = len(V); V += list(q + p); F += [tuple(b + i for i in t) for t in f8]
    m = Mat("Dust specks"); g = m.N("ShaderNodeNewGeometry").outputs["Random Per Island"]; c = m.mix(g, srgb("8f8574"), srgb("e6dfd2")); 
    mt = m.done(m.mixs(.35, m.bsdf("Diffuse", Color=c), m.bsdf("Translucent", Color=c))); add("dust_specks", mesh("dust", V, F), mt, smooth=False)
    V, F = [], []
    for _ in range(330):
        f0 = r.uniform(.36, 1.25); p = np.array(at(f0, r.uniform(-.55, .45) * f0)[:]); 
        if not (DESK_X0 + .02 < p[0] < DESK_X0 + DESK_DEP - .02 and .02 < p[1] < DESK_LEN - .02): continue
        L = np.clip(r.lognormal(math.log(.0028), .6), .0009, .011); a = r.uniform(0, 6.28); k = r.normal(0, 260); w = r.uniform(.000018, .000036); q = p + (0, 0, w * 1.5); b = len(V); ns = 12; arch = L * r.uniform(0, .16)
        for i in range(ns):
            for j in range(3): V.append(q + np.array((math.cos(a + math.pi / 2) * w * math.cos(2.09 * j), math.sin(a + math.pi / 2) * w * math.cos(2.09 * j), w * math.sin(2.09 * j) + arch * math.sin(math.pi * i / (ns - 1)))))
            if i: F += [(b + 3 * (i - 1) + j, b + 3 * (i - 1) + (j + 1) % 3, b + 3 * i + (j + 1) % 3, b + 3 * i + j) for j in range(3)]
            q = q + np.array((math.cos(a), math.sin(a), 0)) * L / ns; a += k * L / ns + r.normal(0, .12)
    add("lint", mesh("lint", V, F), m_simple("Lint", srgb("cfc8bc"), .6))


def motes():
    """Airborne dust for the separate 'air' pass (rendered only there)."""
    r = np.random.default_rng(8); V, F = [], []; o8 = np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float); f8 = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (1, 0, 5), (2, 1, 5), (3, 2, 5), (0, 3, 5)]
    for _ in range(5200):
        f = r.uniform(.30, 3.2) ; p = CAM + _f * f + _r * r.uniform(-.56, .56) * f + Vector((0, 0, r.uniform(-.40, .16) * f))
        if p.z < TOP + .01 or p.x < .02: continue
        a = np.clip(r.lognormal(math.log(.00011), .45), .00005, .00035) * (.55 + .5 * f) ; b = len(V); V += list(o8 * a * r.uniform(.6, 1.3, (6, 1)) + np.array(p)); F += [tuple(b + i for i in t) for t in f8]
    o = add("motes", mesh("motes", V, F), m_simple("Mote", (.9, .87, .8), .8), smooth=False); o.hide_render = True


# ===================================================================== lighting
def lights():
    s = bpy.context.scene; s.world = bpy.data.worlds.new("Morning garden HDRI"); s.world.use_nodes = True; nt = s.world.node_tree; nt.nodes.clear()
    env = nt.nodes.new("ShaderNodeTexEnvironment"); f = BUILD / "garden_4k.exr"; env.image = bpy.data.images.load(str(f if f.exists() else BUILD / "garden_draft.exr")); env.interpolation = "Cubic"
    bg = nt.nodes.new("ShaderNodeBackground"); o = nt.nodes.new("ShaderNodeOutputWorld"); nt.links.new(env.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], o.inputs[0]); bg.inputs[1].default_value = 1.8   # hazier than the clear-sky model: more skylight per unit of sun
    s.world.cycles.sampling_method = "MANUAL"; s.world.cycles.sample_map_resolution = 1024
    d = Vector(SUN["direction"]); E = SUN["irradiance"]; k = max(E)
    L = bpy.data.lights.new("Sun (matched to HDRI)", "SUN"); L.energy = k; L.color = [x / k for x in E]; L.angle = math.radians(.53); q = bpy.data.objects.new("sun", L); COL().objects.link(q); q.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    for y0, y1, z0, z1 in WINDOWS:                                            # portals guide HDRI sampling through the openings
        A = bpy.data.lights.new("portal", "AREA"); A.shape = "RECTANGLE"; A.size, A.size_y = z1 - z0, y1 - y0; A.cycles.is_portal = True
        q = bpy.data.objects.new("portal", A); COL().objects.link(q); q.location = (-WALL_T - .002, (y0 + y1) / 2, (z0 + z1) / 2); q.rotation_euler = (0, -math.pi / 2, 0)
    A = bpy.data.lights.new("Area fill", "AREA"); A.shape = "RECTANGLE"; A.size, A.size_y = 1.5, 1.1; A.energy = 95; A.color = (1.0, .93, .84)
    q = bpy.data.objects.new("Area fill", A); COL().objects.link(q); q.location = (2.35, -1.05, 2.05); q.rotation_euler = (Vector(q.location) - at(.8, .05)).to_track_quat("Z", "Y").to_euler(); q.visible_camera = False
    # a bough outside breaks the sun into soft dapples
    r = np.random.default_rng(31); lf = m_leaf("Bough", (.10, .17, .03), (.16, .22, .05), .5); tgt = Vector((.44, .42, TOP)); u = d.cross(Vector((0, 0, 1))).normalized(); v = d.cross(u).normalized(); P, D, N, L_, W_ = [], [], [], [], []
    for _ in range(26):
        c = tgt + d * r.uniform(2.6, 3.8) + u * r.uniform(-1.0, 1.1) + v * r.uniform(-.75, .55)
        if ((c - tgt).dot(u)) ** 2 / .085 + ((c - tgt).dot(v)) ** 2 / .022 < 1: continue     # keep the focus area mostly in full sun
        for _ in range(9): P.append(np.array(c) + r.normal(0, .075, 3)); D.append(r.normal(size=3) + (0, 0, -.6)); N.append(r.normal(size=3)); l = r.uniform(.05, .085); L_.append(l); W_.append(l * .55)
    leaves("bough", P, D, N, L_, W_, lf)


def camera():
    c = bpy.data.cameras.new("35mm f/2.8"); c.sensor_fit = "HORIZONTAL"; c.sensor_width, c.sensor_height, c.lens = 36, 24, 35; c.clip_start = .01
    c.dof.use_dof = True; c.dof.aperture_fstop = 2.8; c.dof.focus_distance = FOCUS; c.dof.aperture_blades = 9; c.dof.aperture_rotation = .2
    o = bpy.data.objects.new("camera", c); COL().objects.link(o); o.location = CAM; o.rotation_euler = (math.radians(90 + PITCH), 0, CAMROT); bpy.context.scene.camera = o


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.unit_settings.system = "METRIC"; s.render.engine = "CYCLES"
    room(); bookshelf(); chair(1.00, 2.02, math.radians(200)); desk()
    e = open_book(); loupe(e); mug(at(.90, -.235), math.radians(-18)); pen(at(.565, -.215), CAMROT + math.radians(28))
    g = m_simple("Gilt", (.72, .49, .19), .32, 1.0); p = at(1.26, .10); z = TOP
    for w, h, t, hx, r_ in ((.165, .235, .036, "2b3a4a", 62), (.150, .222, .028, "6a5a36", 70), (.138, .205, .041, "4f1d1a", 57), (.118, .178, .022, "33443a", 74)):
        closed_book(p, w, h, t, math.radians(r_), m_cloth("Cloth " + hx, hx), g, z); z += t + .0003
    sprig_vase(at(1.16, -.250)); lamp(at(1.50, -.13), math.radians(-35)); letter(at(1.00, .04), CAMROT + math.radians(-22))
    dust(); motes(); lights(); camera()


if __name__ == "__main__":
    build(); bpy.ops.wm.save_as_mainfile(filepath=str(BUILD / "scene.blend"), compress=False); print("saved scene.blend")
