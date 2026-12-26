"""Small modelling + shading toolkit on top of bpy. Units are metres."""
import math, os, warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import bpy, numpy as np
from mathutils import Vector, Matrix
from layout import *

COL = lambda: bpy.context.scene.collection
srgb = lambda h: tuple((c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4) for c in (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)))


# ------------------------------------------------------------------ materials
class Mat:
    """Terse node-graph builder: every method returns an output socket."""
    def __init__(self, name):
        self.m = bpy.data.materials.new(name); self.m.use_nodes = True
        self.nt = self.m.node_tree; self.nt.nodes.clear()
        self.out = self.N("ShaderNodeOutputMaterial")

    def N(self, kind, **props):
        n = self.nt.nodes.new(kind)
        for k, v in props.items(): setattr(n, k, v)
        return n

    def put(self, sock, v):
        if v is None: return
        if isinstance(v, bpy.types.NodeSocket): self.nt.links.new(v, sock)
        elif isinstance(v, (tuple, list)) and len(v) == 3 and len(getattr(sock, "default_value", (0,) * 3)) == 4: sock.default_value = (*v, 1)
        else: sock.default_value = v

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.N("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)): self.put(n.inputs[i], v)
        return n.outputs[0]
    def mul(self, a, b): return self.math("MULTIPLY", a, b)
    def add(self, a, b): return self.math("ADD", a, b)
    def mad(self, a, b, c): return self.math("MULTIPLY_ADD", a, b, c)

    def vmath(self, op, *v):
        n = self.N("ShaderNodeVectorMath", operation=op)
        for i, x in enumerate(v): self.put(n.inputs[i], x)
        return n.outputs[0]

    def mix(self, f, a, b, blend="MIX"):
        n = self.N("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        self.put(n.inputs[0], f); self.put(n.inputs[6], a); self.put(n.inputs[7], b)
        return n.outputs[2]

    def ramp(self, f, stops):
        n = self.N("ShaderNodeValToRGB"); e = n.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for el, (p, c) in zip(e, stops): el.position = p; el.color = (*c, 1) if isinstance(c, tuple) else (c, c, c, 1)
        self.put(n.inputs[0], f); return n.outputs[0]

    def rng(self, v, a, b, c, d):
        n = self.N("ShaderNodeMapRange"); 
        for i, x in enumerate((v, a, b, c, d)): self.put(n.inputs[i], x)
        return n.outputs[0]

    def coord(self, which="Object"): return self.N("ShaderNodeTexCoord").outputs[which]
    def uv(self, name): return self.N("ShaderNodeUVMap", uv_map=name).outputs[0]
    def mapping(self, v, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
        n = self.N("ShaderNodeMapping"); self.put(n.inputs[0], v)
        n.inputs[1].default_value = loc; n.inputs[2].default_value = rot; n.inputs[3].default_value = scale
        return n.outputs[0]

    def noise(self, v, scale, detail=4, rough=.55, dist=0, out=0):
        n = self.N("ShaderNodeTexNoise"); self.put(n.inputs["Vector"], v)
        for k, x in (("Scale", scale), ("Detail", detail), ("Roughness", rough), ("Distortion", dist)): self.put(n.inputs[k], x)
        return n.outputs[out]

    def image(self, name, vec=None, data=False, ext="REPEAT", interp="Linear"):
        n = self.N("ShaderNodeTexImage", extension=ext, interpolation=interp)
        lo = BUILD / "lo" / name                 # TEX=lo swaps in reduced maps for quick previews
        im = bpy.data.images.load(str(lo if os.environ.get("TEX") == "lo" and lo.exists() else BUILD / name), check_existing=True)
        im.colorspace_settings.name = "Non-Color" if data else "sRGB"; n.image = im
        if vec is not None: self.put(n.inputs[0], vec)
        return n.outputs[0]

    def split(self, c):
        n = self.N("ShaderNodeSeparateColor"); self.put(n.inputs[0], c); return n.outputs
    def bump(self, h, dist, strength=1.0, normal=None):
        n = self.N("ShaderNodeBump"); self.put(n.inputs["Height"], h)
        n.inputs["Distance"].default_value = dist; self.put(n.inputs["Strength"], strength); self.put(n.inputs["Normal"], normal)
        return n.outputs[0]
    def nmap(self, col, uv, strength=1.0):
        n = self.N("ShaderNodeNormalMap", uv_map=uv); self.put(n.inputs[1], col); self.put(n.inputs[0], strength); return n.outputs[0]

    def principled(self, **kw):
        n = self.N("ShaderNodeBsdfPrincipled")
        for k, v in kw.items(): self.put(n.inputs[k.replace("_", " ")], v)
        return n.outputs[0]
    def bsdf(self, kind, **kw):
        n = self.N("ShaderNodeBsdf" + kind)
        for k, v in kw.items(): self.put(n.inputs[k.replace("_", " ")], v)
        return n.outputs[0]
    def mixs(self, f, a, b):
        n = self.N("ShaderNodeMixShader"); self.put(n.inputs[0], f); self.put(n.inputs[1], a); self.put(n.inputs[2], b); return n.outputs[0]
    def done(self, surf):
        self.nt.links.new(surf, self.out.inputs[0]); return self.m


# ------------------------------------------------------------------- geometry
def add(name, me, mat=None, loc=(0, 0, 0), rot=(0, 0, 0), smooth=True):
    o = bpy.data.objects.new(name, me); COL().objects.link(o); o.location = loc; o.rotation_euler = rot
    if mat: me.materials.append(mat)
    if smooth: me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return o


def mesh(name, V, F, uv=None):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, v)) for v in V], [], F); me.update()
    if uv is not None:
        uv = np.asarray(uv, np.float32); l = me.uv_layers.new(name="UVMap")
        idx = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", idx)
        l.data.foreach_set("uv", (uv if len(uv) == len(me.loops) else uv[idx]).ravel())
    return me


def grid_faces(nu, nv, wrap_u=False, wrap_v=False, flip=False):
    F = []
    for j in range(nv - (0 if wrap_v else 1)):
        for i in range(nu - (0 if wrap_u else 1)):
            a, b = j * nu + i, j * nu + (i + 1) % nu
            c, d = ((j + 1) % nv) * nu + (i + 1) % nu, ((j + 1) % nv) * nu + i
            F.append((a, d, c, b) if flip else (a, b, c, d))
    return F


def fillet(P, r, seg=5):
    """Round every interior corner of a 2-D polyline; P = [(x, y[, radius])]."""
    out = [P[0][:2]]
    for i in range(1, len(P) - 1):
        a, b, c = (np.array(P[k][:2], float) for k in (i - 1, i, i + 1)); rr = P[i][2] if len(P[i]) > 2 else r
        u, v = a - b, c - b; lu, lv = np.linalg.norm(u), np.linalg.norm(v); u, v = u / lu, v / lv
        ang = math.acos(np.clip(u @ v, -1, 1))
        if rr <= 0 or ang > 3.05: out.append(tuple(b)); continue
        d = min(rr / math.tan(ang / 2), lu * .45, lv * .45)
        p, q = b + u * d, b + v * d
        out.append(tuple(p + u * d * .12))
        for t in np.linspace(0, 1, seg): out.append(tuple((1 - t) ** 2 * p + 2 * t * (1 - t) * b + t * t * q))
        out.append(tuple(q + v * d * .12))
    out.append(P[-1][:2]); return out


def lathe(name, prof, mat, seg=96, r=.0015, **kw):
    P = np.array(fillet(prof, r) if r else [p[:2] for p in prof]); n = len(P)
    t = np.linspace(0, 2 * np.pi, seg, endpoint=False); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    V = np.stack([np.outer(P[:, 0], np.cos(t)), np.outer(P[:, 0], np.sin(t)), np.repeat(P[:, 1:], seg, 1)], -1).reshape(-1, 3)
    uv = np.stack([np.tile(t / 2 / np.pi, n), np.repeat(s / s[-1], seg)], -1)
    me = mesh(name, V, grid_faces(seg, n, wrap_u=True), uv)
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    return add(name, me, mat, **kw)


def tube(name, path, rad, mat, seg=14, closed=False, sx=1.0, sub=1, **kw):
    """Sweep an (elliptical) section along a path with parallel-transport frames."""
    P = np.array(path, float)
    if sub > 1:                                                        # Catmull-Rom refinement
        Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); R = []
        for i in range(1, len(Q) - 2):
            for t in np.linspace(0, 1, sub, endpoint=False):
                a, b, c, d = Q[i - 1:i + 3]
                R.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
        rad = np.interp(np.linspace(0, 1, len(R) + 1), np.linspace(0, 1, len(P)), np.broadcast_to(rad, len(P)))
        P = np.array(R + [P[-1]])
    n = len(P); rad = np.broadcast_to(rad, n)
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    u = np.cross(T[0], (0, 0, 1) if abs(T[0][2]) < .9 else (1, 0, 0)); u /= np.linalg.norm(u)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False); V = []
    for i in range(n):
        u = u - T[i] * (u @ T[i]); u /= np.linalg.norm(u); w = np.cross(T[i], u)
        V.append(P[i] + rad[i] * (sx * np.outer(np.cos(a), u) + np.outer(np.sin(a), w)))
    V = np.concatenate(V); F = grid_faces(seg, n, wrap_u=True)
    F += [tuple(range(seg))[::-1], tuple(range((n - 1) * seg, n * seg))]
    uv = np.stack([np.tile(a / 2 / np.pi, n), np.repeat(np.linspace(0, 1, n), seg)], -1)
    return add(name, mesh(name, V, F, uv), mat, **kw)


def box(name, lo, hi, mat, bevel=.0015, grain=1, seed=0, seg=3, parent=None, **kw):
    """Bevelled box; UVs map metres onto the oak maps with the grain along `grain`."""
    lo, hi = np.array(lo, float), np.array(hi, float); c, h = (lo + hi) / 2, (hi - lo) / 2
    V = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
    F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    r = np.random.default_rng(seed + 9000); ou, ov = r.random(2); uv = []
    for fi, f in enumerate(F):
        nrm = [0, 0, 1, 1, 2, 2][fi]; ax = [a for a in range(3) if a != nrm]
        g = grain if grain in ax else ax[0]; o = [a for a in ax if a != g][0]
        for i in f: uv.append((V[i][g] / DESK_LEN + ou, (V[i][o] + (h[nrm] if o != nrm else 0) + fi * .09) / DESK_DEP + ov))
    o = add(name, mesh(name, V, F, uv), mat, loc=tuple(c), **kw)
    if bevel:
        b = o.modifiers.new("bevel", "BEVEL"); b.width = min(bevel, h.min() * .9); b.segments = seg; b.harden_normals = True
    if parent: o.parent = parent
    return o


def leaves(name, P, D, Nrm, L, Wd, mat, cup=.18, seg=6):
    """Curved leaf blades: base points P, directions D, face normals Nrm."""
    t = np.linspace(0, 1, seg + 1); prof = np.sin(np.pi * t ** .75) ** .8; V, F, uv = [], [], []
    for p, d, n, l, w in zip(P, D, Nrm, L, Wd):
        d = d / np.linalg.norm(d); s = np.cross(d, n); s /= np.linalg.norm(s); n = np.cross(s, d); b = len(V)
        for i, ti in enumerate(t):
            mid = p + d * l * ti - n * l * cup * ti * ti
            for k in (-1, 0, 1): V.append(mid + s * k * w * .5 * prof[i] + n * abs(k) * w * .12 * prof[i]); uv.append((.5 + k * .5, ti))
        F += [(b + 3 * i + k, b + 3 * i + k + 1, b + 3 * i + k + 4, b + 3 * i + k + 3) for i in range(seg) for k in (0, 1)]
    return add(name, mesh(name, V, F, uv), mat)
