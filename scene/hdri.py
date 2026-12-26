"""Bake a 4096x2048 morning-garden HDRI (physical sky + lit treeline) for the window light.

The sun disc is left out of the map and its measured irradiance is written to
build/sun.json, so the interior can use a noise-free sun lamp that matches the sky.
"""
import json, math, sys, warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import bpy, numpy as np
from mathutils import Vector
from layout import *

rng = np.random.default_rng(4)
AZ, EL = math.radians(SUN_AZ_DEG), math.radians(SUN_EL_DEG)
SUN = Vector((-math.sin(AZ) * math.cos(EL), math.cos(AZ) * math.cos(EL), math.sin(EL)))


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"; s.cycles.device = "CPU"
    s.render.image_settings.media_type = "IMAGE" if hasattr(s.render.image_settings, "media_type") else None
    s.render.image_settings.file_format = "OPEN_EXR"; s.render.image_settings.color_depth = "16"
    s.world = bpy.data.worlds.new("sky"); s.world.use_nodes = True
    nt = s.world.node_tree; nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = EL; sky.sun_rotation = math.atan2(SUN.x, SUN.y) % (2 * math.pi)
    sky.sun_disc = False; sky.air_density = 1.0; sky.aerosol_density = 1.6; sky.ozone_density = 1.0
    bg = nt.nodes.new("ShaderNodeBackground"); out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], out.inputs[0])
    return s, sky


def pano(s, w, h, spp, path, z=1.4):
    cam = bpy.data.objects.new("pano", bpy.data.cameras.new("pano")); s.collection.objects.link(cam); s.camera = cam
    cam.data.type = "PANO"; cam.data.panorama_type = "EQUIRECTANGULAR"
    cam.location = (0, 0, z); cam.rotation_euler = (math.pi / 2, 0, -math.pi / 2)     # image centre = +X, as Cycles maps it
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
    s.cycles.samples = spp; s.render.filepath = str(path); bpy.ops.render.render(write_still=True)


def pixels(path):
    im = bpy.data.images.load(str(path), check_existing=False); im.colorspace_settings.name = "Linear Rec.709"
    a = np.empty(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(a)
    return a.reshape(im.size[1], im.size[0], 4)[..., :3]


def measure_sun():
    """Irradiance of the physical sun disc on a surface facing it, from a white diffuse card."""
    vals = []
    for disc in (False, True):
        s, sky = reset(); sky.sun_disc = disc
        bpy.ops.mesh.primitive_plane_add(size=2, rotation=SUN.to_track_quat("Z", "Y").to_euler())
        m = bpy.data.materials.new("w"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
        d = nt.nodes.new("ShaderNodeBsdfDiffuse"); d.inputs[0].default_value = (1, 1, 1, 1); o = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(d.outputs[0], o.inputs[0]); bpy.context.object.data.materials.append(m)
        c = bpy.data.objects.new("c", bpy.data.cameras.new("c")); s.collection.objects.link(c); s.camera = c
        c.data.type = "ORTHO"; c.data.ortho_scale = .5; c.location = SUN * 5; c.rotation_euler = SUN.to_track_quat("Z", "Y").to_euler()
        s.render.resolution_x = s.render.resolution_y = 48; s.cycles.samples = 256; s.cycles.max_bounces = 0
        s.render.filepath = str(BUILD / "_probe.exr"); bpy.ops.render.render(write_still=True)
        vals.append(pixels(BUILD / "_probe.exr").mean((0, 1)))
    E = (vals[1] - vals[0]) * math.pi
    print("sky-only card", vals[0], "sun irradiance", E)
    (BUILD / "sun.json").write_text(json.dumps({"irradiance": [float(x) for x in E], "direction": list(SUN)}))
    return E


def leaf_mat(name, col, trans):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    info = N("ShaderNodeObjectInfo"); geo = N("ShaderNodeNewGeometry"); hsv = N("ShaderNodeHueSaturation")
    hsv.inputs["Color"].default_value = (*col, 1)
    a = N("ShaderNodeMath"); a.operation = "MULTIPLY_ADD"; L(geo.outputs["Random Per Island"], a.inputs[0]); a.inputs[1].default_value = .7; a.inputs[2].default_value = .55
    b = N("ShaderNodeMath"); b.operation = "MULTIPLY_ADD"; L(info.outputs["Random"], b.inputs[0]); b.inputs[1].default_value = .07; b.inputs[2].default_value = .46
    L(a.outputs[0], hsv.inputs["Value"]); L(b.outputs[0], hsv.inputs["Hue"])
    d, t = N("ShaderNodeBsdfDiffuse"), N("ShaderNodeBsdfTranslucent"); mix = N("ShaderNodeMixShader"); mix.inputs[0].default_value = trans
    g = N("ShaderNodeBsdfGlossy"); g.inputs["Roughness"].default_value = .45; mg = N("ShaderNodeMixShader"); mg.inputs[0].default_value = .05
    L(hsv.outputs[0], d.inputs[0]); L(hsv.outputs[0], t.inputs[0]); L(d.outputs[0], mix.inputs[1]); L(t.outputs[0], mix.inputs[2])
    L(mix.outputs[0], mg.inputs[1]); L(g.outputs[0], mg.inputs[2]); o = N("ShaderNodeOutputMaterial"); L(mg.outputs[0], o.inputs[0])
    return m


def haze(m):
    """Aerial perspective: camera rays fade into sun-lit morning mist with distance."""
    nt = m.node_tree; N, L = nt.nodes.new, nt.links.new
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"); surf = out.inputs[0].links[0].from_socket
    lp, g = N("ShaderNodeLightPath"), N("ShaderNodeNewGeometry")
    def math_(op, a, b):
        n = N("ShaderNodeMath"); n.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: L(v, n.inputs[i])
        return n.outputs[0]
    t = math_("SUBTRACT", 1, math_("EXPONENT", math_("DIVIDE", lp.outputs["Ray Length"], -48.0), 0)); f = math_("MULTIPLY", t, lp.outputs["Is Camera Ray"])
    d = N("ShaderNodeVectorMath"); d.operation = "DOT_PRODUCT"; L(g.outputs["Incoming"], d.inputs[0]); d.inputs[1].default_value = tuple(-SUN)
    s = math_("ADD", 3.2, math_("MULTIPLY", 9.0, math_("POWER", math_("MAXIMUM", d.outputs["Value"], 0), 5)))
    e = N("ShaderNodeEmission"); e.inputs[0].default_value = (1, .90, .74, 1); L(s, e.inputs[1])
    mix = N("ShaderNodeMixShader"); L(f, mix.inputs[0]); L(surf, mix.inputs[1]); L(e.outputs[0], mix.inputs[2]); L(mix.outputs[0], out.inputs[0])


def quads(name, P, size, mat):
    """Leaf cards at points P with random orientation."""
    n = len(P); a = rng.normal(size=(n, 3)); a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(a, rng.normal(size=(n, 3))); b /= np.linalg.norm(b, axis=1, keepdims=True)
    s = size * rng.uniform(.6, 1.3, (n, 1)); a *= s; b *= s * .55
    V = np.stack([P - a, P - b, P + a, P + b], 1).reshape(-1, 3)
    me = bpy.data.meshes.new(name); me.vertices.add(4 * n); me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(4 * n); me.loops.foreach_set("vertex_index", np.arange(4 * n)); me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(n) * 4); me.update(calc_edges=True); me.materials.append(mat)
    return me


def garden(s):
    greens = [((.095, .150, .030), .45), ((.070, .120, .028), .40), ((.150, .185, .040), .5)]
    trees = []
    for i, (c, t) in enumerate(greens):
        lobes = [(rng.normal(0, 1, 3) * (1.35, 1.35, 1.5) + (0, 0, 4.9), rng.uniform(.35, 1.0)) for _ in range(75)]
        P = []
        for ce, r in lobes:
            P.append(ce + rng.normal(size=(620, 3)) * r * (.52, .52, .36))
        trees.append(quads(f"tree{i}", np.concatenate(P), .11, leaf_mat(f"leaf{i}", c, t)))
    d = rng.uniform((-1.6, -.6, 0), (1.6, .6, 1.05), (20000, 3))
    hedge = quads("hedge", d, .05, leaf_mat("hedge", (.050, .095, .022), .35))
    bark = bpy.data.materials.new("bark"); bark.use_nodes = True
    bark.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.06, .045, .035, 1)

    def put(me, loc, sc, rot):
        o = bpy.data.objects.new(me.name, me); o.location = loc; o.scale = sc; o.rotation_euler[2] = rot; s.collection.objects.link(o)
    for _ in range(110):
        a = rng.uniform(0, 2 * math.pi); r = rng.uniform(17, 60); sc = rng.uniform(.65, 1.35)
        x, y = r * math.cos(a), r * math.sin(a)
        put(trees[rng.integers(3)], (x, y, -.2), (sc, sc, sc * rng.uniform(.9, 1.2)), a)
        bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=.16 * sc, depth=5 * sc, location=(x, y, 2.4 * sc)); bpy.context.object.data.materials.append(bark)
    for _ in range(46):                                              # looser planting beyond the window
        a = math.radians(rng.uniform(88, 200)); r = rng.uniform(15, 34); sc = rng.uniform(.55, 1.05)
        if abs(math.degrees(a) - 142) < 24 and r < 30: continue            # keep the sun's path over the lawn open
        put(trees[rng.integers(3)], (r * math.cos(a), r * math.sin(a), -1.2 * sc), (sc * 1.15, sc * 1.15, sc), a * 9)
    for k in range(-9, 10):                                          # clipped hedge across the lawn (window side, -X)
        put(hedge, (-12.5 + .1 * rng.normal(), k * 3.0, 0), (1, 1, 1), math.pi / 2)
    g = bpy.data.materials.new("lawn"); g.use_nodes = True; nt = g.node_tree; p = nt.nodes["Principled BSDF"]
    n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = 60; n.inputs["Detail"].default_value = 8
    r = nt.nodes.new("ShaderNodeValToRGB"); r.color_ramp.elements[0].color = (.045, .075, .018, 1); r.color_ramp.elements[1].color = (.105, .125, .045, 1)
    r.color_ramp.elements[0].position = .35; r.color_ramp.elements[1].position = .68
    nt.links.new(n.outputs[0], r.inputs[0]); nt.links.new(r.outputs[0], p.inputs["Base Color"]); p.inputs["Roughness"].default_value = .8
    bpy.ops.mesh.primitive_plane_add(size=900); bpy.context.object.data.materials.append(g)
    for m in bpy.data.materials: haze(m)


if __name__ == "__main__":
    E = measure_sun()
    s, sky = reset(); garden(s)
    L = bpy.data.lights.new("sun", "SUN"); L.angle = math.radians(.53)
    k = float(E.max()); L.energy = k; L.color = [float(x) / k for x in E]
    o = bpy.data.objects.new("sun", L); o.rotation_euler = SUN.to_track_quat("Z", "Y").to_euler(); s.collection.objects.link(o)
    s.cycles.use_denoising = True; s.cycles.max_bounces = 5; s.cycles.use_adaptive_sampling = True; s.cycles.adaptive_threshold = .03
    draft = "--draft" in sys.argv
    pano(s, *((1024, 512, 24) if draft else (4096, 2048, 36)), BUILD / ("garden_draft.exr" if draft else "garden_4k.exr"))
