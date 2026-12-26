"""Path-trace the scene with Cycles.

  python scene/render.py --w 960 --spp 48 --out draft          quick look
  python scene/render.py --w 3840 --spp 256 --out beauty       final 4K beauty pass
  python scene/render.py --pass air --w 1920 --spp 256 --out air   light shafts + airborne dust
"""
import argparse, time
from kit import *

a = argparse.ArgumentParser(); A = a.add_argument
A("--w", type=int, default=960); A("--ar", default="3:2"); A("--spp", type=int, default=48); A("--out", default="draft"); A("--pass", dest="kind", default="beauty")
A("--thr", type=float, default=.02); A("--border", default=""); A("--rebuild", action="store_true"); A("--no-denoise", action="store_true"); A("--seed", type=int, default=0)
a = a.parse_args(); t0 = time.time()
if a.rebuild:
    import build; build.build()
else: bpy.ops.wm.open_mainfile(filepath=str(BUILD / "scene.blend"))
s = bpy.context.scene; c = s.cycles; r = s.render
n, d = map(int, a.ar.split(":")); r.resolution_x, r.resolution_y, r.resolution_percentage = a.w, round(a.w * d / n), 100
c.device = "CPU"; c.samples = a.spp; c.seed = a.seed; c.use_adaptive_sampling = a.thr > 0; c.adaptive_threshold = max(a.thr, .001); c.adaptive_min_samples = 24
c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 10, 5, 4, 10, 24
c.caustics_reflective = False; c.caustics_refractive = False; c.sample_clamp_indirect = 12.0; c.sample_clamp_direct = 0; c.blur_glossy = .4; c.use_light_tree = True
r.use_persistent_data = False; c.use_denoising = not a.no_denoise; c.denoiser = "OPENIMAGEDENOISE"; c.denoising_input_passes = "RGB_ALBEDO_NORMAL"; c.denoising_prefilter = "ACCURATE"; c.denoising_quality = "HIGH"
if a.border:
    x0, x1, y0, y1 = map(float, a.border.split(",")); r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0, x1, y0, y1
if a.kind == "air":
    # everything black except lit air: a homogeneous haze plus the drifting motes
    k = Mat("black"); black = k.done(k.bsdf("Diffuse", Color=(0, 0, 0)))
    keep = {"motes"}; clear = ("pane", "curtain", "bottle", "water", "loupe_lens")
    tr = Mat("clear"); tr = tr.done(tr.bsdf("Transparent", Color=(1, 1, 1)))
    for o in bpy.data.objects:
        if o.type != "MESH" or o.name.split(".")[0] in keep: continue
        o.data.materials.clear(); o.data.materials.append(tr if o.name.split(".")[0] in clear else black)
    bpy.data.objects["motes"].hide_render = False
    for o in bpy.data.objects:
        if o.type == "LIGHT" and o.name.startswith(("Area", "portal")): o.hide_render = True
    h = Mat("haze"); v = h.N("ShaderNodeVolumeScatter"); v.inputs["Density"].default_value = .020; v.inputs["Anisotropy"].default_value = .55; h.nt.links.new(v.outputs[0], h.out.inputs[1])
    bx = box("haze", (.001, -2.19, .001), (3.59, 3.44, 2.71), h.m, bevel=0); nt = s.world.node_tree
    for q in nt.nodes:
        if q.type == "BACKGROUND": q.inputs[1].default_value = 0
    c.max_bounces = 1; c.volume_bounces = 0; c.sample_clamp_indirect = 0; c.denoising_input_passes = "RGB"
r.image_settings.file_format = "OPEN_EXR"; r.image_settings.color_depth = "16"; r.image_settings.exr_codec = "ZIP"
r.filepath = str(BUILD / f"{a.out}.exr"); bpy.ops.render.render(write_still=True); print(f"rendered {a.out} in {time.time() - t0:.0f}s")
