"""Lens + film finishing on the linear render, then the AgX view transform.

Order follows the light: air glow -> lens (chromatic aberration, bloom, vignette) -> film (exposure, grain).

  python scene/grade.py beauty air final.png [--ev -3.2]
"""
import argparse, sys, warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import numpy as np, cv2, bpy, OpenEXR
from layout import *

a = argparse.ArgumentParser(); A = a.add_argument
A("beauty"); A("air", nargs="?", default="-"); A("out", nargs="?", default="graded.png")
A("--ev", type=float, default=-3.3); A("--air-gain", type=float, default=1.0); A("--ca", type=float, default=1.0); A("--grain", type=float, default=1.0); A("--look", default="AgX - Base Contrast")
a = a.parse_args(); f32 = np.float32


def read(p):
    c = OpenEXR.File(str(BUILD / f"{p}.exr")).channels(); k = [x for x in c if x in ("RGB", "RGBA")]
    return np.ascontiguousarray((c[k[0]].pixels[..., :3] if k else np.stack([c[x].pixels for x in "RGB"], -1)).astype(f32))

x = read(a.beauty); H, W = x.shape[:2]; S = W / 3840                          # S scales pixel-sized effects with resolution
if a.air != "-": x += a.air_gain * cv2.resize(read(a.air), (W, H), interpolation=cv2.INTER_CUBIC).clip(0)
x *= 2 ** a.ev

# lateral chromatic aberration: red images ~0.05 % larger than green, blue ~0.05 % smaller (about 1 px at the 4K corners)
Y, X = np.mgrid[0:H, 0:W].astype(f32); cx, cy = (W - 1) / 2, (H - 1) / 2; dx, dy = (X - cx) / cx, (Y - cy) / cx; r2 = dx * dx + dy * dy
for ch, k in ((0, -.00050), (2, .00060)):
    s = 1 + a.ca * k * (.35 + .65 * r2); x[..., ch] = cv2.remap(x[..., ch], cx + (X - cx) * s, cy + (Y - cy) * s, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
x = x.clip(0)

# veiling glare / halation around the bright window
small = cv2.resize(np.minimum(x, 12), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
glow = sum(w * cv2.GaussianBlur(small, (0, 0), s * S / 4) for w, s in ((.50, 14), (.30, 70), (.20, 280)))
glow = cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR); x = x * .955 + glow * np.array([.052, .045, .038], f32)

# cos^4 falloff of a 35 mm lens, partly corrected as in a real design
t2 = r2 * (18 / 35) ** 2; x *= ((1 / (1 + t2)) ** 1.5)[..., None]

# film grain: luminance-weighted, slightly soft
g = np.random.default_rng(35).standard_normal((H, W, 3)).astype(f32); g = cv2.GaussianBlur(g, (0, 0), max(.62 * S, .3)); g /= g.std()
g = .75 * g.mean(-1, keepdims=True) * 1.73 + .25 * g; L = x.mean(-1, keepdims=True); x *= 1 + a.grain * .020 * g / (1 + 1.5 * L) ** .5
x += a.grain * .0007 * g; x = x.clip(0)

# display transform through Blender's OCIO config
s = bpy.context.scene; s.display_settings.display_device = "sRGB"; s.view_settings.view_transform = "AgX"; s.view_settings.look = a.look
im = bpy.data.images.new("g", W, H, float_buffer=True, alpha=False); im.colorspace_settings.name = "Linear Rec.709"
im.pixels.foreach_set(np.dstack([x, np.ones((H, W), f32)])[::-1].ravel()); s.render.image_settings.file_format = "PNG"; s.render.image_settings.color_mode = "RGB"; s.render.image_settings.color_depth = "8"
im.save_render(str(a.out), scene=s); print("wrote", a.out)
