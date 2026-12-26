"""Shared real-world layout. All units are metres; Z is up.

Desk texture space: u runs along the desk length (world +Y), v runs across it
(world +X, from the window side to the sitter's side).
"""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"          # generated maps, HDRI, raw passes (git-ignored)
BUILD.mkdir(exist_ok=True)

DESK_LEN, DESK_DEP, DESK_H = 1.45, 0.725, 0.76
DESK_X0, DESK_Y0 = 0.03, 0.0    # corner nearest the window wall / camera
TOP_THICK = 0.032

# High-resolution imperfection window on the desk top (u0, v0, du, dv)
HERO = (0.07, 0.09, 0.50, 0.50)

# Sun: direction *towards* the sun, azimuth measured from +Y towards the window (-X)
SUN_AZ_DEG, SUN_EL_DEG = 52.0, 25.0


# Camera: position, heading and tilt shared by the scene and the imperfection maps
CAM_XYZ, CAM_YAW, CAM_PITCH = (0.600, -0.240, DESK_H + 0.315), 13.0, -15.5


def desk_at(fwd, right):
    """Desk-top (u, v) of a point given as metres ahead of / right of the camera."""
    c, s = math.cos(math.radians(CAM_YAW)), math.sin(math.radians(CAM_YAW))
    x, y = CAM_XYZ[0] - s * fwd + c * right, CAM_XYZ[1] + c * fwd + s * right
    return y - DESK_Y0, x - DESK_X0
