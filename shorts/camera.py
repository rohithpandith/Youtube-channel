"""Minimal perspective camera (z-up world) projecting 3D points into the 1080x1920 canvas."""

import math

import numpy as np

from .draw import HEIGHT, WIDTH


class Camera:
    def __init__(self, target=(0, 0, 0), distance=10.0, azimuth=0.0, elevation=30.0, fov=40.0,
                 center=(WIDTH / 2, HEIGHT / 2), offset=None, up=(0, 0, 1)):
        """`offset` (unit vector from target to eye) overrides azimuth/elevation; `up` sets the screen-up direction."""
        self.target = np.asarray(target, dtype=np.float64)
        if offset is None:
            az, el = math.radians(azimuth), math.radians(elevation)
            offset = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        offset = np.asarray(offset, dtype=np.float64)
        self.eye = self.target + distance * offset
        self.forward = -offset
        right = np.cross(self.forward, up)
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.forward)
        self.focal = (HEIGHT / 2) / math.tan(math.radians(fov) / 2)
        self.cx, self.cy = center

    def project(self, pts):
        """Returns (xy[N,2], depth[N], px_per_unit[N]); depth <= 0 means behind the camera."""
        d = np.atleast_2d(np.asarray(pts, dtype=np.float64)) - self.eye
        x, y, z = d @ self.right, d @ self.up, d @ self.forward
        zs = np.maximum(z, 1e-6)
        scale = self.focal / zs
        xy = np.stack([self.cx + x * scale, self.cy - y * scale], axis=1)
        return xy, z, scale

    def project_one(self, p):
        xy, z, s = self.project([p])
        return float(xy[0, 0]), float(xy[0, 1]), float(z[0]), float(s[0])


def circle_points(radius, center=(0, 0, 0), n=160):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    cx, cy, cz = center
    return np.stack([cx + radius * np.cos(a), cy + radius * np.sin(a), np.full(n, cz)], axis=1)
