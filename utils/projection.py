from __future__ import annotations

from math import atan2, cos, pi, radians, sin, sqrt

import numpy as np


def rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Return a 3x3 rotation matrix for yaw/pitch/roll in degrees."""
    y = radians(float(yaw))
    p = radians(float(pitch))
    r = radians(float(roll))

    cy, sy = cos(y), sin(y)
    cp, sp = cos(p), sin(p)
    cr, sr = cos(r), sin(r)

    # Yaw (Y axis), pitch (X axis), roll (Z axis)
    ry = np.array(
        [
            [cy, 0.0, sy],
            [0.0, 1.0, 0.0],
            [-sy, 0.0, cy],
        ],
        dtype=np.float64,
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cp, -sp],
            [0.0, sp, cp],
        ],
        dtype=np.float64,
    )
    rz = np.array(
        [
            [cr, -sr, 0.0],
            [sr, cr, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    return rz @ rx @ ry


def infer_vfov(hfov: float, src_w: int, src_h: int) -> float:
    if src_w <= 0 or src_h <= 0:
        return float(hfov)
    return float(hfov) * (float(src_h) / float(src_w))


def compute_remap_luts(
    out_w: int,
    out_h: int,
    fov: float,
    vfov: float,
    yaw: float,
    pitch: float,
    roll: float,
    src_w: int,
    src_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute OpenCV remap tables and in-bounds mask for ERP projection."""
    if out_w <= 0 or out_h <= 0:
        raise ValueError("Output resolution must be positive")
    if src_w <= 0 or src_h <= 0:
        raise ValueError("Source resolution must be positive")

    hfov_rad = radians(float(fov))
    vfov_rad = radians(float(vfov))
    if hfov_rad <= 0 or vfov_rad <= 0:
        raise ValueError("FOV values must be > 0")

    lon = np.linspace(-pi, pi, out_w, dtype=np.float64)
    lat = np.linspace(pi / 2.0, -pi / 2.0, out_h, dtype=np.float64)
    lon_grid, lat_grid = np.meshgrid(lon, lat)

    x = np.cos(lat_grid) * np.sin(lon_grid)
    y = np.sin(lat_grid)
    z = np.cos(lat_grid) * np.cos(lon_grid)

    world = np.stack((x, y, z), axis=-1)

    # Convert world direction into local camera coordinates.
    r_inv = rotation_matrix(yaw, pitch, roll).T
    local = world @ r_inv.T

    lx = local[..., 0]
    ly = local[..., 1]
    lz = local[..., 2]

    lon_local = np.arctan2(lx, lz)
    lat_local = np.arctan2(ly, np.sqrt(lx * lx + lz * lz))

    half_h = hfov_rad / 2.0
    half_v = vfov_rad / 2.0

    mask = (lz > 0.0) & (np.abs(lon_local) <= half_h) & (np.abs(lat_local) <= half_v)

    map_x = np.full((out_h, out_w), -1.0, dtype=np.float32)
    map_y = np.full((out_h, out_w), -1.0, dtype=np.float32)

    u = ((lon_local / hfov_rad) + 0.5) * (src_w - 1)
    v = (0.5 - (lat_local / vfov_rad)) * (src_h - 1)

    map_x[mask] = u[mask].astype(np.float32)
    map_y[mask] = v[mask].astype(np.float32)

    return map_x, map_y, mask
