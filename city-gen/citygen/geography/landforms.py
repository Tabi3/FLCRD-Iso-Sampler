"""Generate a continuous surface including the sea bed in coastal coordinates."""

import numpy as np
from scipy import ndimage as nd

from .hydrology import route


def noise(rng, n, k):
    return nd.zoom(rng.standard_normal((k, k), dtype="f"), n / k, order=3)


def coast(c, attempt):
    n = c.n
    rng = np.random.default_rng([c.seed, 101, attempt])
    roll = int(rng.integers(4))
    u = (np.arange(n, dtype="f") + 0.5) / n
    x, y = u[None, :], u[::-1, None]
    h = rng.uniform(0.33, 0.67)
    v = rng.uniform(0.29, 0.33)
    radius = rng.uniform(0.115, 0.15)
    phase = rng.uniform(0, 6)
    dx = noise(rng, n, 7) * 0.017
    dy = noise(rng, n, 9) * 0.013
    jitter = noise(rng, n, 24) * 0.004 + noise(rng, n, 90) * 0.0015
    coast = 0.186 + 0.026 * np.cos(10 * x + phase) + dy + jitter
    inland = y - coast
    # Drowned basin behind a pair of rocky shoulders. Distort its outline
    # separately from the deep, gently curving approach.
    rx = (x - h + dx * 0.6 + jitter) / radius
    ry = (y - v + dy * 0.45 + jitter) / 0.082
    bowl = (
        rx * rx + ry * ry - 1 + 0.10 * noise(rng, n, 16) + 0.04 * noise(rng, n, 45)
    ) * 0.044
    # Taper the inner basin to keep the entrance narrower than the basin.
    bowl = np.maximum(bowl, (0.223 - y) * 0.65)
    throat = h + rng.uniform(-0.05, 0.05)
    axis = (
        throat
        + (h - throat) * np.clip((y - 0.15) / 0.13, 0, 1)
        + 0.009 * np.sin(y * 26 + phase)
    )
    channel = np.maximum(
        np.abs(x - axis) - rng.uniform(0.029, 0.042) + 0.35 * jitter, y - v
    )
    inland = np.maximum(
        inland, np.minimum(y - 0.194 + dy * 0.7 + jitter, 0.135 - np.abs(x - h) + dx)
    )
    sdf = np.minimum(inland, np.minimum(bowl, channel))
    # Connected mountain spine with descending side chains. Warped creases
    # produce independent valleys rather than prescribing a river path.
    X = x + dx * 1.6
    Y = y + dy * 1.7
    ridge = 0.83 + 0.11 * np.sin(X * 6 + phase)
    relief = np.exp(-(((Y - ridge) / 0.17) ** 2)) * (
        0.55 + 0.15 * np.cos(X * 18 + phase)
    )
    for _ in range(8):
        a = rng.uniform(0, 1)
        b = 0.83 + 0.11 * np.sin(a * 6 + phase)
        length = rng.uniform(0.20, 0.49)
        t = np.clip((b - Y) / length, 0, 1)
        lateral = X - a - t * rng.uniform(-0.23, 0.23)
        relief += (
            rng.uniform(0.28, 0.6)
            * np.exp(
                -((lateral / rng.uniform(0.037, 0.082)) ** 2)
                - ((Y - b + t * length) / 0.08) ** 2
            )
            * (1 - 0.87 * t)
        )
    texture = np.zeros((n, n), "f")
    for k in (8, 16, 32, 64, 128, 256, 512):
        octave = noise(rng, n, k)
        texture += (0.68 - np.abs(octave)) * (8 / k) ** 1.14
    ramp = np.clip((y - 0.29) / 0.56, 0, 1)
    mass = np.maximum(0.02, relief + 0.14 * texture) * ramp
    delta = x - h + 0.06 * np.sin(y * 9 + phase) + dx
    valley = 1 - 0.82 * np.exp(-((delta / 0.085) ** 2))
    mass *= valley
    uplands = np.maximum(0, mass) * (0.55 + 0.45 * np.clip(inland * 4, 0, 1))
    bench = (
        42 * np.maximum(0, inland) + np.maximum(0, 6 + texture * 5) + 22 * ramp * valley
    )
    bench += 30 * np.exp(
        -(((np.abs(x - h) - 0.102) / 0.052) ** 2) - ((y - 0.21) / 0.047) ** 2
    )
    raw = (bench + uplands / max(0.01, uplands.max()) * c.mountain_height) * np.clip(
        sdf / 0.023, 0, 1
    )
    raw *= c.mountain_height / max(0.01, raw.max())
    depth = np.maximum(-inland * 610, np.maximum(-bowl * 670, -channel * 840))
    # Only marine depressions have negative depth in the sea model.
    z = np.where(sdf < 0, -np.minimum(depth, c.ocean_depth), raw).astype("f")
    ocean, _ = nd.label(z < 0)
    ocean = ocean == ocean[-1, n // 2]
    # Inland depressions belong to freshwater hydrology.
    harbor = ocean & (y > 0.231) & (np.abs(x - h) < 0.20)
    entrance = ocean & (np.abs(y - 0.231) < 0.005) & (np.abs(x - throat) < 0.085)
    masks = {
        "original": z,
        "ocean": ocean,
        "harbor": harbor,
        "entrance": entrance,
        "headland": (~ocean) & (y < 0.29) & (np.abs(x - h) < 0.18) & (y > 0.12),
    }
    return {k: np.ascontiguousarray(np.rot90(a, roll)) for k, a in masks.items()}, roll


def erode(z, sea, step):
    # Bounded stream-power incision; large then small talus relaxation.
    surface = z.copy()
    for radius in (24, 9):
        _, _, area, *rest = route(surface, sea)
        del rest
        slope = np.hypot(*np.gradient(surface, step))
        power = (area * (step**2 / 1e6)) ** 0.43 * np.minimum(0.6, slope)
        incision = nd.gaussian_filter(np.minimum(6, power * 42), max(0.7, 9 / step))
        smooth = nd.gaussian_filter(surface, radius / step)
        moved = surface + 0.16 * np.clip(smooth - surface, -10, 10) - incision
        surface = np.where(sea, z, np.maximum(np.minimum(z, 0.1), moved)).astype("f")
    # Long-term sediment deposition fills shallow or very large closed bowls.
    # Keep smaller, deep lakes. A shallow irregular alluvial plain replaces
    # inland depressions that would otherwise flood whole valleys.
    filled = route(surface, sea)[0]
    hollows = (filled - surface > 0.3) & ~sea
    lab, _ = nd.label(hollows)
    areas = np.bincount(lab.ravel()) * step**2
    deep = np.bincount(lab.ravel(), weights=(filled - surface > 2).ravel())
    retain = (areas <= 1.35e6) & (areas >= 6e4) & (deep * step**2 > 1e4)
    retain[0] = False
    fill = np.where(retain[lab] | sea, 0, filled - surface)
    # Small relief on deposited sediment breaks up long D8 diagonals.
    micro = noise(np.random.default_rng(144), len(z), 94)
    alluvium = surface + fill + np.minimum(fill, 1) * (0.20 + 0.07 * micro)
    return np.where(sea, z, np.maximum(0.01, alluvium)).astype("f")
