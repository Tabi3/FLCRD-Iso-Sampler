"""Geographical tests and screening indicators, in metres and degrees."""

import numpy as np
from scipy import ndimage as nd

from .hydrology import drain
from .landforms import coast, erode


def shift(a, i, j):
    rows = np.clip(np.arange(len(a)) - i, 0, len(a) - 1)
    cols = np.clip(np.arange(len(a)) - j, 0, len(a) - 1)
    return a[np.ix_(rows, cols)]


def connected(mask, seed):
    labels, _ = nd.label(mask)
    ids = np.unique(labels[seed])
    return np.isin(labels, ids[ids > 0])


def generate_relief(c):
    problems = []
    for attempt in range(c.attempts):
        a, rotation = coast(c, attempt)
        sea, z, h = a["ocean"], a["original"], a["harbor"]
        n = len(z)
        r = c.resolution_m
        deep = z <= -15
        sea_edge = np.zeros_like(sea)
        sea_edge[-1] = True
        edge = np.rot90(sea_edge, rotation)
        nav = connected(deep & sea, edge)
        width = a["entrance"].sum() * r * r / (0.01 * c.size_m)
        if not (
            0.15 <= sea.mean() <= 0.35
            and 0.013 <= h.mean() <= 0.053
            and (h & nav).sum() > 0.22 * h.sum()
            and (nav & a["entrance"]).any()
            and 0.032 * c.size_m <= width <= 0.123 * c.size_m
        ):
            problems.append("sea area, inlet width or depth")
            continue
        # Directional fetch to first landfall along 16 rays.
        stride = max(1, n // 384)
        ocean = sea[::stride, ::stride]
        exposure = np.zeros(ocean.shape, "f")
        for theta in np.arange(16) * np.pi / 8:
            clear = ocean.copy()
            for d in np.arange(1, 41) * len(ocean) * 0.005:
                clear &= shift(
                    ocean, round(d * np.sin(theta)), round(d * np.cos(theta))
                )
                exposure += clear / 640
        fetch = resize(exposure, n)
        if fetch[h].mean() > 0.72:
            problems.append("exposed harbor")
            continue
        terrain = erode(z, sea, r)
        a.update(
            elevation=terrain,
            navigable=nav,
            exposure=fetch * sea,
            bathymetry=np.maximum(-z, 0) * sea,
            shallow=sea & ~deep,
            deep=sea & deep,
            shoreline=nd.binary_dilation(sea) & ~sea,
            tidal=np.abs(z) < 1.5,
        )
        islands, _ = nd.label(~sea)
        mainland = np.argmax(np.bincount(islands.ravel())[1:]) + 1
        a["island"] = (islands != mainland) & ~sea
        a["preserve"] = h | a["entrance"] | a["headland"] | a["island"]
        a["preserve"] |= nd.binary_dilation(h, iterations=max(1, round(75 / r))) & ~sea
        return a, {
            "attempt": attempt,
            "rotation": rotation,
            "entrance_m": float(width),
            "sea_fraction": float(sea.mean()),
            "harbor_km2": float(h.sum() * r * r / 1e6),
            "harbor_exposure": float(fetch[h].mean()),
        }
    raise ValueError(f"No admissible harbor in {c.attempts} attempts: {problems}")


def resize(a, n):
    if len(a) == n:
        return a
    return nd.zoom(a, n / len(a), order=1)


def climate(a, c):
    z = a["elevation"]
    n = len(z)
    r = c.resolution_m
    south, east = np.gradient(z, r)
    a["slope"] = np.degrees(np.arctan(np.hypot(south, east)))
    a["aspect"] = np.degrees(np.arctan2(-east, south)) % 360
    a["curvature"] = nd.laplace(z) / r**2
    # Horizon and wind shelter at approximately 24 m spacing.
    m = min(n, 512)
    H = resize(z, m)
    dx = c.size_m / m
    sea = resize(a["ocean"].astype("f"), m)
    sy, sx = np.gradient(H, dx)
    ridge = H - nd.gaussian_filter(H, 180 / dx)
    a["relief"] = resize(ridge, n)

    def horizon(x, y):
        angle = np.zeros_like(H)
        for j in (1, 2, 4, 7, 12, 20, 32, 50, 80, 128):
            up = shift(H, round(j * y), -round(j * x))
            angle = np.maximum(angle, (up - H) / (dx * j))
        return angle

    # Wind direction is a bearing FROM north. Vectors point downwind.
    strengths = []
    axes = []
    rainfall = np.zeros_like(H)
    sea_y, sea_x = np.gradient(nd.gaussian_filter(sea, 500 / dx))
    for i, name in enumerate(("wet", "dry")):
        theta = np.radians(c.wind_direction + 180 * i * c.seasonal_wind_reversal)
        u, v = float(np.sin(theta)), float(np.cos(theta))
        shadow = horizon(u, v)
        shelter = np.clip(shadow * 1.8, 0, 0.9)
        lift = np.clip(sx * u - sy * v, -0.5, 0.5)
        speed = np.clip(
            (5.6 - i * 1.4)
            * (1 - shelter)
            * np.clip(1 + ridge / 100, 0.55, 1.5)
            * (1 - 0.18 * np.minimum(1, np.hypot(sx, sy) * 3) + 0.14 * sea),
            0.25,
            11,
        )
        # Project some flow along contours and add daytime onshore breeze.
        fraction = lift / (0.04 + sx * sx + sy * sy)
        vx = speed * (-u + 0.62 * sx * fraction) - sea_x * 55
        vy = speed * (-v - 0.62 * sy * fraction) + sea_y * 55
        magnitude = np.hypot(vx, vy)
        for k, field in [
            ("east", vx),
            ("north", vy),
            ("speed", magnitude),
            ("shelter", shelter),
        ]:
            a[f"{name}_{k}"] = resize(field.astype("f"), n)
        axes.append((vx + 1j * vy) ** 2 / np.maximum(0.01, magnitude))
        strengths.append(magnitude)
        rainfall += (0.75 if i == 0 else 0.25) * np.clip(
            1 - 1.1 * lift - 0.45 * shelter + 0.0006 * H, 0.32, 2
        )
    resultant = sum(axes)
    a["wind_axis"] = (
        np.round(resize(np.angle(resultant) / 2 * 180 / np.pi, n) / 15) * 15 % 180
    ).astype("B")
    a["wind_confidence"] = resize(
        np.abs(resultant) / np.maximum(0.01, sum(strengths)), n
    )
    a["ventilation"] = resize(np.clip(sum(strengths) / 12, 0, 1), n)
    a["rainfall"] = resize(rainfall * c.rainfall_mm, n)
    lat = np.radians(c.latitude)
    am, pm = np.zeros_like(H), np.zeros_like(H)
    shade = np.zeros_like(H)
    count = 0
    for decl in np.radians([-23.44, 0, 0, 23.44]):
        for hour in np.radians([-75, -45, -15, 15, 45, 75]):
            x = -np.cos(decl) * np.sin(hour)
            y = np.cos(lat) * np.sin(decl) - np.sin(lat) * np.cos(decl) * np.cos(hour)
            zsun = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(
                hour
            )
            if zsun <= 0:
                continue
            length = max(1e-6, np.hypot(x, y))
            blocked = horizon(x / length, y / length) > zsun / length
            shade += blocked
            count += 1
            target = am if hour < 0 else pm
            target += (
                np.maximum(0, zsun - sx * x + sy * y)
                / np.sqrt(1 + sx * sx + sy * sy)
                * (~blocked)
            )
    for key, val in [
        ("morning", am / 12),
        ("afternoon", pm / 12),
        ("solar", (am + pm) / 24),
        ("shadow", shade / max(1, count)),
    ]:
        a[key] = resize(val, n)
    a["cooling"] = 0.6 * a["ventilation"] + 0.4 * (1 - a["solar"])


def classify(a, c):
    z = a["elevation"]
    slope = a["slope"]
    sea = a["ocean"]
    wet = sea | a["river"] | a["lake"]
    r = c.resolution_m
    shore = nd.distance_transform_edt(~sea).astype("f") * r
    a["estuary"] = a["river"] & (shore < 300)
    distance, idx = nd.distance_transform_edt(~wet, return_indices=True)
    height = np.maximum(0, z - a["conditioned"][tuple(idx)])
    proximity = np.exp(-distance.astype("f") * r / 180)
    a["flood"] = np.exp(-height / 4) * proximity * (~sea)
    a["moisture"] = np.clip(
        a["rainfall"] / 4500 + 0.42 * proximity - 0.01 * slope + 0.24 * a["flood"], 0, 1
    )
    a["wetland"] = (a["moisture"] > 0.83) & (slope < 4) & ~wet
    a["erosion_risk"] = np.clip(slope / 42 * a["rainfall"] / 2100, 0, 1)
    a["canal_suitability"] = (~wet & ~a["preserve"]) * np.exp(-slope / 6 - height / 25)
    a["vegetation"] = np.select(
        [
            wet,
            a["wetland"] & (shore < 100),
            a["wetland"],
            slope > 37,
            shore < 100,
            distance * r < 90,
            z > 250,
            a["moisture"] + c.vegetation_bias > 0.43,
        ],
        [0, 2, 3, 8, 1, 4, 6, 5],
        default=7,
    ).astype("B")
    a["ridge"] = (a["relief"] > 12) & ~sea
    a["valley"] = (a["relief"] < -7) & ~sea
    a["pass"] = (
        (z > 90)
        & (slope < 10)
        & (np.abs(a["relief"]) < 6)
        & (nd.maximum_filter(z, 41) - z > 18)
    )
    a["landform"] = np.select(
        [
            a["harbor"],
            sea,
            a["headland"],
            a["lake"],
            slope > 48,
            slope > 32,
            a["pass"],
            a["ridge"],
            a["valley"],
            a["flood"] > 0.45,
            (z > 80) & (slope < 5),
            z > 40,
        ],
        [9, 0, 10, 8, 11, 6, 7, 5, 2, 3, 4, 12],
        default=1,
    ).astype("B")


def physical(c):
    a, stats = generate_relief(c)
    climate(a, c)
    a.update(
        drain(a["elevation"], a["ocean"], a["rainfall"], c.resolution_m, c.stream_area)
    )
    classify(a, c)
    return a, stats
