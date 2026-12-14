"""Cartographic plates. The analytical arrays remain authoritative."""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

INK = "#112832"
WHITE = "#f1f2e9"
MUTED = "#a4c5c8"
GOLD = "#ffc779"


def font(size, bold=False):
    try:
        return ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
    except OSError:
        return ImageFont.load_default(size=size)


def rgb(c):
    return np.array(list(bytes.fromhex(c.strip("#"))), "B")


def ramp(field, stops, colors):
    return np.stack(
        [
            np.interp(field, stops, ch).astype("B")
            for ch in np.array([rgb(c) for c in colors]).T
        ],
        axis=2,
    )


def field(a, key, n):
    f = a[key]
    if len(f) == n:
        return f
    return nd.zoom(f, n / len(f), order=0 if f.dtype.kind in "biu" else 1)


def outline(img, mask, color):
    img[mask & ~nd.binary_erosion(mask)] = rgb(color)


def paint(g, mode, n=1180):
    a = g.layers

    def at(k):
        return field(a, k, n)

    z = at("elevation")
    sea = at("ocean")
    lake = at("lake")
    step = g.config.size_m / n
    dy, dx = np.gradient(nd.gaussian_filter(z, 0.8), step)
    shade = np.clip(0.97 + 1.07 * (dx + dy), 0.46, 1.34)
    land = ramp(
        z,
        [0, 8, 38, 100, 210, 370, 520, 650],
        [
            "e5d9ac",
            "aec599",
            "7faa87",
            "518477",
            "386569",
            "887c69",
            "c1ae90",
            "f7f4e7",
        ],
    )
    marine = ramp(
        z, [-120, -65, -25, -12, 0], ["0a213a", "12436a", "197198", "369da9", "84d0c1"]
    )
    if mode in (
        "wet",
        "dry",
        "solar",
        "cooling",
        "rainfall",
        "moisture",
        "flood",
        "accessibility",
        "bottlenecks",
    ):
        key = mode + "_speed" if mode in ("wet", "dry") else mode
        f = at(key)
        if mode == "bottlenecks":
            f = np.sqrt(f)
        lo, hi = np.percentile(f[~sea], [1, 99.7])
        land = ramp(
            f,
            np.linspace(lo, max(hi, lo + 0.0001), 5),
            ["21384d", "235a6b", "419588", "e3c578", "ff8450"],
        )
        shade = 0.68 + 0.32 * shade
        marine[:] = rgb("132e43")
    elif mode == "vegetation":
        land = np.array(
            [
                rgb(c)
                for c in [
                    "286981",
                    "95b087",
                    "285963",
                    "50999a",
                    "318065",
                    "406650",
                    "264439",
                    "a4ae78",
                    "b09e8a",
                ]
            ]
        )[at("vegetation")]
    elif mode == "drainage":
        rng = np.random.default_rng(93)
        basin = at("watershed")
        palette = rng.choice(
            [
                "536e7f",
                "3b5f71",
                "3d706b",
                "486688",
                "536781",
                "4a847a",
                "737b7e",
                "6a887e",
            ],
            size=256,
        )
        land = np.array([rgb(c) for c in palette])[basin % 256]
        shade = 0.55 + 0.45 * shade
        marine[:] = rgb("132e43")
    elif mode in ("harbor", "exposure", "navigation"):
        land = ramp(z, [0, 100, 600], ["9dafa1", "597674", "3f525c"])
        if mode == "navigation":
            marine[:] = rgb("22435d")
            marine[at("navigable")] = rgb("38afae")
        if mode == "exposure":
            marine = ramp(
                at("exposure"),
                [0, 0.4, 0.75, 1],
                ["2d9887", "76c8bf", "dda969", "d9664a"],
            )
        if mode == "harbor":
            depth = np.floor(z / 10)
            marine[1:][np.diff(depth, axis=0) != 0] = (
                marine[1:][np.diff(depth, axis=0) != 0] * 0.75
            ).astype("B")
            outline(marine, at("harbor"), "fce6ad")
            marine[at("entrance")] = rgb("ff994f")
    img = np.clip(land * shade[:, :, None], 0, 255).astype("B")
    if mode in ("terrain", "detail"):
        contour = np.floor(z / (10 if mode == "detail" else 40))
        marks = nd.maximum_filter(contour, 2) != nd.minimum_filter(contour, 2)
        img[marks] = (img[marks] * 0.82).astype("B")
    img[sea] = marine[sea]
    img[lake] = rgb("408fb1")
    img[at("river")] = rgb("82e3ff" if mode == "drainage" else "2684ac")
    outline(img, sea, "99dacc")
    tile = Image.fromarray(img)
    pen = ImageDraw.Draw(tile)
    if mode in ("terrain", "drainage", "detail"):
        from .hydrology import reaches

        paths = (
            g.detail_reaches
            if hasattr(g, "detail_reaches")
            else reaches(a, g.config.n, g.config.resolution_m)
        )
        for ids, pts in paths:
            coords = (pts - g.origin) / step
            coords[:, 1] = n - coords[:, 1]
            order = (
                int(a["stream_order"].flat[ids[0]])
                if not hasattr(g, "detail_reaches")
                else 1
            )
            if mode != "drainage" and n < 600 and order < 2:
                continue
            pen.line(
                list(map(tuple, coords)),
                fill=("#b3f4fa" if order >= 3 else "#69c6de")
                if mode == "drainage"
                else "#267ca2",
                width=max(1, order - 1) if mode == "drainage" else 1,
            )
    if mode in ("wet", "dry"):
        u, v = at(mode + "_east"), at(mode + "_north")
        spacing = max(26, n // 19)
        for i in range(spacing // 2, n, spacing):
            for j in range(spacing // 2, n, spacing):
                t = math.atan2(-v[i, j], u[i, j])
                r = spacing * 0.32
                x, y = j + r * math.cos(t), i + r * math.sin(t)
                pen.line([(j - r * math.cos(t), i - r * math.sin(t)), (x, y)], WHITE, 2)
                pen.polygon(
                    [(x, y)]
                    + [
                        (x - r * 0.55 * math.cos(t + k), y - r * 0.55 * math.sin(t + k))
                        for k in (-0.5, 0.5)
                    ],
                    WHITE,
                )
    return tile


def plate(g, dest, index, title, mode, insets, legend, caption):
    out = Image.new("RGB", (1800, 1460), INK)
    ink = ImageDraw.Draw(out)

    def text(x, y, value, size=24, color=WHITE, bold=False):
        ink.text((x, y), value, font=font(size, bold), fill=color, anchor="lt")

    text(
        52,
        38,
        f"GEOGRAPHY    /    {index:02d}     +     SEED {g.config.seed}",
        20,
        GOLD,
        True,
    )
    text(52, 81, title, 48, WHITE, True)
    text(
        1310,
        94,
        f"{g.config.size_m / 1000:.3f} km    /    {g.config.resolution_m:g} m samples",
        24,
        MUTED,
    )
    out.paste(paint(g, mode), (52, 172))
    for j, (key, heading) in enumerate(insets):
        y = 172 + j * 480
        text(1310, y, heading, 24, WHITE, True)
        if isinstance(key, Image.Image):
            img = key
        else:
            img = paint(g, key, 415)
        out.paste(img, (1310, y + 42))
    for j, (col, desc) in enumerate(legend):
        y = 1142 + j * 43
        ink.rectangle((1310, y, 1330, y + 20), fill="#" + col)
        text(1347, y, desc, 21, MUTED)
    text(52, 1392, caption, 21, MUTED)
    text(1580, 1392, "NORTH   ↑", 20, GOLD, True)
    out.save(Path(dest) / f"{index:02d}_{mode}.png")


def reports(region, detail, dest):
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    s = region.stats
    plate(
        region,
        dest,
        1,
        "Coastal relief",
        "terrain",
        [("vegetation", "Potential vegetation"), ("moisture", "Moisture index")],
        [
            ("e5d9ac", "Coastal plain"),
            ("518477", "Foothills"),
            ("c1ae90", "Mountain ridges"),
            ("369da9", "Shallow sea"),
            ("12436a", "Deep water"),
        ],
        f"40 m contours     /     Summit {s['summit_m']:.0f} m     /     Ocean {s['sea_fraction']:.1%} of region",
    )
    plate(
        region,
        dest,
        2,
        "River basins and drainage",
        "drainage",
        [("flood", "Flood susceptibility"), ("rainfall", "Rainfall potential")],
        [
            ("b3f4fa", "Higher-order rivers"),
            ("69c6de", "Tributaries"),
            ("408fb1", "Inland lakes"),
            ("ff8450", "High index on inset maps"),
            ("21384d", "Low index on inset maps"),
        ],
        f"Colors distinguish coastal catchments     /     Largest basin {s['largest_catchment_km2']:.1f} km²     /     Maximum Strahler order {s['highest_order']}",
    )
    plate(
        region,
        dest,
        3,
        "Harbor and sea floor",
        "harbor",
        [("navigation", "Deep-water access"), ("exposure", "Open-water exposure")],
        [
            ("fce6ad", "Harbor perimeter"),
            ("ff994f", "Entrance transect"),
            ("38afae", "Connected depth ≥ 15 m"),
            ("2d9887", "Sheltered water"),
            ("d9664a", "Open water"),
        ],
        f"10 m depth intervals     /     Harbor {s['harbor_km2']:.2f} km²     /     Entrance {s['entrance_m']:.0f} m wide",
    )
    scale = [
        ("21384d", "Low"),
        ("235a6b", "Moderately low"),
        ("419588", "Middle"),
        ("e3c578", "Moderately high"),
        ("ff8450", "High"),
    ]
    plate(
        region,
        dest,
        4,
        "Seasonal airflow",
        "wet",
        [("dry", "Dry season wind"), ("solar", "Solar exposure")],
        scale,
        "Wet season wind     /     Arrows point downwind     /     Each map uses its own relative scale",
    )
    plate(
        region,
        dest,
        5,
        "Movement across terrain",
        "bottlenecks",
        [("accessibility", "Accessibility"), ("terrain", "Underlying terrain")],
        scale,
        "Mean current from 32 sampled pairs on a 192 m grid     /     High values indicate potential bottlenecks",
    )
    locator = paint(region, "terrain", 415)
    factor = 415 / region.config.size_m
    x, y = detail.origin
    w = detail.config.size_m
    ImageDraw.Draw(locator).rectangle(
        (x * factor, 415 - (y + w) * factor, (x + w) * factor, 415 - y * factor),
        outline=GOLD,
        width=4,
    )
    section = Image.new("RGB", (415, 415), "#203d48")
    pen = ImageDraw.Draw(section)
    z = detail.layers["elevation"]
    for j, f in enumerate([0.25, 0.5, 0.75]):
        values = z[int(len(z) * f)]
        base = 122 + 134 * j
        profile_y = base - 75 * (values - values.min()) / max(1, np.ptp(values))
        p = list(zip(np.linspace(0, 414, len(values)), profile_y))
        pen.polygon([(0, base), *p, (414, base)], "#447e77")
        pen.line(p, GOLD, 2)
        pen.text(
            (12, base - 111),
            f"{f:.0%}   /   {values.min():.0f} to {values.max():.0f} m",
            font=font(18),
            fill=WHITE,
        )
    plate(
        detail,
        dest,
        6,
        "Harbor hinterland",
        "detail",
        [(locator, "Location in region"), (section, "West to east sections")],
        [
            ("ffc779", "Profile at each section"),
            ("447e77", "Terrain beneath profile"),
            ("2684ac", "Rivers"),
            ("408fb1", "Lakes"),
        ],
        f"10 m contours     /     Southwest origin {x:.0f} m E, {y:.0f} m N     /     Sections measured from the north edge",
    )


def comparison(worlds, dest):
    sheet = Image.new("RGB", (1670, 1810), INK)
    d = ImageDraw.Draw(sheet)
    d.text((40, 25), "Coastlines   /   Seed study", font=font(46, True), fill=WHITE)
    for i, w in enumerate(worlds):
        x, y = 40 + i % 2 * 808, 112 + i // 2 * 843
        d.text(
            (x, y),
            f"SEED {w.config.seed}     /     {w.stats['harbor_km2']:.2f} km² harbor",
            font=font(22, True),
            fill=GOLD,
        )
        sheet.paste(paint(w, "terrain", 775), (x, y + 40))
    sheet.save(Path(dest) / "07_comparison.png")
