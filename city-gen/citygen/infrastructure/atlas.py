"""North-up maps and longitudinal sections for the infrastructure design."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from citygen.geography.atlas import font, ramp, rgb

from .canals import overlay
from .profiles import runs

INK = "#102732"
WHITE = "#f6f4e9"
GOLD = "#ffd480"
GRAY = "#a5c6cc"
MODES = {
    "rail": "f98064",
    "metro": "ffc857",
    "tram": "72ebc8",
    "active": "cae69f",
    "highway": "d3adff",
}
KINDS = ["e7dbaf", "ff9845", "cb9bff", "58ecff"]
LABELS = ["Surface", "Viaduct", "Tunnel", "Water span"]


def label(d, x, y, s, size=20, color=WHITE, bold=False):
    d.text((x, y), s, font=font(size, bold), fill=color)


def background(m, kind, w, origin, span):
    g = m.plan.geography

    def at(v):
        u = (np.arange(w) + 0.5) * span / w
        step = g.config.size_m / len(v)
        return v[
            np.ix_(
                ((g.config.size_m - origin[1] - u[::-1]) / step).astype(int),
                ((origin[0] + u) / step).astype(int),
            )
        ]

    z = at(m.layers["elevation"])
    dy, dx = np.gradient(nd.gaussian_filter(z, 1.4), span / w)
    shade = np.clip(0.98 + 1.35 * (dx + dy), 0.4, 1.36)
    terrain = ramp(
        z, [0, 100, 250, 440, 650], ["668475", "467067", "435e57", "717768", "b3a994"]
    )
    urban = at(m.plan.layers["urban"])
    terrain[urban] = ramp(
        at(m.plan.layers["intensity"]), [0, 0.6, 1], ["89988c", "adad92", "e0c384"]
    )[urban]
    if kind == "earthworks":
        change = at(m.layers["fill"]) - at(m.layers["cut"])
        terrain = ramp(
            change,
            [-7, -1, 0, 1, 7],
            ["9d492e", "ff9866", "374f53", "5bcfce", "1d77a6"],
        )
    if kind == "water":
        terrain = (terrain * 0.62).astype("B")
        terrain[at(m.plan.layers["protected"])] = rgb("406e55")
    sea = at(g.layers["ocean"])
    terrain[sea] = ramp(z, [-110, -10, 0], ["0e2e45", "1f5276", "397e9f"])[sea]
    for key in ("lake", "river"):
        if kind == "water":
            terrain[at(g.layers[key])] = rgb("dcbd76")
        terrain[at(m.layers[key])] = rgb("56b6d6" if kind == "water" else "34759a")
    if kind == "water":
        terrain[at(m.layers["new_water"])] = rgb("7affde")
    return Image.fromarray(np.clip(terrain * shade[:, :, None], 0, 255).astype("uint8"))


def map_view(m, kind, w, origin, span):
    image = background(m, kind, w, origin, span)
    d = ImageDraw.Draw(image)

    def pixel(p):
        x, y = np.round((np.asarray(p)[:, :2] - origin) * w / span).astype(int).T
        return list(zip(x.tolist(), (w - y).tolist()))

    for r in sorted(m.sections, key=lambda r: r["mode"] == "rail"):
        pts = pixel(r["points"])
        width = {"highway": 7, "metro": 6, "rail": 6, "tram": 4, "active": 3}[r["mode"]]
        width = max(2, round(width * w / 1050))
        if kind in ("water", "earthworks"):
            d.line(pts, fill="#152f3e", width=1)
            continue
        d.line(pts, fill=INK, width=width + 3, joint="curve")
        if kind == "structures":
            for k, col in enumerate(KINDS):
                for i, j in runs(r["structure"][:-1] == k):
                    d.line(pts[i : j + 1], fill="#" + col, width=width)
        else:
            d.line(pts, fill="#" + MODES[r["mode"]], width=width, joint="curve")
    if kind == "water":
        groups, count = nd.label(m.layers["culvert_review"], np.ones((3, 3), bool))
        if count:
            coords = nd.center_of_mass(
                m.layers["culvert_review"], groups, range(1, count + 1)
            )
            for x, y in pixel(
                [
                    ((j + 0.5) * m.step, (len(groups) - i - 0.5) * m.step)
                    for i, j in coords
                ]
            ):
                d.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#ff8958", outline=INK)
    if kind in ("network", "detail"):
        for key in m.stations:
            x, y = pixel([m.graph.nodes[key]["xyz"]])[0]
            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=WHITE, outline=INK, width=2)
        for node in m.plan.nodes:
            name = {
                "core": "CENTRAL",
                "port": "PORT",
                "rail_gate": "REGIONAL RAIL",
                "ferry": "FERRY SITE",
            }.get(node["kind"])
            if name is None:
                continue
            x, y = pixel([[node["x"], node["y"]]])[0]
            if not (0 <= x < w and 0 <= y < w):
                continue
            d.text(
                (max(8, min(w - 155, x + 11)), max(6, min(w - 26, y - 22))),
                name,
                font=font(16, True),
                fill=WHITE,
                stroke_width=3,
                stroke_fill=INK,
            )
    for r in m.piers:
        d.line(pixel(r["points"]), fill=WHITE, width=4)
    u = (np.arange(w) + 0.5) * span / w
    n = len(m.layers["canal"])
    idx = np.ix_(
        ((n * m.step - origin[1] - u[::-1]) / m.step).astype(int),
        ((origin[0] + u) / m.step).astype(int),
    )
    return overlay(image, m.layers, idx)


def profiles(m, dest):
    sheet = Image.new("RGB", (1580, 1270), INK)
    d = ImageDraw.Draw(sheet)
    label(d, 50, 28, "05    /    LONGITUDINAL SECTIONS", 20, GOLD, True)
    label(d, 48, 66, "Following the terrain", 45, WHITE, True)
    label(d, 948, 84, "Ground before corridor work   /   Alignment in color", 20, GRAY)
    for j, mode in enumerate(("highway", "rail", "metro", "tram")):
        lines = [(i, r) for i, r in enumerate(m.sections) if r["mode"] == mode]
        if not lines:
            continue
        i, r = max(lines, key=lambda t: t[1]["length"][-1])
        s = r["length"]
        h = r["height"]
        z = r["ground"]
        lo = np.floor(min(h.min(), z.min()) / 10) * 10 - 10
        hi = np.ceil(max(h.max(), z.max()) / 10) * 10 + 10
        y = 158 + j * 268
        col = "#" + MODES[mode]
        label(d, 48, y, f"{mode.upper()}   /   SECTION {i:02}", 22, col, True)
        label(
            d,
            600,
            y,
            f"{s[-1] / 1000:.2f} km     •     Peak grade {abs(np.diff(h) / np.diff(s)).max():.1%}",
            19,
            GRAY,
        )
        x = 126 + 1395 * s / s[-1]

        def level(v, y=y, lo=lo, hi=hi):
            return y + 224 - (v - lo) * 169 / (hi - lo)

        for v in np.linspace(lo, hi, 3):
            d.line((125, level(v), 1521, level(v)), fill="#36515e")
            label(d, 44, level(v) - 11, f"{v:.0f} m", 16, GRAY)
        ground = list(zip(x, level(z)))
        d.polygon([(126, y + 224), *ground, (1521, y + 224)], fill="#39595a")
        d.line(ground, fill="#98b5a3", width=2)
        d.line(list(zip(x, level(h))), fill=col, width=4)
        for q in np.linspace(0, 1, 5):
            label(d, 110 + q * 1395, y + 228, f"{q * s[-1] / 1000:.1f}", 15, GRAY)
    label(
        d,
        48,
        1235,
        "Horizontal distance in km from the section start. Heights use independent vertical scales and mean sea level.",
        17,
        GRAY,
    )
    sheet.save(dest / "05_profiles.png")


def reports(m, path):
    dest = Path(path)
    dest.mkdir(exist_ok=True, parents=True)
    stats = m.stats
    full = m.plan.geography.config.size_m
    colors = list(MODES.values()) + ["ffffff"]
    names = [
        "Regional and freight rail",
        "Metro",
        "Tram",
        "Walking and cycling",
        "Highway",
        "Station candidate",
    ]
    for i, (kind, title, palette, legend) in enumerate(
        [
            ("network", "Regional infrastructure", colors, names),
            ("structures", "Above and below ground", KINDS, LABELS),
            (
                "earthworks",
                "Cut and fill",
                ["ff9866", "374f53", "5bcfce"],
                ["Excavation", "Unchanged ground", "Fill"],
            ),
            (
                "water",
                "Drainage after grading",
                ["56b6d6", "7affde", "dcbd76", "31a5cc", "ff8958", "406e55"],
                [
                    "River or lake",
                    "New surface water",
                    "Former surface water",
                    "Excavated canal",
                    "Culvert review",
                    "Protected land",
                ],
            ),
            ("detail", "Harbor approach", colors, names),
        ],
        1,
    ):
        if kind == "detail":
            i = 6
        origin, span = (m.plan.origin, full / 4) if kind == "detail" else ((0, 0), full)
        sheet = Image.new("RGB", (1560, 1280), INK)
        d = ImageDraw.Draw(sheet)
        label(
            d,
            44,
            23,
            f"INFRASTRUCTURE    /    {i:02}      •      SEED {m.plan.geography.config.seed}",
            18,
            GOLD,
            True,
        )
        label(d, 41, 54, title, 46, WHITE, True)
        sheet.paste(map_view(m, kind, 1072, origin, span), (44, 135))
        x = 1155
        label(d, x, 70, "STAGE   03     /     NORTH   ↑", 20, GRAY, True)
        label(d, x, 141, "MAP KEY", 17, GOLD, True)
        for j, (col, name) in enumerate(zip(palette, legend)):
            y = 191 + j * 43
            d.rectangle((x, y, x + 21, y + 19), fill="#" + col)
            label(d, x + 37, y - 4, name, 19)
        label(d, x, 492, "REGIONAL TOTALS", 17, GOLD, True)
        if kind in ("water", "earthworks"):
            rows = [
                ("Cut", f"{stats['cut_m3'] / 1e6:.2f} Mm³"),
                ("Fill", f"{stats['fill_m3'] / 1e6:.2f} Mm³"),
                ("Canals", str(stats["canals"])),
                ("Review sites", str(stats["culvert_sites"])),
            ]
        else:
            rows = [
                (k.title(), f"{v['length_m'] / 1000:.2f} km")
                for k, v in stats["by_mode"].items()
            ]
        for j, (key, value) in enumerate(rows):
            y = 537 + 43 * j
            label(d, x, y, key, 19, GRAY)
            label(d, x + 190, y, value, 20, WHITE, True)
        label(d, x, 831, "LOCATION", 17, GOLD, True)
        small = background(m, "network", 318, (0, 0), full)
        if kind == "detail":
            xx = origin[0] * 318 / full
            yy = 318 - (origin[1] + span) * 318 / full
            ImageDraw.Draw(small).rectangle(
                (xx, yy, xx + 79, yy + 79), outline=GOLD, width=3
            )
        sheet.paste(small, (x, 880))
        label(
            d,
            44,
            1227,
            f"{span / 1000:.3f} km square    /    {m.step:g} m terrain samples    /    Preliminary alignment study",
            19,
            GRAY,
        )
        width = 1072 * (2000 if span > 5000 else 500) / span
        d.rectangle((1116 - width, 1230, 1116, 1237), fill=WHITE)
        label(d, 1116 - width, 1240, "2 km" if span > 5000 else "500 m", 15)
        sheet.save(dest / f"{i:02}_{kind}.png")
    profiles(m, dest)
