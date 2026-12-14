"""North-up regional development atlas."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from citygen.geography.atlas import font, ramp, rgb

INK = "#102a34"
PAPER = "#f6f3e9"
MUTED = "#9bbabc"
GOLD = "#fac27b"
HEAT = ["264857", "28767a", "55b69c", "f6d581", "f07849"]
LAND = ["ddd9b8", "a4b994", "a28563", "586957", "235546", "296487"]
MODES = {
    "intercity": "ef8756",
    "metro": "ffcb63",
    "tram": "87ecd6",
    "active": "e2eccd",
    "highway": "e491ad",
    "freight": "c59af0",
}
STRATEGY = ["34525a", "bcd5b4", "f6d581", "ef955d", "d66e91", "a198f0", "ffffff"]
TITLES = [
    (
        "constraint",
        "Development constraints",
        "slope",
        "Slope",
        "flood",
        "Flood susceptibility",
    ),
    (
        "fit_residential",
        "Land suitability",
        "fit_business",
        "Business",
        "fit_logistics",
        "Logistics",
    ),
    (
        "centers",
        "Settlement hierarchy",
        "accessibility",
        "Terrain access",
        "capacity",
        "Development capacity",
    ),
    (
        "footprint",
        "Urban expansion",
        "intensity",
        "Development intensity",
        "served_land",
        "Connected land",
    ),
    (
        "population",
        "Residential activity",
        "employment",
        "Employment",
        "leisure",
        "Leisure",
    ),
    (
        "transit",
        "Strategic corridors",
        "transit_access",
        "Proximity to services",
        "highway_reserve",
        "Highway reservations",
    ),
    ("load", "Travel demand", "morning", "Morning trips", "goods", "Freight movements"),
    (
        "ecology",
        "Water and open space",
        "breeze",
        "Seasonal ventilation",
        "retention",
        "Water retention",
    ),
    ("strategy", "Terrain adaptation", "cut", "Depth of cut", "fill", "Depth of fill"),
    (
        "vertical",
        "Vertical development",
        "subsurface",
        "Underground potential",
        "intensity",
        "Development intensity",
    ),
    (
        "master",
        "Regional master plan",
        "population",
        "Residential activity",
        "load",
        "Trip concentration",
    ),
    (
        "detail",
        "Harbor hinterland",
        "locator",
        "Detail window",
        "fit_transport",
        "Transport suitability",
    ),
]


def render(plan, mode, width):
    a = plan.layers
    n = len(a["urban"])
    detail = mode == "detail"
    extent = n * 24
    x0, y0 = plan.origin if detail else (0, 0)
    span = extent / 4 if detail else extent

    # Sample a finer terrain background for the detail map.
    def sample(v):
        u = (np.arange(width) + 0.5) * span / width
        return v[
            np.ix_(
                ((extent - y0 - u[::-1]) * len(v) / extent).astype(int),
                ((x0 + u) * len(v) / extent).astype(int),
            )
        ]

    def layer(key):
        return sample(a[key])

    z = sample(plan.geography.layers["elevation"])
    dy, dx = np.gradient(nd.gaussian_filter(z, 1.3), span / width)
    shade = np.clip(0.99 + 0.78 * (dx + dy), 0.56, 1.2)
    sea = layer("ocean")
    terrain = ramp(
        z, [-120, 0, 80, 300, 600], ["153e54", "96ab93", "617e6c", "6b7969", "c1b292"]
    )
    water = ramp(z, [-100, -12, 0], ["143348", "225572", "327999"])
    urban = layer("urban")

    def paint(key, color):
        terrain[layer(key)] = rgb(color)

    if mode == "constraint":
        terrain = np.array([rgb(c) for c in LAND])[layer(mode)]
    elif mode == "strategy":
        terrain[urban] = np.array([rgb(c) for c in STRATEGY])[layer(mode)[urban]]
        paint("bridge", "ffffff")
    elif mode in ("highway_reserve", "goods", "morning"):
        terrain[:] = rgb("274753")
        v = nd.maximum_filter(layer(mode).astype("f"), 5)
        terrain[v > 0] = ramp(v, [0, max(0.00001, v.max())], ["89d4c1", "ffb365"])[
            v > 0
        ]
    elif mode == "ecology":
        terrain[urban] = rgb("b1b69a")
        for key, color in [
            ("protected", "20503d"),
            ("retention", "60a5be"),
            ("greenway", "88dd84"),
            ("park", "d4df6c"),
            ("ventilation_corridor", "ffe0a5"),
        ]:
            paint(key, color)
    elif mode in (
        "master",
        "detail",
        "centers",
        "footprint",
        "transit",
        "load",
        "locator",
    ):
        paint("protected", "316352")
        paint("greenway", "8fc988")
        paint("park", "c4df86")
        if mode == "footprint":
            paint("urban", "e9d99e")
            paint("central", "ed905d")
        else:
            colors = (
                ["e8e5c9", "eec178", "e3784e"]
                if mode not in ("transit", "load")
                else ["617779", "556c70", "334954"]
            )
            terrain[urban] = ramp(layer("intensity"), [0, 0.5, 1], colors)[urban]
        if mode in ("master", "detail"):
            paint("ventilation_corridor", "afdbba")
    else:
        f = layer(mode).astype(float)
        nonzero = f[f > 0]
        hi = np.percentile(nonzero, 99.5) if len(nonzero) else 1
        terrain = ramp(f / max(hi, 1e-9), [0, 0.25, 0.5, 0.75, 1], HEAT)
    terrain[sea] = water[sea]
    paint("lake", "356e8c")
    paint("river", "469cb6")
    img = Image.fromarray(np.clip(terrain * shade[:, :, None], 0, 255).astype("B"))
    draw = ImageDraw.Draw(img)

    def xy(x, y):
        return (round((x - x0) * width / span), round((y0 + span - y) * width / span))

    def path(cells):
        return [
            xy(i % (n // 2) * 48 + 24, extent - i // (n // 2) * 48 - 24) for i in cells
        ]

    if mode == "locator":
        x, y = plan.origin
        draw.rectangle(
            [xy(x, y + extent / 4), xy(x + extent / 4, y)], outline=GOLD, width=4
        )
    if mode in ("master", "detail", "ecology", "transit"):
        for canal in plan.canals:
            draw.line(
                [xy(x * 24 + 12, extent - y * 24 - 12) for y, x in canal],
                fill="#88ffff",
                width=5,
            )
    if mode in ("master", "detail", "transit", "load"):
        for lane in plan.approaches:
            draw.line(path(lane["cells"]), fill="#94d9ef", width=3)
        peak = max(r["load"] for r in plan.routes)
        for r in sorted(plan.routes, key=lambda r: r["load"]):
            pts = path(r["cells"])
            w = round(
                (
                    2 + 12 * r["load"] / peak
                    if mode == "load"
                    else 3 + (r["mode"] in ("intercity", "metro")) * 2
                )
                * width
                / 1024
            )
            color = (
                "#" + MODES[r["mode"]]
                if mode != "load"
                else ("#ff975e" if r["load"] > 0.5 * peak else "#ffe0a0")
            )
            draw.line(pts, fill=INK, width=max(2, w + 3), joint="curve")
            draw.line(pts, fill=color, width=max(1, w), joint="curve")
    if mode in ("master", "detail", "centers", "transit", "load"):
        for node in reversed(plan.nodes):
            kind = node["kind"]
            x, y = xy(node["x"], node["y"])
            if not (0 <= x < width and 0 <= y < width):
                continue
            size = {
                "core": 15,
                "secondary": 10,
                "town": 7,
                "local": 5,
                "intermediate": 4,
            }.get(kind, 8)
            size = max(2, round(size * width / 1024))
            shape = draw.rectangle if node["id"] >= plan.k else draw.ellipse
            shape(
                (x - size, y - size, x + size, y + size),
                fill=INK,
                outline=PAPER,
                width=max(1, round(2 * width / 1024)),
            )
            if node["interchange"] or kind == "core":
                draw.ellipse(
                    (x - size // 2, y - size // 2, x + size // 2, y + size // 2),
                    fill=GOLD,
                )
            if (
                width >= 960
                and mode in ("centers", "master", "detail")
                and kind not in ("town", "local", "intermediate")
            ):
                name = {
                    "core": "CORE",
                    "secondary": f"HUB {node['id']:02}",
                    "ferry": "FERRY",
                    "rail_gate": "RAIL",
                    "road_gate": "ROAD",
                    "port": "PORT",
                    "pass": "PASS",
                }[kind]
                draw.text(
                    (
                        min(width - 84, x + size + 6),
                        max(3, min(width - 23, y - (32 if kind == "pass" else 12))),
                    ),
                    name,
                    font=font(16, True),
                    fill=PAPER,
                    stroke_width=3,
                    stroke_fill=INK,
                )
    return img


def reports(plan, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    s = plan.stats
    total = plan.geography.config.size_m
    notes = [
        "Environmental screening before settlement growth",
        "Residential potential across eligible land",
        f"{plan.k} centers and {s['gateways']} gateway candidates",
        f"{s['urban_km2']:.1f} km² developed   /   {s['central_share']:.1%} in the central system",
        "Relative activity per 24 m planning cell",
        f"{s['services']} conceptual services   /   {s['crossings']} unique spans",
        f"Weighted trip time   {s['network']['mean_minutes']:.1f} min   /   Radial reference   {s['radial']['mean_minutes']:.1f} min",
        "Potential canals and seasonal breezeways",
        f"Estimated cut   {s['cut_m3'] / 1e6:.1f} Mm³   /   Fill   {s['fill_m3'] / 1e6:.1f} Mm³",
        "Potential intensity of elevated development",
        f"{s['agglomerations']} connected footprints   /   {s['urban_km2']:.1f} km² developed",
        f"Southwest corner   {plan.origin[0]} m E   /   {plan.origin[1]} m N",
    ]
    for i, (mode, title, k1, t1, k2, t2) in enumerate(TITLES, 1):
        sheet = Image.new("RGB", (1520, 1270), INK)
        d = ImageDraw.Draw(sheet)

        def text(x, y, s, size=20, color=PAPER, bold=False, d=d):
            d.text((x, y), s, font=font(size, bold), fill=color)

        text(
            40,
            23,
            f"REGIONAL PLANNING    /    {i:02}     •     SEED {plan.config.seed}",
            18,
            GOLD,
            True,
        )
        text(37, 49, title, 45, PAPER, True)
        text(1118, 62, "STAGE   02     /     NORTH   ↑", 21, MUTED, True)
        sheet.paste(render(plan, mode, 1024), (40, 126))
        for y, key, name in [(126, k1, t1), (563, k2, t2)]:
            text(1104, y - 3, name, 21, PAPER, True)
            sheet.paste(render(plan, key, 376), (1104, y + 35))
        text(1104, 1012, "MAP KEY", 17, GOLD, True)
        legend = {
            "constraint": list(
                zip(
                    LAND,
                    [
                        "Preferred",
                        "Adaptable",
                        "Restricted",
                        "Reserved",
                        "Protected",
                        "Water",
                    ],
                )
            ),
            "strategy": list(
                zip(
                    STRATEGY[1:],
                    [
                        "Natural",
                        "Graded",
                        "Terraced",
                        "Elevated",
                        "Underground",
                        "Span",
                    ],
                )
            ),
            "footprint": [("ed905d", "Central"), ("e9d99e", "Outer")],
            "ecology": [
                ("20503d", "Protected"),
                ("88dd84", "Greenway"),
                ("d4df6c", "Park"),
                ("ffe0a5", "Airflow"),
                ("88ffff", "Canal"),
                ("60a5be", "Retention"),
            ],
            "load": [("ff975e", "Top half¹"), ("ffe0a0", "Lower load")],
            "centers": [("102a34", "Core / hub"), ("fac27b", "Transfer²")],
        }.get(mode)
        if mode in ("transit", "master", "detail"):
            legend = [(v, k.title()) for k, v in MODES.items()]
        if legend:
            for j, (color, name) in enumerate(legend):
                x = 1104 + j % 2 * 193
                y = 1048 + j // 2 * 35
                d.rectangle((x, y, x + 19, y + 19), fill="#" + color, outline=PAPER)
                text(x + 29, y - 2, name, 17)
        else:
            for j, color in enumerate(HEAT):
                d.rectangle(
                    (1104 + j * 75, 1054, 1179 + j * 75, 1077), fill="#" + color
                )
            text(1104, 1086, "Lower")
            text(1420, 1086, "Higher")
        text(40, 1176, notes[i - 1], 22, PAPER, True)
        span = total / (4 if mode == "detail" else 1)
        metres = 500 if mode == "detail" else 2000
        bar = min(960, round(metres * 1024 / span))
        d.rectangle((1064 - bar, 1183, 1064, 1190), fill=PAPER)
        text(1064 - bar, 1197, f"{bar * span / 1024 / 1000:.1f} km", 16)
        note = {
            "load": "¹ Above 50% of peak service load. Line width increases with trip share.",
            "centers": "² Gold dots mark the core and interchanges. Squares mark gateway candidates.",
        }.get(
            mode,
            "Circles mark settlements and squares mark gateways. Inset colors use independent scales.",
        )
        if mode not in ("load", "centers", "master", "detail", "transit"):
            note = "Inset maps use independent scales. Warmer colors indicate higher values in continuous fields."
        if mode in ("master", "transit", "detail"):
            note = "Circles mark centers and squares mark gateways. Offshore lanes stop at the deep-water limit."
        text(40, 1220, note, 16, MUTED)
        text(1104, 1175, f"{span / 1000:.3f} km square", 22, PAPER, True)
        text(1104, 1213, "24 m planning cells", 18, MUTED)
        sheet.save(dest / f"{i:02}_{mode}.png")


def comparison(plans, dest):
    sheet = Image.new("RGB", (1664, 1800), INK)
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (38, 25),
        "Regional development   /   Seed study",
        font=font(42, True),
        fill=PAPER,
    )
    for i, p in enumerate(plans):
        x, y = 40 + 806 * (i % 2), 103 + 837 * (i // 2)
        draw.text(
            (x, y),
            f"SEED {p.config.seed}     /     {p.k} centers     /     {p.stats['urban_km2']:.1f} km² developed",
            font=font(21, True),
            fill=GOLD,
        )
        sheet.paste(render(p, "master", 776), (x, y + 40))
    Path(dest).mkdir(exist_ok=True, parents=True)
    sheet.save(Path(dest) / "13_comparison.png")
