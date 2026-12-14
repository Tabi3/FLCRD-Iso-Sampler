"""District map plates and projected topographic sections."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from ..geography.atlas import rgb
from ..infrastructure.atlas import GOLD, GRAY, INK, WHITE, label
from ..infrastructure.canals import overlay
from .mesh import TYPES

PALETTE = [
    "f27c55",
    "efb363",
    "efda9d",
    "c5c79f",
    "92bca0",
    "83aca6",
    "ac9fcc",
    "deafbc",
    "b89173",
    "947a72",
    "82ac66",
    "bec7b5",
]
WARM = ["245771", "359384", "c6d888", "f9c879", "e66e4f"]
LAND = ["0e3346", "d8d8a2", "669787", "be895d", "5775a4", "a96b56", "a4bd92"]
ROADS = {
    "boulevard": "fa8055",
    "transit": "ffd46d",
    "hillside": "f3e1bc",
    "arterial": "f4ead6",
    "incline": "84d8f4",
    "service": "d8acfc",
    "connector": "c6dcd4",
    "interdistrict": "ffa474",
}
PAGES = [
    ("natural", "Natural landforms", "Benches, slopes and ridges before grading"),
    (
        "divisions",
        "Surface divisions",
        "Water, protected land and surface rights of way",
    ),
    ("districts", "District character", "Dominant activity and development form"),
    (
        "orientation",
        "Local grid directions",
        "Combined contour, shoreline, transport and wind axes",
    ),
    (
        "mesh",
        "Arterial cells",
        "Quad fitting and irregular transitions at district boundaries",
    ),
    ("junctions", "Street intersections", "Connections and changes in grid direction"),
    (
        "terraces",
        "Plot terraces",
        "Shared downhill grades across adjoining plots",
    ),
    ("retaining", "Retaining edges", "Step boundaries and natural cliffs"),
    ("earth", "Terrain change", "Cut and fill relative to Stage 3"),
    ("roads", "District arterials", "Street hierarchy including inclined links"),
    ("highway", "Highway connections", "Access candidates and service streets"),
    ("access", "Station access", "Walking and vertical access from developed terraces"),
    ("vertical", "Vertical circulation", "Lift candidates and inclined connections"),
    (
        "drainage",
        "Drainage and cooling",
        "Surface water and review sites after district grading",
    ),
    (
        "master",
        "District master plan",
        "Districts, arterial streets and regional transport",
    ),
    ("detail", "Harbor district", "Stage 1 detail window in regional coordinates"),
]


def focus(p):
    a = p.layers
    score = nd.uniform_filter(
        (a["retaining"].astype("f") + 0.6 * a["road"] + 0.18 * (a["terrace_id"] > 0)),
        176,
    )
    y, x = np.unravel_index(
        score[140:-140, 140:-140].argmax(), score[140:-140, 140:-140].shape
    )
    return (x + 140) * 6, (len(score) - y - 140) * 6


def key(mode):
    if mode == "natural":
        return list(
            zip(LAND[1:], ["Bench", "Slope", "Ridge", "Valley", "Cliff", "Pass"])
        )
    if mode in ("districts", "master", "detail"):
        return [(col, t.title()) for col, t in zip(PALETTE, TYPES)]
    if mode in ("roads", "highway"):
        return [(col, t.title()) for t, col in ROADS.items()]
    if mode == "earth":
        return [("ec8760", "Cut"), ("37616b", "Unchanged"), ("67ddcb", "Fill")]
    if mode == "access":
        return list(zip(WARM, ["0 min", "5 min", "10 min", "15 min", "20+ min"])) + [
            ("893b5d", "No walk route")
        ]
    if mode == "junctions":
        return [
            ("ffe0a3", "T"),
            ("ff8361", "Y"),
            ("78d8d7", "Four-way"),
            ("daaffc", "Five or more"),
            ("f9ed73", "Circle site"),
        ]
    if mode == "drainage":
        return [
            ("5ed1eb", "Water"),
            ("ff845f", "Review"),
            ("edd472", "Ponding"),
            ("76be8a", "Cooling"),
        ]
    if mode == "retaining":
        return [("ffc96b", "Step edge"), ("e37353", "Cliff")]
    if mode == "vertical":
        return [("f0c662", "Lift link"), ("84d8f4", "Incline"), ("eb735e", "Deferred")]
    if mode == "mesh":
        return [("ffb756", "Voronoi"), ("f0e7b1", "Quad"), ("bdd0bf", "Edge cell")]
    if mode == "orientation":
        return list(zip(PALETTE, ["0°", "15°", "30°", "45°", "60°", "75°"]))
    return (
        [("89bfac", "Lower"), ("f8cb80", "Higher"), ("213f4b", "Step edge")]
        if mode == "terraces"
        else [("c6c493", "Separate areas"), ("ed9366", "Surface route")]
    )


def render(p, mode, width, origin, span):
    a = p.layers
    m = p.infrastructure
    n = len(a["urban"])
    x, y = origin
    u = (np.arange(width) + 0.5) * span / width
    idx = np.ix_(
        np.clip(((n * 6 - y - u[::-1]) / 6).astype(int), 0, n - 1),
        np.clip(((x + u) / 6).astype(int), 0, n - 1),
    )

    def field(k):
        return a[k][idx]

    def pixels(pts):
        v = (np.asarray(pts)[:, :2] - origin) * width / span
        v[:, 1] = width - v[:, 1]
        return [tuple(t) for t in v.round().astype(int).tolist()]

    z = field(
        "original"
        if mode == "natural"
        else "terraced"
        if mode == "terraces"
        else "elevation"
    )
    dy, dx = np.gradient(nd.gaussian_filter(z, 0.8), span / width)
    shade = np.clip(0.97 + 0.92 * (dx + dy), 0.56, 1.24)
    image = ramp(z, [0, 140, 350, 650], ["64887a", "456d61", "54716d", "a49876"])
    urb = field("urban")
    image[urb] = rgb("849486")
    if mode == "natural":
        image = np.asarray([rgb(t) for t in LAND])[field("natural_form")]
    if mode == "divisions":
        ids = field("division")
        image[ids > 0] = np.array([rgb(c) for c in PALETTE])[
            ids[ids > 0] % len(PALETTE)
        ]
        image[field("barrier")] = rgb("ed9366")
    if mode in ("districts", "master", "detail", "orientation"):
        look = [rgb("82948c")] + [
            rgb(
                PALETTE[
                    (
                        z["angle"] // 15
                        if mode == "orientation"
                        else TYPES.index(z["kind"])
                    )
                    % len(PALETTE)
                ]
            )
            for z in p.districts
        ]
        ids = field("district")
        image[ids > 0] = np.array(look)[ids[ids > 0]]
    if mode in ("terraces", "retaining", "vertical"):
        terrace = field("terrace_id") > 0
        if terrace.any():
            v = z[terrace]
            image[terrace] = ramp(
                v,
                np.linspace(v.min(), v.max() + 1, 5),
                ["89bfac", "9cc79f", "decf89", "f8cb80", "ef885b"],
            )
        image[field("retaining")] = rgb("213f4b" if mode != "retaining" else "ffc96b")
        if mode == "retaining":
            image[field("natural_form") == 5] = rgb("e37353")
        if mode == "vertical":
            image[field("deferred")] = rgb("eb735e")
    if mode == "earth":
        image = ramp(
            field("fill") - field("cut"),
            [-10, -2, 0, 2, 10],
            ["b44737", "ec8760", "37616b", "67ddcb", "158bd3"],
        )
    if mode == "access":
        t = field("station_minutes")
        image[t >= 0] = ramp(t[t >= 0], [0, 5, 10, 15, 20], WARM)
        image[(field("terrace_id") > 0) & (t < 0)] = rgb("893b5d")
    if mode == "drainage":
        image = ramp(field("cooling"), [0, 0.42, 0.87], ["3b515b", "577765", "76be8a"])
        image[field("pool_review")] = rgb("edd472")
    sea = m.plan.geography.layers["ocean"][idx]
    image[sea] = ramp(z[sea], [-120, -15, 0], ["11344b", "215476", "387c94"])
    image[field("water") & ~sea] = rgb("337da1")
    if mode == "drainage":
        image[field("river") | field("lake")] = rgb("5ed1eb")
        image[nd.maximum_filter(field("drainage_review"), 7)] = rgb("ff845f")
    im = Image.fromarray(np.clip(image * shade[:, :, None], 0, 255).astype("B"))
    d = ImageDraw.Draw(im)
    if mode == "mesh":
        for tile in p.cells:
            col = (
                "ffb756"
                if tile["kind"] == "voronoi"
                else "f0e7b1"
                if tile["quad"]
                else "bdd0bf"
            )
            d.polygon(
                pixels(tile["geometry"].exterior.coords), fill="#" + col, outline=INK
            )
    if mode in ("orientation", "districts", "mesh"):
        for r in p.districts:
            d.line(pixels(r["geometry"].exterior.coords), fill=INK, width=2)
            if mode == "orientation":
                t = np.radians(r["angle"])
                center = np.array(r["geometry"].representative_point().coords[0])
                for theta in (t, t + np.pi / 2):
                    v = np.array([np.cos(theta), np.sin(theta)]) * 160
                    d.line(pixels([center - v, center + v]), fill=WHITE, width=3)
    if mode in (
        "roads",
        "highway",
        "vertical",
        "junctions",
        "master",
        "detail",
        "access",
    ):
        for r in p.roads:
            pts = pixels(r["points"])
            color = ROADS[r["kind"]]
            if mode == "vertical" and r["kind"] != "incline":
                continue
            w = max(1, round(r["width"] * width / span * 0.69))
            if mode in ("junctions", "access") or (
                mode == "highway" and r["kind"] != "service"
            ):
                d.line(pts, fill=INK, width=1)
            elif mode in ("master", "detail"):
                d.line(pts, fill="#263e48", width=w + 1)
                if w > 2:
                    d.line(pts, fill="#f7ecd6", width=w - 1)
            else:
                d.line(pts, fill="#" + color, width=w)
    if mode in ("master", "detail", "highway", "access"):
        for r in m.sections:
            if r["mode"] not in ("metro", "highway", "rail"):
                continue
            pts = pixels(r["points"])
            w = 5 if r["mode"] == "highway" else 3
            d.line(pts, fill=INK, width=w + 2)
            d.line(
                pts,
                fill={"rail": "#ff725a", "highway": "#d4abfc", "metro": "#ffcf57"}[
                    r["mode"]
                ],
                width=w,
            )
        for node in m.stations:
            u, v = pixels([m.graph.nodes[node]["xyz"]])[0]
            d.ellipse((u - 4, v - 4, u + 4, v + 4), fill=INK, outline=WHITE, width=2)
    if mode in ("vertical", "highway", "detail", "master"):
        for r in p.links:
            if mode == "vertical" and r["kind"] == "lift":
                d.line(pixels(r["points"]), fill=GOLD, width=2)
            elif mode != "vertical" and r["kind"] == "ramp":
                d.line(pixels(r["points"]), fill="#ffe78f", width=4)
    if mode == "junctions":
        colors = {
            "Y": "ff8361",
            "T": "ffe0a3",
            "multi": "daaffc",
            "roundabout": "f9ed73",
        }
        for r in p.junctions:
            if r["degree"] < 3:
                continue
            u, v = pixels([r["xyz"]])[0]
            radius = 6 if r["kind"] == "roundabout" else 3
            d.ellipse(
                (u - radius, v - radius, u + radius, v + radius),
                fill="#" + colors.get(r["kind"], "78d8d7"),
                outline=INK,
            )
    if mode in ("master", "detail", "highway", "access"):
        return overlay(im, m.layers, idx)
    return im


def reports(p, path):
    dest = Path(path)
    dest.mkdir(exist_ok=True, parents=True)
    full = len(p.layers["urban"]) * 6
    center = np.array(focus(p))
    for i, (mode, title, note) in enumerate(PAGES, 1):
        if mode == "mesh" and p.search:
            note = "Street graph faces after district search and fragment merging"
        board = Image.new("RGB", (1590, 1290), INK)
        d = ImageDraw.Draw(board)
        label(
            d, 42, 24, f"STAGE   04    /    DISTRICTS     •     {i:02}", 19, GOLD, True
        )
        label(d, 38, 53, title, 46, WHITE, True)
        label(d, 1150, 69, f"SEED  {p.config.seed}     /     NORTH   ↑", 21, GRAY, True)
        origin, span = (
            (p.infrastructure.plan.origin, full / 4)
            if mode == "detail"
            else ((0, 0), full)
        )
        board.paste(render(p, mode, 1070, origin, span), (40, 131))
        label(d, 1150, 132, "HILLSIDE STUDY   /   1.2 km", 19, GOLD, True)
        board.paste(render(p, mode, 400, center - 600, 1200), (1150, 175))
        legend = key(mode)
        for j, (col, text) in enumerate(legend):
            x = 1150 + j % 2 * 202
            y = 610 + 37 * (j // 2)
            d.rectangle((x, y, x + 17, y + 17), fill="#" + col)
            label(d, x + 26, y - 2, text, 16)
        label(d, 1150, 863, "REGIONAL TOTALS", 18, GOLD, True)
        s = p.stats
        for j, (name, val) in enumerate(
            [
                ("Districts", len(p.districts)),
                ("Cells", len(p.cells)),
                ("Terraces", len(p.terraces)),
                ("Stepped ground", f"{s['stepped_km2']:.2f} km²"),
                ("Streets", f"{s['road_km']:.1f} km"),
                ("Access ramps", s["links"].get("ramp", 0)),
            ]
        ):
            label(d, 1150, 908 + 43 * j, name, 20, GRAY)
            label(d, 1407, 908 + 43 * j, str(val), 20, WHITE, True)
        label(d, 40, 1220, note, 21)
        label(
            d,
            40,
            1254,
            f"{span / 1000:.3f} km square    /    6 m ground samples    /    Preliminary district planning",
            17,
            GRAY,
        )
        bar = round(1070 * (500 if mode == "detail" else 2000) / span)
        d.rectangle((1110 - bar, 1228, 1110, 1236), fill=WHITE)
        label(d, 1110 - bar, 1241, "500 m" if mode == "detail" else "2 km", 16)
        board.save(dest / f"{i:02}_{mode}.png")


def ramp(z, levels, colors):
    channels = np.asarray([rgb(v) for v in colors]).T
    return np.stack(
        [np.interp(z, levels, values).astype("B") for values in channels], axis=-1
    )


def study(p, dest):
    """Orthographic projection of the relief. Separate top and wall faces."""
    a = p.layers
    x, y = focus(p)
    j, i = int(x / 6), int(len(a["urban"]) - y / 6)
    side = 180
    sl = np.s_[i - 90 : i + 90, j - 90 : j + 90]
    z = a["terraced"][sl]
    rotation = int(np.argmax([np.rot90(z, t)[:50, :50].mean() for t in range(4)]))

    def data(k):
        return np.rot90(a[k][sl], rotation)

    z = data("terraced").astype(float)
    ids = data("terrace_id")
    palette = ramp(
        z,
        np.linspace(z.min(), z.max(), 5),
        ["67b9ab", "83c5ab", "b9d797", "ead595", "ecb375"],
    )
    rock = ramp(z, [z.min(), z.max()], ["41685c", "899984"])
    palette[ids == 0] = rock[ids == 0]
    palette[data("water")] = rgb("497da5")
    colors = {tuple(c): tuple(map(int, c)) for c in palette.reshape(-1, 3)}
    # Rotate the crop so higher ground is at the back, exaggerate Z twofold.
    image = Image.new("RGB", (1800, 1360), INK)
    d = ImageDraw.Draw(image)
    label(d, 60, 36, "17  /  TERRAIN STUDY     •     1,080 m square", 22, GOLD, True)
    label(d, 57, 78, "Plot levels and retaining faces", 50, WHITE, True)
    label(d, 1300, 88, f"{z.min():.0f}–{z.max():.0f} m elevation", 25, GRAY)
    u, v = np.indices(z.shape)
    sx = (v - u) * 4.48 + 900
    sy = (v + u) * 1.83 - (z - z.min()) * 1.94
    sy = sy - sy.min() + 190
    floor = sy + (z - z.min() + 15) * 1.94
    for row in range(side):
        for col in range(side):
            cx, cy = sx[row, col], sy[row, col]
            top = (cx, cy)
            right = (cx + 4.48, cy + 1.83)
            left = (cx - 4.48, cy + 1.83)
            front = (cx, cy + 3.66)
            colr = colors[tuple(palette[row, col])]
            for k, (yy, xx, edge) in enumerate(
                ((row + 1, col, left), (row, col + 1, right))
            ):
                outside = yy >= side or xx >= side
                drop = (
                    floor[row, col] - cy
                    if outside
                    else (z[row, col] - z[yy, xx]) * 1.94
                )
                if drop > 0:
                    wall = (
                        ["#29434a", "#365159"][k]
                        if outside
                        else ["#995e41", "#bd8154"][k]
                        if drop >= 3
                        else colr
                    )
                    d.polygon(
                        [
                            front,
                            edge,
                            (edge[0], edge[1] + drop + 1),
                            (front[0], front[1] + drop + 1),
                        ],
                        fill=wall,
                    )
            d.polygon([top, right, front, left], fill=colr)
    label(
        d,
        60,
        1268,
        "Sea green to gold     /     Terraced land from low to high          •          Ochre     /     Exposed faces",
        23,
        WHITE,
    )
    label(
        d,
        60,
        1310,
        f"Center {x:.0f} m E, {y:.0f} m N     /     Plot grading with road surfaces hidden     /     Vertical scale ×2",
        19,
        GRAY,
    )
    image.save(dest / "17_oblique.png")
    board = Image.new("RGB", (1640, 1240), INK)
    d = ImageDraw.Draw(board)
    label(d, 55, 32, "18  /  WEST TO EAST     •     SAME HILLSIDE", 21, GOLD, True)
    label(d, 54, 75, "Natural slope to stepped ground", 44, WHITE, True)
    keys = [
        ("original", "Natural", "#91bfa7"),
        ("infrastructure", "Stage 3", "#7bc8ee"),
        ("terraced", "Terraces", GOLD),
        ("elevation", "After streets", "#fa836a"),
    ]
    for k, (_, name, color) in enumerate(keys):
        px = 56 + 275 * k
        d.line((px, 168, px + 35, 168), fill=color, width=5)
        label(d, px + 48, 155, name, 20)
    for h, offset in enumerate((-38, 0, 43)):
        yy = 221 + h * 324
        fields = np.array([a[k][i + offset, j - 100 : j + 100] for k, _, _ in keys])
        lo = 10 * np.floor(fields.min() / 10) - 5
        hi = 10 * np.ceil(fields.max() / 10) + 5
        label(
            d,
            55,
            yy,
            f"Section {h + 1}    /    {y - offset * 6:.0f} m N",
            18,
            GRAY,
            True,
        )
        for v in np.linspace(lo, hi, 5):
            py = yy + 258 - 208 * (v - lo) / (hi - lo)
            d.line((140, py, 1575, py), fill="#33515a")
            label(d, 55, py - 11, f"{v:.0f} m", 17, GRAY)
        px = np.linspace(140, 1575, 200)
        for values, (_, name, color) in zip(fields, keys):
            py = yy + 258 - 208 * (values - lo) / (hi - lo)
            d.line(list(zip(px, py)), fill=color, width=4 if name == "Terraces" else 2)
    label(
        d,
        55,
        1192,
        "Each profile spans 1.2 km. The vertical scale varies by section.",
        20,
        GRAY,
    )
    board.save(dest / "18_sections.png")
    frontage_study(p, dest)
    from .treads import block_study

    block_study(p, dest)


def frontage_study(p, dest):
    """Compare lot boundaries and finished levels in the same study window."""
    board = Image.new("RGB", (1880, 1200), INK)
    draw = ImageDraw.Draw(board)
    label(
        draw,
        50,
        34,
        "19   /   DISTRICT STUDY      •      1,080 m square     /     North up",
        21,
        GOLD,
        True,
    )
    label(draw, 48, 74, "Shared grades across street-facing plots", 46, WHITE, True)
    x, y = focus(p)
    j, i = int(x / 6), int(len(p.layers["urban"]) - y / 6)
    sl = np.s_[i - 90 : i + 90, j - 90 : j + 90]
    ids = p.layers["plot_id"][sl]
    z = p.layers["elevation"][sl]
    lo, hi = np.percentile(z, [2, 98])
    colors = np.array(
        [rgb("203742")] + [rgb(PALETTE[TYPES.index(b["use"])]) for b in p.plots]
    )
    for left, title, pixels in [
        (50, "01    Lots and street frontage", colors[ids]),
        (966, "02    Finished elevation", ramp(z, np.linspace(lo, hi + 1, 5), WARM)),
    ]:
        label(draw, left, 153, title, 26, WHITE, True)
        pixels[ids == 0] = rgb("233e46")
        pixels[p.layers["water"][sl]] = rgb("174d70")
        pixels[p.layers["road"][sl]] = rgb("efe7cf")
        img = Image.fromarray(pixels.astype("B")).resize(
            (864, 864), Image.Resampling.NEAREST
        )
        pen = ImageDraw.Draw(img)
        for axis in (0, 1):
            for row, col in zip(*np.nonzero(np.diff(ids, axis=axis))):
                u, v = (col + axis) * 4.8, (row + 1 - axis) * 4.8
                pen.line(
                    (u, v, u + 4.8 * (1 - axis), v + 4.8 * axis), fill=INK, width=2
                )
        if left == 50:
            for b in p.plots:
                u, v = b["frontage_point"]
                cx, cy = (u - x + 540) * 0.8, (y + 540 - v) * 0.8
                if 0 <= cx < 864 and 0 <= cy < 864:
                    pen.ellipse(
                        (cx - 4, cy - 4, cx + 4, cy + 4),
                        fill="white",
                        outline=INK,
                        width=2,
                    )
        board.paste(img, (left, 205))
    label(
        draw,
        50,
        1090,
        "District colors   /   White dots mark frontage   /   Ivory streets",
        20,
        WHITE,
    )
    label(draw, 50, 1132, f"Window center     {x:,.0f} m E     {y:,.0f} m N", 19, GRAY)
    for k, color in enumerate(WARM):
        left = 966 + k * 170
        draw.rectangle((left, 1096, left + 158, 1110), fill="#" + color)
        label(draw, left, 1124, f"{lo + k * (hi + 1 - lo) / 4:.0f} m", 19, WHITE)
    board.save(dest / "19_frontage.png")
