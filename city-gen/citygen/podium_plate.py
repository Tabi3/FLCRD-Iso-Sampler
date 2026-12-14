"""Regional plan, matched level plans and a true-scale transverse section."""

import numpy as np
import shapely as sh
from PIL import Image, ImageDraw, ImageFont

from .local import pixels
from .podium import frame

INK = "#102632"
WHITE = "#eff2db"
GOLD = "#ffc367"
TEAL = "#59d3cc"
GREEN = "#85ba79"
LIFT = "#ee735b"


def label(draw, x, y, s, size, color=WHITE, bold=False):
    font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    draw.text((x, y), s, font=font, fill=color)


def render(p, out, masks, shadows, stats):
    a = p.a
    base = np.zeros((p.n, p.n, 3), "B")
    base[:] = [26, 61, 61]
    base[a["water"] > 0] = [27, 75, 107]
    base[a["plot_id"] > 0] = [52, 85, 96]
    base[a["road"] > 0] = [133, 153, 151]
    base[masks["deck_id"] > 0] = [255, 191, 91]
    base[masks["service"] > 0] = [24, 54, 66]
    Image.fromarray(base).save(out / "region.png")
    if not p.sites:
        return
    q = p.sites[0]
    origin = q["mid"]
    xy, _ = frame(origin, q["angle"])
    board = Image.new("RGB", (1640, 1450), INK)
    d = ImageDraw.Draw(board)
    label(
        d,
        60,
        36,
        f"STAGE  06     /     SITE  01     /     {q['use'].upper()} DISTRICT     /     SEED  {p.c.seed}",
        22,
        GOLD,
        True,
    )
    label(d, 58, 78, "Reaching the upper level without lifts", 52, WHITE, True)
    label(d, 60, 166, "01   Ground and midday shade", 29, WHITE, True)
    label(
        d, 860, 166, f"02   Upper level    +{q['z'] - q['base']:.1f} m", 29, WHITE, True
    )
    scale = 720 / 156
    bounds = sh.box(*(origin - 78), *(origin + 78))
    for left in [60, 860]:
        tile = Image.new("RGB", (720, 720), "#1e4147")
        t = ImageDraw.Draw(tile)

        def coords(pt):
            return tuple(360 + (np.array(pt[:2]) - origin) * [scale, -scale])

        def poly(geom, color, outline=None, t=t):
            for part in sh.get_parts(geom):
                if part.geom_type != "Polygon" or part.is_empty:
                    continue
                t.polygon(
                    [coords(v) for v in part.exterior.coords],
                    fill=color,
                    outline=outline,
                    width=2,
                )
                for inner in part.interiors:
                    t.polygon([coords(v) for v in inner.coords], fill="#c5d2c8")

        for k in p.land.query(bounds):
            poly(p.land.geometries[k], "#345864", "#24444d")
        for k in p.street_tree.query(bounds.buffer(24)):
            r, line = p.roads[k]
            poly(line.buffer(r["width"] / 2), "#849698")
            t.line([coords(v) for v in line.coords], fill="#b7c2b5", width=2)
        for k in p.local_tree.query(bounds):
            poly(p.local[k], "#7998a1")
        if left == 60:
            from shapely.affinity import translate

            dx, dy = p.offsets[1] * (q["z"] - q["base"])
            shadow = translate(q["deck"], dx, dy)
            ImageDraw.Draw(tile, "RGBA").polygon(
                [coords(v) for v in shadow.exterior.coords], fill=(6, 16, 38, 155)
            )
            poly(q["deck"], None, WHITE)
            for wing in q["supports"]:
                poly(wing, TEAL, INK)
            for tap, (_, point, _, _) in zip(q["pair"], q["lifts"]):
                t.line(
                    [coords(p.walk["nodes"][tap]["xyz"]), coords(point)],
                    fill=WHITE,
                    width=22,
                )
        else:
            poly(q["deck"], "#c5d2c8", WHITE)
            poly(q["garden"], GREEN)
            poly(q["service"], "#536670")
            for j, lot in enumerate(q["lots"]):
                poly(lot, GOLD, INK)
                x, y = coords(lot.representative_point().coords[0])
                t.text(
                    (x, y),
                    str(j + 1),
                    font=ImageFont.truetype("DejaVuSans-Bold.ttf", 25),
                    fill=INK,
                    anchor="mm",
                )
        for core, *_ in q["lifts"]:
            poly(core, LIFT, INK)
        for route in q["backup"]:
            color = {
                "stair": "#ec68a8",
                "cycle_ramp": "#45f1ed",
                "service_ramp": "#ff9142",
            }[route["kind"]]
            path = route["path"]
            edge = route["inside"][0 if left == 60 else -1, 2]
            pts = [coords(pt) for pt in path if abs(pt[2] - edge) < 6]
            for width, col in [(10, INK), (6, color)]:
                t.line(pts, fill=col, width=width, joint="curve")
        board.paste(tile, (left, 218))
    for x, name, color in [
        (60, "Stairs", "#ec68a8"),
        (350, "Lifts", LIFT),
        (640, "Walk and cycle ramp", "#45f1ed"),
        (1140, "Service ramp", "#ff9142"),
    ]:
        d.rectangle((x, 964, x + 25, 989), color)
        label(d, x + 40, 960, name, 23)
    d.line((60, 1023, 1580, 1023), fill="#456474", width=2)
    label(d, 60, 1043, "03   Cross section through the first lift", 27, WHITE, True)
    label(d, 1115, 1048, "Equal horizontal and vertical scale", 21)
    section = sh.LineString([xy(-q["half"], -75), xy(-q["half"], 75)])
    u = np.arange(-75, 75.1, 0.25)
    points = np.array([xy(-q["half"], v) for v in u])
    levels = p.a["elevation"][pixels(points, p.n)]
    # Keep high-relief sites within the section frame.
    factor = min(10, 224 / max(1, q["z"] - levels.min()))

    def project(v, z):
        return (820 + factor * v, 1140 + factor * (q["z"] - z))

    def bars(geom, lo, hi, color):
        segment = section.intersection(geom)
        for part in sh.get_parts(segment):
            if part.length < 0.01:
                continue
            v = [section.project(sh.Point(pt)) - 75 for pt in part.coords]
            d.rectangle([project(min(v), hi), project(max(v), lo)], fill=color)

    z = q["z"]
    for wing in q["supports"]:
        bars(wing, levels.min() - 1, z - 2, TEAL)
    for core, *_ in q["lifts"]:
        bars(core, levels.min() - 1, z, LIFT)
    bars(q["deck"], z - 2, z, WHITE)
    for r in q["backup"]:
        if r["kind"] == "stair":
            continue
        col = "#45f1ed" if r["kind"] == "cycle_ramp" else "#ff9142"
        for a, b in zip(r["inside"][:-1], r["inside"][1:]):
            pt = section.intersection(sh.LineString([a, b]))
            if pt.geom_type != "Point" or pt.is_empty:
                continue
            v = section.project(pt) - 75
            h = pt.z
            d.line(
                [project(v - r["width"] / 2, h), project(v + r["width"] / 2, h)],
                fill=INK,
                width=10,
            )
            d.line(
                [project(v - r["width"] / 2, h), project(v + r["width"] / 2, h)],
                fill=col,
                width=5,
            )
    for lot in q["lots"]:
        bars(lot, z, z + 0.8, GOLD)
    ground = [project(v, h) for v, h in zip(u, levels)]
    d.polygon([*ground, (ground[-1][0], 1388), (ground[0][0], 1388)], fill="#466461")
    d.line(ground, fill=WHITE, width=3)
    label(
        d,
        60,
        1400,
        f"Region     /     {len(p.sites)} decks     •     {stats['upper_lots']} upper plots     •     {stats['gross_deck_m2'] / 10000:.1f} ha of elevated surface",
        23,
        GOLD,
        True,
    )
    board.save(out / "detail.png")
