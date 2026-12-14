"""Local street overlays, routing graphs and north-up review plate."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import shapely as sh
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from shapely.geometry import mapping


def export(p, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    features = []

    def add(geom, **props):
        features.append(
            {"type": "Feature", "geometry": mapping(geom), "properties": props}
        )

    n = p.n * 3
    kind = np.zeros((n, n), "B")
    height = np.zeros((n, n), "uint16")
    for route in p.routes:
        data = route.copy()
        line = data.pop("geom")
        add(line, feature="route", **data)
        area = line.buffer(data["width"] / 2, cap_style="flat")
        add(area, feature="pavement", route=data["id"])
        x0, y0, x1, y1 = area.bounds
        sl = np.s_[
            max(0, n - int(y1 / 2) - 1) : n - int(y0 / 2),
            max(0, int(x0 / 2)) : int(x1 / 2) + 1,
        ]
        y, x = np.mgrid[sl]
        xy = np.stack([2 * x + 1, 2 * (n - y) - 1], axis=-1)
        mask = sh.contains_xy(area, *np.moveaxis(xy, -1, 0))
        a, b = np.array(line.coords)
        t = (xy[mask] - a[:2]) @ (b - a)[:2] / line.length**2
        z = a[2] + t * (b - a)[2]
        if np.any((z <= -200) | (z > 1110)):
            raise ValueError("Street Z exceeds PNG range")
        height[sl][mask] = np.rint((z + 200) * 50).clip(1, 65535)
        kind[sl][mask] = 1 if data["kind"] == "alley" else 2 + int(data["one_way"])
    for key, geom in p.reserved.items():
        for j, q in enumerate(sh.get_parts(geom)):
            add(q, feature="remaining_site", parent=key, part=j, area_m2=q.area)

    def write(file, data):
        (out / file).write_text(
            json.dumps(data, allow_nan=False, separators=(",", ":"))
        )

    write("local.geojson", {"type": "FeatureCollection", "features": features})
    for file, g in [("walk", p.graph), ("delivery", p.delivery)]:
        edges = []
        for u, v, e in g.edges(data=True):
            if file == "walk":
                if "walk" not in e and e.get("section") != -1:
                    continue
                e = dict(e, minutes=e.get("walk", e["minutes"]))
            edges.append(dict(u=u, v=v, **e))
        write(
            file + ".json",
            {
                "directed": g.is_directed(),
                "nodes": {k: p.graph.nodes[k] for k in g},
                "edges": edges,
            },
        )
    write(
        "station_times.json",
        {
            k: [p.before.get(k), p.after.get(k)]
            for k in p.graph
            if k.startswith("bench/")
        },
    )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "source": p.meta["config"],
                "config": asdict(p.c),
                "stats": p.stats,
                "transform": [2, 0, 0, 0, -2, n * 2],
                "height": "0 outside, otherwise metres = value / 50 - 200",
                "classes": [
                    "outside",
                    "walking alley",
                    "two-way local",
                    "one-way local",
                ],
            },
            indent=2,
        )
    )
    for name, arr in [
        ("height", height),
        ("class", kind),
        ("alleys", kind == 1),
        ("two_way", kind == 2),
        ("one_way", kind == 3),
    ]:
        Image.fromarray(arr).save(out / (name + ".png"))
    plate(p, kind, out)


def plate(p, kind, out):
    a = p.a
    plots = a["plot_id"]
    base = np.zeros((*plots.shape, 3), "B")
    base[:] = [24, 51, 54]
    base[a["protected"] > 0] = [33, 73, 62]
    base[a["water"] > 0] = [25, 70, 100]
    base[a["canal"] > 0] = [72, 159, 201]
    base[plots > 0] = [76, 105, 115]
    base[
        (plots > 0)
        & ((plots != np.roll(plots, 1, 0)) | (plots != np.roll(plots, 1, 1)))
    ] = [46, 73, 82]
    base[a["road"] > 0] = [205, 201, 176]
    im = Image.fromarray(base).resize((p.n * 3, p.n * 3), Image.Resampling.NEAREST)
    colors = ["#6ce5cb", "#ffb04c", "#ff735c"]
    for i, c in enumerate(colors, 1):
        im.paste(c, (0, 0, *im.size), Image.fromarray(kind == i))
    im.save(out / "region.png")
    # Use the same terrain and exact crop in both panels.
    score = nd.uniform_filter(
        (kind.reshape(p.n, 3, p.n, 3).max((1, 3)) > 0).astype("f"), 200
    )
    n = p.n
    y, x = (
        np.array(
            np.unravel_index(score[100:-100, 100:-100].argmax(), (n - 200, n - 200))
        )
        + 100
    )
    box = (int(x - 100), int(y - 100), int(x + 100), int(y + 100))
    ink = "#10262e"
    board = Image.new("RGB", (1900, 1230), ink)
    d = ImageDraw.Draw(board)

    def label(x, y, text, size, color="#f1f3df", bold=False):
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        d.text((x, y), text, font=ImageFont.truetype(face, size), fill=color)

    label(
        50,
        30,
        f"STAGE  05     /     SEED  {p.c.seed}      /      NORTH UP     /     1.2 KM SQUARE",
        21,
        colors[1],
        True,
    )
    label(48, 69, "Local streets and walking alleys", 49, bold=True)
    for left, title in [(50, "District network"), (970, "Local connections")]:
        label(left, 155, title, 27, bold=True)
        tile = (
            Image.fromarray(base).crop(box).resize((880, 880), Image.Resampling.NEAREST)
        )
        board.paste(tile, (left, 206))
    for r in p.routes:
        pts = np.array(r["geom"].coords)[:, :2]
        pts[:, 1] = n * 6 - pts[:, 1]
        pts = (pts - np.array(box[:2]) * 6) * 880 / 1200
        if np.any(pts.max(0) < 0) or np.any(pts.min(0) > 880):
            continue
        col = colors[0 if r["width"] == 4 else 1 + int(r["one_way"])]
        layer = ImageDraw.Draw(tile)
        layer.line(list(map(tuple, pts)), fill=col, width=5 if r["width"] == 4 else 9)
        for u, v in pts:
            layer.ellipse((u - 5, v - 5, u + 5, v + 5), fill=col, outline=ink, width=2)
        if r["one_way"]:
            mid = pts.mean(0)
            t = (pts[1] - pts[0]) / np.linalg.norm(pts[1] - pts[0])
            normal = t[::-1] * [-1, 1]
            layer.polygon(
                [
                    tuple(mid + 11 * t),
                    tuple(mid - 7 * t + 7 * normal),
                    tuple(mid - 7 * t - 7 * normal),
                ],
                fill=ink,
            )
    board.paste(tile, (970, 206))
    for i, (color, title) in enumerate(
        zip(
            ["#cdc9b0", *colors],
            ["District street", "Walking alley", "Two-way local", "One-way local"],
        )
    ):
        left = 50 + i * 460
        d.rectangle((left, 1122, left + 30, 1148), fill=color)
        label(left + 46, 1118, title, 24)
    label(
        50,
        1171,
        f"Southwest corner    {box[0] * 6:,} m E    {(n - box[3]) * 6:,} m N         /         Region total    {p.stats['length_km']:.1f} km added",
        21,
        "#9cbec3",
    )
    board.save(out / "comparison.png")
