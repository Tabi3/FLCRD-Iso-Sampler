"""Direct comparison of station walks on the same north-up window."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from ..infrastructure.atlas import GOLD, GRAY, INK, WHITE, label


def comparison(previous, graph, out):
    m = graph.infrastructure
    n = len(graph.layers["urban"])
    if m is not previous.infrastructure:
        raise ValueError("Use identical infrastructure for both layouts")
    # Choose a dense station neighborhood, independently of access times.
    scores = nd.uniform_filter(
        ((previous.layers["plot_id"] > 0) & (graph.layers["plot_id"] > 0)).astype("f"),
        300,
    )
    positions = [m.graph.nodes[k]["xyz"][:2] for k in m.stations]
    candidates = [
        (scores[n - 1 - int(y / 6), int(x / 6)], x, y)
        for x, y in positions
        if 960 <= min(x, y) and max(x, y) <= 6 * n - 960
    ]
    _, cx, cy = max(candidates, default=(0, n * 3, n * 3))
    x, y = np.rint(np.array([cx, cy]) / 6) * 6 - 960
    board = Image.new("RGB", (1880, 1350), INK)
    d = ImageDraw.Draw(board)
    label(
        d,
        54,
        36,
        f"STREET NETWORKS     /     SEED {graph.config.seed}     •     1,920 m square     /     North up",
        21,
        GOLD,
        True,
    )
    label(d, 51, 78, "Walking access to transit", 48, WHITE, True)
    for model, left, title in [
        (previous, 54, "Hybrid cells"),
        (graph, 962, "Graph search"),
    ]:
        s = model.stats
        label(d, left, 164, title, 29, WHITE, True)
        label(
            d,
            left + 430,
            170,
            f"{s['optimized_station_links']} added station links regionwide",
            21,
            GRAY,
        )

        def field(key, model=model):
            return model.window(key, x, y, 1920, 2)

        ids = field("plot_id")
        t = field("station_minutes")
        pixels = np.empty((*ids.shape, 3), "B")
        pixels[:] = [31, 57, 65]
        pixels[field("protected")] = [40, 84, 73]
        pixels[field("water")] = [44, 120, 156]
        pixels[ids > 0] = [113, 114, 131]
        pixels[(t >= 0) & (t <= 15)] = [92, 180, 145]
        pixels[(t >= 0) & (t <= 7.5)] = [165, 211, 157]
        for axis in (0, 1):
            pixels[np.nonzero(np.diff(ids, axis=axis))] = [35, 66, 75]
        pixels[field("road")] = [242, 235, 206]
        image = Image.fromarray(pixels)
        pen = ImageDraw.Draw(image)

        def point(xy):
            return ((xy[0] - x) / 2, (y + 1920 - xy[1]) / 2)

        for r in model.links:
            if "access_gain" in r:
                pts = list(map(point, r["points"]))
                pen.line(pts, fill=INK, width=8)
                pen.line(pts, fill="#ffae4b", width=5)
        for u, v in map(point, positions):
            pen.ellipse(
                (u - 10, v - 10, u + 10, v + 10), fill=INK, outline=GOLD, width=4
            )
        board.paste(image.resize((864, 864), Image.Resampling.LANCZOS), (left, 212))
        stats = s["mobility"]
        label(
            d,
            left,
            1105,
            f"{stats['walk15_bench_population_share']:.1%}",
            38,
            WHITE,
            True,
        )
        label(
            d, left + 154, 1117, "of plot population within 15 min regionwide", 23, GRAY
        )
        label(
            d,
            left,
            1164,
            f"Before extra links   {stats['walk15_before_spurs']:.1%}      /      {s['road_km']:.1f} km of roads      /      {s['plots']:,} lots",
            22,
            GRAY,
        )
    for left, color, name in [
        (54, "#a5d39d", "≤ 7.5 min"),
        (325, "#5cb491", "7.5–15 min"),
        (614, "#717283", "Farther or unserved"),
        (1040, "#f2ebce", "Street"),
        (1260, "#ffae4b", "New walking link"),
    ]:
        d.rectangle((left, 1260, left + 26, 1286), fill=color)
        label(d, left + 40, 1256, name, 22, WHITE)
    d.ellipse((1650, 1260, 1676, 1286), outline=GOLD, width=4)
    label(d, 1690, 1256, "Station", 22, WHITE)
    board.save(out)
