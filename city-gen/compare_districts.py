"""Compare arterial cells and their street-facing lots on aligned Stage 4 grids."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from shapely.geometry import shape

from citygen.districts.quality import plot_shapes
from citygen.infrastructure.atlas import GOLD, GRAY, INK, WHITE, label


def read(path):
    features = json.loads((path / "districts.geojson").read_text())["features"]
    cells = [
        shape(f["geometry"]) for f in features if f["properties"]["feature"] == "cell"
    ]
    lots = [
        shape(f["geometry"])
        for f in features
        if f["properties"]["feature"] in ("terrace", "plot")
    ]
    area, _, _, square = plot_shapes(cells)
    lot_area, aspect, fill, _ = plot_shapes(lots)
    rectangle = (fill >= 0.8) & (aspect >= 1 / 2.5) & (aspect <= 1 / 1.35)
    with np.load(path / "layers.npz") as data:
        ids = data["plot_id"]
        lookup = np.r_[0, np.where(rectangle, 2, 1)]
        return (
            cells,
            square,
            area[square].sum() / 1e6,
            ids,
            lookup[ids],
            data["road"],
            lot_area[rectangle].sum() / 1e6,
            data["cell_id"],
        )


def compare(before, after, out, dense=False):
    views = [read(before), read(after)]
    density = nd.uniform_filter(
        ((views[0][3] > 0) & (views[1][3] > 0)).astype("f"), 180
    )
    if not dense:
        for _, square, _, ids, codes, _, _, cell_id in views:
            sq = np.r_[False, square][cell_id]
            share = nd.uniform_filter(sq.astype("f"), 180) / np.maximum(
                0.01, nd.uniform_filter((cell_id > 0).astype("f"), 180)
            )
            density -= abs(share - sq.sum() / max(1, (cell_id > 0).sum()))
            fraction = nd.uniform_filter((codes == 2).astype("f"), 180) / np.maximum(
                0.01, nd.uniform_filter((ids > 0).astype("f"), 180)
            )
            density -= abs(fraction - (codes == 2).sum() / max(1, (ids > 0).sum()))
    core = density[100:-100, 100:-100]
    y, x = np.array(np.unravel_index(core.argmax(), core.shape)) + 100
    sl = np.s_[y - 90 : y + 90, x - 90 : x + 90]
    board = Image.new("RGB", (1600, 1850), INK)
    draw = ImageDraw.Draw(board)
    label(
        draw,
        53,
        36,
        "STAGE 4     /     1,080 m square     •     North up     /     Areas measured regionwide",
        21,
        GOLD,
        True,
    )
    label(draw, 50, 76, "Square street blocks, rectangular plots", 48, WHITE, True)
    for left, title, view in zip((54, 826), ("Previous", "Revised"), views):
        cells, square, total, ids, codes, road, rect, _ = view
        label(draw, left, 160, title, 28, WHITE, True)
        label(draw, left + 221, 165, f"Near-square cells    {total:.2f} km²", 24, GOLD)
        image = Image.new("RGB", (720, 720), "#203944")
        pen = ImageDraw.Draw(image)
        for cell, good in zip(cells, square):
            for ring in [cell.exterior, *cell.interiors]:
                pts = [
                    ((u / 6 - x + 90) * 4, (len(ids) - v / 6 - y + 90) * 4)
                    for u, v in ring.coords
                ]
                color = GOLD if good else "#547280"
                pen.polygon(
                    pts,
                    fill=color if ring.is_ccw == cell.exterior.is_ccw else "#203944",
                    outline=INK,
                    width=4,
                )
        board.paste(image, (left, 212))
        label(
            draw, left, 968, f"Rectangular plots    {rect:.2f} km²", 25, "#8ed9bc", True
        )
        tile = codes[sl].copy()
        tile[road[sl]] = 3
        palette = np.array(
            [[32, 57, 68], [84, 114, 128], [142, 217, 188], [238, 234, 219]], "B"
        )
        image = Image.fromarray(palette[tile]).resize(
            (720, 720), Image.Resampling.NEAREST
        )
        pen = ImageDraw.Draw(image)
        for axis in (0, 1):
            for row, col in zip(*np.nonzero(np.diff(ids[sl], axis=axis))):
                u, v = (col + axis) * 4, (row + 1 - axis) * 4
                pen.line((u, v, u + 4 * (1 - axis), v + 4 * axis), fill=INK, width=2)
        board.paste(image, (left, 1016))
    label(
        draw,
        54,
        1770,
        f"Center    {x * 6:,} m E    {(len(density) - y) * 6:,} m N      /      Gold cells ≤ 1.33 : 1      •      Mint plots 1.35–2.5 : 1      •      Both fill ≥ 80% of their rectangle",
        20,
        GRAY,
    )
    board.save(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    compare(args.before, args.after, args.out, args.dense)
