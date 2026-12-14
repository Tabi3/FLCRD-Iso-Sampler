"""Axonometric inspection of one block, with vertical relief exaggerated."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from ..infrastructure.atlas import GOLD, GRAY, INK, WHITE, label


def block_study(p, dest):
    a = p.layers
    groups = a["grading_group"]
    if not groups.any():
        return
    counts = np.bincount(groups.ravel(), weights=a["riser"].ravel())
    sizes = np.bincount(groups.ravel())
    score = counts * np.minimum(1, 1600 / np.maximum(1, sizes))
    # Prefer a compact block that displays all three treads.
    for k, sl in enumerate(nd.find_objects(groups), 1):
        area = (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)
        score[k] *= (sizes[k] / area) ** 2
    for code in (1, 2, 3):
        score *= np.bincount(groups[a["tread"] == code], minlength=len(score)) > 0
    score[0] = -1
    key = int(score.argmax())
    lots = [r for r in p.terraces if r["grading_group"] == key]
    y, x = np.nonzero(groups == key)
    # Look uphill from the low side of the block.
    angle = np.arctan2(lots[0]["north_grade"], lots[0]["east_grade"])
    rot = int(np.round((angle - np.pi * 0.75) / (np.pi / 2))) % 4
    sl = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]

    def view(name):
        return np.pad(np.rot90(a[name][sl], -rot), 1)

    mask = view("grading_group") == key
    ids = view("plot_id")
    levels = view("tread")
    z = view("elevation").astype(float)
    v, u = np.nonzero(mask)
    lo, hi = z[mask].min(), z[mask].max()
    board = Image.new("RGB", (1800, 1260), INK)
    d = ImageDraw.Draw(board)
    label(
        d,
        64,
        42,
        f"20    /    BLOCK STUDY      •      GROUP {key}      /      {len(lots)} PLOTS",
        22,
        GOLD,
        True,
    )
    label(d, 60, 86, "Stepped lots on a shared grade", 50, WHITE, True)
    label(
        d,
        64,
        166,
        f"{lo:.2f}–{hi:.2f} m above sea level     /     {p.config.drainage_grade * 100:.1f}% fall     /     {p.config.terrace_step * p.config.terrace_intensity:.2f} m per riser",
        24,
        GRAY,
    )
    colors = ["", "#60b9b2", "#acd69e", "#f8cd80"]
    for i, name in enumerate(["Lower", "Middle", "Upper"], 1):
        left = 1120 + 190 * (i - 1)
        d.rectangle((left, 105, left + 24, 129), fill=colors[i])
        label(d, left + 34, 102, name, 21, WHITE)
    size = min(1590 / (np.ptp(u - v) + 2), 580 / (np.ptp(u + v) * 0.42 + 1))
    depth = 260 / max(0.01, hi - lo)
    sx = (u - v) * size
    sx += 900 - (sx.max() + sx.min()) / 2
    sy = (u + v) * size * 0.42 - (z[mask] - lo) * depth
    sy += 660 - (sy.max() + sy.min()) / 2
    floor = sy + (z[mask] - lo) * depth + 70
    for k in np.argsort(u + v):
        row, col = v[k], u[k]
        cx, cy = sx[k], sy[k]
        top = (cx, cy)
        left = (cx - size, cy + 0.42 * size)
        right = (cx + size, cy + 0.42 * size)
        front = (cx, cy + 0.84 * size)
        color = colors[levels[row, col]]
        for side, (i, j, end) in enumerate(
            [(row + 1, col, left), (row, col + 1, right)]
        ):
            outer = not mask[i, j]
            drop = floor[k] - cy if outer else (z[row, col] - z[i, j]) * depth
            if drop > 0:
                wall = (
                    ("#274953", "#396472")[side]
                    if outer
                    else (
                        ("#b36140", "#da8858")[side]
                        if levels[row, col] != levels[i, j]
                        else color
                    )
                )
                d.polygon(
                    [
                        front,
                        end,
                        (end[0], end[1] + drop + 1),
                        (front[0], front[1] + drop + 1),
                    ],
                    fill=wall,
                )
        d.polygon([top, left, front, right], fill=color)
        for i, j, end in [(row - 1, col, left), (row, col - 1, right)]:
            if ids[i, j] != ids[row, col]:
                d.line([top, end], fill=INK, width=2)
    label(
        d,
        64,
        1166,
        "6 m raster samples     /     Vertical relief exaggerated for inspection     /     Neighboring streets omitted",
        22,
        WHITE,
    )
    board.save(dest / "20_treads.png")
