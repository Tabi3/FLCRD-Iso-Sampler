"""Deck plan, support reservations, movement edges and shadow maps."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import shapely as sh
from PIL import Image
from shapely.geometry import mapping


def export(p, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = p.n
    masks = {
        k: np.zeros((n, n), "uint16")
        for k in [
            "deck_id",
            "deck_z",
            "support",
            "access_hall",
            "upper_plot",
            "garden",
            "service",
            "lift",
        ]
    }
    shadows = np.zeros((3, n, n), bool)
    streets = np.zeros((n, n), bool)
    features = []
    rows = []
    changed = {}

    def add(kind, geom, **kw):
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(geom),
                "properties": dict(deck=i, kind=kind, **kw),
            }
        )

    for i, q in enumerate(p.sites, 1):
        deck = q["deck"]
        z = q["z"]
        y, x = q["y"], q["x"]
        e, north = (x + 0.5) * 6, (n - y - 0.5) * 6
        shadows[:, y, x] |= q["shade"]
        streets[y, x] |= q["public"]

        def paint(key, geom, value=i, y=y, x=x, e=e, north=north):
            hit = sh.contains_xy(geom, e, north)
            masks[key][y[hit], x[hit]] = value
            if key == "lift" and not hit.any():
                idx = np.unravel_index(
                    np.argmin(
                        (e - geom.centroid.x) ** 2 + (north - geom.centroid.y) ** 2
                    ),
                    e.shape,
                )
                masks[key][y[idx], x[idx]] = value

        paint("access_hall", q["openings"])
        add("access_hall", q["openings"], z=z)
        paint("deck_id", deck)
        paint("deck_z", deck, round((z + 200) * 50))
        add("deck", deck, z=z, underside=z - 2, road=q["road"], district_type=q["use"])
        for name in ("service", "garden"):
            paint(name, q[name])
            add(name, q[name], z=z)
        for j, wing in enumerate(q["supports"]):
            paint("support", wing)
            ground = p.a["elevation"][y, x][sh.contains_xy(wing, e, north)]
            add(
                "support",
                wing,
                wing=j,
                top=z - 2,
                base_min=float(ground.min()),
                base_max=float(ground.max()),
            )
        for j, lot in enumerate(q["lots"]):
            paint("upper_plot", lot)
            add("upper_plot", lot, z=z, entrance=f"deck/{i}/lot/{j}", area_m2=lot.area)
        for j, (core, point, ground, side) in enumerate(q["lifts"]):
            paint("lift", core)
            add("lift", core, bottom=ground, top=z)
        links = q["links"]
        reservations = list(q["supports"])
        for edge in links:
            a, b = [p.walk["nodes"][edge[k]]["xyz"] for k in ("u", "v")]
            if edge["kind"] == "lift":
                continue
            route = sh.LineString([a, b])
            add(edge["kind"] + "_path", route, start=edge["u"], end=edge["v"])
            if edge["kind"] == "approach":
                drive = sh.force_2d(route).buffer(3, cap_style="flat")
                reservations.append(drive)
                add("driveway", drive)
        for route in q["backup"]:
            if "drive" in route:
                drive = route["drive"].buffer(route["width"] / 2, cap_style="flat")
                reservations.append(drive)
                add("ramp_approach", drive)
        land = sh.union_all(reservations)
        for k in p.land.query(land, predicate="intersects"):
            key = p.plot_keys[k]
            changed[key] = changed.get(key, p.plots[key]).difference(land)
        rows.append(
            {
                "id": i,
                "street": q["road"],
                "z": z,
                "above_median": z - q["base"],
                "clearance": q["clearance"],
                "area": deck.area,
                "upper": sum(v.area for v in q["lots"]),
                "bearing": sum(v.area for v in q["supports"]),
                "garden": q["garden"].area,
                "service": q["service"].area,
                "shaded_street": q["shaded"],
                "district_type": q["use"],
                "score": q["score"],
                "taps": q["pair"],
            }
        )
    for key, geom in changed.items():
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(geom),
                "properties": {"kind": "ground_remainder", "parent": key},
            }
        )
    for key, mask in masks.items():
        Image.fromarray(mask).save(out / (key + ".png"))
    shadows[:, masks["support"] > 0] = False
    for hour, layer in zip([9, 12, 15], shadows):
        Image.fromarray(layer).save(out / f"shade_{hour:02}.png")
    Image.fromarray(shadows.sum(axis=0).astype("B")).save(out / "shade_count.png")

    def total(key):
        return round(sum(r[key] for r in rows), 1)

    stats = {
        "feasible": p.count,
        "decks": len(rows),
        "upper_lots": len(rows) * 4,
        "gross_deck_m2": total("area"),
        "upper_plot_m2": total("upper"),
        "garden_m2": total("garden"),
        "support_building_m2": total("bearing"),
        "ground_reserved_m2": round(
            sum(p.plots[k].area - v.area for k, v in changed.items()), 1
        ),
        "mean_shaded_ground_m2": int(shadows.sum() * 12),
        "mean_shaded_street_m2": int((shadows & streets).sum() * 12),
        "rise_m": [
            round(v, 1)
            for v in (
                min((r["above_median"] for r in rows), default=0),
                max((r["above_median"] for r in rows), default=0),
            )
        ],
    }

    def write(file, data):
        (out / file).write_text(
            json.dumps(data, allow_nan=False, separators=(",", ":"))
        )

    from .passive import save_routes

    save_routes(p, out, write)
    stats["outage"] = p.audit
    write("platforms.geojson", {"type": "FeatureCollection", "features": features})
    write("walk.json", p.walk)
    write("delivery.json", p.delivery)
    write(
        "platforms.json",
        {
            "config": asdict(p.c),
            "stats": stats,
            "sites": rows,
            "transform": [6, 0, 0, 0, -6, n * 6],
            "deck_z": "0 outside, otherwise value / 50 - 200 metres",
            "latitude": p.meta["source"]["latitude"],
            "offsets": p.offsets.tolist(),
        },
    )
    from .podium_plate import render

    render(p, out, masks, shadows, stats)
    return stats
