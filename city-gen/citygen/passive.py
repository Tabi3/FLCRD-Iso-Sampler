"""Unpowered routes in district rights of way and occupied podium wings."""

import networkx as nx
import numpy as np
import shapely as sh
from scipy.spatial import cKDTree

from .local import pixels


def spiral(wing, xy, side, sign, row, half, ground, z, vehicle):
    """Opposite tangents allow entry from and exit toward the street axis."""
    radius, width, grade, pitch = (
        (9.0, 4.0, 0.10, 3.75) if vehicle else (8.5, 2.4, 0.06, 2.65)
    )
    rise = z - ground
    turns = np.ceil(rise / (grade * radius * 6.27) - 0.5) + 0.5
    if rise / turns < pitch:
        return
    center = wing.centroid
    if center.distance(wing.boundary) < radius + width / 2 - 0.001:
        return
    t = np.linspace(0, turns * 2 * np.pi, int(turns * 48) + 1)
    axis = xy(1, 0) - xy(0, 0)
    normal = xy(0, 1) - xy(0, 0)
    path = np.array(center.coords[0]) + radius * (
        -side * np.cos(t[:, None]) * axis + sign * np.sin(t[:, None]) * normal
    )
    return np.column_stack((path, np.linspace(ground, z, len(path))))


def flights(start, along, across, z):
    """Alternating straight stair flights with level return landings."""
    x, y, h = start
    count = 2 * int(np.ceil((z - h) / 3.6))
    path = [start]
    for i in range(count):
        a = np.array([x, y]) + (along if i % 2 else 0) + across * (i % 2)
        b = np.array([x, y]) + (along if i % 2 == 0 else 0) + across * (i % 2)
        if i:
            path.append([*a, h + (z - h) * i / count])
        path.append([*b, h + (z - h) * (i + 1) / count])
    return np.asarray(path)


def backup(p, q, xy):
    """Two stairs, a rolling route and an independently routed service ramp."""
    z, half, row = q["z"], q["half"], q["row"]
    plans = []
    axis = xy(1, 0) - xy(0, 0)
    cross = xy(0, 1) - xy(0, 0)
    for j, (core, pt, h, side) in enumerate(q["lifts"]):
        tap = np.asarray(p.walk["nodes"][q["pair"][j]]["xyz"])
        sign = 1 if (pt - q["mid"]) @ cross > 0 else -1
        idx = 2 * j + int(sign > 0)
        wing = q["supports"][idx]
        a = pt + side * 5 * axis
        stair = flights([*a, h], 3.6 * side * axis, 2 * sign * cross, z)
        if not wing.covers(sh.LineString(stair).buffer(0.85)):
            stair = flights(
                [*(pt - side * 5 * axis), h], -3.6 * side * axis, 2 * sign * cross, z
            )
        if not wing.covers(sh.LineString(stair).buffer(0.85)):
            return
        path = np.vstack([tap, stair, [*pt, z]])
        plans.append(
            {
                "kind": "stair",
                "j": j,
                "lot": idx,
                "path": path,
                "width": 1.7,
                "inside": stair,
            }
        )
    for vehicle_side in (0, 1):
        ramps = []
        for j, (_, pt, h, side) in enumerate(q["lifts"]):
            sign = -1 if (pt - q["mid"]) @ cross > 0 else 1
            idx = 2 * j + int(sign > 0)
            vehicle = j == vehicle_side
            wing = q["supports"][idx]
            tap = np.asarray(p.walk["nodes"][q["pair"][j]]["xyz"])
            center = np.array(wing.centroid.coords[0])
            ground = float(p.a["elevation"][pixels(center[None], p.n)][0])
            if abs(ground - tap[2]) > 4.5:
                break
            h = float(np.clip(ground, tap[2] - 0.04 * row, tap[2] + 0.04 * row))
            coil = spiral(wing, xy, side, sign, row, half, h, z, vehicle)
            if coil is None:
                break
            # Smooth lateral offset from the street to the tangent of the ramp.
            t = np.linspace(0, 1, 14)[:, None]
            run = (coil[0, :2] - tap[:2]) @ cross
            shift = (coil[0, :2] - tap[:2]) @ axis
            enter = tap[:2] + t * run * cross + (3 * t * t - 2 * t**3) * shift * axis
            radius = 9 if vehicle else 8.5
            turn = np.linspace(0, np.pi / 2, 12)
            exit_path = (
                coil[-1, :2]
                - sign * cross * radius * np.sin(turn[:, None])
                + side * axis * radius * (np.cos(turn[:, None]) - 1)
            )
            entry = xy(side * half, sign * (row - 6))
            width = 4 if vehicle else 2.4
            drive = sh.LineString(enter)
            if len(p.local_tree.query(drive, predicate="dwithin", distance=width / 2)):
                break
            if any(
                k != q["road"]
                and p.roads[k][1].distance(drive)
                < p.roads[k][0]["width"] / 2 + width / 2
                for k in p.street_tree.query(drive.buffer(24))
            ):
                break
            path = np.vstack(
                (
                    np.column_stack((enter, np.linspace(tap[2], h, len(t))))[:-1],
                    coil,
                    np.column_stack((exit_path[1:], np.full(len(turn) - 1, z))),
                    [*entry, z],
                )
            )
            ramps.append(
                {
                    "kind": "service_ramp" if vehicle else "cycle_ramp",
                    "j": j,
                    "lot": idx,
                    "path": path,
                    "width": width,
                    "inside": coil,
                    "drive": drive,
                }
            )
        if len(ramps) == 2:
            return plans + ramps


def metric(path):
    delta = np.diff(path, axis=0)
    run = np.linalg.norm(delta[:, :2], axis=1)
    return float(np.linalg.norm(delta, axis=1).sum()), float(
        np.max(np.abs(delta[:, 2]) / np.maximum(run, 1e-8))
    )


def fold(path, limit):
    """Fit three parallel ramp runs and two level landings along the incline."""
    curve = sh.LineString(path[:, :2])
    if curve.length < 30:
        return
    ends = np.linspace(3, curve.length - 3, int(curve.length / 3) + 1)
    axis = sh.get_coordinates(sh.line_interpolate_point(curve, ends))
    tangent = np.gradient(axis, axis=0)
    normal = tangent[:, ::-1] * [-1, 1] / np.linalg.norm(tangent, axis=1)[:, None]
    result = [path[0]]
    for i, offset in enumerate([-1.8, 0, 1.8]):
        arm = axis + offset * normal
        if i == 1:
            arm = arm[::-1]
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(arm, axis=0), axis=1))]
        z = path[0, 2] + (path[-1, 2] - path[0, 2]) * (i + dist / dist[-1]) / 3
        result.extend(np.column_stack((arm, z)))
    result = np.asarray([*result, path[-1]])
    if metric(result)[1] <= limit and sh.LineString(result).is_simple:
        return result


def build(p):
    """Keep original powered edges available and export a parallel passive network."""
    nodes = p.walk["nodes"]
    g = nx.Graph()
    additions = []
    p.passages = []
    stairs = []

    def xyz(k):
        return np.array(nodes[k]["xyz"])

    blocked = p.a["protected"] | p.a["water"] | p.a["canal"]

    def add(u, v, path, kind, width, deck=0):
        # Check the pavement against whole blocked raster cells in its local window.
        line = sh.LineString(path)
        x0, y0, x1, y1 = line.buffer(width / 2).bounds
        i0 = max(0, p.n - 1 - int(y1 / 6))
        j0 = max(0, int(x0 / 6))
        ii, jj = np.nonzero(blocked[i0 : p.n - int(y0 / 6), j0 : int(x1 / 6) + 1])
        if len(ii):
            x = (jj + j0) * 6
            y = (p.n - 1 - ii - i0) * 6
            if sh.dwithin(line, sh.box(x, y, x + 6, y + 6), width / 2).any():
                return
        length, grade = metric(path)
        stair = kind == "stair"
        minutes = length / (48 if stair else 75) + abs(path[-1, 2] - path[0, 2]) / (
            15 if stair else 40
        )
        rid = len(p.passages)
        p.passages.append(
            {
                "kind": kind,
                "deck": deck,
                "start": u,
                "end": v,
                "width": width,
                "length": length,
                "grade": grade,
                "path": path,
            }
        )
        van = kind == "service_ramp"
        if van:
            for a, b in ((u, v), (v, u)):
                p.delivery["edges"].append(
                    {
                        "u": a,
                        "v": b,
                        "kind": kind,
                        "deck": deck,
                        "route": rid,
                        "minutes": length / 80,
                        "metres": length,
                    }
                )
            return
        # Keep parallel powered and unpowered routes distinct in simple graphs.
        mid = f"passive/{rid}"
        line = sh.LineString(path)
        nodes[mid] = {
            "mode": "landing",
            "xyz": list(line.interpolate(0.5, normalized=True).coords[0]),
        }
        for a, b in [(u, mid), (mid, v)]:
            edge = {
                "u": a,
                "v": b,
                "kind": kind,
                "route": rid,
                "minutes": minutes / 2,
                "metres": length / 2,
                "passive": True,
                "rolling": bool(not stair and grade <= p.c.roll_grade + 1e-7),
            }
            if deck:
                edge["deck"] = deck
            additions.append(edge)
            g.add_edge(a, b, **edge)
        if stair:
            stairs.append(rid)

    def times(graph):
        stops = [k for k in graph if nodes[k]["mode"] in ("rail", "tram", "metro")]
        return (
            nx.multi_source_dijkstra_path_length(graph, stops, weight="minutes")
            if stops
            else {}
        )

    def report(values):
        return {
            "plots": sum(k.startswith("bench/") for k in values),
            "within15": int(
                sum(k.startswith("bench/") and v <= 15 for k, v in values.items())
            ),
            "upper_plots": sum(k.startswith("deck/") and "/lot/" in k for k in values),
        }

    # Baseline excludes unverified station transfers as well as powered links.
    candidates = []
    for e in p.walk["edges"]:
        u, v = e["u"], e["v"]
        k = e.get("kind")
        if k not in ("lift", "incline", None):
            g.add_edge(u, v, **e)
        if (
            k
            in (
                "incline",
                "lift",
                "ramp_walk",
                "terrace_access",
                "station_access",
                "feeder",
            )
            and "deck" not in e
        ):
            candidates.append(e)
    baseline = report(times(g))
    g.clear()
    for e in p.walk["edges"]:
        u, v = e["u"], e["v"]
        k = e.get("kind")
        if k in (
            None,
            "lift",
            "incline",
            "ramp_walk",
            "terrace_access",
            "station_access",
            "feeder",
        ):
            continue
        grade = abs(xyz(u)[2] - xyz(v)[2]) / max(e["metres"], 0.001)
        if "road" in e:
            grade = max(grade, p.roads[e["road"]][0]["grade"])
        e.update(passive=True, rolling=bool(grade <= p.c.roll_grade + 1e-7))
        g.add_edge(u, v, **e)
    # Regrade paths along the original dry alignment. Folded or missing geometry
    # never becomes a step-free edge on the basis of endpoint proximity alone.
    for e in candidates:
        u, v = e["u"], e["v"]
        if e["kind"] == "incline":
            line = p.roads[e["road"]][1]
            from shapely.ops import substring

            line = substring(
                line, line.project(sh.Point(xyz(u))), line.project(sh.Point(xyz(v)))
            )
        else:
            line = p.connections.get(frozenset((u, v)))
        if line is None or line.length < 1:
            continue
        path = np.array(line.coords)
        if np.linalg.norm(path[-1, :2] - xyz(u)[:2]) < 0.01:
            path = path[::-1].copy()
        path[0], path[-1] = xyz(u), xyz(v)
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
        keep = np.r_[True, np.diff(dist) > 0.01]
        path = path[keep]
        dist = dist[keep]
        if len(path) < 2:
            continue
        path[-1] = xyz(v)
        path[:, 2] = xyz(u)[2] + dist / dist[-1] * (xyz(v)[2] - xyz(u)[2])
        _length, grade = metric(path)
        if e["kind"] == "incline" and grade > p.c.roll_grade:
            switch = fold(path, p.c.roll_grade)
            if switch is not None:
                add(u, v, switch, "switchback", 1.6)
                # Separate the stepped path on the remaining side of the incline.
                tangent = np.gradient(path[:, :2], axis=0)
                offset = (
                    tangent[:, ::-1]
                    * [-1, 1]
                    / np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 0.001)
                )
                path[1:-1, :2] += 3.7 * offset[1:-1]
        if grade > 0.43:
            continue
        if grade <= p.c.roll_grade + 1e-7:
            kind = "graded_path"
        elif grade <= 0.10:
            kind = "footpath"
        else:
            kind = "stair"
        add(u, v, path, kind, 2.4 if kind == "graded_path" else 1.8)
    # Look for approach switchbacks within the same plot and road margin.
    for e in candidates:
        u, v = e["u"], e["v"]
        if v.startswith("bench/"):
            u, v = v, u
        if not u.startswith("bench/"):
            continue
        a, b = xyz(u), xyz(v)
        run = np.linalg.norm(a[:2] - b[:2])
        if run < 30 or abs(a[2] - b[2]) <= p.c.roll_grade * run:
            continue
        switch = fold(np.array([a, b]), p.c.roll_grade)
        if switch is None:
            continue
        line = sh.LineString(switch)
        if len(p.local_tree.query(line, predicate="dwithin", distance=1)):
            continue
        ij = pixels(sh.get_coordinates(sh.segmentize(line, 1)), p.n)
        ids = p.a["plot_id"][ij]
        if p.hard[ij].any() or np.any((ids > 0) & (ids != int(u.split("/")[1]))):
            continue
        if any(
            wing.distance(line) < 1
            for site in p.sites
            if site["deck"].distance(line) < 2
            for wing in site["supports"]
        ):
            continue
        add(u, v, switch, "switchback", 1.6)
    for e in candidates:
        u, v = e["u"], e["v"]
        if not {nodes[k]["mode"] for k in (u, v)} & {"metro", "rail", "tram"}:
            continue
        line = p.connections.get(frozenset((u, v)))
        if (
            not line
            or line.length < 30
            or abs(xyz(u)[2] - xyz(v)[2]) <= line.length * p.c.roll_grade
        ):
            continue
        path = np.array(line.coords)
        if np.linalg.norm(path[-1, :2] - xyz(u)[:2]) < 0.01:
            path = path[::-1].copy()
        path[0], path[-1] = xyz(u), xyz(v)
        option = fold(path, p.c.roll_grade)
        if option is not None and not any(
            wing.distance(sh.LineString(option)) < 1
            for site in p.sites
            if site["deck"].distance(line) < 5
            for wing in site["supports"]
        ):
            add(u, v, option, "switchback", 1.6)
    for i, q in enumerate(p.sites, 1):
        for r in q["backup"]:
            add(
                q["pair"][r["j"]],
                f"deck/{i}/lot/{r['lot']}",
                r["path"],
                r["kind"],
                r["width"],
                i,
            )

    def rolling():
        return nx.subgraph_view(g, filter_edge=lambda u, v: g[u][v]["rolling"])

    before = times(rolling())
    # Seek alternate gentle entrances to adjacent streets on the same terrace.
    keys = [k for k in nodes if nodes[k]["mode"] == "street" and k in before]
    if keys:
        tree = cKDTree([xyz(k)[:2] for k in keys])
        wings = sh.STRtree([wing for q in p.sites for wing in q["supports"]])
        for u in sorted(nodes):
            if not u.startswith("bench/") or u in before:
                continue
            a = xyz(u)
            choices = []
            for j in tree.query_ball_point(a[:2], p.c.walk_radius):
                v = keys[j]
                b = xyz(v)
                run = np.linalg.norm(a[:2] - b[:2])
                if run < 4 or abs(a[2] - b[2]) > p.c.roll_grade * run:
                    continue
                path = np.linspace(a, b, int(run) + 2)
                ij = pixels(path[:, :2], p.n)
                if (
                    p.hard[ij].any()
                    or np.max(abs(p.a["elevation"][ij] - path[:, 2])) > 2
                ):
                    continue
                ids = p.a["plot_id"][ij]
                if np.any((ids > 0) & (ids != int(u.split("/")[1]))):
                    continue
                line = sh.LineString([a, b])
                if len(wings.query(line, predicate="dwithin", distance=1.2)):
                    continue
                if len(p.local_tree.query(line, predicate="intersects")):
                    continue
                if any(
                    p.roads[k][1].distance(sh.Point(b)) > 0.05
                    for k in p.street_tree.query(line, predicate="intersects")
                ):
                    continue
                choices.append((run / 75 + before[v], v))
            if choices:
                _, v = min(choices)
                add(u, v, np.array([a, xyz(v)]), "garden_path", 2.4)
    p.walk["edges"].extend(additions)
    for e in p.walk["edges"]:
        if e.get("rolling"):
            speed = (
                75
                if e["kind"] in ("switchback", "cycle_ramp", "approach", "deck_service")
                else 180
            )
            e["cycle_minutes"] = float(
                e["metres"] / speed + abs(xyz(e["u"])[2] - xyz(e["v"])[2]) / 30
            )
    p.passive = g
    p.walk_times = times(g)
    p.roll_times = times(rolling())
    p.audit = {
        "original_outage": baseline,
        "walking": report(times(g)),
        "rolling": report(times(rolling())),
        "rolling_before_detours": report(before),
        "stairs": len(stairs),
        "connections": len(p.passages),
    }


def save_routes(p, out, write):
    from PIL import Image, ImageDraw

    from .podium_plate import GOLD, INK, WHITE, label

    layers = {
        k: Image.new("1", (p.n, p.n))
        for k in ["stairs", "step_free", "service_ramps", "switchbacks"]
    }
    pens = {k: ImageDraw.Draw(v) for k, v in layers.items()}
    features = []
    for i, r in enumerate(p.passages):
        k = r["kind"]
        coords = r["path"]
        points = [(float(x / 6), float(p.n - y / 6)) for x, y, z in coords]
        if k == "stair":
            pens["stairs"].line(points, 1)
        if k == "service_ramp":
            pens["service_ramps"].line(points, 1)
        if k == "switchback":
            pens["switchbacks"].line(points, 1)
        if k not in ("stair", "service_ramp") and r["grade"] <= p.c.roll_grade + 1e-7:
            pens["step_free"].line(points, 1)
        attrs = {a: b for a, b in r.items() if a != "path"}
        features.append(
            {
                "type": "Feature",
                "properties": dict(id=i, **attrs),
                "geometry": {
                    "type": "LineString",
                    "coordinates": coords.round(4).tolist(),
                },
            }
        )
    write("passive.geojson", {"type": "FeatureCollection", "features": features})
    for k, v in layers.items():
        v.save(out / (k + ".png"))
    # Matched plots and palette, with grey for entrances outside the station graph.
    plots = p.a["plot_id"]
    base = np.zeros((p.n, p.n, 3), "B")
    base[:] = [27, 52, 63]
    base[p.a["water"] > 0] = [30, 71, 96]
    base[p.a["road"] > 0] = [94, 116, 123]
    board = Image.new("RGB", (1860, 1220), INK)
    d = ImageDraw.Draw(board)
    label(
        d,
        45,
        28,
        "REGION    /    POWER OUTAGE     /     GROUND ENTRANCES",
        20,
        GOLD,
        True,
    )
    label(d, 44, 63, "Can you reach a station without a lift?", 42, WHITE, True)
    colors = ["#59616f", "#e8b465", "#57e1be"]
    for left, title, values in [
        (45, "On foot", p.walk_times),
        (955, "Step-free", p.roll_times),
    ]:
        rgb = base.copy()
        codes = np.zeros(int(plots.max()) + 1, dtype="B")
        for k, time in values.items():
            if k.startswith("bench/"):
                codes[int(k.split("/")[1])] = 2 if time <= 15 else 1
        for i, color in enumerate(colors):
            rgb[(plots > 0) & (codes[plots] == i)] = list(bytes.fromhex(color[1:]))
        im = Image.fromarray(rgb)
        im.save(out / ("walk_access.png" if left == 45 else "rolling_access.png"))
        label(
            d,
            left,
            139,
            f"{title}     /     {np.count_nonzero(codes):,} entrances",
            26,
            WHITE,
            True,
        )
        board.paste(im.resize((860, 860), Image.Resampling.LANCZOS), (left, 192))
    for j, (col, title) in enumerate(
        zip(
            colors,
            ["No route in this model", "More than 15 minutes", "Within 15 minutes"],
        )
    ):
        d.rectangle((46 + 590 * j, 1092, 70 + 590 * j, 1116), fill=col)
        label(d, 86 + 590 * j, 1088, title, 23)
    label(
        d,
        46,
        1154,
        "Travel times end at station nodes. Train service and station operations are outside the outage test.",
        21,
    )
    board.save(out / "outage.png")
