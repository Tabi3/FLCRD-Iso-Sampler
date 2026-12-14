"""Piecewise linear, grade-constrained rail and road profiles in metres."""

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from shapely import LineString

from .layout import Corridor, index, networks, xy


class Profile:
    def __init__(
        self,
        sections,
        stops,
        design,
        n,
        corridor,
        z,
        step,
        wet,
        water_level,
        previous,
        canals=None,
    ):
        self.sections = []
        self.design = design
        self.ends = {}
        self.rows = []
        self.z = []
        self.smooth = []
        self.bounds = []
        self.cross = []
        for cells, services in sections:
            raw = np.array([xy(i, n) for i in cells])
            p, r = corridor.fit(raw, design)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            ground = z[index(p, len(z), step)]
            take = np.unique(np.r_[np.arange(0, len(p) - 1, 6), len(p) - 1])
            ids = []
            for t in take:
                key = cells[0] if t == 0 else cells[-1] if t == len(p) - 1 else None
                if key is not None and key in self.ends:
                    ids.append(self.ends[key])
                else:
                    ids.append(len(self.z))
                    if key is not None:
                        self.ends[key] = ids[-1]
                    self.z.append(float(ground[t]))
            ids = np.array(ids)
            lengths = np.diff(s[take])
            for j, d in enumerate(lengths):
                station = design.mode in ("rail", "metro", "tram") and (
                    (cells[0] in stops and s[take[j]] < 32)
                    or (cells[-1] in stops and s[-1] - s[take[j + 1]] < 32)
                )
                limit = d * (0.002 if station else design.grade)
                self.rows.append(({ids[j]: 1, ids[j + 1]: -1}, limit))
            for j in range(1, len(ids) - 1):
                l1, l2 = lengths[j - 1 : j + 1]
                self.smooth.append(
                    {ids[j - 1]: 1 / l1, ids[j]: -1 / l1 - 1 / l2, ids[j + 1]: 1 / l2}
                )
            section = {
                "mode": design.mode,
                "start": cells[0],
                "end": cells[-1],
                "services": services,
                "points": p,
                "length": s,
                "ground": ground,
                "ids": ids,
                "take": take,
                "radius": r,
                "width": design.width,
            }
            self.sections.append(section)
            # Resolve water and prior structures as contiguous spans. Include both
            # flanking control points so interpolated values respect the envelope.
            ij = index(p, len(z), step)
            water = wet[ij]
            top = water_level[ij] + 6
            bottom = ground - 10
            if canals is not None:
                near, high, low = canals.bounds(p, design.width)
                section["canal_span"] = near
                top[near] = np.maximum(top[near], high[near])
                bottom[near] = np.minimum(bottom[near], low[near])
                water |= near
            self.avoid(section, water, top, bottom)
            for other in previous:
                threshold = (design.width + other["width"]) / 2 + 3.1
                distances, nearest = other["tree"].query(p)
                h = other["height"][nearest]
                self.avoid(section, distances <= threshold, h + 9, h - 9)
            for other in self.sections[:-1]:
                l = LineString(p)
                m = LineString(other["points"])
                if not l.crosses(m):
                    continue
                near = cKDTree(other["points"]).query(p)
                close = near[0] < design.width + 3
                for lo, hi in runs(close):
                    if lo == 0 or hi == len(p):
                        continue
                    j = (lo + hi) // 2
                    i = near[1][j]
                    b = other["ids"][np.argmin(abs(other["take"] - i))]
                    a = ids[np.argmin(abs(take - j))]
                    if a != b:
                        self.cross.append((a, b))
        self.solve()
        for section in self.sections:
            take = section.pop("take")
            ids = section.pop("ids")
            s = section["length"]
            section["height"] = np.interp(s, s[take], self.solution[ids])
            section["tree"] = cKDTree(section["points"])

    def avoid(self, section, mask, above, below):
        take = section["take"]
        for lo, hi in runs(mask):
            left = max(0, take.searchsorted(lo) - 1)
            right = min(len(take) - 1, take.searchsorted(hi - 1))
            interval = section["ids"][left : right + 1]
            top = []
            bottom = []
            for j in range(left, right + 1):
                part = slice(
                    max(lo, take[max(0, j - 1)]),
                    min(hi, take[min(len(take) - 1, j + 1)] + 1),
                )
                top.append(above[part].max())
                bottom.append(below[part].min())
            self.bounds.append((interval, np.asarray(top), np.asarray(bottom)))

    def solve(self):
        # Minimise absolute earthwork and changes of gradient. Endpoints at
        # junctions share one elevation variable across every incident edge.
        m = len(self.z)
        k = len(self.smooth)
        costs = np.r_[np.zeros(m), np.ones(m), np.full(k, 450.0)]
        rows = []
        cols = []
        data = []
        rhs = []

        def row(terms, limit):
            for i, w in terms.items():
                rows.append(len(rhs))
                cols.append(i)
                data.append(w)
            rhs.append(limit)

        for sign in (-1, 1):
            for i, h in enumerate(self.z):
                row({i: sign, m + i: -1}, sign * h)
            for terms, d in self.rows:
                row({i: sign * w for i, w in terms.items()}, d)
            for j, terms in enumerate(self.smooth):
                eq = {i: sign * w for i, w in terms.items()}
                eq[2 * m + j] = -1
                row(eq, 0)

        def fit(low, high):
            if np.any(low > high):
                return None
            A = sparse.csr_matrix((data, (rows, cols)), shape=(len(rhs), len(costs)))
            res = linprog(
                costs,
                A_ub=A,
                b_ub=rhs,
                bounds=np.column_stack(
                    (np.r_[low, np.zeros(m + k)], np.r_[high, np.full(m + k, np.inf)])
                ),
                method="highs",
            )
            return res.x[:m] if res.success else None

        low = np.full(m, -np.inf)
        high = -low
        base = fit(low, high)
        if base is None:
            raise ValueError("Grade model infeasible")
        for a, b in self.cross:
            if base[a] > base[b]:
                a, b = b, a
            row({a: 1, b: -1}, -10)

        def attempt(preferred):
            lo = low.copy()
            hi = high.copy()
            for ids, top, bottom in self.bounds:
                if not preferred or (top + bottom - 2 * base[ids]).mean() < 0:
                    np.maximum.at(lo, ids, top)
                else:
                    np.minimum.at(hi, ids, bottom)
            return fit(lo, hi)

        self.solution = attempt(True)
        if self.solution is None:
            # In narrow valleys adjacent constraints may require a continuous
            # viaduct or tunnel. Compare both feasible alternatives by deviation.
            above = attempt(False)
            for ids, _, bottom in self.bounds:
                np.minimum.at(high, ids, bottom)
            below = fit(low, high)
            options = [x for x in (above, below) if x is not None]
            if not options:
                raise ValueError(f"Conflicting clearances for {self.design.mode}")
            self.solution = min(options, key=lambda x: abs(x - self.z).mean())


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def align(plan, z, step, wet, water_level, canals=None):
    corridor = Corridor(plan.layers, plan.terrain_graph)
    sections = []
    for design, stops, chains, n in networks(plan):
        model = Profile(
            chains,
            stops,
            design,
            n,
            corridor,
            z,
            step,
            wet,
            water_level,
            sections,
            canals,
        )
        sections.extend(model.sections)
    return sections
