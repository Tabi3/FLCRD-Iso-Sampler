"""Canal clearances at the full width of a transport corridor."""

import numpy as np
from scipy.spatial import cKDTree

BRIDGE_GAP = 6.0
TUNNEL_COVER = 10.0


class CanalEnvelope:
    def __init__(self, canal, bed, step, depth):
        y, x = np.nonzero(canal)
        self.step = step
        self.tree = cKDTree(
            np.column_stack(((x + 0.5) * step, (len(canal) - y - 0.5) * step))
        )
        self.bottom = bed[y, x]
        self.top = self.bottom + depth

    def bounds(self, points, width):
        # Include pixel corners and half of the sampling interval so that a
        # bank cannot fall between consecutive alignment samples.
        gap = np.linalg.norm(np.diff(points, axis=0), axis=1).max(initial=0)
        radius = max(width / 2, self.step * 0.72) + self.step / np.sqrt(2) + gap / 2
        lo = np.full(len(points), np.inf)
        hi = np.full(len(points), -np.inf)
        if self.tree.n:
            for i in np.flatnonzero(self.tree.query(points)[0] <= radius):
                cells = self.tree.query_ball_point(points[i], radius)
                lo[i] = self.bottom[cells].min() - TUNNEL_COVER
                hi[i] = self.top[cells].max() + BRIDGE_GAP
        return np.isfinite(lo), hi, lo


def overlay(image, layers, idx):
    """Draw the open channel over tunnels and indicate decks over the channel."""
    canal = layers["canal"][idx]
    if not canal.any():
        return image
    from PIL import Image

    pixels = np.array(image)
    pixels[canal] = (49, 165, 204)
    pixels[canal & layers["bridge"][idx]] = (255, 210, 111)
    return Image.fromarray(pixels)


def audit(m, roads, links):
    """Check vector pavement widths and report grade-separated pixel overlaps."""
    import shapely as sh
    from scipy import ndimage as nd

    a = m.layers
    canal = a["canal"]
    y, x = np.nonzero(canal)
    step = m.step
    bank = sh.union_all(
        sh.box(
            x * step,
            (len(canal) - 1 - y) * step,
            (x + 1) * step,
            (len(canal) - y) * step,
        )
    )
    spans = []
    if len(x):
        if np.any(canal & (a["surface"] | a["supports"] | a["portals"])):
            raise ValueError(
                "Surface conflict on canal. Regenerate Stage 3 with canal clearance."
            )
        for group in (roads, links):
            for r in group:
                radius = r.get("width", 8 if r["kind"] == "ramp" else 0) / 2
                if sh.dwithin(bank, sh.LineString(r["points"][:, :2]), radius):
                    raise ValueError(f"{r['kind']} footprint reaches canal")
        for mode in ("highway", "rail", "metro", "tram", "active"):
            if mode not in a:
                continue
            ids, _ = nd.label(canal & a[mode], np.ones((3, 3)))
            for key, sl in enumerate(nd.find_objects(ids), 1):
                mask = ids[sl] == key
                dz = (a[mode + "_z"][sl] - a["elevation"][sl])[mask]
                if dz.max() <= -TUNNEL_COVER + 0.001:
                    kind = "tunnel"
                elif dz.min() >= m.config.canal_depth + BRIDGE_GAP - 0.001:
                    kind = "bridge"
                else:
                    raise ValueError(
                        f"Insufficient {mode} clearance. Regenerate Stage 3."
                    )
                spans.append(
                    {
                        "mode": mode,
                        "kind": kind,
                        "bed_gap_m": float(abs(dz).min()),
                        "pixels": int(mask.sum()),
                    }
                )
    return {
        "channel_pixels": len(x),
        "regional_crossings": spans,
        "district_streets_checked": len(roads),
        "access_links_checked": len(links),
    }
