import numpy as np


def validate(a, c):
    sea = a["ocean"]
    area = a["catchment"]
    outlet = sea & (area > 0)
    if area[sea].sum() != (~sea).sum():
        raise ValueError("Drainage mass balance failed")
    if not np.isclose(
        a["runoff"][sea].sum(dtype="d"),
        a["rainfall"][~sea].sum(dtype="d") * c.resolution_m**2 / 1000,
        rtol=0.0001,
    ):
        raise ValueError("Runoff mass balance failed")
    receiver = a["receiver"].ravel()
    values = a["conditioned"].ravel()
    for start in range(0, receiver.size, 262144):
        p = slice(start, start + 262144)
        j = receiver[p]
        if np.any((j >= 0) & (values[p] < values[j])):
            raise ValueError("Uphill drainage")
        if np.any((j >= 0) & ~sea.ravel()[j] & (area.ravel()[p] >= area.ravel()[j])):
            raise ValueError("Receiver cycle or missing contributing area")
    fraction = float(area.max() / sea.size)
    if fraction < 0.025:
        raise ValueError("Insufficient river catchment")
    if not (a["stream_order"][outlet].max() > 0):
        raise ValueError("No river mouth")
    if np.any(a["wind_axis"] % 15):
        raise ValueError("Invalid planning axis")
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ValueError("Invalid numeric layer")
    return {
        "largest_catchment_km2": float(area.max() * c.resolution_m**2 / 1e6),
        "highest_order": int(a["stream_order"].max()),
        "summit_m": float(a["elevation"].max()),
        "lake_km2": float(a["lake"].sum() * c.resolution_m**2 / 1e6),
    }
