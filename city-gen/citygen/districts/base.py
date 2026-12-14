"""Read-only inputs shared by all district passes."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np

from citygen.infrastructure import load_plan


@dataclass(frozen=True)
class DistrictConfig:
    seed: int = 7
    layout: str = "hybrid"
    graph_trials: int = 12
    station_links: int = -1
    resilience_weight: float = 0.35
    orientation_step: int = 15
    quad_preference: float = 0.85
    pole_density: float = 0.15
    terrace_step: float = 0.4
    tread_run: float = 60
    terrace_intensity: float = 0.75
    natural_terrain_bias: float = 0.65
    modularity: float = 0.85
    wind_alignment: float = 0.70
    transit_priority: float = 0.90
    arterial_density: float = 1.0
    drainage_grade: float = 0.008
    max_grade: float = 0.065
    min_bench_m2: float = 900
    plot_scale: float = 1.0
    plot_aspect: float = 1.75

    def __post_init__(self):
        if (
            self.seed < 0
            or self.layout not in ("hybrid", "quad", "voronoi", "graph")
            or type(self.graph_trials) is not int
            or type(self.station_links) is not int
            or not -1 <= self.station_links <= 200
            or not 1 <= self.graph_trials <= 128
            or not 0 <= self.resilience_weight <= 5
            or self.orientation_step <= 0
            or 90 % self.orientation_step
        ):
            raise ValueError("Invalid district seed, layout or orientation")
        if not all(
            0 <= v <= 1
            for v in (
                self.quad_preference,
                self.pole_density,
                self.terrace_intensity,
                self.natural_terrain_bias,
                self.modularity,
                self.wind_alignment,
                self.transit_priority,
            )
        ):
            raise ValueError("Expected fractional district controls")
        if not (
            0 <= self.terrace_step <= 24
            and 12 <= self.tread_run <= 480
            and 0.4 <= self.arterial_density <= 2
            and 0.005 <= self.drainage_grade <= 0.02
            and 0.02 <= self.max_grade <= 0.12
            and 1 <= self.plot_aspect <= 4
            and 0.4 <= self.plot_scale <= 3
            and 500 <= self.min_bench_m2 <= 50000
        ):
            raise ValueError("Invalid design dimensions")


EXTRA = [
    "central",
    "axis",
    "breeze",
    "population",
    "employment",
    "settlement",
    "agglomeration",
    "use",
    "transit_access",
    "ventilation_corridor",
    "park",
    "grade_target",
    "residential",
    "research",
    "leisure",
    "civic",
    "logistics",
    "business",
]


def load_infrastructure(region, regional, infrastructure):
    parent = load_plan(region, regional)
    folder = Path(infrastructure)
    meta = json.loads((folder / "metadata.json").read_text())
    data = json.loads((folder / "graph.json").read_text())
    if (
        meta["geography"]
        != json.loads((Path(region) / "metadata.json").read_text())["config"]
    ):
        raise ValueError("Mismatched stage inputs")
    with np.load(Path(regional) / "layers.npz") as f:
        parent.layers.update({k: f[k] for k in EXTRA})
    graph = nx.Graph()
    for name, v in data["nodes"].items():
        graph.add_node(name, **v)
    for edge in data["edges"]:
        graph.add_edge(edge.pop("start"), edge.pop("end"), **edge)
    for node in parent.nodes:
        if graph.nodes["hub/" + str(node["id"])]["xyz"][:2] != [node["x"], node["y"]]:
            raise ValueError("Regional and infrastructure hubs differ")
    with np.load(folder / "layers.npz") as f:
        layers = {
            k: f[k]
            for k in f.files
            if k
            not in (
                "runoff",
                "conditioned",
                "watershed",
                "receiver",
                "catchment",
                "stream_order",
                "width",
                "water_depth",
                "cut",
                "fill",
            )
        }
    features = json.loads((folder / "infrastructure.geojson").read_text())["features"]
    sections = []
    stations = []
    for item in features:
        props = item["properties"]
        if props["kind"] == "alignment":
            pts = np.array(item["geometry"]["coordinates"])
            sections.append(
                {
                    "mode": props["mode"],
                    "start": props["start"],
                    "end": props["end"],
                    "points": pts[:, :2],
                    "height": pts[:, 2],
                    "width": props["width_m"],
                }
            )
        if props["kind"] == "station":
            stations.append(props["node"])
    return SimpleNamespace(
        plan=parent,
        config=SimpleNamespace(**meta["design"]),
        layers=layers,
        step=parent.geography.config.resolution_m,
        graph=graph,
        stations=stations,
        sections=sections,
    )
