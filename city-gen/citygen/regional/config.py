import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RegionalConfig:
    seed: int = 7
    urban_coverage: float = 0.55
    core_area_share: float = 0.50
    transit_priority: float = 0.85
    verticality: float = 0.65
    terraform_intensity: float = 0.70
    orientation_step: int = 15
    population: int | None = None
    concentration: float = 0.55
    merge_distance: float = 1
    max_travel_m: float = 22000
    industry: float = 0.5
    mixed_use: float = 0.6
    ecology: float = 0.6
    canal_preference: float = 0.65
    wind_alignment: float = 0.7
    randomness: float = 0.45
    symmetry: float = 0

    def __post_init__(self):
        for name, v in vars(self).items():
            if name in (
                "population",
                "seed",
                "max_travel_m",
                "merge_distance",
                "orientation_step",
            ):
                continue
            if not 0 <= v <= 1:
                raise ValueError(name)
        if (
            self.seed < 0
            or self.urban_coverage == 0
            or self.orientation_step <= 0
            or 180 % self.orientation_step
            or self.population is not None
            and self.population <= 0
            or not all(
                math.isfinite(v) and v > 0
                for v in (self.merge_distance, self.max_travel_m)
            )
        ):
            raise ValueError("Invalid regional parameters")
