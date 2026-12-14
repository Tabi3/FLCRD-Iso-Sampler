from dataclasses import dataclass


@dataclass(frozen=True)
class GeographyConfig:
    seed: int = 7
    size_m: int = 12288
    resolution_m: float = 6
    mountain_height: float = 600
    ocean_depth: float = 120
    latitude: float = 14
    wind_direction: float = 45
    seasonal_wind_reversal: bool = True
    stream_area: float = 150000
    rainfall_mm: float = 2100
    vegetation_bias: float = 0
    attempts: int = 8

    @property
    def n(self):
        return round(self.size_m / self.resolution_m)

    def __post_init__(self):
        if (
            self.seed < 0
            or self.resolution_m <= 0
            or not 256 <= self.n <= 4096
            or self.n * self.resolution_m != self.size_m
        ):
            raise ValueError(
                "Use a nonnegative seed and 256–4096 cells across with exact metric spacing"
            )
        if not (
            -90 <= self.latitude <= 90
            and self.ocean_depth >= 20
            and self.mountain_height > 0
            and self.stream_area > 0
            and self.rainfall_mm > 0
            and self.attempts > 0
        ):
            raise ValueError("Invalid climate, terrain, drainage or attempt limit")
