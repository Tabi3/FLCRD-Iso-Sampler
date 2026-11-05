import json
import subprocess
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine, from_origin

from flcrd_iso_sampler import sample_raster


def write_raster(path, data, *, crs="EPSG:32651", transform=None, nodata=255):
    transform = transform if transform is not None else from_origin(500000, 1600000, 30, 30)
    with rasterio.open(
        path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1],
        count=1, dtype=data.dtype, crs=crs, transform=transform, nodata=nodata,
    ) as dataset:
        dataset.write(data, 1)
    return path


def test_raster_workflow_masks_classes_metadata_and_outputs(tmp_path):
    data = np.ones((20, 20), dtype=np.uint8)
    data[:2] = 255
    data[2:4] = 0
    data[4:6] = 2
    source = write_raster(tmp_path / "forest.tif", data)
    output = tmp_path / "outputs" / "patches.tif"
    summary = sample_raster(source, output, 5, 20, seed=42)
    with rasterio.open(source) as original, rasterio.open(output) as labels:
        assert labels.crs == original.crs
        assert labels.transform == original.transform
        assert labels.shape == original.shape
        assert labels.dtypes == ("uint32",)
        assert labels.nodata == 0
        sampled = labels.read(1)
    assert not np.any(sampled[data != 1])
    assert summary["forest_pixel_count"] == 280
    assert summary["sampled_pixel_count"] == 56
    assert summary["forest_area_m2"] == 280 * 900
    assert summary["actual_percentage"] == 20
    assert json.loads(output.with_suffix(".summary.json").read_text()) == summary
    features = json.loads(output.with_suffix(".seeds.geojson").read_text())["features"]
    assert len(features) == 5
    for feature in features:
        props = feature["properties"]
        assert sampled[props["row"], props["column"]] == props["patch_id"]
        lon, lat = feature["geometry"]["coordinates"]
        assert 120 < lon < 126 and 10 < lat < 20
    with pytest.raises(FileExistsError):
        sample_raster(source, output, 5, 20, seed=42)
    assert sample_raster(source, output, 5, 20, seed=42, overwrite=True) == summary


def test_geographic_area_weights(tmp_path):
    data = np.ones((10, 10), dtype=np.uint8)
    source = write_raster(tmp_path / "geo.tif", data, crs="EPSG:4326", transform=from_origin(120, 65, 0.1, 4))
    summary = sample_raster(source, tmp_path / "sample.tif", 3, 30, seed=3)
    assert summary["area_method"] == "geodesic"
    assert 30 <= summary["actual_percentage"] < 32
    # Latitude-dependent cell area means percentage cannot be inferred by count.
    assert summary["actual_percentage"] != pytest.approx(summary["sampled_pixel_count"])


@pytest.mark.parametrize("crs,transform,match", [
    (None, from_origin(0, 10, 1, 1), "needs a CRS"),
    ("EPSG:4326", Affine(0.1, 0.01, 120, 0.01, -0.1, 20), "Rotated geographic"),
    ("EPSG:4326", from_origin(0, 95, 1, 1), "latitude boundaries"),
])
def test_invalid_georeferencing(tmp_path, crs, transform, match):
    source = write_raster(tmp_path / "input.tif", np.ones((5, 5), np.uint8), crs=crs, transform=transform)
    output = tmp_path / "result.tif"
    with pytest.raises(ValueError, match=match):
        sample_raster(source, output, 1, 30, seed=1)
    assert not output.exists()


def test_masked_forest_pixels_are_excluded(tmp_path):
    source = write_raster(tmp_path / "input.tif", np.ones((10, 10), np.uint8))
    with rasterio.open(source, "r+") as dataset:
        mask = np.full((10, 10), 255, np.uint8)
        mask[:2] = 0
        dataset.write_mask(mask)
    result = sample_raster(source, tmp_path / "result.tif", 2, 100, seed=5)
    assert result["forest_pixel_count"] == result["sampled_pixel_count"] == 80


def test_nonforest_and_no_outputs_on_unreachable_target(tmp_path):
    source = write_raster(tmp_path / "input.tif", np.eye(10, dtype=np.uint8))
    with pytest.raises(ValueError, match="unreachable"):
        sample_raster(source, tmp_path / "result.tif", 1, 100, seed=0)
    assert not list(tmp_path.glob("result*"))
    with pytest.raises(ValueError, match="No eligible forest"):
        sample_raster(source, tmp_path / "result.tif", 1, 10, forest_values=(9,))


def test_input_protection_and_sidecar_collision(tmp_path):
    source = write_raster(tmp_path / "input.tif", np.ones((10, 10), np.uint8))
    before = source.read_bytes()
    with pytest.raises(ValueError, match="differ from the input"):
        sample_raster(source, source, 1, 20, overwrite=True)
    assert source.read_bytes() == before
    sidecar = tmp_path / "result.summary.json"
    sidecar.write_text("user data")
    with pytest.raises(FileExistsError):
        sample_raster(source, tmp_path / "result.tif", 1, 20)
    assert sidecar.read_text() == "user data"
    assert not (tmp_path / "result.tif").exists()


def test_custom_forest_values(tmp_path):
    source = write_raster(tmp_path / "input.tif", np.full((10, 10), 2, np.uint8))
    summary = sample_raster(source, tmp_path / "result.tif", 2, 10, forest_values=(2,), seed=0)
    assert summary["sampled_pixel_count"] == 10


def test_cli_success_and_actionable_error(tmp_path):
    source = write_raster(tmp_path / "input.tif", np.ones((10, 10), np.uint8))
    command = [sys.executable, "-m", "flcrd_iso_sampler", str(source), str(tmp_path / "result.tif"), "-n", "3", "-p", "25", "--seed", "42"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "25% of forest area" in result.stdout
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode == 1
    assert "Output exists" in failed.stderr
    assert "Traceback" not in failed.stderr
