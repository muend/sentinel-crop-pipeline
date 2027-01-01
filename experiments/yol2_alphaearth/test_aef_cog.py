# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "pandas",
#     "pyarrow",
#     "pyproj",
#     "pytest",
#     "rasterio",
#     "shapely",
# ]
# ///
"""Unit tests for `aef_cog.py` (south-up orientation, seam mosaic, dequantization, L2 norm)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aef_cog  # noqa: E402


def _write_south_up_tile(path: Path, x0: float, y_south: float, data_64hw_north_up: np.ndarray, res: float = 10.0):
    """Write a synthetic south-up (e = +res) 64-band int8 GeoTIFF from a north-up array."""
    c, h, w = data_64hw_north_up.shape
    south_up = data_64hw_north_up[:, ::-1, :].copy()
    transform = Affine(res, 0.0, x0, 0.0, res, y_south)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=c,
        dtype="int8",
        crs="EPSG:32635",
        transform=transform,
        nodata=-128,
    ) as ds:
        ds.write(south_up)


def test_south_up_orientation_restored_to_north_up(tmp_path: Path):
    """NW/NE/SW/SE corner markers must land in exact north-up corners after reading."""
    h, w = 8, 10
    truth = np.full((64, h, w), 10, dtype=np.int8)
    # Place distinct markers in the 4 corners of north-up image
    truth[:, 0, 0] = 11   # NW (max Y, min X)
    truth[:, 0, -1] = 22  # NE (max Y, max X)
    truth[:, -1, 0] = 33  # SW (min Y, min X)
    truth[:, -1, -1] = 44 # SE (min Y, max X)
    # Distinct vertical gradient on band 0
    for r in range(h):
        truth[0, r, 1:-1] = np.int8(50 + r)

    tile = tmp_path / "south_up.tif"
    x0, y_south = 500000.0, 4200000.0
    _write_south_up_tile(tile, x0, y_south, truth, res=10.0)

    # Read sub-window as well as full window
    out, tr = aef_cog.read_utm_window_int8(
        [str(tile)],
        epsg=32635,
        bbox_utm=(x0, y_south, x0 + w * 10.0, y_south + h * 10.0),
        res=10.0,
        max_workers=4,
    )
    assert tr.a == 10.0 and tr.e == -10.0
    assert tr.c == x0 and tr.f == y_south + h * 10.0
    assert np.array_equal(out, truth)

    # Sub-window covering NW quadrant (rows 0..3, cols 0..4 in north-up -> y in [4200040, 4200080])
    sub, sub_tr = aef_cog.read_utm_window_int8(
        [str(tile)],
        epsg=32635,
        bbox_utm=(x0, y_south + 40.0, x0 + 50.0, y_south + 80.0),
        res=10.0,
        max_workers=4,
    )
    assert sub_tr.c == x0 and sub_tr.f == y_south + 80.0
    assert np.array_equal(sub, truth[:, 0:4, 0:5])


def test_multi_tile_seam_mosaic_preserves_valid_pixels(tmp_path: Path):
    """Two adjacent south-up tiles stitch seamlessly with nodata filled from neighbor."""
    left_truth = np.full((64, 6, 6), 15, dtype=np.int8)
    left_truth[:, :, -1] = -128  # seam nodata column on right edge
    right_truth = np.full((64, 6, 6), 25, dtype=np.int8)
    right_truth[:, 0, 0] = -128  # nodata corner in overlap

    t_left = tmp_path / "left.tif"
    t_right = tmp_path / "right.tif"
    _write_south_up_tile(t_left, 500000.0, 4200000.0, left_truth, res=10.0)
    # 1-column overlap at x=500050
    _write_south_up_tile(t_right, 500050.0, 4200000.0, right_truth, res=10.0)

    out, tr = aef_cog.read_utm_window_int8(
        [str(t_left), str(t_right)],
        epsg=32635,
        bbox_utm=(500000.0, 4200000.0, 500110.0, 4200060.0),
        res=10.0,
        max_workers=2,
    )
    assert tr.e == -10.0
    assert out.shape == (64, 6, 11)
    assert np.all(out[:, :, 0:5] == 15)
    # Overlapping col 5 had -128 in left, filled by right (25 except row 0 which is -128 in both)
    assert out[0, 0, 5] == -128
    assert np.all(out[:, 1:, 5] == 25)
    assert np.all(out[:, :, 6:11] == 25)


def test_dequantization_exact_formula():
    """Verify exact sign(x) * (x / 127.5)^2 formula and -128 -> NaN."""
    raw = np.array([-128, -127, -64, 0, 64, 127], dtype=np.int8)
    got = aef_cog.dequantize_int8(raw)
    assert np.isnan(got[0])
    assert got[3] == 0.0
    expected_pos = (127.0 / 127.5) ** 2
    expected_mid = (64.0 / 127.5) ** 2
    assert np.isclose(got[1], -expected_pos, atol=1e-6)
    assert np.isclose(got[2], -expected_mid, atol=1e-6)
    assert np.isclose(got[4], expected_mid, atol=1e-6)
    assert np.isclose(got[5], expected_pos, atol=1e-6)


def test_reduce_parcel_embeddings_l2_normalized_and_ignores_nodata():
    """Parcel reduction averages valid pixels only and returns exact L2 unit-norm vectors."""
    rng = np.random.default_rng(7)
    raw = rng.integers(-60, 60, size=(64, 4, 4), dtype=np.int8)
    # Corrupt one band of pixel (0, 0) to nodata
    raw[10, 0, 0] = -128
    index = np.full((4, 4), -1, dtype=np.int32)
    index[0, 0] = 0  # invalid pixel for parcel 0
    index[0, 1] = 0
    index[0, 2] = 0
    index[2:4, 2:4] = 2  # 4 valid pixels for parcel 2
    # parcel 1 intentionally empty

    emb, counts = aef_cog.reduce_parcel_embeddings(raw, index, n_parcels=3)
    assert counts.tolist() == [2, 0, 4]
    assert np.isnan(emb[1]).all()
    assert np.isclose(np.linalg.norm(emb[0]), 1.0, atol=1e-6)
    assert np.isclose(np.linalg.norm(emb[2]), 1.0, atol=1e-6)

    # Check exact match with manual computation for parcel 0
    p0_vals = aef_cog.dequantize_int8(raw[:, [0, 0], [1, 2]])
    p0_mean = p0_vals.mean(axis=1)
    p0_unit = p0_mean / np.linalg.norm(p0_mean)
    assert np.allclose(emb[0], p0_unit, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
