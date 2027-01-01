"""Offline checks for the season download helper (no network, fake fetcher)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

_SPEC = importlib.util.spec_from_file_location(
    "colab_season_download",
    Path(__file__).resolve().parents[1] / "notebooks/colab_season_download.py",
)
season = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(season)

DATES = season.SEASON_2026[:2]


class FakeFetch:
    """Returns a GeoTIFF whose pixel values encode absolute grid position."""

    def __init__(self, scl_value=4, fail_after=None):
        self.calls, self.scl_value, self.fail_after = [], scl_value, fail_after

    def __call__(self, payload):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise season.DownloadError("simulated outage")
        self.calls.append(payload)
        w, h = payload["output"]["width"], payload["output"]["height"]
        minx, miny, maxx, maxy = payload["input"]["bounds"]["bbox"]
        res = (maxx - minx) / w
        n = payload["evalscript"].count("s.")
        cols = (minx + res * np.arange(w)) / res
        rows = (maxy - res * np.arange(h)) / res
        base = ((cols[None, :] + rows[:, None]) % 5000 + 1).astype("uint16")
        data = np.repeat(base[None], n, axis=0)
        if '"SCL"' in payload["evalscript"]:
            data[-1] = self.scl_value
        with MemoryFile() as mem:
            with mem.open(driver="GTiff", dtype="uint16", count=n, width=w, height=h,
                          crs="EPSG:32635",
                          transform=from_origin(minx, maxy, res, res)) as dst:
                dst.write(data)
            return mem.read()


def test_grids_are_native_aligned():
    bbox10, w10, h10 = season.grid_for(10)
    assert bbox10 == season.BBOX_10M and (w10, h10) == (3067, 2672)
    bbox20, w20, h20 = season.grid_for(20)
    ox, oy = season.S2_GRID_ORIGIN
    assert (bbox20[0] - ox) % 20 == 0 and (oy - bbox20[3]) % 20 == 0
    assert bbox20[0] <= bbox10[0] and bbox20[1] <= bbox10[1]
    assert bbox20[2] >= bbox10[2] and bbox20[3] >= bbox10[3]
    assert max(w20, h20) <= season.MAX_PROCESS_DIM


def test_plan_stays_inside_default_caps():
    p = season.plan()
    assert p["dates"] == 19 and p["requests_per_date"] == 5
    assert p["total_requests"] <= season.DEFAULT_MAX_REQUESTS
    days = [d for d, _, _ in season.SEASON_2026]
    assert days == sorted(set(days))
    assert all(sid[11:19] == d.replace("-", "") for d, sid, _ in season.SEASON_2026)


def test_payload_is_explicit():
    p = season.process_payload((0, 0, 10, 10), 1, 1, "2026-06-10", ["B02", "SCL"])
    proc = p["input"]["data"][0]["processing"]
    assert proc == {"harmonizeValues": True, "upsampling": "NEAREST",
                    "downsampling": "NEAREST"}
    assert p["input"]["data"][0]["dataFilter"]["timeRange"]["from"].startswith("2026-06-10")


def test_run_mosaics_tiles_and_resumes(tmp_path):
    fetch = FakeFetch()
    out = season.run(tmp_path, fetch=fetch, dates=DATES, log=lambda *_: None)
    assert out["downloaded"] == [d for d, _, _ in DATES]
    assert len(fetch.calls) == 10 and out["requests_used"] == 10

    with rasterio.open(tmp_path / "S2_20260111_10m.tif") as src:
        assert (src.count, src.width, src.height) == (5, 3067, 2672)
        assert src.crs.to_epsg() == 32635 and src.descriptions[-1] == "SCL"
        assert src.transform.c == season.BBOX_10M[0] and src.transform.f == season.BBOX_10M[3]
        band = src.read(1)
        # seam continuity: value depends only on absolute position
        cols = (season.BBOX_10M[0] + 10 * np.arange(src.width)) / 10
        rows = (season.BBOX_10M[3] - 10 * np.arange(src.height)) / 10
        expected = ((cols[None, :] + rows[:, None]) % 5000 + 1).astype("uint16")
        assert np.array_equal(band, expected)
    with rasterio.open(tmp_path / "S2_20260111_20m.tif") as src:
        assert src.count == 6 and src.res == (20.0, 20.0)
        assert src.descriptions == tuple(season.BANDS_20M)

    rec = json.loads((tmp_path / "S2_20260111_record.json").read_text())
    assert rec["files"]["10m"]["quality"]["usable_fraction"] == 1.0
    assert not list(tmp_path.glob("*.part"))

    again = FakeFetch()
    out2 = season.run(tmp_path, fetch=again, dates=DATES, log=lambda *_: None)
    assert again.calls == [] and out2["skipped"] == [d for d, _, _ in DATES]


def test_interrupted_date_is_redone_and_corruption_detected(tmp_path):
    with pytest.raises(season.DownloadError, match="simulated"):
        season.run(tmp_path, fetch=FakeFetch(fail_after=7), dates=DATES, log=lambda *_: None)
    assert (tmp_path / "S2_20260111_record.json").exists()
    assert not (tmp_path / "S2_20260225_record.json").exists()

    fetch = FakeFetch()
    season.run(tmp_path, fetch=fetch, dates=DATES, log=lambda *_: None)
    assert len(fetch.calls) == 5          # only the unfinished date

    target = tmp_path / "S2_20260225_20m.tif"
    raw = bytearray(target.read_bytes())
    raw[-1] ^= 0xFF
    target.write_bytes(bytes(raw))
    fetch = FakeFetch()
    season.run(tmp_path, fetch=fetch, dates=DATES, log=lambda *_: None)
    assert len(fetch.calls) == 5          # corrupted date fetched again


def test_request_cap_stops_before_sending(tmp_path):
    fetch = FakeFetch()
    with pytest.raises(season.DownloadError, match="request cap"):
        season.run(tmp_path, fetch=fetch, dates=DATES, max_requests=3, log=lambda *_: None)
    assert len(fetch.calls) == 3


def test_bad_scl_is_rejected(tmp_path):
    with pytest.raises(season.DownloadError, match="SCL code"):
        season.run(tmp_path, fetch=FakeFetch(scl_value=99), dates=DATES[:1],
                   log=lambda *_: None)
    assert not (tmp_path / "S2_20260111_record.json").exists()
