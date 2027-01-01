# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "pandas",
#     "pyarrow",
#     "pyproj",
#     "rasterio",
#     "shapely",
# ]
# ///
"""Commercial-clean AlphaEarth Foundations (CC BY 4.0) COG reader & reducer.

Handles:
- Public Source Cooperative spatial index (`aef_index.parquet`) with GCS/SourceCoop HTTPS URLs
- South-up (transform.e > 0) and north-up (transform.e < 0) GeoTIFF tiles aligned onto north-up UTM grids
- Parallel band reading for band-interleaved 64-band ZSTD int8 COGs
- Exact non-linear int8 dequantization matching official `aef_vector_sampler.py`
- Vectorized L2-normalized parcel mean embedding reduction
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from pathlib import Path
import threading
import time
import urllib.request

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

INDEX_URL = "https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet"
GCS_BASE = "https://storage.googleapis.com/alphaearth_foundations/satellite_embedding/v1/annual"
SOURCE_COOP_BASE = "https://data.source.coop/tge-labs/aef/v1/annual"
S3_PREFIX = "s3://us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/"
INDEX_COLUMNS = [
    "crs",
    "path",
    "year",
    "utm_zone",
    "utm_west",
    "utm_south",
    "utm_east",
    "utm_north",
    "wgs84_west",
    "wgs84_south",
    "wgs84_east",
    "wgs84_north",
]
N_BANDS = 64
NODATA_INT8 = -128
_GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    GDAL_HTTP_MULTIRANGE="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_HTTP_TIMEOUT="45",
    GDAL_HTTP_MAX_RETRY="3",
    GDAL_HTTP_RETRY_DELAY="2",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff,.tif",
    VSI_CACHE="TRUE",
    VSI_CACHE_SIZE="67108864",
)


def ensure_index(cache_dir: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Download and cache `aef_index.parquet` if missing, returning selected columns."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "aef_index.parquet"
    if not index_path.exists() or index_path.stat().st_size < 1_000_000:
        tmp = index_path.with_suffix(".parquet.part")
        req = urllib.request.Request(INDEX_URL, headers={"User-Agent": "sentinel-crop-pipeline/aef"})
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(index_path)
    cols = columns if columns is not None else INDEX_COLUMNS
    return pd.read_parquet(index_path, columns=cols)


def tile_relpath(path: str) -> str:
    """Normalize an index path/URL to `{year}/{utm_zone}/{filename}`."""
    s = str(path).strip()
    for prefix in (S3_PREFIX, SOURCE_COOP_BASE + "/", GCS_BASE + "/"):
        if s.startswith(prefix):
            return s[len(prefix):]
    marker = "/v1/annual/"
    if marker in s:
        return s.split(marker, 1)[1]
    return s.lstrip("/")


def tile_https_url(path: str, prefer_gcs: bool = True) -> str:
    """Convert index path to direct HTTPS COG URL (GCS by default, Source Coop fallback)."""
    rel = tile_relpath(path)
    base = GCS_BASE if prefer_gcs else SOURCE_COOP_BASE
    return f"{base}/{rel}"


def tile_url_candidates(path: str, prefer_gcs: bool = True) -> list[str]:
    """Return ordered `[primary_url, fallback_url]` for a tile path."""
    if path.startswith("/") or (len(path) > 2 and path[1] == ":" and Path(path).exists()):
        return [path]
    if path.startswith("file://"):
        return [path]
    rel = tile_relpath(path)
    primary = f"{GCS_BASE if prefer_gcs else SOURCE_COOP_BASE}/{rel}"
    secondary = f"{SOURCE_COOP_BASE if prefer_gcs else GCS_BASE}/{rel}"
    return [primary, secondary]


def find_utm_tiles(
    index_df: pd.DataFrame,
    year: int,
    epsg: int,
    bbox_utm: tuple[float, float, float, float],
) -> pd.DataFrame:
    """Filter index rows intersecting a UTM bounding box `(x0, y0, x1, y1)` for a year/EPSG."""
    x0, y0, x1, y1 = bbox_utm
    # Support both `EPSG:32635` string and integer CRS formats
    crs_str = index_df["crs"].astype(str)
    utm_zone = f"{epsg - 32600}N" if 32601 <= epsg <= 32660 else f"{epsg - 32700}S"
    mask = (
        (index_df["year"] == year)
        & ((crs_str == f"EPSG:{epsg}") | (crs_str == str(epsg)) | (index_df["utm_zone"].astype(str) == utm_zone))
        & (index_df["utm_east"] > x0)
        & (index_df["utm_west"] < x1)
        & (index_df["utm_north"] > y0)
        & (index_df["utm_south"] < y1)
    )
    return index_df.loc[mask].copy()


def _is_remote(url: str) -> bool:
    return url.startswith("http://") or url.startswith("https://") or url.startswith("/vsicurl/")


def _gdal_path(url: str) -> str:
    if url.startswith("http://") or url.startswith("https://"):
        return "/vsicurl/" + url
    return url


def _is_aligned_grid(transform: Affine, x0: float, y0: float, x1: float, y1: float, res: float, tol: float = 1e-3) -> bool:
    """Return True if source transform is axis-aligned with |a|=|e|=res and snapped to target bbox."""
    if abs(transform.b) > tol or abs(transform.d) > tol:
        return False
    if abs(abs(transform.a) - res) > tol or abs(abs(transform.e) - res) > tol:
        return False
    if transform.a <= 0:
        return False
    dx = (x0 - transform.c) / transform.a
    dy = (y0 - transform.f) / transform.e
    return abs(dx - round(dx)) < 1e-3 and abs(dy - round(dy)) < 1e-3


def _read_band_group_from_tile(
    url_candidates: list[str],
    band_indices: list[int],
    epsg: int,
    bbox_utm: tuple[float, float, float, float],
    target_transform: Affine,
    height: int,
    width: int,
    res: float,
    tls: threading.local,
) -> tuple[list[int], np.ndarray, tuple[int, int, int, int] | None]:
    """Read a group of 1-based bands from a tile, returning `(band_indices, data, (tr0,tr1,tc0,tc1))`.

    Reuses a thread-local rasterio handle per URL when possible for HTTP keep-alive speed.
    """
    x0, y0, x1, y1 = bbox_utm
    last_err: Exception | None = None
    for cand in url_candidates:
        gpath = _gdal_path(cand)
        env_ctx = rasterio.Env(**_GDAL_ENV) if _is_remote(cand) else rasterio.Env()
        for attempt in range(3):
            try:
                handles = getattr(tls, "handles", None)
                if handles is None:
                    handles = {}
                    tls.handles = handles
                with env_ctx:
                    ds = handles.get(gpath)
                    if ds is None or ds.closed:
                        ds = rasterio.open(gpath)
                        handles[gpath] = ds
                    bounds = ds.bounds
                    sx_min = min(bounds.left, bounds.right)
                    sx_max = max(bounds.left, bounds.right)
                    sy_min = min(bounds.bottom, bounds.top)
                    sy_max = max(bounds.bottom, bounds.top)
                    ix0, iy0 = max(x0, sx_min), max(y0, sy_min)
                    ix1, iy1 = min(x1, sx_max), min(y1, sy_max)
                    if ix0 >= ix1 or iy0 >= iy1:
                        return band_indices, np.empty((0, 0, 0), dtype=np.int8), None

                    t = ds.transform
                    if _is_aligned_grid(t, x0, y0, x1, y1, res) and (ds.crs is None or ds.crs.to_epsg() == epsg):
                        tc0 = int(round((ix0 - x0) / res))
                        tc1 = int(round((ix1 - x0) / res))
                        tr0 = int(round((y1 - iy1) / res))
                        tr1 = int(round((y1 - iy0) / res))
                        sc0 = int(round((ix0 - t.c) / t.a))
                        sc1 = int(round((ix1 - t.c) / t.a))
                        if t.e > 0:
                            # South-up GeoTIFF: row 0 is at minimum Y (t.f)
                            sr0 = int(round((iy0 - t.f) / t.e))
                            sr1 = int(round((iy1 - t.f) / t.e))
                            flip_y = True
                        else:
                            # Standard north-up GeoTIFF: row 0 is at maximum Y (t.f)
                            sr0 = int(round((iy1 - t.f) / t.e))
                            sr1 = int(round((iy0 - t.f) / t.e))
                            flip_y = False
                        win = Window(col_off=sc0, row_off=sr0, width=sc1 - sc0, height=sr1 - sr0)
                        arr = ds.read(band_indices, window=win, boundless=False)
                        if flip_y:
                            arr = arr[:, ::-1, :].copy()
                        expected_h, expected_w = tr1 - tr0, tc1 - tc0
                        if arr.shape != (len(band_indices), expected_h, expected_w):
                            raise RuntimeError(f"Unexpected read shape {arr.shape} vs {(len(band_indices), expected_h, expected_w)}")
                        return band_indices, arr.astype(np.int8, copy=False), (tr0, tr1, tc0, tc1)
                    else:
                        # Non-aligned or different CRS fallback via WarpedVRT
                        with WarpedVRT(
                            ds,
                            crs=f"EPSG:{epsg}",
                            transform=target_transform,
                            width=width,
                            height=height,
                            resampling=Resampling.nearest,
                            src_nodata=NODATA_INT8,
                            nodata=NODATA_INT8,
                        ) as vrt:
                            arr = vrt.read(band_indices)
                        return band_indices, arr.astype(np.int8, copy=False), (0, height, 0, width)
            except Exception as exc:
                last_err = exc
                handles = getattr(tls, "handles", {})
                old = handles.pop(gpath, None)
                if old is not None:
                    try:
                        old.close()
                    except Exception:
                        pass
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"Failed reading bands {band_indices} from {url_candidates}: {last_err}")


def read_utm_window_int8(
    tile_paths: list[str],
    epsg: int,
    bbox_utm: tuple[float, float, float, float],
    res: float = 10.0,
    max_workers: int = 12,
    prefer_gcs: bool = True,
    band_chunk: int = 4,
) -> tuple[np.ndarray, Affine]:
    """Read and seam-mosaic 64-band AlphaEarth int8 embeddings onto a north-up UTM grid.

    Returns `(arr_64hw_int8, north_up_transform)`.
    """
    x0, y0, x1, y1 = bbox_utm
    width = int(round((x1 - x0) / res))
    height = int(round((y1 - y0) / res))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid bbox {bbox_utm} for res={res}")
    target_transform = from_origin(x0, y1, res, res)
    out = np.full((N_BANDS, height, width), NODATA_INT8, dtype=np.int8)

    band_groups = [
        list(range(i, min(i + band_chunk, N_BANDS + 1)))
        for i in range(1, N_BANDS + 1, band_chunk)
    ]

    for tile_path in tile_paths:
        cands = tile_url_candidates(tile_path, prefer_gcs=prefer_gcs)
        created_handles: list[object] = []
        lock = threading.Lock()
        tls = threading.local()

        def _worker(bg: list[int]):
            res_tuple = _read_band_group_from_tile(
                cands, bg, epsg, bbox_utm, target_transform, height, width, res, tls
            )
            return res_tuple

        def _worker_tracked(bg: list[int]):
            out_t = _worker(bg)
            handles = getattr(tls, "handles", None)
            if handles:
                with lock:
                    for h in handles.values():
                        if h not in created_handles:
                            created_handles.append(h)
            return out_t

        try:
            if len(band_groups) == 1 or max_workers <= 1:
                for bg in band_groups:
                    bidx, arr, sl = _worker_tracked(bg)
                    if sl is None:
                        continue
                    tr0, tr1, tc0, tc1 = sl
                    b0 = [b - 1 for b in bidx]
                    target_slice = out[b0, tr0:tr1, tc0:tc1]
                    fill = target_slice == NODATA_INT8
                    target_slice[fill] = arr[fill]
                    out[b0, tr0:tr1, tc0:tc1] = target_slice
            else:
                with ThreadPoolExecutor(max_workers=min(max_workers, len(band_groups))) as pool:
                    futs = [pool.submit(_worker_tracked, bg) for bg in band_groups]
                    for fut in as_completed(futs):
                        bidx, arr, sl = fut.result()
                        if sl is None:
                            continue
                        tr0, tr1, tc0, tc1 = sl
                        b0 = [b - 1 for b in bidx]
                        target_slice = out[b0, tr0:tr1, tc0:tc1]
                        fill = target_slice == NODATA_INT8
                        target_slice[fill] = arr[fill]
                        out[b0, tr0:tr1, tc0:tc1] = target_slice
        finally:
            for h in created_handles:
                try:
                    h.close()
                except Exception:
                    pass

    return out, target_transform


def dequantize_int8(raw: np.ndarray) -> np.ndarray:
    """Exact non-linear dequantization matching official `aef_vector_sampler.py`.

    Formula: `sign(x) * (x / 127.5)^2` with `-128` mapped to `NaN`.
    """
    raw_arr = np.asarray(raw)
    valid = raw_arr != NODATA_INT8
    f = raw_arr.astype(np.float32)
    out = np.full(f.shape, np.nan, dtype=np.float32)
    if valid.any():
        fv = f[valid]
        out[valid] = np.sign(fv) * ((fv / 127.5) ** 2)
    return out


def valid_pixel_mask_int8(raw_64hw: np.ndarray) -> np.ndarray:
    """Boolean `(H, W)` mask where all 64 bands are valid (`!= -128`)."""
    return np.all(raw_64hw != NODATA_INT8, axis=0)


def reduce_parcel_embeddings(
    emb_64hw: np.ndarray,
    index_hw: np.ndarray,
    n_parcels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized L2-normalized mean embeddings per parcel.

    Accepts either dequantized float `emb_64hw` (NaN = invalid) OR raw `int8` (-128 = invalid).
    Returns `(emb_n64_float32, valid_px_count_int32)`.
    """
    if emb_64hw.dtype == np.int8:
        valid = valid_pixel_mask_int8(emb_64hw)
        use = (index_hw >= 0) & (index_hw < n_parcels) & valid
        if not use.any():
            return np.full((n_parcels, N_BANDS), np.nan, dtype=np.float32), np.zeros(n_parcels, dtype=np.int32)
        ids = index_hw[use].astype(np.int64, copy=False)
        vals = dequantize_int8(emb_64hw[:, use])  # (64, M) float32
    else:
        valid = np.all(np.isfinite(emb_64hw), axis=0)
        use = (index_hw >= 0) & (index_hw < n_parcels) & valid
        if not use.any():
            return np.full((n_parcels, N_BANDS), np.nan, dtype=np.float32), np.zeros(n_parcels, dtype=np.int32)
        ids = index_hw[use].astype(np.int64, copy=False)
        vals = emb_64hw[:, use].astype(np.float32, copy=False)

    counts = np.bincount(ids, minlength=n_parcels).astype(np.int32)
    sums = np.empty((n_parcels, N_BANDS), dtype=np.float64)
    for b in range(N_BANDS):
        sums[:, b] = np.bincount(ids, weights=vals[b], minlength=n_parcels)

    out = np.full((n_parcels, N_BANDS), np.nan, dtype=np.float32)
    ok = counts > 0
    means = sums[ok] / counts[ok, None]
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    nz = (norms[:, 0] > 0) & np.isfinite(norms[:, 0])
    ok_idx = np.flatnonzero(ok)[nz]
    out[ok_idx] = (means[nz] / norms[nz]).astype(np.float32)
    return out, counts
