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
"""Step 3: Stream & cache 100% Urla district AlphaEarth 2025 & 2024 + polygon embeddings.

Strictly READ-ONLY on Astra's directories and Google Drive.
Outputs:
- `data/aef_cache/urla_aef_2025_int8.tif` (64 bands, int8, ZSTD, north-up EPSG:32635)
- `data/aef_cache/urla_aef_2024_int8.tif` (64 bands, int8, ZSTD, north-up EPSG:32635)
- `data/aef_cache/urla_stability_2024_2025.tif` (float32 cosine similarity 2024 vs 2025)
- `experiments/yol2_alphaearth/outputs/urla_v1_aef_2025.csv` (171 fields)
- `experiments/yol2_alphaearth/outputs/urla_v2_aef_2025.csv` (328 fields/segments)
- `experiments/yol2_alphaearth/outputs/urla_leads_aef_2025.csv` (Z/C/K/L/B + Bademler + U001-U012 flagged blind_holdout=True)
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import Affine, from_origin
from shapely.geometry import shape
from shapely.ops import transform as shapely_transform

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DRIVE_BASE = Path("G:/Drive'ım/sentinel-crop-pipeline")
CACHE_DIR = REPO_ROOT / "data/aef_cache"
OUT_DIR = SCRIPT_DIR / "outputs"
LABELS_DIR = REPO_ROOT / "data/labels"

ORIGIN_X = 464970.0
ORIGIN_Y = 4253610.0
RES = 10.0
EPSG = 32635

sys.path.insert(0, str(SCRIPT_DIR))
import aef_cog  # noqa: E402

TO_UTM = Transformer.from_crs(4326, EPSG, always_xy=True).transform
TO_WGS = Transformer.from_crs(EPSG, 4326, always_xy=True).transform


def compute_urla_bbox(boundary_path: Path) -> tuple[float, float, float, float]:
    """Full Urla bbox padded by 100 m and snapped to exact 10 m grid aligned with v1/v2 masks."""
    geo = json.loads(boundary_path.read_text(encoding="utf-8-sig"))
    geoms = [shapely_transform(TO_UTM, shape(f["geometry"])) for f in geo["features"]]
    minx = min(g.bounds[0] for g in geoms) - 100.0
    miny = min(g.bounds[1] for g in geoms) - 100.0
    maxx = max(g.bounds[2] for g in geoms) + 100.0
    maxy = max(g.bounds[3] for g in geoms) + 100.0

    x0 = ORIGIN_X + math.floor((minx - ORIGIN_X) / RES) * RES
    x1 = ORIGIN_X + math.ceil((maxx - ORIGIN_X) / RES) * RES
    y1 = ORIGIN_Y + math.ceil((maxy - ORIGIN_Y) / RES) * RES
    y0 = ORIGIN_Y + math.floor((miny - ORIGIN_Y) / RES) * RES
    return (x0, y0, x1, y1)


def ensure_urla_year_tif(
    idx_df: pd.DataFrame,
    year: int,
    bbox: tuple[float, float, float, float],
    out_path: Path,
    max_workers: int,
    band_chunk: int,
) -> Path:
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        print(f"Using cached {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return out_path
    tiles = aef_cog.find_utm_tiles(idx_df, year, EPSG, bbox)
    if tiles.empty:
        raise RuntimeError(f"No AlphaEarth {year} tiles found for Urla bbox {bbox}")
    print(f"Streaming Urla {year} from {len(tiles)} tile(s) for bbox {bbox}...", flush=True)
    t0 = time.time()
    arr, tr = aef_cog.read_utm_window_int8(
        tiles["path"].tolist(),
        epsg=EPSG,
        bbox_utm=bbox,
        res=RES,
        max_workers=max_workers,
        prefer_gcs=True,
        band_chunk=band_chunk,
    )
    _, h, w = arr.shape
    tmp = out_path.with_suffix(".tmp.tif")
    with rasterio.open(
        tmp,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=64,
        dtype="int8",
        crs=f"EPSG:{EPSG}",
        transform=tr,
        nodata=-128,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="zstd",
        interleave="band",
    ) as ds:
        ds.write(arr)
        ds.descriptions = tuple(f"A{i:02d}" for i in range(64))
        ds.update_tags(source="Google/DeepMind AlphaEarth Foundations V1 Annual", license="CC BY 4.0", year=str(year))
    tmp.replace(out_path)
    print(f"Saved {out_path.name}: {arr.shape}, {out_path.stat().st_size / 1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)
    return out_path


def compute_stability_tif(
    tif_2024: Path,
    tif_2025: Path,
    out_stab: Path,
    land_mask_path: Path,
) -> dict:
    """Compute per-pixel 2024-2025 cosine similarity inside Urla bbox."""
    with rasterio.open(tif_2024) as d24, rasterio.open(tif_2025) as d25:
        assert d24.transform == d25.transform and d24.shape == d25.shape
        h, w = d24.shape
        tr = d24.transform
        # Land mask
        geo = json.loads(land_mask_path.read_text(encoding="utf-8-sig"))
        geoms = [shapely_transform(TO_UTM, shape(f["geometry"])) for f in geo["features"]]
        inside = geometry_mask(geoms, out_shape=(h, w), transform=tr, invert=True)

        stab = np.full((h, w), np.nan, dtype=np.float32)
        valid25_inside = 0
        valid_both_inside = 0
        sample_norms = []
        chunk_rows = 256
        for r0 in range(0, h, chunk_rows):
            r1 = min(h, r0 + chunk_rows)
            win = rasterio.windows.Window(0, r0, w, r1 - r0)
            a24 = d24.read(window=win)
            a25 = d25.read(window=win)
            v24 = aef_cog.valid_pixel_mask_int8(a24)
            v25 = aef_cog.valid_pixel_mask_int8(a25)
            both = v24 & v25
            in_sl = inside[r0:r1]
            valid25_inside += int((v25 & in_sl).sum())
            valid_both_inside += int((both & in_sl).sum())
            if both.any():
                br, bc = np.nonzero(both)
                f24 = aef_cog.dequantize_int8(a24[:, br, bc])
                f25 = aef_cog.dequantize_int8(a25[:, br, bc])
                n24 = np.linalg.norm(f24, axis=0)
                n25 = np.linalg.norm(f25, axis=0)
                ok = (n24 > 0) & (n25 > 0)
                dots = np.sum(f24[:, ok] * f25[:, ok], axis=0) / (n24[ok] * n25[ok])
                stab[r0 + br[ok], bc[ok]] = dots.astype(np.float32)
                if len(sample_norms) < 2000 and ok.any():
                    step = max(1, int(ok.sum()) // 200)
                    sample_norms.extend(n25[ok][::step].tolist())

        tmp = out_stab.with_suffix(".tmp.tif")
        with rasterio.open(
            tmp,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            dtype="float32",
            crs=f"EPSG:{EPSG}",
            transform=tr,
            nodata=np.nan,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="zstd",
        ) as out:
            out.write(stab, 1)
            out.set_band_description(1, "cosine_sim_2024_2025")
        tmp.replace(out_stab)

        inside_px = int(inside.sum())
        valid_stab = stab[inside & np.isfinite(stab)]
        stats = {
            "grid_hw": [h, w],
            "urla_inside_px": inside_px,
            "valid_2025_inside_px": valid25_inside,
            "valid_2025_pct": round(100.0 * valid25_inside / max(inside_px, 1), 2),
            "valid_both_inside_px": valid_both_inside,
            "median_pixel_l2_norm_2025": round(float(np.median(sample_norms)), 4) if sample_norms else None,
            "stability_median": round(float(np.median(valid_stab)), 4) if len(valid_stab) else None,
            "stability_p10_p90": [round(float(np.percentile(valid_stab, 10)), 4), round(float(np.percentile(valid_stab, 90)), 4)] if len(valid_stab) else None,
        }
        print("Urla AEF stats:", json.dumps(stats), flush=True)
        return stats


def _extract_polygon_row(
    raw_25: np.ndarray,
    stab: np.ndarray,
    tr: Affine,
    geom_utm,
    buffer_m: float = -7.1,
) -> tuple[np.ndarray | None, int, float, float, float]:
    """Return `(emb_64, valid_px, stab_med, lon, lat)` for a shapely UTM polygon."""
    h, w = stab.shape
    core = geom_utm.buffer(buffer_m) if buffer_m else geom_utm
    use_geom = core if (not core.is_empty and core.area > 0) else geom_utm
    minx, miny, maxx, maxy = use_geom.bounds
    c0 = max(0, int(math.floor((minx - tr.c) / tr.a)))
    c1 = min(w, int(math.ceil((maxx - tr.c) / tr.a)))
    r0 = max(0, int(math.floor((tr.f - maxy) / (-tr.e))))
    r1 = min(h, int(math.ceil((tr.f - miny) / (-tr.e))))
    lon, lat = TO_WGS(geom_utm.representative_point().x, geom_utm.representative_point().y)
    if c0 >= c1 or r0 >= r1:
        return None, 0, float("nan"), float(lon), float(lat)
    sub_tr = tr * Affine.translation(c0, r0)
    mask = geometry_mask([use_geom], out_shape=(r1 - r0, c1 - c0), transform=sub_tr, invert=True)
    sub_raw = raw_25[:, r0:r1, c0:c1]
    sub_stab = stab[r0:r1, c0:c1]
    valid = mask & aef_cog.valid_pixel_mask_int8(sub_raw)
    cnt = int(valid.sum())
    if cnt == 0:
        return None, 0, float("nan"), float(lon), float(lat)
    vecs = aef_cog.dequantize_int8(sub_raw[:, valid])
    mean = vecs.mean(axis=1)
    norm = float(np.linalg.norm(mean))
    if not np.isfinite(norm) or norm == 0:
        return None, 0, float("nan"), float(lon), float(lat)
    emb = (mean / norm).astype(np.float32)
    sv = sub_stab[valid]
    sv = sv[np.isfinite(sv)]
    smed = float(np.median(sv)) if len(sv) else float("nan")
    return emb, cnt, smed, float(lon), float(lat)


def _read_small_npz_arrays(npz_path: Path, keys: list[str]) -> dict[str, np.ndarray]:
    """Read ONLY tiny `.npy` members from a zip `.npz` (avoids pulling 300-500 MB `x.npy` from Drive)."""
    out = {}
    with zipfile.ZipFile(npz_path) as zf:
        for k in keys:
            out[k] = np.load(io.BytesIO(zf.read(f"{k}.npy")), allow_pickle=False)
    return out


def _emb_dict(emb: np.ndarray | None) -> dict:
    if emb is None:
        return {f"A{i:02d}": np.nan for i in range(64)}
    return {f"A{i:02d}": round(float(emb[i]), 7) for i in range(64)}


def extract_v1_v2_csvs(raw_25: np.ndarray, stab: np.ndarray, tr: Affine) -> None:
    h, w = stab.shape
    # Verify exact integer offset of sinif_maskesi_v1.tif (464970, 4253610)
    alan_tif = DRIVE_BASE / "labels/urla_v1/alan_no_v1.tif"
    alan_json = json.loads((DRIVE_BASE / "labels/urla_v1/alan_no_v1.json").read_text(encoding="utf-8"))
    id_to_idx = {str(v): int(k) for k, v in alan_json.items()}
    with rasterio.open(alan_tif) as ds:
        assert abs(ds.transform.a - RES) < 1e-6 and abs(ds.transform.e + RES) < 1e-6
        col_off = int(round((ds.transform.c - tr.c) / RES))
        row_off = int(round((tr.f - ds.transform.f) / RES))
        mh, mw = ds.shape
        alan_arr = ds.read(1)
    # Clip mask to overlap with the cached Urla bbox (old Sentinel-2 scene extends slightly east over Güzelbahçe/sea)
    sr0, sc0 = max(0, -row_off), max(0, -col_off)
    sr1, sc1 = min(mh, h - row_off), min(mw, w - col_off)
    dr0, dc0 = max(0, row_off), max(0, col_off)
    dr1, dc1 = dr0 + (sr1 - sr0), dc0 + (sc1 - sc0)
    print(f"v1 mask aligned at row_off={row_off}, col_off={col_off}, shape=({mh},{mw}) -> overlap dst=[{dr0}:{dr1},{dc0}:{dc1}]", flush=True)

    # Read tiny v1 arrays
    v1_arrs = _read_small_npz_arrays(
        DRIVE_BASE / "datasets/urla_v1/patches.npz",
        ["field", "field_class", "field_fold", "field_ids", "classes"],
    )
    v1_classes = [str(c) for c in v1_arrs["classes"]]
    v1_fc = v1_arrs["field_class"].astype(int)
    v1_ff = v1_arrs["field_fold"].astype(int)
    v1_fids = [str(x) for x in v1_arrs["field_ids"]]
    v1_in_patch = set(int(x) for x in np.unique(v1_arrs["field"]) if x >= 0)
    assert len(v1_fids) == 171, f"Expected 171 v1 fields, got {len(v1_fids)}"

    alan_ov = alan_arr[sr0:sr1, sc0:sc1]
    sub_raw_v1 = raw_25[:, dr0:dr1, dc0:dc1]
    sub_stab_v1 = stab[dr0:dr1, dc0:dc1]
    n_alan = max(id_to_idx.values()) + 1
    emb_alan, cnt_alan = aef_cog.reduce_parcel_embeddings(sub_raw_v1, alan_ov, n_alan)

    v1_rows = []
    for fi, fid in enumerate(v1_fids):
        aid = id_to_idx.get(fid, -1)
        if aid >= 0 and cnt_alan[aid] > 0:
            rr, cc = np.nonzero(alan_ov == aid)
            cx = tr.c + (dc0 + float(np.median(cc)) + 0.5) * RES
            cy = tr.f - (dr0 + float(np.median(rr)) + 0.5) * RES
            lon, lat = TO_WGS(cx, cy)
            sv = sub_stab_v1[rr, cc]
            sv = sv[np.isfinite(sv)]
            smed = float(np.median(sv)) if len(sv) else float("nan")
            emb = emb_alan[aid]
            cnt = int(cnt_alan[aid])
        else:
            lon = lat = smed = float("nan")
            emb = None
            cnt = 0
        sinif = v1_classes[v1_fc[fi]]
        v1_rows.append(
            {
                "field_id": fid,
                "sinif": sinif,
                "class_idx": int(v1_fc[fi]),
                "is_crop": bool(sinif != "tarim_disi"),
                "fold": int(v1_ff[fi]),
                "in_unet_eval": bool(fi in v1_in_patch),
                "verified": False,
                "label_status": "UNVERIFIED weak labels - rehearsal only",
                "valid_px": cnt,
                "stability_24_25": round(smed, 4) if np.isfinite(smed) else np.nan,
                "longitude": round(float(lon), 6) if np.isfinite(lon) else np.nan,
                "latitude": round(float(lat), 6) if np.isfinite(lat) else np.nan,
                **_emb_dict(emb),
            }
        )
    df_v1 = pd.DataFrame(v1_rows)
    df_v1.to_csv(OUT_DIR / "urla_v1_aef_2025.csv", index=False)
    print(
        f"Saved urla_v1_aef_2025.csv: {len(df_v1)} rows, valid={int((df_v1['valid_px']>0).sum())}, "
        f"in_unet_eval={int(df_v1['in_unet_eval'].sum())}, crops={df_v1[df_v1['is_crop']]['sinif'].value_counts().to_dict()}",
        flush=True,
    )

    # Urla v2 (328 fields/segments from patches.npz tiny arrays mapped onto v2 mask grid)
    v2_mask_tif = DRIVE_BASE / "labels/urla_v2/sinif_maskesi_v2.tif"
    with rasterio.open(v2_mask_tif) as ds:
        col2 = int(round((ds.transform.c - tr.c) / RES))
        row2 = int(round((tr.f - ds.transform.f) / RES))
        assert (row2, col2) == (row_off, col_off), "v1 and v2 masks should share origin"
        m2h, m2w = ds.shape
    v2_arrs = _read_small_npz_arrays(
        DRIVE_BASE / "datasets/urla_v2/patches.npz",
        ["field", "origin", "field_class", "field_fold", "field_ids", "classes"],
    )
    v2_classes = [str(c) for c in v2_arrs["classes"]]
    v2_fc = v2_arrs["field_class"].astype(int)
    v2_ff = v2_arrs["field_fold"].astype(int)
    v2_fids = [str(x) for x in v2_arrs["field_ids"]]
    v2_field_patches = v2_arrs["field"]    # (76, 128, 128)
    v2_origin = v2_arrs["origin"]          # (76, 2) -> (r0, c0) on v2 mask grid
    n_v2 = len(v2_fids)

    # Paint unique field IDs back onto mask grid (only non-negative pixels)
    v2_id_grid = np.full((m2h, m2w), -1, dtype=np.int32)
    for pi in range(len(v2_origin)):
        pr, pc = int(v2_origin[pi, 0]), int(v2_origin[pi, 1])
        fp = v2_field_patches[pi]
        sel = fp >= 0
        # Clip safely inside mask bounds
        eh = min(128, m2h - pr)
        ew = min(128, m2w - pc)
        sub_sel = sel[:eh, :ew]
        sl = v2_id_grid[pr:pr + eh, pc:pc + ew]
        sl[sub_sel] = fp[:eh, :ew][sub_sel]
        v2_id_grid[pr:pr + eh, pc:pc + ew] = sl

    v2_ov = v2_id_grid[sr0:sr1, sc0:sc1]
    emb_v2, cnt_v2 = aef_cog.reduce_parcel_embeddings(sub_raw_v1, v2_ov, n_v2)
    # Vectorized centroid / stability per v2 field
    valid_ids = v2_ov >= 0
    rr_all, cc_all = np.nonzero(valid_ids)
    fid_all = v2_ov[rr_all, cc_all]
    order = np.argsort(fid_all, kind="stable")
    rr_s, cc_s, fid_s = rr_all[order], cc_all[order], fid_all[order]
    starts = np.searchsorted(fid_s, np.arange(n_v2), side="left")
    ends = np.searchsorted(fid_s, np.arange(n_v2), side="right")

    v2_rows = []
    for fi, fid in enumerate(v2_fids):
        s, e = starts[fi], ends[fi]
        if e > s and cnt_v2[fi] > 0:
            rr_f, cc_f = rr_s[s:e], cc_s[s:e]
            cx = tr.c + (dc0 + float(np.median(cc_f)) + 0.5) * RES
            cy = tr.f - (dr0 + float(np.median(rr_f)) + 0.5) * RES
            lon, lat = TO_WGS(cx, cy)
            sv = sub_stab_v1[rr_f, cc_f]
            sv = sv[np.isfinite(sv)]
            smed = float(np.median(sv)) if len(sv) else float("nan")
            emb = emb_v2[fi]
            cnt = int(cnt_v2[fi])
        else:
            lon = lat = smed = float("nan")
            emb = None
            cnt = 0
        sinif = v2_classes[v2_fc[fi]]
        v2_rows.append(
            {
                "field_id": fid,
                "sinif": sinif,
                "class_idx": int(v2_fc[fi]),
                "fold": int(v2_ff[fi]),
                "verified": False,
                "label_status": "UNVERIFIED weak labels - rehearsal only",
                "valid_px": cnt,
                "stability_24_25": round(smed, 4) if np.isfinite(smed) else np.nan,
                "longitude": round(float(lon), 6) if np.isfinite(lon) else np.nan,
                "latitude": round(float(lat), 6) if np.isfinite(lat) else np.nan,
                **_emb_dict(emb),
            }
        )
    df_v2 = pd.DataFrame(v2_rows)
    df_v2.to_csv(OUT_DIR / "urla_v2_aef_2025.csv", index=False)
    print(
        f"Saved urla_v2_aef_2025.csv: {len(df_v2)} rows, valid={int((df_v2['valid_px']>0).sum())}, "
        f"classes={df_v2['sinif'].value_counts().to_dict()}",
        flush=True,
    )


def extract_leads_csv(raw_25: np.ndarray, stab: np.ndarray, tr: Affine) -> None:
    """Read-only extraction for Astra's leads (Z/C/K/L/B + Bademler + U001-U012 flagged blind_holdout=True)."""
    rows = []

    def add_geojson(path: Path, source_group: str, id_key: str, buf_m: float, filter_fn=None):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        for f in data["features"]:
            p = f["properties"]
            if filter_fn and not filter_fn(p):
                continue
            geom = shapely_transform(TO_UTM, shape(f["geometry"]))
            emb, cnt, smed, lon, lat = _extract_polygon_row(raw_25, stab, tr, geom, buffer_m=buf_m)
            lead_id = str(p.get(id_key) or p.get("field_id") or "")
            blind_id = str(p.get("blind_id") or "")
            rows.append(
                {
                    "lead_id": lead_id,
                    "field_id": str(p.get("field_id") or lead_id),
                    "source_group": source_group,
                    "blind_holdout": bool(blind_id),
                    "blind_id": blind_id,
                    "mahalle": str(p.get("mahalle") or ""),
                    "hint": str(p.get("hint") or p.get("nearest") or ""),
                    "rf4_s2_screen": p.get("rf4", np.nan),
                    "rf10_s2_screen": p.get("rf10", np.nan),
                    "s2_rank_index": p.get("rank_index", np.nan),
                    "wc_tree": p.get("wc_tree", np.nan),
                    "wc_built": p.get("wc_built", np.nan),
                    "verified": False,
                    "training_allowed": False,
                    "valid_px": cnt,
                    "stability_24_25": round(smed, 4) if np.isfinite(smed) else np.nan,
                    "longitude": round(lon, 6),
                    "latitude": round(lat, 6),
                    **_emb_dict(emb),
                }
            )

    add_geojson(LABELS_DIR / "urla_olive_v1/olive_review.geojson", "Z_olive_review", "review_id", -7.1)
    add_geojson(LABELS_DIR / "urla_olive_v1/contrast.geojson", "C_contrast", "review_id", -7.1)
    add_geojson(
        LABELS_DIR / "urla_olive_v1/urla_reference.geojson",
        "U_blind_holdout",
        "blind_id",
        -7.1,
        filter_fn=lambda p: bool(p.get("blind_id")),
    )
    add_geojson(
        LABELS_DIR / "urla_olive_v1/urla_reference.geojson",
        "BADEMLER_2023",
        "field_id",
        -7.1,
        filter_fn=lambda p: "BADEMLER" in str(p.get("field_id") or "").upper() and not p.get("blind_id"),
    )
    add_geojson(LABELS_DIR / "urla_olive_discovery/candidates.geojson", "K_discovery_rf", "id", 0.0)
    add_geojson(LABELS_DIR / "urla_olive_discovery/local.geojson", "L_discovery_local", "id", 0.0)
    add_geojson(LABELS_DIR / "urla_olive_discovery/common.geojson", "B_discovery_common", "id", 0.0)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "urla_leads_aef_2025.csv", index=False)
    print(
        f"Saved urla_leads_aef_2025.csv: {len(df)} rows | by group: {df['source_group'].value_counts().to_dict()} "
        f"| blind_holdout={int(df['blind_holdout'].sum())} | valid={int((df['valid_px']>0).sum())}",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--band-chunk", type=int, default=4)
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    boundary_path = DRIVE_BASE / "urla_survey_20261109/inventory/urla_boundary_osm.geojson"
    bbox = compute_urla_bbox(boundary_path)
    w = int(round((bbox[2] - bbox[0]) / RES))
    h = int(round((bbox[3] - bbox[1]) / RES))
    print(f"Full 100% Urla bbox (EPSG:{EPSG}): {bbox} -> shape=({h}, {w})", flush=True)

    idx_df = aef_cog.ensure_index(CACHE_DIR)
    tif_2025 = ensure_urla_year_tif(idx_df, 2025, bbox, CACHE_DIR / "urla_aef_2025_int8.tif", args.max_workers, args.band_chunk)
    tif_2024 = ensure_urla_year_tif(idx_df, 2024, bbox, CACHE_DIR / "urla_aef_2024_int8.tif", args.max_workers, args.band_chunk)

    stab_tif = CACHE_DIR / "urla_stability_2024_2025.tif"
    stats = compute_stability_tif(tif_2024, tif_2025, stab_tif, boundary_path)
    (OUT_DIR / "urla_aef_extraction_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    with rasterio.open(tif_2025) as d25, rasterio.open(stab_tif) as ds:
        raw_25 = d25.read()
        stab = ds.read(1)
        tr = d25.transform

    extract_v1_v2_csvs(raw_25, stab, tr)
    extract_leads_csv(raw_25, stab, tr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
