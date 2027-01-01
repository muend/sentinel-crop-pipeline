"""Build pre-cached multimodal Urla parcel feature tables (AEF 64-D + DEM + WorldCover + 7 CLMS 2024 + S2).

Windowed raster reads keep RAM tiny (<50 MB) while reducing:
1. All 69 blind-queue parcels -> `data/clms_cache/urla_queue_multimodal_69.parquet` (joined with S2 2025-2026)
2. All 2,138 Urla reference/FTW parcels -> `data/clms_cache/urla_ftw_multimodal_2138.parquet`

Strictly READ-ONLY on Astra's files and Google Drive.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.windows import Window
from shapely.geometry import box, shape
from shapely.ops import transform as shp_transform, unary_union

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
YOL2_DIR = REPO_ROOT / "experiments" / "yol2_alphaearth"
AEF_CACHE = REPO_ROOT / "data" / "aef_cache"
CLMS_CACHE = REPO_ROOT / "data" / "clms_cache"
WARPED_2024 = CLMS_CACHE / "warped_2024"
NEUTRAL_GJ = REPO_ROOT / "experiments" / "yol1_blind_verify" / "outputs" / "blind_queue_neutral.geojson"
REF_GJ = REPO_ROOT / "data" / "labels" / "urla_olive_v1" / "urla_reference.geojson"
S2_PHENO_CSV = SCRIPT_DIR / "outputs" / "urla_queue_s2_phenology.csv"

sys.path.insert(0, str(YOL2_DIR))
import aef_cog  # noqa: E402

TO_UTM = Transformer.from_crs(4326, 32635, always_xy=True).transform
EMB_COLS = [f"A{i:02d}" for i in range(64)]
ANNUAL_CTY_CODES = {1110, 1120, 1130, 1140, 1150, 1210, 1220, 1310, 1320, 1410, 1420, 1430, 1440, 3100}

# Exact block grid from data/labels/urla_olive_v1/inventory.py (EPSG:32635)
ORIGIN_X = 464970.0
ORIGIN_Y = 4253610.0
BLOCK_M = 2560.0


def block_id_utm(g_utm) -> str:
    c = g_utm.centroid
    return f"{int((c.x - ORIGIN_X) // BLOCK_M)}_{int((ORIGIN_Y - c.y) // BLOCK_M)}"


def block_box_utm(bid: str):
    bx, by = [int(v) for v in bid.split("_")]
    x0 = ORIGIN_X + bx * BLOCK_M
    y1 = ORIGIN_Y - by * BLOCK_M
    return box(x0, y1 - BLOCK_M, x0 + BLOCK_M, y1)


def safe_mode(vals: np.ndarray) -> int:
    if len(vals) == 0:
        return -1
    u, c = np.unique(vals, return_counts=True)
    return int(u[int(np.argmax(c))])


def extract_for_features(
    feats: list[dict],
    datasets: dict[str, rasterio.DatasetReader],
    is_queue: bool,
    reserved_blocks: set[str] | None = None,
    true_block_union=None,
    holdout_u_union=None,
) -> pd.DataFrame:
    ref = datasets["aef"]
    tr = ref.transform
    h, w = ref.height, ref.width
    rows = []
    t0 = time.time()

    for idx, feat in enumerate(feats):
        p = feat["properties"]
        g_utm = shp_transform(TO_UTM, shape(feat["geometry"]))
        core = g_utm.buffer(-5.0)
        use_g = core if (not core.is_empty and core.area > 50.0) else g_utm
        minx, miny, maxx, maxy = use_g.bounds
        c0 = max(0, int(math.floor((minx - tr.c) / tr.a)))
        c1 = min(w, int(math.ceil((maxx - tr.c) / tr.a)))
        r0 = max(0, int(math.floor((tr.f - maxy) / (-tr.e))))
        r1 = min(h, int(math.ceil((tr.f - miny) / (-tr.e))))

        if is_queue:
            base = {
                "review_code": p["review_code"],
                "split": p["split"],
                "mahalle": p["mahalle"],
                "area_ha": p["area_ha"],
                "lon": p["lon"],
                "lat": p["lat"],
                "training_allowed": bool(p["training_allowed"]),
            }
        else:
            bid = block_id_utm(g_utm)
            d_blk = round(float(g_utm.distance(true_block_union)), 1) if true_block_union is not None else np.nan
            d_u = round(float(g_utm.distance(holdout_u_union)), 1) if holdout_u_union is not None else np.nan
            strict_ho = bool(
                (reserved_blocks is not None and bid in reserved_blocks)
                or (np.isfinite(d_blk) and d_blk < 500.0)
                or (np.isfinite(d_u) and d_u < 500.0)
                or bool(p.get("holdout_zone"))
            )
            base = {
                "field_id": p["field_id"],
                "blind_id": p.get("blind_id") or "",
                "block": bid,
                "mahalle": p.get("mahalle") or "",
                "area_ha": p.get("area_ha"),
                "holdout_zone": bool(p.get("holdout_zone")),
                "dist_to_true_2560m_blocks_m": d_blk,
                "dist_to_u_polygons_m": d_u,
                "strict_holdout_500": strict_ho,
                "training_allowed": bool(p.get("training_allowed", False)),
            }

        if c0 >= c1 or r0 >= r1:
            base["aef_valid_px"] = 0
            rows.append(base)
            continue

        win = Window(col_off=c0, row_off=r0, width=c1 - c0, height=r1 - r0)
        sub_tr = tr * Affine.translation(c0, r0)
        mask = geometry_mask([use_g], out_shape=(r1 - r0, c1 - c0), transform=sub_tr, invert=True)
        if not mask.any():
            mask = geometry_mask([use_g], out_shape=(r1 - r0, c1 - c0), transform=sub_tr, invert=True, all_touched=True)

        # AEF 64-D
        raw_aef = ref.read(window=win)
        v_aef = mask & aef_cog.valid_pixel_mask_int8(raw_aef)
        cnt = int(v_aef.sum())
        base["aef_valid_px"] = cnt
        if cnt > 0:
            vecs = aef_cog.dequantize_int8(raw_aef[:, v_aef])
            mean = vecs.mean(axis=1)
            norm = float(np.linalg.norm(mean))
            if np.isfinite(norm) and norm > 0:
                emb = (mean / norm).astype(np.float32)
                for bi in range(64):
                    base[EMB_COLS[bi]] = round(float(emb[bi]), 7)
            else:
                for bi in range(64):
                    base[EMB_COLS[bi]] = np.nan
        else:
            for bi in range(64):
                base[EMB_COLS[bi]] = np.nan

        # Stability 2024-2025
        sv = datasets["stab"].read(1, window=win)[mask]
        sv = sv[np.isfinite(sv)]
        base["stability_24_25"] = round(float(np.median(sv)), 4) if len(sv) else np.nan

        # Terrain 5 bands
        terr = datasets["terr"].read(window=win)
        for bi, col in enumerate(["elevation_m", "slope_deg", "aspect_sin", "aspect_cos", "tpi_150m"]):
            tv = terr[bi][mask]
            tv = tv[np.isfinite(tv)]
            base[col] = round(float(np.median(tv)), 3) if len(tv) else np.nan

        # WorldCover 2021
        wc = datasets["wc"].read(1, window=win)[mask]
        wc = wc[wc > 0]
        nw = max(len(wc), 1)
        base["wc_mode"] = safe_mode(wc)
        base["wc_tree_pct"] = round(100.0 * float((wc == 10).sum()) / nw, 1) if len(wc) else np.nan
        base["wc_shrub_pct"] = round(100.0 * float((wc == 20).sum()) / nw, 1) if len(wc) else np.nan
        base["wc_grass_pct"] = round(100.0 * float((wc == 30).sum()) / nw, 1) if len(wc) else np.nan
        base["wc_crop_pct"] = round(100.0 * float((wc == 40).sum()) / nw, 1) if len(wc) else np.nan
        base["wc_built_pct"] = round(100.0 * float((wc == 50).sum()) / nw, 1) if len(wc) else np.nan

        # CLMS 2024 CTY + CTYCL
        cty = datasets["cty"].read(1, window=win)[mask]
        cty = cty[~np.isin(cty, [255, 65535])]
        nc = max(len(cty), 1)
        base["cty_mode"] = safe_mode(cty)
        base["cty_olives_pct"] = round(100.0 * float((cty == 2200).sum()) / nc, 1) if len(cty) else np.nan
        base["cty_grapes_pct"] = round(100.0 * float((cty == 2100).sum()) / nc, 1) if len(cty) else np.nan
        base["cty_fruits_pct"] = round(100.0 * float((cty == 2310).sum()) / nc, 1) if len(cty) else np.nan
        base["cty_annual_pct"] = round(100.0 * float(np.isin(cty, list(ANNUAL_CTY_CODES)).sum()) / nc, 1) if len(cty) else np.nan

        ctycl = datasets["ctycl"].read(1, window=win)[mask]
        ctycl = ctycl[ctycl <= 100]
        base["ctycl_median"] = round(float(np.median(ctycl)), 1) if len(ctycl) else np.nan

        # TCD
        tcd = datasets["tcd"].read(1, window=win)[mask]
        tcd = tcd[tcd <= 100]
        base["tcd_median"] = round(float(np.median(tcd)), 1) if len(tcd) else np.nan
        base["tcd_mean"] = round(float(tcd.mean()), 1) if len(tcd) else np.nan

        # DLT (0=non_tree, 1=broadleaved, 2=coniferous)
        dlt = datasets["dlt"].read(1, window=win)[mask]
        dlt = dlt[np.isin(dlt, [0, 1, 2])]
        nd = max(len(dlt), 1)
        base["dlt_non_tree_pct"] = round(100.0 * float((dlt == 0).sum()) / nd, 1) if len(dlt) else np.nan
        base["dlt_broadleaved_pct"] = round(100.0 * float((dlt == 1).sum()) / nd, 1) if len(dlt) else np.nan
        base["dlt_coniferous_pct"] = round(100.0 * float((dlt == 2).sum()) / nd, 1) if len(dlt) else np.nan

        # CPFLP, GRA, PLOUGH
        cp = datasets["cpflp"].read(1, window=win)[mask]
        cp = cp[cp < 254]
        base["cpflp_mean"] = round(float(cp.mean()), 2) if len(cp) else np.nan
        gr = datasets["gra"].read(1, window=win)[mask]
        gr = gr[gr <= 1]
        base["gra_pct"] = round(100.0 * float((gr == 1).sum()) / max(len(gr), 1), 1) if len(gr) else np.nan
        pl = datasets["plough"].read(1, window=win)[mask]
        pl = pl[pl <= 100]
        base["plough_pct"] = round(100.0 * float(pl.mean()), 2) if len(pl) else np.nan

        rows.append(base)
        if (idx + 1) % 500 == 0 or idx + 1 == len(feats):
            print(f"  [{'queue' if is_queue else 'ftw'}] {idx+1}/{len(feats)} ({time.time()-t0:.1f}s)", flush=True)

    return pd.DataFrame(rows)


def main() -> None:
    paths = {
        "aef": AEF_CACHE / "urla_aef_2025_int8.tif",
        "stab": AEF_CACHE / "urla_stability_2024_2025.tif",
        "terr": CLMS_CACHE / "urla_terrain_10m.tif",
        "wc": CLMS_CACHE / "urla_worldcover_2021_10m.tif",
        "cty": WARPED_2024 / "urla_clms_cty_2024_10m.tif",
        "ctycl": WARPED_2024 / "urla_clms_ctycl_2024_10m.tif",
        "tcd": WARPED_2024 / "urla_clms_tcd_2024_10m.tif",
        "dlt": WARPED_2024 / "urla_clms_dlt_2024_10m.tif",
        "cpflp": WARPED_2024 / "urla_clms_cpflp_2024_10m.tif",
        "gra": WARPED_2024 / "urla_clms_gra_2024_10m.tif",
        "plough": WARPED_2024 / "urla_clms_plough_2024_10m.tif",
    }
    for k, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing required raster '{k}': {p}")

    dss = {k: rasterio.open(p) for k, p in paths.items()}
    try:
        # 1. Queue 69 parcels (+ join S2 2025-2026 phenology if present)
        q_feats = json.loads(NEUTRAL_GJ.read_text(encoding="utf-8"))["features"]
        df_q = extract_for_features(q_feats, dss, is_queue=True)
        if S2_PHENO_CSV.exists():
            df_s2 = pd.read_csv(S2_PHENO_CSV)
            df_q = df_q.merge(df_s2.drop(columns=["split"], errors="ignore"), on="review_code", how="left")
            print(f"[joined] S2 2025-2026 phenology -> {df_q.shape}", flush=True)
        out_q = CLMS_CACHE / "urla_queue_multimodal_69.parquet"
        df_q.to_parquet(out_q, index=False)
        print(f"[wrote] {out_q} ({len(df_q)} rows, {len(df_q.columns)} cols, valid_aef={int((df_q['aef_valid_px']>0).sum())})", flush=True)

        # 2. All 2,138 Urla reference/FTW parcels with exact 2560 m + 500 m strict holdout flags
        r_feats = json.loads(REF_GJ.read_text(encoding="utf-8"))["features"]
        blind_feats = [f for f in r_feats if str(f["properties"].get("blind_id") or "").startswith("U")]
        reserved_blocks = {block_id_utm(shp_transform(TO_UTM, shape(f["geometry"]))) for f in blind_feats}
        true_block_union = unary_union([block_box_utm(b) for b in reserved_blocks]).buffer(0)
        holdout_u_union = unary_union([shp_transform(TO_UTM, shape(f["geometry"])) for f in blind_feats]).buffer(0)
        df_r = extract_for_features(
            r_feats,
            dss,
            is_queue=False,
            reserved_blocks=reserved_blocks,
            true_block_union=true_block_union,
            holdout_u_union=holdout_u_union,
        )
        out_r = CLMS_CACHE / "urla_ftw_multimodal_2138.parquet"
        df_r.to_parquet(out_r, index=False)
        n_clean = int((~df_r["strict_holdout_500"]).sum())
        n_strict = int(df_r["strict_holdout_500"].sum())
        print(
            f"[wrote] {out_r} ({len(df_r)} rows, {len(df_r.columns)} cols, valid_aef={int((df_r['aef_valid_px']>0).sum())}, "
            f"strict_holdout_500={n_strict}, clean_round2_pool={n_clean})",
            flush=True,
        )
    finally:
        for ds in dss.values():
            ds.close()


if __name__ == "__main__":
    main()
