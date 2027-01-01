"""Fetch Copernicus DEM GLO-30 and ESA WorldCover 2021 v200 over Urla (10 m)
and cross-audit against AlphaEarth 2025 CORINE-9 predictions.

Public zero-auth AWS S3 COGs (CC BY 4.0 / Copernicus open license):
- Copernicus DEM GLO-30 N38_E026 (~17.5 MB)
- ESA WorldCover 2021 v200 N36E024 (~20.3 MB)
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from scipy.ndimage import gaussian_filter, uniform_filter
from shapely.geometry import shape
from shapely.ops import transform as shp_transform
from pyproj import Transformer

ROOT = Path(r"c:\Projeler\sentinel-crop-pipeline")
AEF_CACHE = ROOT / "data" / "aef_cache"
CLMS_CACHE = ROOT / "data" / "clms_cache"
RAW_PUBLIC = CLMS_CACHE / "raw_public"
OUT_DIR = ROOT / "experiments" / "yol3_clms_hrl" / "outputs"

URLA_MAP_PATH = AEF_CACHE / "urla_aef_2025_corine9_map.tif"
URLA_CONF_PATH = AEF_CACHE / "urla_aef_2025_corine9_conf.tif"
URLA_BOUNDARY_PATH = Path(
    r"G:\Drive'ım\sentinel-crop-pipeline\urla_survey_20261109\inventory\urla_boundary_osm.geojson"
)

DEM_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_N38_00_E026_00_DEM/"
    "Copernicus_DSM_COG_10_N38_00_E026_00_DEM.tif"
)
WC_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
    "v200/2021/map/ESA_WorldCover_10m_2021_v200_N36E024_Map.tif"
)

CORINE_9 = [
    "bag",
    "zeytinlik_meyvelik",
    "yillik_tarla_sebze",
    "sera",
    "orman",
    "maki_calilik",
    "cayir_mera",
    "yapilasmis",
    "su",
]

WC_CLASSES = {
    10: "Tree_cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built_up",
    60: "Bare_sparse",
    70: "Snow_ice",
    80: "Permanent_water",
    90: "Herbaceous_wetland",
    95: "Mangroves",
    100: "Moss_lichen",
}

SLOPE_BINS = [
    ("lt_8", 0.0, 8.0),
    ("8_15", 8.0, 15.0),
    ("15_25", 15.0, 25.0),
    ("gt_25", 25.0, 91.0),
]

ELEV_BINS = [
    ("lt_100", -9999.0, 100.0),
    ("100_250", 100.0, 250.0),
    ("gt_250", 250.0, 9999.0),
]


def download_if_missing(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"[cache hit] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")
        return dst
    print(f"[download] {url} -> {dst.name}")
    req = urllib.request.Request(url, headers={"User-Agent": "urla-crop-research/1.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
        print(f"  downloaded {done / 1e6:.2f} MB (expected {total / 1e6:.2f} MB)")
    tmp.replace(dst)
    return dst


def normalized_gaussian(arr: np.ndarray, valid: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    num = gaussian_filter(np.where(valid, arr, 0.0).astype(np.float64), sigma=sigma, mode="nearest")
    den = gaussian_filter(valid.astype(np.float64), sigma=sigma, mode="nearest")
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    good = den > 1e-6
    out[good] = num[good] / den[good]
    return out


def normalized_uniform(arr: np.ndarray, valid: np.ndarray, size: int = 15) -> np.ndarray:
    num = uniform_filter(np.where(valid, arr, 0.0).astype(np.float64), size=size, mode="nearest")
    den = uniform_filter(valid.astype(np.float64), size=size, mode="nearest")
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    good = den > 1e-6
    out[good] = num[good] / den[good]
    return out


def build_terrain_raster(dem_path: Path, ref_profile: dict, out_path: Path) -> dict[str, np.ndarray]:
    with rasterio.open(dem_path) as src:
        vrt_kwargs = dict(
            crs=ref_profile["crs"],
            transform=ref_profile["transform"],
            width=ref_profile["width"],
            height=ref_profile["height"],
            resampling=Resampling.bilinear,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
        )
        with WarpedVRT(src, **vrt_kwargs) as vrt:
            elev = vrt.read(1).astype(np.float32)

    valid = np.isfinite(elev)
    # Mild 3x3-equivalent Gaussian smoothing (sigma=0.8) before gradient at 10 m spacing
    elev_s = normalized_gaussian(elev, valid, sigma=0.8)
    # Replace NaNs temporarily with nearest-smoothed fill only for gradient, then re-mask
    fill_val = float(np.nanmedian(elev_s)) if np.any(valid) else 0.0
    elev_for_grad = np.where(np.isfinite(elev_s), elev_s, fill_val)
    # North-up transform: row increases southward (dy = +10 -> south), col increases eastward (dx = +10 -> east)
    dz_dy_south, dz_dx_east = np.gradient(elev_for_grad, 10.0, 10.0)
    dz_dy_north = -dz_dy_south
    slope_rad = np.arctan(np.hypot(dz_dx_east, dz_dy_north))
    slope_deg = np.degrees(slope_rad).astype(np.float32)
    # Downslope aspect clockwise from North: atan2(-dz/dx, -dz/dy_north)
    aspect_rad = np.arctan2(-dz_dx_east, -dz_dy_north)
    aspect_sin = np.sin(aspect_rad).astype(np.float32)
    aspect_cos = np.cos(aspect_rad).astype(np.float32)
    # Flat areas: set aspect sin/cos to 0
    flat = slope_deg < 0.05
    aspect_sin[flat] = 0.0
    aspect_cos[flat] = 0.0

    # TPI 150 m (15x15 pixels at 10 m)
    mean_150 = normalized_uniform(elev, valid, size=15)
    tpi_150 = (elev - mean_150).astype(np.float32)

    for arr in (elev, slope_deg, aspect_sin, aspect_cos, tpi_150):
        arr[~valid] = np.nan

    profile = ref_profile.copy()
    profile.update(
        driver="GTiff",
        dtype="float32",
        count=5,
        nodata=np.nan,
        compress="ZSTD",
        zstd_level=3,
        predictor=3,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        BIGTIFF="IF_SAFER",
    )
    band_names = ["elevation_m", "slope_deg", "aspect_sin", "aspect_cos", "tpi_150m"]
    with rasterio.open(out_path, "w", **profile) as dst:
        for idx, (name, arr) in enumerate(
            zip(band_names, [elev, slope_deg, aspect_sin, aspect_cos, tpi_150]), start=1
        ):
            dst.write(arr, idx)
            dst.set_band_description(idx, name)
    print(f"[wrote] {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return {
        "elevation_m": elev,
        "slope_deg": slope_deg,
        "aspect_sin": aspect_sin,
        "aspect_cos": aspect_cos,
        "tpi_150m": tpi_150,
    }


def build_worldcover_raster(wc_path: Path, ref_profile: dict, out_path: Path) -> np.ndarray:
    with rasterio.open(wc_path) as src:
        vrt_kwargs = dict(
            crs=ref_profile["crs"],
            transform=ref_profile["transform"],
            width=ref_profile["width"],
            height=ref_profile["height"],
            resampling=Resampling.nearest,
            src_nodata=0,
            dst_nodata=0,
        )
        with WarpedVRT(src, **vrt_kwargs) as vrt:
            wc = vrt.read(1).astype(np.uint8)

    profile = ref_profile.copy()
    profile.update(
        driver="GTiff",
        dtype="uint8",
        count=1,
        nodata=0,
        compress="ZSTD",
        zstd_level=3,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(wc, 1)
        dst.set_band_description(1, "esa_worldcover_2021_v200")
    print(f"[wrote] {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return wc


def rasterize_urla_boundary(geojson_path: Path, ref_profile: dict) -> np.ndarray:
    gj = json.loads(geojson_path.read_text(encoding="utf-8"))
    to_utm = Transformer.from_crs(4326, ref_profile["crs"], always_xy=True).transform
    geoms = []
    if gj.get("type") == "FeatureCollection":
        for feat in gj["features"]:
            geoms.append((shp_transform(to_utm, shape(feat["geometry"])), 1))
    elif gj.get("type") == "Feature":
        geoms.append((shp_transform(to_utm, shape(gj["geometry"])), 1))
    else:
        geoms.append((shp_transform(to_utm, shape(gj)), 1))

    mask = features.rasterize(
        geoms,
        out_shape=(ref_profile["height"], ref_profile["width"]),
        transform=ref_profile["transform"],
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    )
    return mask.astype(bool)


def stratify_class(
    mask_cls: np.ndarray,
    wc: np.ndarray,
    elev: np.ndarray,
    slope: np.ndarray,
) -> dict:
    total_ha = float(mask_cls.sum()) * 0.01
    by_wc: dict[str, dict] = {}
    for code in sorted(np.unique(wc[mask_cls]).tolist()):
        wc_name = WC_CLASSES.get(int(code), f"wc_{int(code)}")
        m = mask_cls & (wc == code)
        ha = float(m.sum()) * 0.01
        if ha <= 0:
            continue
        slope_ok = m & np.isfinite(slope)
        elev_ok = m & np.isfinite(elev)
        slope_breakdown = {}
        for s_name, s_lo, s_hi in SLOPE_BINS:
            sm = slope_ok & (slope >= s_lo) & (slope < s_hi)
            slope_breakdown[s_name] = round(float(sm.sum()) * 0.01, 2)
        elev_breakdown = {}
        for e_name, e_lo, e_hi in ELEV_BINS:
            em = elev_ok & (elev >= e_lo) & (elev < e_hi)
            elev_breakdown[e_name] = round(float(em.sum()) * 0.01, 2)
        by_wc[f"{code}_{wc_name}"] = {
            "ha": round(ha, 2),
            "pct_of_class": round(100.0 * ha / total_ha, 2) if total_ha > 0 else 0.0,
            "slope_deg_median": round(float(np.nanmedian(slope[slope_ok])), 2) if np.any(slope_ok) else None,
            "elevation_m_median": round(float(np.nanmedian(elev[elev_ok])), 1) if np.any(elev_ok) else None,
            "slope_ha": slope_breakdown,
            "elev_ha": elev_breakdown,
        }

    # Global slope x elev matrix for this class
    slope_x_elev = {}
    valid_dem = mask_cls & np.isfinite(slope) & np.isfinite(elev)
    for s_name, s_lo, s_hi in SLOPE_BINS:
        row = {}
        for e_name, e_lo, e_hi in ELEV_BINS:
            m = valid_dem & (slope >= s_lo) & (slope < s_hi) & (elev >= e_lo) & (elev < e_hi)
            row[e_name] = round(float(m.sum()) * 0.01, 2)
        slope_x_elev[s_name] = row

    return {
        "total_ha": round(total_ha, 2),
        "slope_deg_p10_p50_p90": [
            round(float(np.nanpercentile(slope[mask_cls], q)), 2) for q in (10, 50, 90)
        ] if np.any(mask_cls & np.isfinite(slope)) else None,
        "elevation_m_p10_p50_p90": [
            round(float(np.nanpercentile(elev[mask_cls], q)), 1) for q in (10, 50, 90)
        ] if np.any(mask_cls & np.isfinite(elev)) else None,
        "by_worldcover": by_wc,
        "slope_x_elev_ha": slope_x_elev,
    }


def main() -> None:
    CLMS_CACHE.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dem_raw = download_if_missing(DEM_URL, RAW_PUBLIC / "Copernicus_DSM_COG_10_N38_00_E026_00_DEM.tif")
    wc_raw = download_if_missing(WC_URL, RAW_PUBLIC / "ESA_WorldCover_10m_2021_v200_N36E024_Map.tif")

    with rasterio.open(URLA_MAP_PATH) as ref:
        aef_map = ref.read(1)
        ref_profile = ref.profile.copy()

    with rasterio.open(URLA_CONF_PATH) as ds_conf:
        aef_conf = ds_conf.read(1).astype(np.float32)

    terrain = build_terrain_raster(dem_raw, ref_profile, CLMS_CACHE / "urla_terrain_10m.tif")
    wc = build_worldcover_raster(wc_raw, ref_profile, CLMS_CACHE / "urla_worldcover_2021_10m.tif")

    urla_bnd = rasterize_urla_boundary(URLA_BOUNDARY_PATH, ref_profile)
    valid = urla_bnd & (aef_map != 255)
    print(
        f"[mask] urla_boundary={urla_bnd.sum():,} px ({urla_bnd.sum()*0.01:.1f} ha), "
        f"aef_valid={int((aef_map!=255).sum()):,} px, intersection={valid.sum():,} px ({valid.sum()*0.01:.1f} ha)"
    )

    # Cross-tabulate AEF 2025 CORINE-9 x ESA WorldCover 2021 (ha)
    present_wc = sorted(int(c) for c in np.unique(wc[valid]).tolist())
    rows = []
    for cls_idx, cls_name in enumerate(CORINE_9):
        row = {"aef_2025_class": cls_name}
        m_cls = valid & (aef_map == cls_idx)
        row["total_ha"] = round(float(m_cls.sum()) * 0.01, 2)
        for wc_code in present_wc:
            col = f"wc_{wc_code}_{WC_CLASSES.get(wc_code, 'unknown')}"
            row[col] = round(float((m_cls & (wc == wc_code)).sum()) * 0.01, 2)
        rows.append(row)

    # Totals row
    tot = {"aef_2025_class": "TOTAL", "total_ha": round(float(valid.sum()) * 0.01, 2)}
    for wc_code in present_wc:
        col = f"wc_{wc_code}_{WC_CLASSES.get(wc_code, 'unknown')}"
        tot[col] = round(float((valid & (wc == wc_code)).sum()) * 0.01, 2)
    rows.append(tot)

    df_cross = pd.DataFrame(rows)
    cross_csv = OUT_DIR / "urla_worldcover_crosstab_ha.csv"
    df_cross.to_csv(cross_csv, index=False, encoding="utf-8")
    print(f"[wrote] {cross_csv}")

    elev = terrain["elevation_m"]
    slope = terrain["slope_deg"]

    # High-value diagnostic: how much of AEF orman is on gentle slope (<15 deg) & low elev (<250 m) with Tree/Shrub/Crop
    orman_m = valid & (aef_map == 4)
    zeyt_m = valid & (aef_map == 1)
    orman_low_gentle = orman_m & np.isfinite(slope) & (slope < 15.0) & np.isfinite(elev) & (elev < 250.0)
    orman_low_gentle_tree = orman_low_gentle & (wc == 10)
    orman_low_gentle_crop = orman_low_gentle & (wc == 40)
    orman_low_gentle_shrub = orman_low_gentle & (wc == 20)
    orman_conf_lt70_gentle = orman_m & (aef_conf < 0.70) & np.isfinite(slope) & (slope < 15.0) & np.isin(wc, [10, 20, 40])

    # Agreement check: WorldCover Cropland (40) vs AEF crop union {0,1,2,3}
    wc_crop = valid & (wc == 40)
    aef_crop = valid & np.isin(aef_map, [0, 1, 2, 3])
    aef_annual = valid & (aef_map == 2)

    audit = {
        "sources": {
            "dem": DEM_URL,
            "worldcover": WC_URL,
            "aef_map": str(URLA_MAP_PATH),
            "urla_boundary": str(URLA_BOUNDARY_PATH),
        },
        "grid": {
            "crs": str(ref_profile["crs"]),
            "shape": [ref_profile["height"], ref_profile["width"]],
            "pixel_m": 10.0,
            "urla_valid_px": int(valid.sum()),
            "urla_valid_ha": round(float(valid.sum()) * 0.01, 2),
        },
        "terrain_summary_urla": {
            "elevation_m_min_p50_max": [
                round(float(np.nanmin(elev[valid])), 1),
                round(float(np.nanmedian(elev[valid])), 1),
                round(float(np.nanmax(elev[valid])), 1),
            ],
            "slope_deg_p50_p90_max": [
                round(float(np.nanmedian(slope[valid])), 2),
                round(float(np.nanpercentile(slope[valid], 90)), 2),
                round(float(np.nanmax(slope[valid])), 2),
            ],
        },
        "worldcover_cropland_vs_aef": {
            "wc40_cropland_ha": round(float(wc_crop.sum()) * 0.01, 2),
            "aef_crop_union_ha": round(float(aef_crop.sum()) * 0.01, 2),
            "aef_annual_ha": round(float(aef_annual.sum()) * 0.01, 2),
            "overlap_wc40_and_aef_crop_ha": round(float((wc_crop & aef_crop).sum()) * 0.01, 2),
            "wc40_assigned_to_aef_orman_ha": round(float((wc_crop & orman_m).sum()) * 0.01, 2),
            "wc40_assigned_to_aef_maki_ha": round(float((wc_crop & valid & (aef_map == 5)).sum()) * 0.01, 2),
            "wc10_tree_assigned_to_aef_zeyt_ha": round(float((valid & (wc == 10) & zeyt_m).sum()) * 0.01, 2),
            "wc20_shrub_assigned_to_aef_zeyt_ha": round(float((valid & (wc == 20) & zeyt_m).sum()) * 0.01, 2),
            "wc40_crop_assigned_to_aef_zeyt_ha": round(float((wc_crop & zeyt_m).sum()) * 0.01, 2),
        },
        "orman_olive_leakage_diagnostic": {
            "aef_orman_total_ha": round(float(orman_m.sum()) * 0.01, 2),
            "aef_orman_slope_lt15_elev_lt250_ha": round(float(orman_low_gentle.sum()) * 0.01, 2),
            "aef_orman_gentle_low_wc10_tree_ha": round(float(orman_low_gentle_tree.sum()) * 0.01, 2),
            "aef_orman_gentle_low_wc20_shrub_ha": round(float(orman_low_gentle_shrub.sum()) * 0.01, 2),
            "aef_orman_gentle_low_wc40_crop_ha": round(float(orman_low_gentle_crop.sum()) * 0.01, 2),
            "aef_orman_conf_lt070_slope_lt15_wc10_20_40_ha": round(float(orman_conf_lt70_gentle.sum()) * 0.01, 2),
        },
        "stratified_classes": {
            name: stratify_class(valid & (aef_map == idx), wc, elev, slope)
            for idx, name in [(4, "orman"), (1, "zeytinlik_meyvelik"), (0, "bag"), (2, "yillik_tarla_sebze")]
        },
    }

    audit_path = OUT_DIR / "urla_worldcover_terrain_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[wrote] {audit_path}")

    print("\n=== Cross-tab AEF 2025 CORINE-9 x ESA WorldCover 2021 (ha) ===")
    print(df_cross.to_string(index=False))
    print("\n=== Cropland / Olive-vs-Forest Audit ===")
    print(json.dumps(audit["worldcover_cropland_vs_aef"], indent=2))
    print(json.dumps(audit["orman_olive_leakage_diagnostic"], indent=2))


if __name__ == "__main__":
    main()
