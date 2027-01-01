"""Ready-to-run CLMS HRL VLCC 2024 (10 m, tile E57N18, EPSG:3035) module for Urla.

Supports:
- --mode status : display verified 2024 UUID/S3 catalog and check local cache
- --mode s3     : download all 7 verified 2024 layers via CDSE S3 (eodata.dataspace.copernicus.eu)
                  using CDSE_S3_ACCESS_KEY / CDSE_S3_SECRET_KEY from .env (never printing secrets),
                  then warp to Urla 10 m grid and run full cross-audit
- --mode local  : analyze user-downloaded .tif files placed in data/clms_cache/raw/
- --mode cdse   : legacy OAuth check (note: Sentinel Hub OAuth sh- IDs do not serve OData CLMS downloads)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(r"c:\Projeler\sentinel-crop-pipeline")
CLMS_CACHE = ROOT / "data" / "clms_cache"
RAW_DIR = CLMS_CACHE / "raw"
OUT_DIR = ROOT / "experiments" / "yol3_clms_hrl" / "outputs"
URLA_MAP_PATH = ROOT / "data" / "aef_cache" / "urla_aef_2025_corine9_map.tif"
TERRAIN_PATH = CLMS_CACHE / "urla_terrain_10m.tif"
WC_PATH = CLMS_CACHE / "urla_worldcover_2021_10m.tif"
URLA_BOUNDARY_PATH = Path(
    r"G:\Drive'ım\sentinel-crop-pipeline\urla_survey_20261109\inventory\urla_boundary_osm.geojson"
)

S3_ENDPOINT = "https://eodata.dataspace.copernicus.eu"
S3_BUCKET = "eodata"

# Verified CDSE OData UUIDs & S3Paths for CLMS HRL VLCC 2024 10 m, tile E57N18 (EPSG:3035)
# Covers E=5760727..5791326, N=1824467..1873195 (Urla, Izmir)
CLMS_2024_E57N18 = {
    "CTY": {
        "name": "CLMS_HRLVLCC_CTY_S2024_R10m_E57N18_03035_V01_R00",
        "uuid": "4cdd3417-ccf2-48da-acb5-b1866ffbd299",
        "s3_prefix": "CLMS/landcover_landuse/crop_types/clms_vlcc_crop-types_europe_10m_yearly_v1/2024/01/01/CLMS_HRLVLCC_CTY_S2024_R10m_E57N18_03035_V01_R00",
        "bytes": 2829820,
        "description": "Crop Types 2024 (10 m)",
    },
    "CTYCL": {
        "name": "CLMS_HRLVLCC_CTYCL_S2024_R10m_E57N18_03035_V01_R00",
        "uuid": "7ff5c072-6179-4872-bc94-51d48637a763",
        "s3_prefix": "CLMS/landcover_landuse/crop_types/clms_vlcc_crop-types-confidence-layer_europe_10m_yearly_v1/2024/01/01/CLMS_HRLVLCC_CTYCL_S2024_R10m_E57N18_03035_V01_R00",
        "bytes": 6844600,
        "description": "Crop Types Confidence Level 2024 (10 m)",
    },
    "TCD": {
        "name": "CLMS_HRLVLCC_TCD_S2024_R10m_E57N18_03035_V01_R00",
        "uuid": "d025afca-245a-4ebd-8973-d881a303cccc",
        "s3_prefix": "CLMS/landcover_landuse/tree_cover_density/clms_vlcc_tree-cover-density_europe_10m_yearly_v1/2024/01/01/CLMS_HRLVLCC_TCD_S2024_R10m_E57N18_03035_V01_R00",
        "bytes": 11801551,
        "description": "Tree Cover Density 2024 (10 m)",
    },
    "DLT": {
        "name": "CLMS_HRLVLCC_DLT_S2024_R10m_E57N18_03035_V01_R00",
        "uuid": "cd9fc1be-7ae4-49d5-b888-b0b9dc7925a0",
        "s3_prefix": "CLMS/landcover_landuse/dominant_leaf_type/clms_vlcc_dominant-leaf-type_europe_10m_yearly_v1/2024/01/01/CLMS_HRLVLCC_DLT_S2024_R10m_E57N18_03035_V01_R00",
        "bytes": 3250018,
        "description": "Dominant Leaf Type 2024 (10 m; broadleaf vs coniferous)",
    },
    "CPFLP": {
        "name": "CLMS_HRLVLCC_CPFLP_S2024_R10m_E57N18_03035_V01_R00",
        "uuid": "e7816b52-2698-40a8-9012-cc0b7819c5f4",
        "s3_prefix": "CLMS/landcover_landuse/cropping_patterns/clms_vlcc_fallow-land-presence_europe_10m_yearly_v1/2024/01/01/CLMS_HRLVLCC_CPFLP_S2024_R10m_E57N18_03035_V01_R00",
        "bytes": 974133,
        "description": "Cropland Fallow Land Presence / Crop Presence 2024 (10 m)",
    },
    "GRA": {
        "name": "CLMS_HRLVLCC_GRA_S2024_R10m_E57N18_03035_V01_R00",
        "uuid": "4f5d967e-5cf0-47d8-8fdc-219f1af1d816",
        "s3_prefix": "CLMS/landcover_landuse/grassland_and_herbaceous/clms_vlcc_grassland_europe_10m_yearly_v1/2024/01/01/CLMS_HRLVLCC_GRA_S2024_R10m_E57N18_03035_V01_R00",
        "bytes": 2458550,
        "description": "Grassland 2024 (10 m)",
    },
    "PLOUGH": {
        "name": "CLMS_HRLVLCC_PLOUGH_S2024_R10m_E57N18_03035_V01_R00",
        "uuid": "32c3cd1e-4015-49a8-b4c0-930d86656363",
        "s3_prefix": "CLMS/landcover_landuse/grassland_and_herbaceous/clms_vlcc_ploughing-indicator_europe_10m_yearly_v1/2024/01/01/CLMS_HRLVLCC_PLOUGH_S2024_R10m_E57N18_03035_V01_R00",
        "bytes": 1738543,
        "description": "Ploughing Indicator 2024 (10 m)",
    },
}

CTY_LEGEND = {
    0: "Non-cropland",
    1110: "Wheat",
    1120: "Barley",
    1130: "Maize",
    1140: "Rice",
    1150: "Other cereals",
    1210: "Fresh vegetables",
    1220: "Dry pulses",
    1310: "Potatoes",
    1320: "Sugar beet",
    1410: "Sunflower",
    1420: "Soybeans",
    1430: "Rapeseed",
    1440: "Other industrial crops",
    2100: "Grapes (vineyard)",
    2200: "Olives",
    2310: "Fruits",
    2320: "Nuts",
    3100: "Unclassified annual cropland",
    3200: "Unclassified permanent cropland",
    255: "Outside / nodata",
    65535: "Outside / nodata",
}

DLT_LEGEND = {0: "non_tree", 1: "broadleaved", 2: "coniferous", 254: "unclassifiable", 255: "outside"}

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

TUIK_2025_HA = {
    "bag": 144.0,
    "zeytinlik_meyvelik": 4800.0,
    "yillik_tarla_sebze": 1697.0,
}

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
ODATA_DL_FMT = "https://zipper.dataspace.copernicus.eu/odata/v1/Products({uuid})/$value"


def load_env_values(env_path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not env_path.exists():
        return vals
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def get_s3_creds() -> tuple[str, str]:
    env = load_env_values(ROOT / ".env")
    def pick(keys: list[str]) -> str:
        for k in keys:
            v = os.environ.get(k) or env.get(k, "")
            if v:
                return v
        return ""
    ak = pick(["CDSE_S3_ACCESS_KEY", "S3_ACCESS_KEY", "AWS_ACCESS_KEY_ID"])
    sk = pick(["CDSE_S3_SECRET_KEY", "S3_SECRET_KEY", "AWS_SECRET_ACCESS_KEY"])
    return ak, sk


def print_status() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ak, sk = get_s3_creds()
    print("=== CLMS HRL VLCC 2024 E57N18 Catalog (Urla, EPSG:3035, 10 m) ===")
    print(f"S3 creds configured: {'YES' if (ak and sk) else 'NO'}")
    found = 0
    for key, meta in CLMS_2024_E57N18.items():
        matches = sorted(set(list(RAW_DIR.glob(f"*{meta['name']}*.tif")) + list(RAW_DIR.glob(f"*_{key}_2024*.tif"))))
        state = f"LOCAL ({matches[0].name})" if matches else "MISSING"
        if matches:
            found += 1
        print(f"  {key:<7} {meta['bytes']/1e6:5.2f} MB  {meta['uuid']}  [{state}]  - {meta['description']}")
    print(f"\nLocal readiness: {found}/{len(CLMS_2024_E57N18)} layers present in {RAW_DIR}")


def download_s3_products() -> int:
    import boto3
    from botocore.client import Config
    from botocore.exceptions import ClientError

    ak, sk = get_s3_creds()
    if not ak or not sk:
        print("[S3] CDSE_S3_ACCESS_KEY / CDSE_S3_SECRET_KEY missing in .env.")
        return 2

    print(f"[S3] Connecting to {S3_ENDPOINT} (access_key len={len(ak)}, secret set={bool(sk)})...", flush=True)
    s3 = boto3.client(
        "s3",
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
        endpoint_url=S3_ENDPOINT,
        config=Config(signature_version="s3v4"),
    )
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for key, meta in CLMS_2024_E57N18.items():
        prefix = meta["s3_prefix"].lstrip("/")
        try:
            resp = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix)
        except ClientError as exc:
            err_code = exc.response.get("Error", {}).get("Code", "Unknown")
            print(f"[S3 error] {key}: ClientError {err_code}", flush=True)
            return 3
        objs = resp.get("Contents") or []
        tifs = [o for o in objs if o["Key"].lower().endswith(".tif")]
        if not tifs:
            keys_found = [Path(o["Key"]).name for o in objs]
            print(f"[S3 warn] {key}: no .tif found under prefix (objects={keys_found})", flush=True)
            continue
        for o in tifs:
            obj_key = o["Key"]
            size = int(o["Size"])
            dst = RAW_DIR / Path(obj_key).name
            if dst.exists() and dst.stat().st_size == size:
                print(f"[skip] {key}: cached {dst.name} ({size/1e6:.2f} MB)", flush=True)
            else:
                print(f"[download] {key}: {dst.name} ({size/1e6:.2f} MB)...", flush=True)
                tmp = dst.with_suffix(dst.suffix + ".part")
                s3.download_file(S3_BUCKET, obj_key, str(tmp))
                tmp.replace(dst)
        ok += 1
    print(f"[S3] Downloaded/verified {ok}/{len(CLMS_2024_E57N18)} layers.", flush=True)
    return 0 if ok > 0 else 4


def print_cdse_refresh_instructions() -> None:
    print(
        "\n[CDSE OAuth] Credentials in .env are rejected by CDSE OAuth (HTTP 401).\n"
        "Note: For CLMS 2024 downloads, use --mode s3 with CDSE_S3_ACCESS_KEY / CDSE_S3_SECRET_KEY.\n"
        "For Sentinel Hub Process API (S2), create a new OAuth client at:\n"
        "  https://shapps.dataspace.copernicus.eu/dashboard/#/account/settings\n"
    )


def get_cdse_token() -> str | None:
    env_file = load_env_values(ROOT / ".env")
    cid = os.environ.get("CDSE_CLIENT_ID") or env_file.get("CDSE_CLIENT_ID", "")
    csec = os.environ.get("CDSE_CLIENT_SECRET") or env_file.get("CDSE_CLIENT_SECRET", "")
    if not cid or not csec:
        print("[CDSE] CDSE_CLIENT_ID or CDSE_CLIENT_SECRET is empty/missing.")
        print_cdse_refresh_instructions()
        return None
    print(f"[CDSE] Requesting token (client_id len={len(cid)}, secret set={bool(csec)})...")
    payload = urllib.parse.urlencode(
        {"grant_type": "client_credentials", "client_id": cid, "client_secret": csec}
    ).encode("utf-8")
    req = urllib.request.Request(
        TOKEN_URL,
        data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            tok = json.loads(resp.read().decode("utf-8")).get("access_token")
            return tok
    except urllib.error.HTTPError as exc:
        print(f"[CDSE] HTTP {exc.code} during OAuth token request.")
        print_cdse_refresh_instructions()
        return None


def analyze_local() -> int:
    import numpy as np
    import pandas as pd
    import rasterio
    from pyproj import Transformer
    from rasterio import features
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from shapely.geometry import shape
    from shapely.ops import transform as shp_transform

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    found: dict[str, Path] = {}
    for key, meta in CLMS_2024_E57N18.items():
        cands = sorted(set(list(RAW_DIR.glob(f"*{meta['name']}*.tif")) + list(RAW_DIR.glob(f"*_{key}_2024*.tif"))))
        if cands:
            found[key] = cands[0]

    if not found:
        print(f"[local] No CLMS 2024 .tif files found in {RAW_DIR}")
        print_status()
        return 1

    with rasterio.open(URLA_MAP_PATH) as ref:
        aef_map = ref.read(1)
        ref_profile = ref.profile.copy()

    slope = None
    if TERRAIN_PATH.exists():
        with rasterio.open(TERRAIN_PATH) as tds:
            slope = tds.read(2).astype(np.float32)

    gj = json.loads(URLA_BOUNDARY_PATH.read_text(encoding="utf-8"))
    to_utm = Transformer.from_crs(4326, ref_profile["crs"], always_xy=True).transform
    geoms = (
        [(shp_transform(to_utm, shape(f["geometry"])), 1) for f in gj["features"]]
        if gj.get("type") == "FeatureCollection"
        else [(shp_transform(to_utm, shape(gj["geometry"] if gj.get("type") == "Feature" else gj)), 1)]
    )
    urla_bnd = features.rasterize(
        geoms,
        out_shape=(ref_profile["height"], ref_profile["width"]),
        transform=ref_profile["transform"],
        fill=0,
        dtype=np.uint8,
    ).astype(bool)
    valid = urla_bnd & (aef_map != 255)

    warped_dir = CLMS_CACHE / "warped_2024"
    warped_dir.mkdir(parents=True, exist_ok=True)
    warped_arrays: dict[str, np.ndarray] = {}

    summary: dict = {
        "layers_analyzed": sorted(found.keys()),
        "urla_valid_ha": round(float(valid.sum()) * 0.01, 2),
        "tuik_2025_ha": TUIK_2025_HA,
        "stats_ha": {},
    }

    for key, path in sorted(found.items()):
        with rasterio.open(path) as src:
            with WarpedVRT(
                src,
                crs=ref_profile["crs"],
                transform=ref_profile["transform"],
                width=ref_profile["width"],
                height=ref_profile["height"],
                resampling=Resampling.nearest,
            ) as vrt:
                arr = vrt.read(1)
        out_tif = warped_dir / f"urla_clms_{key.lower()}_2024_10m.tif"
        prof = ref_profile.copy()
        prof.update(dtype=str(arr.dtype), count=1, compress="ZSTD", tiled=True, blockxsize=256, blockysize=256)
        with rasterio.open(out_tif, "w", **prof) as dst:
            dst.write(arr, 1)
            dst.set_band_description(1, CLMS_2024_E57N18[key]["description"])
        print(f"[warped] {out_tif.name} dtype={arr.dtype}", flush=True)
        warped_arrays[key] = arr

        if key in ("CTY", "DLT", "CPFLP", "GRA", "PLOUGH"):
            vals, cnts = np.unique(arr[valid], return_counts=True)
            summary["stats_ha"][key] = {
                str(int(v)): round(float(c) * 0.01, 2) for v, c in zip(vals, cnts)
            }
        elif key == "TCD":
            vv = arr[valid]
            vv = vv[vv <= 100]
            summary["stats_ha"]["TCD_summary"] = {
                "p25_p50_p75_p90": [round(float(np.percentile(vv, q)), 1) for q in (25, 50, 75, 90)] if len(vv) else None,
                "tree_gt0_ha": round(float((vv > 0).sum()) * 0.01, 2),
                "tree_ge30_ha": round(float((vv >= 30).sum()) * 0.01, 2),
            }

    # CTY cross-tab vs AEF 2025 CORINE-9
    if "CTY" in warped_arrays:
        cty = warped_arrays["CTY"]
        vals = sorted(int(v) for v in np.unique(cty[valid]).tolist() if int(v) not in (255, 65535))
        rows = []
        for idx, cls_name in enumerate(CORINE_9):
            m = valid & (aef_map == idx)
            r = {"aef_2025_class": cls_name, "total_ha": round(float(m.sum()) * 0.01, 2)}
            for code in vals:
                lbl = CTY_LEGEND.get(code, f"code_{code}")
                r[f"cty_{code}_{lbl}"] = round(float((m & (cty == code)).sum()) * 0.01, 2)
            rows.append(r)
        tot = {"aef_2025_class": "TOTAL", "total_ha": round(float(valid.sum()) * 0.01, 2)}
        for code in vals:
            lbl = CTY_LEGEND.get(code, f"code_{code}")
            tot[f"cty_{code}_{lbl}"] = round(float((valid & (cty == code)).sum()) * 0.01, 2)
        rows.append(tot)
        df_cty = pd.DataFrame(rows)
        out_csv = OUT_DIR / "clms_2024_cty_crosstab_ha.csv"
        df_cty.to_csv(out_csv, index=False, encoding="utf-8")
        print(f"[wrote] {out_csv}", flush=True)

        cty_named = {}
        for code in vals:
            ha = round(float((valid & (cty == code)).sum()) * 0.01, 2)
            cty_named[f"{code}_{CTY_LEGEND.get(code, 'unknown')}"] = ha
        summary["cty_2024_urla_named_ha"] = cty_named
        print("\n=== CLMS 2024 CTY Urla Totals (ha) ===")
        for k, v in cty_named.items():
            if v > 0:
                print(f"  {k:<38}: {v:10.2f} ha")

    # DLT x AEF 2025 x slope < 15 deg
    if "DLT" in warped_arrays:
        dlt = warped_arrays["DLT"]
        dlt_audit = {}
        for idx, name in [(4, "orman"), (1, "zeytinlik_meyvelik"), (0, "bag"), (5, "maki_calilik")]:
            m_all = valid & (aef_map == idx)
            entry: dict = {"total_ha": round(float(m_all.sum()) * 0.01, 2), "all_slope": {}, "slope_lt15": {}}
            for dcode, dname in DLT_LEGEND.items():
                ha_all = round(float((m_all & (dlt == dcode)).sum()) * 0.01, 2)
                if ha_all > 0:
                    entry["all_slope"][dname] = ha_all
                if slope is not None:
                    ha_g = round(float((m_all & (dlt == dcode) & np.isfinite(slope) & (slope < 15.0)).sum()) * 0.01, 2)
                    if ha_g > 0:
                        entry["slope_lt15"][dname] = ha_g
            dlt_audit[name] = entry
        summary["dlt_x_aef2025_x_slope_ha"] = dlt_audit
        print("\n=== CLMS 2024 DLT (Broadleaved vs Coniferous) x AEF 2025 (ha) ===")
        print(json.dumps(dlt_audit, indent=2))

    # TCD inside key classes
    if "TCD" in warped_arrays:
        tcd = warped_arrays["TCD"]
        tcd_audit = {}
        subsets = {
            "aef_zeytinlik_meyvelik": valid & (aef_map == 1),
            "aef_orman": valid & (aef_map == 4),
            "aef_maki_calilik": valid & (aef_map == 5),
            "aef_bag": valid & (aef_map == 0),
        }
        if "CTY" in warped_arrays:
            subsets["clms_olives_2200"] = valid & (warped_arrays["CTY"] == 2200)
        for sname, smask in subsets.items():
            vv = tcd[smask]
            vv = vv[vv <= 100]
            if len(vv):
                tcd_audit[sname] = {
                    "ha": round(float(len(vv)) * 0.01, 2),
                    "p25": round(float(np.percentile(vv, 25)), 1),
                    "p50": round(float(np.percentile(vv, 50)), 1),
                    "p75": round(float(np.percentile(vv, 75)), 1),
                    "mean": round(float(vv.mean()), 1),
                }
        summary["tcd_2024_by_class"] = tcd_audit
        print("\n=== CLMS 2024 TCD (%) by Class ===")
        print(json.dumps(tcd_audit, indent=2))

    out_json = OUT_DIR / "clms_2024_audit.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[wrote] {out_json}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CLMS HRL VLCC 2024 (E57N18) module for Urla")
    ap.add_argument("--mode", choices=["status", "s3", "local", "cdse"], default="status")
    args = ap.parse_args()

    if args.mode == "status":
        print_status()
        return 0
    if args.mode == "s3":
        rc = download_s3_products()
        if rc != 0:
            return rc
        return analyze_local()
    if args.mode == "local":
        return analyze_local()
    if args.mode == "cdse":
        tok = get_cdse_token()
        if not tok:
            return 2
        print("[CDSE] OAuth token valid! (Use --mode s3 for CLMS downloads.)")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
