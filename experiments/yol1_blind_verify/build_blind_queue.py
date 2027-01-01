"""Build strictly blind, holdout-segregated verification queue for Urla (Yol 1).

Exact holdout grid matches `data/labels/urla_olive_v1/inventory.py` (EPSG:32635):
- ORIGIN_X = 464970.0, ORIGIN_Y = 4253610.0, BLOCK_M = 2560.0
- block = f"{int((c.x - 464970.0) // 2560.0)}_{int((4253610.0 - c.y) // 2560.0)}"

Zero-leakage guarantees:
- Excludes full 2560x2560 m reserved block cells for U001-U012 PLUS 500 m buffer in EPSG:32635,
  AND any polygon with `holdout_zone=True` (+500 m buffer), AND any candidate whose block ID
  matches a reserved block.
- Every DEV and HOLDOUT record gets its exact computed `block` ID (zero empty blocks).
- `outputs/blind_queue_neutral.geojson` contains ONLY neutral properties:
  review_code, cohort, mahalle, area_ha, lon, lat, split, training_allowed.
- `outputs/analyst_key_private.csv` keeps the private mapping to canonical field_id and exact block.
"""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import shapes
from shapely.geometry import Point, Polygon, box, mapping, shape
from shapely.ops import transform as shp_transform, unary_union

ROOT = Path(r"c:\Projeler\sentinel-crop-pipeline")
DRIVE_BASE = Path(r"G:\Drive'ım\sentinel-crop-pipeline")
LABELS_DIR = ROOT / "data" / "labels"
AEF_CACHE = ROOT / "data" / "aef_cache"
CLMS_CACHE = ROOT / "data" / "clms_cache"
OUT_DIR = ROOT / "experiments" / "yol1_blind_verify" / "outputs"

ORIGIN_X = 464970.0
ORIGIN_Y = 4253610.0
BLOCK_M = 2560.0

TO_UTM = Transformer.from_crs(4326, 32635, always_xy=True).transform
TO_WGS = Transformer.from_crs(32635, 4326, always_xy=True).transform


def to_utm_geom(g):
    return shp_transform(TO_UTM, g)


def to_wgs_geom(g):
    return shp_transform(TO_WGS, g)


def block_id_utm(g_utm) -> str:
    """Exact block formula matching data/labels/urla_olive_v1/inventory.py."""
    c = g_utm.centroid
    bx = int((c.x - ORIGIN_X) // BLOCK_M)
    by = int((ORIGIN_Y - c.y) // BLOCK_M)
    return f"{bx}_{by}"


def block_box_utm(bid: str):
    """Exact 2560x2560 m square geometry for a block ID in EPSG:32635."""
    bx, by = [int(v) for v in bid.split("_")]
    x0 = ORIGIN_X + bx * BLOCK_M
    x1 = x0 + BLOCK_M
    y1 = ORIGIN_Y - by * BLOCK_M
    y0 = y1 - BLOCK_M
    return box(x0, y0, x1, y1)


def geom_area_ha(g_utm) -> float:
    return round(float(g_utm.area) / 10000.0, 4)


def geom_lonlat(g_utm) -> tuple[float, float]:
    pt = g_utm.representative_point()
    lon, lat = TO_WGS(pt.x, pt.y)
    return round(float(lon), 6), round(float(lat), 6)


def load_v1_polygons() -> dict[str, tuple[object, str]]:
    """Polygonize exact v1 weak fields from alan_no_v1.tif + alan_no_v1.json -> {field_id: (geom_utm, sinif)}."""
    alan_tif = DRIVE_BASE / "labels" / "urla_v1" / "alan_no_v1.tif"
    alan_json = json.loads((DRIVE_BASE / "labels" / "urla_v1" / "alan_no_v1.json").read_text(encoding="utf-8"))
    idx_to_id = {int(k): str(v) for k, v in alan_json.items()}
    df_v1 = pd.read_csv(ROOT / "experiments" / "yol2_alphaearth" / "outputs" / "urla_v1_aef_2025.csv")
    sinif_map = dict(zip(df_v1["field_id"].astype(str), df_v1["sinif"].astype(str)))

    geoms_by_fid: dict[str, list] = {}
    with rasterio.open(alan_tif) as ds:
        arr = ds.read(1)
        tr = ds.transform
        mask = arr >= 0
        for g_dict, val in shapes(arr, mask=mask, transform=tr):
            fid = idx_to_id.get(int(val))
            if fid:
                geoms_by_fid.setdefault(fid, []).append(shape(g_dict))

    out: dict[str, tuple[object, str]] = {}
    for fid, parts in geoms_by_fid.items():
        g = unary_union(parts).buffer(0)
        if not g.is_empty:
            out[fid] = (g, sinif_map.get(fid, "unknown"))
    return out


def nearest_mahalle(pt_utm, ref_mahalles: list[tuple[object, str]]) -> str:
    if not ref_mahalles:
        return "Urla"
    best_d, best_m = float("inf"), "Urla"
    for g, m in ref_mahalles:
        d = pt_utm.distance(g)
        if d < best_d:
            best_d, best_m = d, m
    return best_m


def sample_uncertain_forest_olive_cells(
    n_target: int,
    reserved_blocks: set[str],
    holdout_zone_500,
    avoid_union_utm,
    ref_mahalles: list[tuple[object, str]],
) -> list[dict]:
    """Select 50x50 m cells in gentle (<15 deg) WC 10/20 zones where AEF conf < 0.70 and orman/zeytin compete."""
    from scipy.ndimage import maximum_filter

    with rasterio.open(AEF_CACHE / "urla_aef_2025_corine9_map.tif") as ds:
        aef_map = ds.read(1)
        tr = ds.transform
    with rasterio.open(AEF_CACHE / "urla_aef_2025_corine9_conf.tif") as ds:
        aef_conf = ds.read(1).astype(np.float32)
    with rasterio.open(CLMS_CACHE / "urla_worldcover_2021_10m.tif") as ds:
        wc = ds.read(1)
    with rasterio.open(CLMS_CACHE / "urla_terrain_10m.tif") as ds:
        slope = ds.read(2).astype(np.float32)

    has_orman = maximum_filter((aef_map == 4).astype(np.uint8), size=9) > 0
    has_zeyt = maximum_filter((aef_map == 1).astype(np.uint8), size=9) > 0
    cand = (
        np.isin(aef_map, [1, 4])
        & has_orman
        & has_zeyt
        & np.isin(wc, [10, 20])
        & np.isfinite(slope)
        & (slope < 15.0)
        & np.isfinite(aef_conf)
        & (aef_conf < 0.70)
    )
    rr, cc = np.nonzero(cand)
    if len(rr) == 0:
        return []
    order = np.argsort(aef_conf[rr, cc])

    chosen = []
    chosen_pts: list[tuple[float, float]] = []
    for idx in order:
        r, c = int(rr[idx]), int(cc[idx])
        cx = tr.c + (c + 0.5) * tr.a
        cy = tr.f + (r + 0.5) * tr.e
        if any(math.hypot(cx - px, cy - py) < 500.0 for px, py in chosen_pts):
            continue
        cell = Polygon([
            (cx - 25.0, cy - 25.0),
            (cx + 25.0, cy - 25.0),
            (cx + 25.0, cy + 25.0),
            (cx - 25.0, cy + 25.0),
        ])
        bid = block_id_utm(cell)
        if bid in reserved_blocks or cell.intersects(holdout_zone_500) or cell.intersects(avoid_union_utm):
            continue
        chosen_pts.append((cx, cy))
        k_id = f"UNC-{len(chosen) + 1:02d}"
        chosen.append({
            "canonical_field_id": k_id,
            "source_file": "derived_aef2025_wc2021_dem",
            "source_group": "uncertain_forest_olive_50m",
            "block": bid,
            "mahalle": nearest_mahalle(Point(cx, cy), ref_mahalles),
            "geom_utm": cell,
            "split": "dev",
            "training_allowed": True,
            "notes_private": f"aef_cls={int(aef_map[r,c])};conf={aef_conf[r,c]:.3f};wc={int(wc[r,c])};slope={slope[r,c]:.1f}",
        })
        if len(chosen) >= n_target:
            break
    return chosen


def greedy_diverse_pick(items: list[dict], must_ids: list[str], k: int) -> list[dict]:
    selected = []
    used = set()
    by_id = {x["canonical_field_id"]: x for x in items}
    for mid in must_ids:
        if mid in by_id and mid not in used:
            selected.append(by_id[mid])
            used.add(mid)
    rem = [x for x in items if x["canonical_field_id"] not in used]
    if not selected and rem:
        rem_sorted = sorted(rem, key=lambda x: x["geom_utm"].representative_point().x)
        selected.append(rem_sorted[0])
        used.add(rem_sorted[0]["canonical_field_id"])
    while len(selected) < k:
        pool = [x for x in items if x["canonical_field_id"] not in used]
        if not pool:
            break
        best = max(
            pool,
            key=lambda cand: min(
                cand["geom_utm"].representative_point().distance(s["geom_utm"].representative_point())
                for s in selected
            ),
        )
        selected.append(best)
        used.add(best["canonical_field_id"])
    return selected[:k]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_gj = json.loads((LABELS_DIR / "urla_olive_v1" / "urla_reference.geojson").read_text(encoding="utf-8"))
    ref_feats = ref_gj["features"]

    # 1. Exact reserved 2560x2560 m grid cells matching inventory.py + U001-U012 + holdout_zone polygons + 500 m buffer
    blind_feats = [f for f in ref_feats if str(f["properties"].get("blind_id") or "").startswith("U")]
    assert len(blind_feats) == 12, f"Expected 12 U001-U012 features, got {len(blind_feats)}"
    blind_blocks = sorted({block_id_utm(to_utm_geom(shape(f["geometry"]))) for f in blind_feats})
    reserved_set = set(blind_blocks)

    true_block_union = unary_union([block_box_utm(b) for b in blind_blocks]).buffer(0)
    holdout_u_union = unary_union([to_utm_geom(shape(f["geometry"])) for f in blind_feats]).buffer(0)
    holdout_ref_polys = [
        to_utm_geom(shape(f["geometry"]))
        for f in ref_feats
        if str(f["properties"].get("block") or "") in reserved_set or bool(f["properties"].get("holdout_zone"))
    ]
    holdout_raw_union = unary_union([true_block_union, holdout_u_union] + holdout_ref_polys).buffer(0)
    holdout_zone_500 = holdout_raw_union.buffer(500.0)
    print(
        f"Reserved 2560m blocks ({len(blind_blocks)}): {blind_blocks} | "
        f"true_grid={true_block_union.area/1e6:.2f} km2 | holdout+500m={holdout_zone_500.area/1e6:.2f} km2"
    )

    ref_mahalles = [
        (to_utm_geom(shape(f["geometry"])).representative_point(), str(f["properties"].get("mahalle") or "Urla"))
        for f in ref_feats
        if f["properties"].get("mahalle")
    ]
    ref_by_id = {str(f["properties"]["field_id"]): f for f in ref_feats}

    v1_polys = load_v1_polygons()
    avoid_list = [to_utm_geom(shape(f["geometry"])) for f in ref_feats] + [g for g, _ in v1_polys.values()]
    avoid_union = unary_union(avoid_list).buffer(0)

    dev_records: list[dict] = []
    seen_fids: set[str] = set()
    skipped_holdout: list[dict] = []

    def is_blocked(g_utm) -> bool:
        return (block_id_utm(g_utm) in reserved_set) or g_utm.intersects(holdout_zone_500)

    def try_add_dev(rec: dict) -> bool:
        fid = rec["canonical_field_id"]
        if fid in seen_fids:
            return False
        bid = block_id_utm(rec["geom_utm"])
        rec["block"] = bid
        if bid in reserved_set or rec["geom_utm"].intersects(holdout_zone_500):
            skipped_holdout.append({"canonical_field_id": fid, "source_group": rec["source_group"], "block": bid})
            return False
        seen_fids.add(fid)
        dev_records.append(rec)
        return True

    # Group 1: weak v1 zeytinlik_meyvelik
    for fid, (g_utm, sinif) in sorted(v1_polys.items()):
        if sinif == "zeytinlik_meyvelik":
            try_add_dev({
                "canonical_field_id": fid,
                "source_file": "labels/urla_v1/alan_no_v1.tif",
                "source_group": "v1_weak_olive_orchard",
                "mahalle": nearest_mahalle(g_utm.representative_point(), ref_mahalles),
                "geom_utm": g_utm,
                "split": "dev",
                "training_allowed": True,
                "notes_private": "v1_weak=zeytinlik_meyvelik",
            })

    # Group 2: Z01-Z20 + C01-C04 + BADEMLER-1..9a
    for fname, sgrp in [
        ("olive_review.geojson", "astra_olive_review"),
        ("contrast.geojson", "astra_contrast"),
    ]:
        gj = json.loads((LABELS_DIR / "urla_olive_v1" / fname).read_text(encoding="utf-8"))
        for f in gj["features"]:
            p = f["properties"]
            fid = str(p["field_id"])
            g_utm = to_utm_geom(shape(f["geometry"]))
            try_add_dev({
                "canonical_field_id": fid,
                "source_file": f"urla_olive_v1/{fname}",
                "source_group": sgrp,
                "mahalle": str(p.get("mahalle") or nearest_mahalle(g_utm.representative_point(), ref_mahalles)),
                "geom_utm": g_utm,
                "split": "dev",
                "training_allowed": True,
                "notes_private": f"review_id={p.get('review_id','')}",
            })

    for bid_name in [f"BADEMLER-{i}" for i in range(1, 9)] + ["BADEMLER-9a"]:
        if bid_name in ref_by_id:
            f = ref_by_id[bid_name]
            p = f["properties"]
            g_utm = to_utm_geom(shape(f["geometry"]))
            try_add_dev({
                "canonical_field_id": bid_name,
                "source_file": "urla_olive_v1/urla_reference.geojson",
                "source_group": "bademler_named",
                "mahalle": str(p.get("mahalle") or "Bademler"),
                "geom_utm": g_utm,
                "split": "dev",
                "training_allowed": True,
                "notes_private": "bademler_subset",
            })

    # Group 3: 12 spatially diverse K/L/B discovery cells strictly outside true 2560m blocks + 500m
    disc_pool: list[dict] = []
    for fname in ("common.geojson", "local.geojson", "candidates.geojson"):
        gj = json.loads((LABELS_DIR / "urla_olive_discovery" / fname).read_text(encoding="utf-8"))
        for f in gj["features"]:
            p = f["properties"]
            did = str(p["id"])
            g_utm = to_utm_geom(shape(f["geometry"]))
            bid = block_id_utm(g_utm)
            if is_blocked(g_utm):
                skipped_holdout.append({"canonical_field_id": did, "source_group": f"discovery_{fname}", "block": bid})
                continue
            disc_pool.append({
                "canonical_field_id": did,
                "source_file": f"urla_olive_discovery/{fname}",
                "source_group": f"discovery_{fname.replace('.geojson','')}",
                "block": bid,
                "mahalle": str(p.get("mahalle") or nearest_mahalle(g_utm.representative_point(), ref_mahalles)),
                "geom_utm": g_utm,
                "split": "dev",
                "training_allowed": True,
                "notes_private": f"discovery_kind={p.get('kind','')}",
            })
    for rec in greedy_diverse_pick(disc_pool, ["B01", "B02", "L10", "K18", "K03"], k=12):
        try_add_dev(rec)

    # Group 4: 12 representative v1 bag / yillik_tarla_sebze fields
    for cls_name, k_cls in [("bag", 6), ("yillik_tarla_sebze", 6)]:
        pool = []
        for fid, (g_utm, sinif) in sorted(v1_polys.items()):
            if sinif != cls_name or fid in seen_fids:
                continue
            bid = block_id_utm(g_utm)
            if is_blocked(g_utm):
                skipped_holdout.append({"canonical_field_id": fid, "source_group": f"v1_weak_{cls_name}", "block": bid})
                continue
            pool.append({
                "canonical_field_id": fid,
                "source_file": "labels/urla_v1/alan_no_v1.tif",
                "source_group": f"v1_weak_{cls_name}",
                "block": bid,
                "mahalle": nearest_mahalle(g_utm.representative_point(), ref_mahalles),
                "geom_utm": g_utm,
                "split": "dev",
                "training_allowed": True,
                "notes_private": f"v1_weak={cls_name}",
            })
        for rec in greedy_diverse_pick(pool, [], k=k_cls):
            try_add_dev(rec)

    for must_fid in ("OSM-WAY-886723945", "OSM-WAY-887582794"):
        if must_fid not in seen_fids and must_fid in ref_by_id:
            f = ref_by_id[must_fid]
            p = f["properties"]
            try_add_dev({
                "canonical_field_id": must_fid,
                "source_file": "urla_olive_v1/urla_reference.geojson",
                "source_group": "ref_named_must",
                "mahalle": str(p.get("mahalle") or "Urla"),
                "geom_utm": to_utm_geom(shape(f["geometry"])),
                "split": "dev",
                "training_allowed": True,
                "notes_private": "named_check",
            })

    # Group 5: 12 high-uncertainty olive-vs-forest 50x50 m cells strictly outside true 2560m blocks + 500m
    for rec in sample_uncertain_forest_olive_cells(12, reserved_set, holdout_zone_500, avoid_union, ref_mahalles):
        try_add_dev(rec)

    # Segregated HOLDOUT_TEST cohort: U001-U012
    holdout_records: list[dict] = []
    for f in sorted(blind_feats, key=lambda x: str(x["properties"]["blind_id"])):
        p = f["properties"]
        bid = str(p["blind_id"])
        fid = str(p["field_id"])
        g_utm = to_utm_geom(shape(f["geometry"]))
        holdout_records.append({
            "review_code": f"TEST-{bid}",
            "canonical_field_id": fid,
            "source_file": "urla_olive_v1/urla_reference.geojson",
            "source_group": "blind_holdout_u",
            "block": block_id_utm(g_utm),
            "mahalle": str(p.get("mahalle") or "Urla"),
            "geom_utm": g_utm,
            "split": "holdout_test",
            "training_allowed": False,
            "notes_private": f"blind_id={bid}",
        })

    rng = random.Random(2026)
    rng.shuffle(dev_records)
    for idx, rec in enumerate(dev_records, start=1):
        rec["review_code"] = f"DEV-{idx:03d}"

    # Hard self-assertions matching exact inventory.py grid
    min_dist_true_blocks = min(rec["geom_utm"].distance(true_block_union) for rec in dev_records)
    min_dist_u = min(rec["geom_utm"].distance(holdout_u_union) for rec in dev_records)
    empty_blocks = sum(1 for rec in dev_records + holdout_records if not str(rec.get("block") or "").strip())
    assert min_dist_true_blocks >= 500.0, f"LEAKAGE: min dist to true 2560m blocks = {min_dist_true_blocks:.1f} m"
    assert min_dist_u >= 500.0, f"LEAKAGE: min dist to U001-U012 = {min_dist_u:.1f} m"
    assert empty_blocks == 0, f"Found {empty_blocks} empty block IDs!"
    assert all(rec["block"] not in reserved_set for rec in dev_records), "DEV block collides with reserved holdout block!"

    all_recs = dev_records + holdout_records
    features_out = []
    for rec in all_recs:
        lon, lat = geom_lonlat(rec["geom_utm"])
        features_out.append({
            "type": "Feature",
            "geometry": mapping(to_wgs_geom(rec["geom_utm"])),
            "properties": {
                "review_code": rec["review_code"],
                "cohort": rec["split"],
                "mahalle": rec["mahalle"],
                "area_ha": geom_area_ha(rec["geom_utm"]),
                "lon": lon,
                "lat": lat,
                "split": rec["split"],
                "training_allowed": bool(rec["training_allowed"]),
            },
        })

    neutral_path = OUT_DIR / "blind_queue_neutral.geojson"
    neutral_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features_out}, ensure_ascii=False),
        encoding="utf-8",
    )

    key_path = OUT_DIR / "analyst_key_private.csv"
    key_cols = [
        "review_code", "canonical_field_id", "source_file", "source_group",
        "block", "mahalle", "split", "training_allowed", "notes_private",
    ]
    with open(key_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=key_cols)
        w.writeheader()
        for rec in all_recs:
            w.writerow({k: rec.get(k, "") for k in key_cols})

    group_counts: dict[str, int] = {}
    for rec in dev_records:
        group_counts[rec["source_group"]] = group_counts.get(rec["source_group"], 0) + 1

    report = {
        "grid_origin_epsg32635": [ORIGIN_X, ORIGIN_Y],
        "block_size_m": BLOCK_M,
        "holdout_blocks": blind_blocks,
        "true_2560m_blocks_km2": round(true_block_union.area / 1e6, 2),
        "holdout_union_plus_500m_km2": round(holdout_zone_500.area / 1e6, 2),
        "dev_count": len(dev_records),
        "holdout_test_count": len(holdout_records),
        "dev_group_counts": group_counts,
        "dev_unique_blocks": len({r["block"] for r in dev_records}),
        "dev_empty_block_count": 0,
        "dev_min_dist_to_true_2560m_blocks_m": round(float(min_dist_true_blocks), 1),
        "dev_min_dist_to_u_polygons_m": round(float(min_dist_u), 1),
        "skipped_due_to_holdout": skipped_holdout,
        "outputs": {
            "neutral_geojson": str(neutral_path),
            "analyst_key_private": str(key_path),
        },
    }
    report_path = OUT_DIR / "queue_build_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[wrote] {neutral_path} (dev={len(dev_records)}, holdout_test={len(holdout_records)})")
    print(f"DEV min dist to TRUE 2560m blocks: {min_dist_true_blocks:.1f} m (>= 500 m)")
    print(f"DEV min dist to U001-U012 polygons: {min_dist_u:.1f} m (>= 500 m)")
    print(f"DEV unique blocks: {report['dev_unique_blocks']} | empty blocks: 0")
    print("DEV breakdown:", json.dumps(group_counts, ensure_ascii=False))
    print(f"Skipped due to holdout overlap ({len(skipped_holdout)}):", sorted({s['canonical_field_id'] for s in skipped_holdout}))


if __name__ == "__main__":
    main()
