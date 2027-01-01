"""Leakage (EXACT inventory.py 2560m grid), schema, sightline, media-isolation, and round-trip tests."""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import pandas as pd
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform as shp_transform, unary_union

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
OUT_DIR = SCRIPT_DIR / "outputs"
NEUTRAL_GJ = OUT_DIR / "blind_queue_neutral.geojson"
KEY_CSV = OUT_DIR / "analyst_key_private.csv"
SIGHTLINES_JSON = OUT_DIR / "road_sightlines.json"
MEDIA_DEV = SCRIPT_DIR / "verification_media" / "dev"
HTML_PATH = SCRIPT_DIR / "blind_workbench.html"
QUEUE_PQ = ROOT / "data" / "clms_cache" / "urla_queue_multimodal_69.parquet"

# Independent copy of exact block grid from data/labels/urla_olive_v1/inventory.py
ORIGIN_X = 464970.0
ORIGIN_Y = 4253610.0
BLOCK_M = 2560.0

TO_UTM = Transformer.from_crs(4326, 32635, always_xy=True).transform
FORBIDDEN = [
    "rf4",
    "rf10",
    "aef_bin_olive",
    "aef_pred3",
    "URLA-BIRGI-OLIVE01",
    "BADEMLER-1",
    "zeytinlik_meyvelik",
    "s2_rank_index",
    "wc_tree",
]
ALLOWED_KEYS = {
    "review_code",
    "cohort",
    "mahalle",
    "area_ha",
    "lon",
    "lat",
    "split",
    "training_allowed",
}


def _block_id(g_utm) -> str:
    c = g_utm.centroid
    return f"{int((c.x - ORIGIN_X) // BLOCK_M)}_{int((ORIGIN_Y - c.y) // BLOCK_M)}"


def _block_box(bid: str):
    bx, by = [int(v) for v in bid.split("_")]
    x0 = ORIGIN_X + bx * BLOCK_M
    y1 = ORIGIN_Y - by * BLOCK_M
    return box(x0, y1 - BLOCK_M, x0 + BLOCK_M, y1)


def _exact_holdout_geoms():
    ref = json.loads((ROOT / "data/labels/urla_olive_v1/urla_reference.geojson").read_text(encoding="utf-8"))
    feats = ref["features"]
    blind_feats = [f for f in feats if str(f["properties"].get("blind_id") or "").startswith("U")]
    assert len(blind_feats) == 12
    reserved_blocks = {_block_id(shp_transform(TO_UTM, shape(f["geometry"]))) for f in blind_feats}
    true_grid_union = unary_union([_block_box(b) for b in reserved_blocks]).buffer(0)
    u_union = unary_union([shp_transform(TO_UTM, shape(f["geometry"])) for f in blind_feats]).buffer(0)
    return reserved_blocks, true_grid_union, u_union


def test_zero_holdout_overlap_true_2560m_grid():
    gj = json.loads(NEUTRAL_GJ.read_text(encoding="utf-8"))
    reserved_blocks, true_grid_union, u_union = _exact_holdout_geoms()
    key = pd.read_csv(KEY_CSV)
    key_by_code = {str(r["review_code"]): r for _, r in key.iterrows()}

    devs = [f for f in gj["features"] if f["properties"]["split"] == "dev"]
    tests = [f for f in gj["features"] if f["properties"]["split"] == "holdout_test"]
    assert len(devs) >= 50, f"Expected >=50 dev items, got {len(devs)}"
    assert len(tests) == 12, f"Expected exactly 12 holdout items, got {len(tests)}"

    # Zero empty block IDs in private key
    empty_b = key["block"].isna() | (key["block"].astype(str).str.strip() == "")
    assert int(empty_b.sum()) == 0, f"Found {int(empty_b.sum())} empty block IDs in analyst_key_private.csv"

    for f in tests:
        code = f["properties"]["review_code"]
        assert f["properties"]["training_allowed"] is False
        assert code.startswith("TEST-U")
        g_utm = shp_transform(TO_UTM, shape(f["geometry"]))
        assert str(key_by_code[code]["block"]) == _block_id(g_utm)

    for f in devs:
        code = f["properties"]["review_code"]
        assert f["properties"]["training_allowed"] is True
        g_utm = shp_transform(TO_UTM, shape(f["geometry"]))
        bid = _block_id(g_utm)
        assert bid not in reserved_blocks, f"DEV {code} inside reserved block {bid}!"
        assert str(key_by_code[code]["block"]) == bid, f"Block mismatch for {code}: key={key_by_code[code]['block']} vs geom={bid}"
        d_grid = g_utm.distance(true_grid_union)
        d_u = g_utm.distance(u_union)
        assert d_grid >= 500.0, f"DEV {code} only {d_grid:.1f} m from true 2560m holdout block (< 500 m)!"
        assert d_u >= 500.0, f"DEV {code} only {d_u:.1f} m from U001-U012 polygon (< 500 m)!"

    codes = [f["properties"]["review_code"] for f in gj["features"]]
    assert len(codes) == len(set(codes)), "Duplicate review_code!"
    assert set(codes) == set(key_by_code.keys()), "1-to-1 mismatch between GeoJSON and analyst_key_private.csv"


def test_zero_forbidden_strings_in_geojson_and_html():
    gj_raw = NEUTRAL_GJ.read_text(encoding="utf-8")
    gj = json.loads(gj_raw)
    for f in gj["features"]:
        extra = set(f["properties"].keys()) - ALLOWED_KEYS
        assert not extra, f"Extra keys in neutral GeoJSON: {extra}"
    for bad in FORBIDDEN:
        assert bad not in gj_raw, f"Forbidden string '{bad}' leaked into neutral GeoJSON"

    html = HTML_PATH.read_text(encoding="utf-8")
    for sid in ("queue-data", "sightlines-data", "pano-data"):
        m = re.search(rf'<script id="{sid}" type="application/json">(.*?)</script>', html, flags=re.S)
        assert m, f"Embedded {sid} script not found in blind_workbench.html"
        embedded = m.group(1)
        for bad in FORBIDDEN:
            assert bad not in embedded, f"Forbidden string '{bad}' leaked into HTML {sid}"


def test_road_sightlines_media_and_cache_sync():
    assert SIGHTLINES_JSON.exists(), "road_sightlines.json missing"
    raw = SIGHTLINES_JSON.read_text(encoding="utf-8")
    for bad in FORBIDDEN:
        assert bad not in raw, f"Forbidden string '{bad}' leaked into road_sightlines.json"
    sight = json.loads(raw)
    gj = json.loads(NEUTRAL_GJ.read_text(encoding="utf-8"))
    all_codes = {f["properties"]["review_code"] for f in gj["features"]}
    dev_codes = [f["properties"]["review_code"] for f in gj["features"] if f["properties"]["split"] == "dev"]
    dev_hits = [c for c in dev_codes if c in sight]
    assert len(dev_hits) >= int(0.7 * len(dev_codes)), f"Low DEV road coverage: {len(dev_hits)}/{len(dev_codes)}"
    for code, s in sight.items():
        hdg = s["road_heading"]
        assert isinstance(hdg, int) and 0 <= hdg <= 359, f"Bad heading for {code}: {hdg}"

    assert MEDIA_DEV.exists(), "verification_media/dev missing"
    jpgs = sorted(p.name for p in MEDIA_DEV.glob("*_map.jpg"))
    assert len(jpgs) == len(dev_codes), f"Expected {len(dev_codes)} DEV map jpgs, got {len(jpgs)}"
    assert not any(n.startswith("TEST-U") for n in jpgs), "Holdout image leaked into verification_media/dev!"
    manifest = MEDIA_DEV / "manifest.csv"
    assert manifest.exists(), "manifest.csv missing"
    with open(manifest, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["review_code"] for r in rows} == set(dev_codes), "manifest.csv review_code mismatch!"

    if QUEUE_PQ.exists():
        pq = pd.read_parquet(QUEUE_PQ)
        assert set(pq["review_code"].astype(str)) == all_codes, "Queue parquet review_code mismatch!"
        assert int((pq["aef_valid_px"] > 0).sum()) == len(all_codes)
        assert int((pq["s2_valid_steps"] > 0).sum()) == len(all_codes)


def test_roundtrip_validator(tmp_path: Path):
    sys.path.insert(0, str(SCRIPT_DIR))
    import validate_verified_labels as vvl

    gj = json.loads(NEUTRAL_GJ.read_text(encoding="utf-8"))
    dev_codes = [f["properties"]["review_code"] for f in gj["features"] if f["properties"]["split"] == "dev"][:3]
    test_code = [f["properties"]["review_code"] for f in gj["features"] if f["properties"]["split"] == "holdout_test"][0]

    cols = [
        "field_id", "class", "crop_detail", "season_year", "evidence_type",
        "evidence_date", "evidence_ref", "confidence", "verified_by", "notes",
        "boundary_status", "permission_research", "permission_commercial",
    ]
    good_csv = tmp_path / "good_dev.csv"
    with open(good_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, code in enumerate(dev_codes):
            w.writerow({
                "field_id": code,
                "class": ["zeytinlik_meyvelik", "bag", "yillik_tarla_sebze"][i],
                "crop_detail": "test",
                "season_year": "2026",
                "evidence_type": "goruntu",
                "evidence_date": "2027-01-01",
                "evidence_ref": "esri-2026-test",
                "confidence": "yuksek",
                "verified_by": "TEST",
                "notes": "",
                "boundary_status": "tam_uygun",
                "permission_research": "evet",
                "permission_commercial": "evet" if i == 0 else "belirsiz",
            })

    rc = vvl.main(["--csv", str(good_csv), "--split", "dev", "--out-dir", str(tmp_path / "out_ok")])
    assert rc == 0, "Valid DEV CSV must be accepted"
    out_gj = json.loads((tmp_path / "out_ok" / "verified_polygons_2026_dev.geojson").read_text(encoding="utf-8"))
    assert len(out_gj["features"]) == 3

    leak_csv = tmp_path / "leak_dev.csv"
    with open(leak_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow({
            "field_id": test_code,
            "class": "bag",
            "crop_detail": "",
            "season_year": "2026",
            "evidence_type": "goruntu",
            "evidence_date": "2027-01-01",
            "evidence_ref": "leak-test",
            "confidence": "yuksek",
            "verified_by": "TEST",
            "notes": "",
            "boundary_status": "tam_uygun",
            "permission_research": "evet",
            "permission_commercial": "hayir",
        })
    out_leak = tmp_path / "out_leak"
    rc_leak = vvl.main(["--csv", str(leak_csv), "--split", "dev", "--out-dir", str(out_leak)])
    assert rc_leak == 1, "Leaked holdout item in DEV CSV must be rejected"
    assert not out_leak.exists() or not list(out_leak.glob("*")), "Rejected leak CSV must write ZERO output files!"

    bad_csv = tmp_path / "bad_schema.csv"
    with open(bad_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow({
            "field_id": dev_codes[0],
            "class": "bag",
            "crop_detail": "",
            "season_year": "2026",
            "evidence_type": "tahmin",
            "evidence_date": "not-a-date",
            "evidence_ref": "",
            "confidence": "yuksek",
            "verified_by": "TEST",
            "notes": "",
            "boundary_status": "tam_uygun",
            "permission_research": "evet",
            "permission_commercial": "hayir",
        })
    out_bad = tmp_path / "out_bad"
    rc_bad = vvl.main(["--csv", str(bad_csv), "--split", "dev", "--out-dir", str(out_bad)])
    assert rc_bad == 1, "Invalid schema CSV must be rejected"
    assert not out_bad.exists() or not list(out_bad.glob("*")), "Rejected bad schema CSV must write ZERO output files!"


def test_ftw_round2_strict_holdout_filter():
    ftw_pq = ROOT / "data" / "clms_cache" / "urla_ftw_multimodal_2138.parquet"
    assert ftw_pq.exists(), "urla_ftw_multimodal_2138.parquet missing"
    df_ftw = pd.read_parquet(ftw_pq)
    assert "strict_holdout_500" in df_ftw.columns, "strict_holdout_500 column missing!"
    reserved_blocks, true_grid_union, u_union = _exact_holdout_geoms()
    ref = json.loads((ROOT / "data/labels/urla_olive_v1/urla_reference.geojson").read_text(encoding="utf-8"))
    geom_by_fid = {str(f["properties"]["field_id"]): shp_transform(TO_UTM, shape(f["geometry"])) for f in ref["features"]}

    clean = df_ftw[~df_ftw["strict_holdout_500"]]
    assert len(clean) >= 500, f"Unexpectedly small clean Round-2 pool: {len(clean)}"
    for _, r in clean.iterrows():
        fid = str(r["field_id"])
        g = geom_by_fid[fid]
        bid = _block_id(g)
        assert bid not in reserved_blocks, f"Round-2 FTW {fid} inside reserved block {bid}!"
        assert str(r["block"]) == bid
        assert g.distance(true_grid_union) >= 500.0, f"Round-2 FTW {fid} within 500 m of true 2560m block!"
        assert g.distance(u_union) >= 500.0, f"Round-2 FTW {fid} within 500 m of U001-U012 polygon!"
