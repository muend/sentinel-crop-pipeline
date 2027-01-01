"""Join reviewer CSV with private analyst key and validate via exact agri-unet labels.py contract.

Checks:
1. Exact schema validation using `c:/Projeler/agri-unet/agri_unet/labels.py`.
2. Holdout-block leakage guard (DEV CSV must contain ZERO holdout_test rows).
3. Commercial permission summary (`permission_commercial == 'evet'`).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(r"c:\Projeler\sentinel-crop-pipeline")
AGRI_UNET_ROOT = Path(r"c:\Projeler\agri-unet")
OUT_DIR = ROOT / "experiments" / "yol1_blind_verify" / "outputs"
DEFAULT_KEY = OUT_DIR / "analyst_key_private.csv"
DEFAULT_GJ = OUT_DIR / "blind_queue_neutral.geojson"

DEFAULT_CLASSES = ["bag", "zeytinlik_meyvelik", "yillik_tarla_sebze", "sera", "tarim_disi"]


def load_key(key_path: Path) -> dict[str, dict]:
    out = {}
    with open(key_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out[row["review_code"].strip()] = {k: (v or "").strip() for k, v in row.items()}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate blind-verified Urla 2026 labels")
    ap.add_argument("--csv", required=True, help="Reviewer exported CSV (labels_2026_verified_dev.csv)")
    ap.add_argument("--split", choices=["dev", "holdout_test"], default="dev")
    ap.add_argument("--key", default=str(DEFAULT_KEY))
    ap.add_argument("--neutral-geojson", default=str(DEFAULT_GJ))
    ap.add_argument("--study-year", type=int, default=2026)
    ap.add_argument("--out-dir", default=str(OUT_DIR / "validated"))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(AGRI_UNET_ROOT))
    from agri_unet.labels import COLUMNS, validate_labels

    key = load_key(Path(args.key))
    gj = json.loads(Path(args.neutral_geojson).read_text(encoding="utf-8"))
    geom_by_code = {f["properties"]["review_code"]: f["geometry"] for f in gj["features"]}

    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        raw_rows = [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]

    if not raw_rows:
        print("REJECTED: CSV has 0 data rows.")
        return 1

    restored_rows: list[dict] = []
    out_features: list[dict] = []
    leakage_errors: list[str] = []
    skipped_uncertain = 0
    perm_comm_counts: dict[str, int] = {}

    for line_no, r in enumerate(raw_rows, start=2):
        code = r.get("field_id", "")
        if r.get("class") == "belirsiz":
            skipped_uncertain += 1
            continue
        meta = key.get(code)
        if meta is None:
            # Allow already-canonical field_id only if uniquely matched in key
            matches = [v for v in key.values() if v["canonical_field_id"] == code]
            if len(matches) == 1:
                meta = matches[0]
                code = meta["review_code"]
            else:
                leakage_errors.append(f"line {line_no}: unknown review_code/field_id '{code}'")
                continue

        if args.split == "dev" and (meta["split"] != "dev" or meta["training_allowed"].lower() != "true"):
            leakage_errors.append(
                f"line {line_no} ({code} -> {meta['canonical_field_id']}): HOLDOUT LEAKAGE! "
                f"split={meta['split']} training_allowed={meta['training_allowed']}"
            )
        canon_id = meta["canonical_field_id"]
        rr = dict(r)
        rr["field_id"] = canon_id
        restored_rows.append(rr)

        pc = (r.get("permission_commercial") or "belirsiz").lower()
        perm_comm_counts[pc] = perm_comm_counts.get(pc, 0) + 1

        geom = geom_by_code.get(code)
        if geom:
            out_features.append({
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "field_id": canon_id,
                    "review_code": code,
                    "class": r.get("class", ""),
                    "crop_detail": r.get("crop_detail", ""),
                    "season_year": r.get("season_year", ""),
                    "evidence_type": r.get("evidence_type", ""),
                    "evidence_date": r.get("evidence_date", ""),
                    "confidence": r.get("confidence", ""),
                    "boundary_status": r.get("boundary_status", ""),
                    "permission_research": r.get("permission_research", "belirsiz"),
                    "permission_commercial": pc,
                    "split": meta["split"],
                    "training_allowed": meta["training_allowed"].lower() == "true",
                },
            })

    valid_fids = {v["canonical_field_id"] for v in key.values()}
    problems = leakage_errors + validate_labels(restored_rows, DEFAULT_CLASSES, valid_fids, args.study_year)

    comm_yes = [r for r in restored_rows if (r.get("permission_commercial") or "").lower() == "evet"]
    class_counts = {c: sum(1 for r in restored_rows if r.get("class") == c) for c in DEFAULT_CLASSES}
    comm_class_counts = {c: sum(1 for r in comm_yes if r.get("class") == c) for c in DEFAULT_CLASSES}

    print(f"Input rows: {len(raw_rows)} | skipped 'belirsiz': {skipped_uncertain} | checked: {len(restored_rows)}")
    print(f"Class counts ({args.split}): {class_counts}")
    print(f"permission_commercial breakdown: {perm_comm_counts}")
    print(f"Commercial-clean (evet) count={len(comm_yes)}: {comm_class_counts}")

    # Atomic rejection: write NO output files when any validation or leakage problem exists
    if problems:
        print(f"REJECTED ({len(problems)} problems) — zero output files written:")
        for p in problems:
            print("  PROBLEM:", p)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"labels_canonical_{args.study_year}_{args.split}.csv"
    extra_cols = ["boundary_status", "permission_research", "permission_commercial"]
    write_cols = COLUMNS + [c for c in extra_cols if any(c in r for r in restored_rows)]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=write_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(restored_rows)

    out_gj = out_dir / f"verified_polygons_{args.study_year}_{args.split}.geojson"
    out_gj.write_text(json.dumps({"type": "FeatureCollection", "features": out_features}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_gj}")
    print("ACCEPTED (exact agri-unet labels.py contract + 0 holdout leakage)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
