"""Post-hoc physical contradiction auditor & blind Cohen's kappa tool for Urla labels.

Subcommands:
  --audit --csv <labels.csv>          : flag physical conflicts vs CLMS 2024/DLT/TCD, DEM, AEF stability, S2 NDVI
  --make-kappa-subset --n 12          : create neutral re-labeling subset (KAP-01..KAP-NN) from DEV labels
  --score-kappa --r1 <csv> --r2 <csv> : compute exact Cohen's kappa & confusion matrix
  --self-test                         : verify conflict flagging & kappa math on synthetic data
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
OUT_DIR = SCRIPT_DIR / "outputs"
KEY_CSV = OUT_DIR / "analyst_key_private.csv"
MULTIMODAL_PQ = REPO_ROOT / "data" / "clms_cache" / "urla_queue_multimodal_69.parquet"


def cohen_kappa(y1: list[str], y2: list[str]) -> dict:
    assert len(y1) == len(y2) and len(y1) > 0
    labels = sorted(set(y1) | set(y2))
    idx = {c: i for i, c in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k), dtype=np.int64)
    for a, b in zip(y1, y2):
        cm[idx[a], idx[b]] += 1
    n = float(len(y1))
    po = float(np.trace(cm)) / n
    row_m = cm.sum(axis=1) / n
    col_m = cm.sum(axis=0) / n
    pe = float(np.sum(row_m * col_m))
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0
    return {
        "n": int(n),
        "labels": labels,
        "observed_agreement": round(po, 4),
        "expected_agreement": round(pe, 4),
        "cohen_kappa": round(float(kappa), 4),
        "confusion": cm.tolist(),
    }


def evaluate_conflicts(df_merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df_merged.iterrows():
        cls = str(r.get("class") or "")
        if cls in ("", "belirsiz"):
            continue
        reasons = []
        dlt_con = float(r.get("dlt_coniferous_pct", np.nan))
        dlt_brd = float(r.get("dlt_broadleaved_pct", np.nan))
        tcd = float(r.get("tcd_median", np.nan))
        stab = float(r.get("stability_24_25", np.nan))
        slope = float(r.get("slope_deg", np.nan))
        cty_ol = float(r.get("cty_olives_pct", np.nan))
        s2_win = float(r.get("s2_ndvi_win_med", np.nan))
        s2_sum = float(r.get("s2_ndvi_sum_med", np.nan))

        if cls == "zeytinlik_meyvelik":
            if np.isfinite(dlt_con) and dlt_con >= 50.0:
                reasons.append(f"HIGH: DLT coniferous={dlt_con:.0f}% (pine forest risk)")
            if np.isfinite(stab) and stab < 0.88:
                reasons.append(f"MED: AEF 24-25 stability={stab:.3f} < 0.88 (land change?)")
            if np.isfinite(s2_win) and s2_win < 0.15:
                reasons.append(f"MED: S2 winter NDVI={s2_win:.2f} < 0.15 (bare/deciduous?)")
        elif cls == "tarim_disi":
            if np.isfinite(cty_ol) and cty_ol >= 30.0:
                reasons.append(f"HIGH: CLMS 2024 Olives={cty_ol:.0f}% inside tarim_disi")
            if np.isfinite(dlt_brd) and dlt_brd >= 40.0 and np.isfinite(slope) and slope < 12.0:
                reasons.append(f"MED: DLT broadleaved={dlt_brd:.0f}% & gentle slope={slope:.1f}°")
        elif cls == "yillik_tarla_sebze":
            if np.isfinite(tcd) and tcd >= 25.0:
                reasons.append(f"HIGH: CLMS TCD={tcd:.0f}% >= 25% (trees inside annual crop?)")
            if np.isfinite(stab) and stab < 0.85:
                reasons.append(f"INFO: low stability={stab:.3f} (normal for rotation, double-check)")
        elif cls == "bag":
            if np.isfinite(tcd) and tcd >= 35.0:
                reasons.append(f"HIGH: CLMS TCD={tcd:.0f}% >= 35% (tree canopy inside vineyard?)")
            if np.isfinite(s2_win) and s2_win >= 0.60:
                reasons.append(f"MED: S2 winter NDVI={s2_win:.2f} >= 0.60 (evergreen?)")

        if reasons:
            sev = "HIGH" if any(x.startswith("HIGH:") for x in reasons) else ("MED" if any(x.startswith("MED:") for x in reasons) else "INFO")
            rows.append({
                "review_code": r.get("review_code", r.get("field_id", "")),
                "class": cls,
                "crop_detail": r.get("crop_detail", ""),
                "confidence": r.get("confidence", ""),
                "severity": sev,
                "reasons": " | ".join(reasons),
                "dlt_coniferous_pct": round(dlt_con, 1) if np.isfinite(dlt_con) else "",
                "dlt_broadleaved_pct": round(dlt_brd, 1) if np.isfinite(dlt_brd) else "",
                "tcd_median": round(tcd, 1) if np.isfinite(tcd) else "",
                "cty_olives_pct": round(cty_ol, 1) if np.isfinite(cty_ol) else "",
                "slope_deg": round(slope, 1) if np.isfinite(slope) else "",
                "stability_24_25": round(stab, 3) if np.isfinite(stab) else "",
                "s2_ndvi_win_med": round(s2_win, 3) if np.isfinite(s2_win) else "",
                "s2_ndvi_sum_med": round(s2_sum, 3) if np.isfinite(s2_sum) else "",
            })
    return pd.DataFrame(rows)


def resolve_review_codes(df_lbl: pd.DataFrame) -> pd.DataFrame:
    df = df_lbl.copy()
    if "review_code" in df.columns:
        return df
    key = pd.read_csv(KEY_CSV)
    by_code = set(key["review_code"].astype(str))
    fid_to_code = dict(zip(key["canonical_field_id"].astype(str), key["review_code"].astype(str)))
    codes = []
    for x in df["field_id"].astype(str):
        codes.append(x if x in by_code else fid_to_code.get(x, x))
    df["review_code"] = codes
    return df


def cmd_audit(csv_path: Path, mm_path: Path) -> int:
    df_lbl = resolve_review_codes(pd.read_csv(csv_path))
    df_mm = pd.read_parquet(mm_path)
    merged = df_lbl.merge(df_mm, on="review_code", how="left", suffixes=("", "_mm"))
    conflicts = evaluate_conflicts(merged)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "label_conflict_report.csv"
    conflicts.to_csv(out_csv, index=False, encoding="utf-8")
    summary = {
        "input_rows": int(len(df_lbl)),
        "flagged_rows": int(len(conflicts)),
        "severity_counts": conflicts["severity"].value_counts().to_dict() if len(conflicts) else {},
        "report_csv": str(out_csv),
    }
    out_json = OUT_DIR / "label_conflict_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if len(conflicts):
        print(conflicts[["review_code", "class", "severity", "reasons"]].to_string(index=False))
    return 0


def cmd_make_kappa(n: int, seed: int = 2026) -> int:
    key = pd.read_csv(KEY_CSV)
    dev_codes = sorted(key[key["split"] == "dev"]["review_code"].astype(str).tolist())
    rng = random.Random(seed)
    picked = rng.sample(dev_codes, min(n, len(dev_codes)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q_path = OUT_DIR / "kappa_relabel_queue.csv"
    k_path = OUT_DIR / "kappa_key_private.csv"
    with open(q_path, "w", encoding="utf-8", newline="") as fq, open(k_path, "w", encoding="utf-8", newline="") as fk:
        wq = csv.writer(fq)
        wk = csv.writer(fk)
        wq.writerow(["kappa_code", "class", "confidence", "notes"])
        wk.writerow(["kappa_code", "review_code"])
        for i, rc in enumerate(picked, start=1):
            kc = f"KAP-{i:02d}"
            wq.writerow([kc, "", "", ""])
            wk.writerow([kc, rc])
    print(f"[wrote] {q_path} ({len(picked)} blind re-label items)")
    print(f"[wrote] {k_path}")
    return 0


def cmd_score_kappa(r1_path: Path, r2_path: Path) -> int:
    d1 = resolve_review_codes(pd.read_csv(r1_path))
    d2 = pd.read_csv(r2_path)
    if "kappa_code" in d2.columns:
        kk = pd.read_csv(OUT_DIR / "kappa_key_private.csv")
        d2 = d2.merge(kk, on="kappa_code", how="inner")
    else:
        d2 = resolve_review_codes(d2)
    m = d1[["review_code", "class"]].merge(d2[["review_code", "class"]], on="review_code", suffixes=("_r1", "_r2"))
    m = m[(m["class_r1"].notna()) & (m["class_r2"].notna()) & (m["class_r1"] != "belirsiz") & (m["class_r2"] != "belirsiz")]
    res = cohen_kappa(m["class_r1"].astype(str).tolist(), m["class_r2"].astype(str).tolist())
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_self_test() -> int:
    synth = pd.DataFrame([
        {"review_code": "DEV-001", "class": "zeytinlik_meyvelik", "crop_detail": "zeytin", "confidence": "yuksek",
         "dlt_coniferous_pct": 80.0, "dlt_broadleaved_pct": 10.0, "tcd_median": 55.0, "cty_olives_pct": 0.0,
         "slope_deg": 22.0, "stability_24_25": 0.84, "s2_ndvi_win_med": 0.12, "s2_ndvi_sum_med": 0.45},
        {"review_code": "DEV-002", "class": "tarim_disi", "crop_detail": "orman", "confidence": "yuksek",
         "dlt_coniferous_pct": 0.0, "dlt_broadleaved_pct": 60.0, "tcd_median": 25.0, "cty_olives_pct": 45.0,
         "slope_deg": 7.0, "stability_24_25": 0.98, "s2_ndvi_win_med": 0.48, "s2_ndvi_sum_med": 0.46},
        {"review_code": "DEV-003", "class": "yillik_tarla_sebze", "crop_detail": "domates", "confidence": "yuksek",
         "dlt_coniferous_pct": 0.0, "dlt_broadleaved_pct": 20.0, "tcd_median": 35.0, "cty_olives_pct": 0.0,
         "slope_deg": 2.0, "stability_24_25": 0.94, "s2_ndvi_win_med": 0.18, "s2_ndvi_sum_med": 0.62},
        {"review_code": "DEV-004", "class": "bag", "crop_detail": "uzum", "confidence": "yuksek",
         "dlt_coniferous_pct": 0.0, "dlt_broadleaved_pct": 0.0, "tcd_median": 0.0, "cty_olives_pct": 0.0,
         "slope_deg": 3.0, "stability_24_25": 0.96, "s2_ndvi_win_med": 0.22, "s2_ndvi_sum_med": 0.55},
    ])
    cf = evaluate_conflicts(synth)
    assert set(cf["review_code"].tolist()) == {"DEV-001", "DEV-002", "DEV-003"}, f"Unexpected conflicts: {cf}"
    kp = cohen_kappa(
        ["bag", "bag", "zeytin", "zeytin", "tarim_disi", "tarim_disi"],
        ["bag", "bag", "zeytin", "tarim_disi", "tarim_disi", "tarim_disi"],
    )
    assert kp["observed_agreement"] == round(5 / 6, 4)
    assert abs(kp["cohen_kappa"] - 0.75) < 0.001, f"Unexpected kappa: {kp}"
    print(f"SELF-TEST PASSED: flagged={len(cf)}/3 expected, kappa={kp['cohen_kappa']} (po={kp['observed_agreement']})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-hoc conflict auditor & Cohen's kappa tool")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--csv", help="Path to reviewer CSV")
    ap.add_argument("--multimodal", default=str(MULTIMODAL_PQ))
    ap.add_argument("--make-kappa-subset", type=int, default=0)
    ap.add_argument("--score-kappa", action="store_true")
    ap.add_argument("--r1", help="Round 1 CSV")
    ap.add_argument("--r2", help="Round 2 CSV")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return cmd_self_test()
    if args.audit:
        if not args.csv:
            raise ValueError("--csv required for --audit")
        return cmd_audit(Path(args.csv), Path(args.multimodal))
    if args.make_kappa_subset > 0:
        return cmd_make_kappa(args.make_kappa_subset)
    if args.score_kappa:
        if not args.r1 or not args.r2:
            raise ValueError("--r1 and --r2 required for --score-kappa")
        return cmd_score_kappa(Path(args.r1), Path(args.r2))
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
