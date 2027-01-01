"""Verified Urla 2026 training, spatial CV ablation, active learning & single-shot holdout scorer.

Usage:
  python train_verified_urla.py --dev-csv labels_2026_verified_dev.csv
  python train_verified_urla.py --dev-csv labels_2026_verified_dev.csv --final-holdout-csv labels_2026_verified_holdout_test.csv
  python train_verified_urla.py --self-test

Hard safety guarantees:
- Strictly rejects ANY row from holdout_test / U001-U012 / training_allowed=False inside --dev-csv.
- StandardScaler + median imputation fit strictly INSIDE each spatial fold.
- --final-holdout-csv is evaluated ONCE using the model frozen on --dev-csv only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
CLMS_CACHE = REPO_ROOT / "data" / "clms_cache"
QUEUE_PQ = CLMS_CACHE / "urla_queue_multimodal_69.parquet"
FTW_PQ = CLMS_CACHE / "urla_ftw_multimodal_2138.parquet"
KEY_CSV = REPO_ROOT / "experiments" / "yol1_blind_verify" / "outputs" / "analyst_key_private.csv"
OUT_DIR = SCRIPT_DIR / "outputs" / "verified_urla_run"

EMB_COLS = [f"A{i:02d}" for i in range(64)]
S2_COLS = [
    "s2_ndvi_win25", "s2_ndvi_sum25", "s2_ndvi_win26", "s2_ndvi_sum26",
    "s2_ndvi_win_med", "s2_ndvi_sum_med", "s2_ndvi_p10", "s2_ndvi_p90",
    "s2_ndvi_amp", "s2_ndre_med", "s2_ndmi_med", "s2_ndmi_sum_med",
]
AUX_COLS = [
    "stability_24_25", "elevation_m", "slope_deg", "aspect_sin", "aspect_cos", "tpi_150m",
    "wc_tree_pct", "wc_shrub_pct", "wc_grass_pct", "wc_crop_pct",
    "cty_olives_pct", "cty_grapes_pct", "cty_fruits_pct", "cty_annual_pct",
    "tcd_median", "dlt_broadleaved_pct", "dlt_coniferous_pct", "dlt_non_tree_pct",
    "cpflp_mean", "gra_pct", "plough_pct",
]


def resolve_and_check_dev(df_lbl: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    df = df_lbl.copy()
    by_code = set(key["review_code"].astype(str))
    fid_to_code = dict(zip(key["canonical_field_id"].astype(str), key["review_code"].astype(str)))
    id_col = "review_code" if "review_code" in df.columns else "field_id"
    df["review_code"] = [x if x in by_code else fid_to_code.get(x, "") for x in df[id_col].astype(str)]
    if (df["review_code"] == "").any():
        bad = df[df["review_code"] == ""][id_col].tolist()
        raise ValueError(f"Unknown field_id(s) in dev CSV: {bad[:5]}")
    m = df.merge(key[["review_code", "canonical_field_id", "split", "training_allowed", "block"]], on="review_code", how="left", suffixes=("", "_k"))
    leaked = m[(m["split"] != "dev") | (~m["training_allowed"].astype(str).str.lower().isin(["true", "1"]))]
    if len(leaked) > 0:
        raise ValueError(f"HOLDOUT LEAKAGE REJECTED in --dev-csv: {leaked['review_code'].tolist()}")
    m = m[m["class"].notna() & (~m["class"].isin(["", "belirsiz"]))].copy()
    m["block_grp"] = m["block"].fillna("").replace("", "noblock").astype(str) + "_" + m["review_code"].astype(str)
    # Use actual block when present, else assign per-parcel group
    m["block_grp"] = np.where(m["block"].fillna("") != "", m["block"].astype(str), m["review_code"].astype(str))
    return m


def fit_eval_cv(df: pd.DataFrame, cols: list[str], classes: list[str], n_splits: int = 5) -> dict:
    cmap = {c: i for i, c in enumerate(classes)}
    y = np.array([cmap[c] for c in df["class"]], dtype=np.int64)
    groups = df["block_grp"].astype(str).values
    use_cols = [c for c in cols if c in df.columns]
    X_raw = df[use_cols].values.astype(np.float32)

    k = min(n_splits, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=max(k, 2))
    preds = np.full(len(df), -1, dtype=np.int64)

    for tr, te in gkf.split(X_raw, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        Xtr, Xte = X_raw[tr].copy(), X_raw[te].copy()
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr = np.where(np.isfinite(Xtr), Xtr, med)
        Xte = np.where(np.isfinite(Xte), Xte, med)
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xte = sc.transform(Xte)
        mdl = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=42)
        mdl.fit(Xtr, y[tr])
        preds[te] = mdl.predict(Xte)

    ok = preds >= 0
    f1s = f1_score(y[ok], preds[ok], labels=list(range(len(classes))), average=None, zero_division=0)
    present = [i for i in range(len(classes)) if (y[ok] == i).any()]
    return {
        "n": int(ok.sum()),
        "n_features": len(use_cols),
        "accuracy": round(float(accuracy_score(y[ok], preds[ok])), 4),
        "macro_f1": round(float(np.mean([f1s[i] for i in present])), 4),
        "per_class_f1": {classes[i]: round(float(f1s[i]), 4) for i in range(len(classes))},
        "confusion": confusion_matrix(y[ok], preds[ok], labels=list(range(len(classes)))).tolist(),
    }


def fit_full_model(df: pd.DataFrame, cols: list[str], classes: list[str]):
    cmap = {c: i for i, c in enumerate(classes)}
    y = np.array([cmap[c] for c in df["class"]], dtype=np.int64)
    use_cols = [c for c in cols if c in df.columns]
    X = df[use_cols].values.astype(np.float32)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isfinite(X), X, med)
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    mdl = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=42)
    mdl.fit(Xs, y)
    return mdl, sc, med, use_cols


def run_pipeline(df_dev_lbl: pd.DataFrame, df_holdout_lbl: pd.DataFrame | None, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    key = pd.read_csv(KEY_CSV)
    dev_checked = resolve_and_check_dev(df_dev_lbl, key)
    df_q = pd.read_parquet(QUEUE_PQ)
    dev_mm = dev_checked.merge(df_q, on="review_code", how="inner", suffixes=("", "_mm"))
    dev_mm = dev_mm[dev_mm["aef_valid_px"] > 0].copy().reset_index(drop=True)

    classes = sorted(dev_mm["class"].unique().tolist())
    feature_sets = {
        "AEF_64": EMB_COLS,
        "AEF_64_plus_S2_2025_2026": EMB_COLS + S2_COLS,
        "Multimodal_AEF_S2_CLMS24_DEM": EMB_COLS + S2_COLS + AUX_COLS,
    }
    report: dict = {"n_dev": int(len(dev_mm)), "classes": classes, "cv_ablation": {}}
    best_name, best_f1 = "", -1.0
    for name, cols in feature_sets.items():
        res = fit_eval_cv(dev_mm, cols, classes)
        report["cv_ablation"][name] = res
        print(f"  [DEV CV] {name:30s}: macro_F1={res['macro_f1']:.4f} acc={res['accuracy']:.4f} per_cls={res['per_class_f1']}")
        if res["macro_f1"] > best_f1:
            best_f1 = res["macro_f1"]
            best_name = name
    report["selected_feature_set"] = best_name

    # Fit frozen model on DEV and score strictly clean non-holdout FTW parcels (true 2560m block + 500m buffer)
    ftw_cols = EMB_COLS + [c for c in AUX_COLS if best_name == "Multimodal_AEF_S2_CLMS24_DEM"]
    mdl_ftw, sc_ftw, med_ftw, used_ftw = fit_full_model(dev_mm, ftw_cols, classes)
    df_ftw = pd.read_parquet(FTW_PQ)
    dev_fids = set(dev_mm["canonical_field_id"].astype(str)) if "canonical_field_id" in dev_mm.columns else set()
    if "strict_holdout_500" not in df_ftw.columns:
        raise RuntimeError("FTW cache missing strict_holdout_500! Re-run build_urla_multimodal_cache.py.")
    df_ftw_ok = df_ftw[
        (~df_ftw["strict_holdout_500"])
        & (df_ftw["dist_to_true_2560m_blocks_m"] >= 500.0)
        & (df_ftw["dist_to_u_polygons_m"] >= 500.0)
        & (df_ftw["aef_valid_px"] > 0)
        & (~df_ftw["field_id"].astype(str).isin(dev_fids))
    ].copy().reset_index(drop=True)
    assert len(df_ftw_ok) > 0, "Empty clean Round-2 FTW pool!"
    assert float(df_ftw_ok["dist_to_true_2560m_blocks_m"].min()) >= 500.0
    assert float(df_ftw_ok["dist_to_u_polygons_m"].min()) >= 500.0

    Xf = df_ftw_ok[used_ftw].values.astype(np.float32)
    Xf = np.where(np.isfinite(Xf), Xf, med_ftw)
    probs = mdl_ftw.predict_proba(sc_ftw.transform(Xf))
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0)), axis=1)
    df_ftw_ok["pred_class"] = [classes[i] for i in probs.argmax(axis=1)]
    df_ftw_ok["max_prob"] = probs.max(axis=1).round(4)
    df_ftw_ok["entropy"] = entropy.round(4)
    al_cols = [
        "field_id", "mahalle", "block", "area_ha", "dist_to_true_2560m_blocks_m",
        "pred_class", "max_prob", "entropy", "dlt_broadleaved_pct",
        "dlt_coniferous_pct", "tcd_median", "cty_olives_pct",
    ]
    top25 = df_ftw_ok.sort_values("entropy", ascending=False).head(25)
    assert float(top25["dist_to_true_2560m_blocks_m"].min()) >= 500.0
    top25[al_cols].to_csv(out_dir / "active_learning_round2_top25.csv", index=False, encoding="utf-8")
    report["round2_clean_pool_count"] = int(len(df_ftw_ok))
    report["round2_min_dist_to_true_2560m_blocks_m"] = round(float(df_ftw_ok["dist_to_true_2560m_blocks_m"].min()), 1)
    report["ftw_non_holdout_pred_counts"] = df_ftw_ok["pred_class"].value_counts().to_dict()

    # Optional single-shot final holdout evaluation — NEVER drops unseen true classes!
    if df_holdout_lbl is not None:
        by_code = set(key["review_code"].astype(str))
        fid_to_code = dict(zip(key["canonical_field_id"].astype(str), key["review_code"].astype(str)))
        id_col = "review_code" if "review_code" in df_holdout_lbl.columns else "field_id"
        dh = df_holdout_lbl.copy()
        dh["review_code"] = [x if x in by_code else fid_to_code.get(x, "") for x in dh[id_col].astype(str)]
        dh = dh.merge(key[["review_code", "split"]], on="review_code", how="inner", suffixes=("", "_k"))
        dh = dh[dh["split"] == "holdout_test"].copy()
        n_belirsiz = int((dh["class"].fillna("").astype(str).str.strip().isin(["", "belirsiz"])).sum())
        dh = dh[~dh["class"].fillna("").astype(str).str.strip().isin(["", "belirsiz"])].copy()
        dh_mm = dh.merge(df_q, on="review_code", how="inner", suffixes=("", "_mm"))
        mdl_h, sc_h, med_h, used_h = fit_full_model(dev_mm, feature_sets[best_name], classes)
        Xh = dh_mm[used_h].values.astype(np.float32)
        Xh = np.where(np.isfinite(Xh), Xh, med_h)
        pred_idx = mdl_h.predict(sc_h.transform(Xh))
        pred_cls = [classes[int(i)] for i in pred_idx]
        true_cls = dh_mm["class"].astype(str).tolist()
        eval_classes = sorted(set(classes) | set(true_cls))
        unseen_true = sorted(set(true_cls) - set(classes))
        ecmap = {c: i for i, c in enumerate(eval_classes)}
        yh = np.array([ecmap[c] for c in true_cls], dtype=np.int64)
        ph = np.array([ecmap[c] for c in pred_cls], dtype=np.int64)
        f1s = f1_score(yh, ph, labels=list(range(len(eval_classes))), average=None, zero_division=0)
        present_true = [i for i in range(len(eval_classes)) if (yh == i).any()]
        report["final_holdout_single_shot"] = {
            "n": int(len(yh)),
            "skipped_belirsiz": n_belirsiz,
            "eval_classes": eval_classes,
            "unseen_true_classes": unseen_true,
            "accuracy": round(float(accuracy_score(yh, ph)), 4),
            "macro_f1": round(float(np.mean([f1s[i] for i in present_true])) if present_true else 0.0, 4),
            "per_class_f1": {eval_classes[i]: (round(float(f1s[i]), 4) if (yh == i).any() else None) for i in range(len(eval_classes))},
            "confusion": confusion_matrix(yh, ph, labels=list(range(len(eval_classes)))).tolist(),
        }

    (out_dir / "verified_urla_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[wrote] {out_dir / 'verified_urla_summary.json'}")
    print(f"[wrote] {out_dir / 'active_learning_round2_top25.csv'}")
    return report


def run_self_test() -> int:
    key = pd.read_csv(KEY_CSV)
    dev_codes = key[key["split"] == "dev"]["review_code"].astype(str).tolist()
    test_code = key[key["split"] == "holdout_test"]["review_code"].astype(str).iloc[0]

    # 1. Confirm leakage rejection
    try:
        resolve_and_check_dev(pd.DataFrame([{"field_id": test_code, "class": "bag"}]), key)
        raise AssertionError("Leakage guard failed to reject holdout row!")
    except ValueError as exc:
        assert "LEAKAGE" in str(exc)
        print(f"  [ok] leakage guard rejected holdout row ({test_code})")

    # 2. Synthetic dry-run on DEV codes + synthetic holdout with an unseen true class ('sera')
    test_codes = key[key["split"] == "holdout_test"]["review_code"].astype(str).tolist()[:4]
    classes = ["bag", "zeytinlik_meyvelik", "yillik_tarla_sebze", "tarim_disi"]
    synth_dev = pd.DataFrame([
        {"field_id": c, "class": classes[i % len(classes)]}
        for i, c in enumerate(dev_codes[:32])
    ])
    synth_ho = pd.DataFrame([
        {"field_id": test_codes[0], "class": "bag"},
        {"field_id": test_codes[1], "class": "zeytinlik_meyvelik"},
        {"field_id": test_codes[2], "class": "tarim_disi"},
        {"field_id": test_codes[3], "class": "sera"},  # unseen during DEV training!
    ])
    tmp_out = SCRIPT_DIR / "outputs" / "_selftest_tmp"
    rep = run_pipeline(synth_dev, synth_ho, tmp_out)
    assert rep["n_dev"] == 32
    assert rep["round2_min_dist_to_true_2560m_blocks_m"] >= 500.0
    top25 = pd.read_csv(tmp_out / "active_learning_round2_top25.csv")
    assert len(top25) == 25 and float(top25["dist_to_true_2560m_blocks_m"].min()) >= 500.0
    ho = rep["final_holdout_single_shot"]
    assert ho["n"] == 4, f"Unseen class row was dropped! n={ho['n']}"
    assert "sera" in ho["unseen_true_classes"]
    assert ho["per_class_f1"]["sera"] == 0.0
    import shutil
    shutil.rmtree(tmp_out, ignore_errors=True)
    print(f"  [ok] round2 clean pool={rep['round2_clean_pool_count']}, min_dist={rep['round2_min_dist_to_true_2560m_blocks_m']} m")
    print(f"  [ok] unseen holdout class 'sera' retained (n=4, F1=0.0, macro_F1={ho['macro_f1']})")
    print("SELF-TEST PASSED (dry-run synthetic only; zero real holdout touched).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Train & calibrate verified Urla 2026 multimodal models")
    ap.add_argument("--dev-csv")
    ap.add_argument("--final-holdout-csv")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if not args.dev_csv:
        ap.error("--dev-csv is required (or pass --self-test)")
    dh = pd.read_csv(args.final_holdout_csv) if args.final_holdout_csv else None
    run_pipeline(pd.read_csv(args.dev_csv), dh, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
