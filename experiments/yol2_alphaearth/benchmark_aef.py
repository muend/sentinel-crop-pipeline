# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "lightgbm",
#     "numpy",
#     "pandas",
#     "pyproj",
#     "rasterio",
#     "scikit-learn",
#     "shapely",
#     "torch",
# ]
# ///
"""Step 4: Comprehensive AlphaEarth Foundations (64-D, 10 m) benchmark & 100% Urla 2025 mapping.

Suites:
- A: Exact BG/ES 2025 apples-to-apples benchmark (3-class + 95% window bootstrap CI,
     125 Spanish olives report, 16 crop groups, BG fine veggies, BG<->ES zero-shot,
     few-shot learning curve).
- B: Zero-shot BG/ES -> Urla transfer (zero Urla weak labels in training) on Urla weak
     fields & Astra's olive leads (U001-U012 strictly read-only, never tuned on).
- C: Urla v1 & v2 grouped 5-fold spatial CV rehearsal (UNVERIFIED weak labels) +
     full 100% Urla 2025 district 9-class CORINE map (both adapted & zero-Urla-crop-label)
     vs TUIK 2025 + 2024-2025 cosine stability diagnostics.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.features import geometry_mask
from shapely.geometry import shape
from shapely.ops import transform as shapely_transform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, jaccard_score
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DRIVE_BASE = Path("G:/Drive'ım/sentinel-crop-pipeline")
CACHE_DIR = REPO_ROOT / "data/aef_cache"
OUT_DIR = SCRIPT_DIR / "outputs"
EMB_COLS = [f"A{i:02d}" for i in range(64)]

CLASSES_3 = ["bag", "zeytinlik_meyvelik", "yillik_tarla_sebze"]
GROUP_3 = {
    "vineyard": 0,
    "olive": 1,
    "orchard": 1,
    "citrus": 1,
    **{
        g: 2
        for g in (
            "cereal",
            "legume",
            "melon_squash",
            "other_vegetable",
            "rapeseed",
            "summer_field_crop",
            "summer_vegetable",
        )
    },
}
GROUPS_16 = [
    "aromatic",
    "berry",
    "cereal",
    "citrus",
    "fallow",
    "forage",
    "grassland",
    "greenhouse",
    "legume",
    "melon_squash",
    "olive",
    "orchard",
    "other_vegetable",
    "summer_field_crop",
    "summer_vegetable",
    "vineyard",
]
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
TO_UTM = Transformer.from_crs(4326, 32635, always_xy=True).transform


class SimpleMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _balanced_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    cnt = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.where(cnt > 0, cnt.sum() / (max((cnt > 0).sum(), 1) * np.maximum(cnt, 1)), 0.0)
    return w.astype(np.float32)


def fit_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 60,
    lr: float = 2e-3,
    batch_size: int = 256,
    seed: int = 42,
    dropout: float = 0.2,
) -> SimpleMLP:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SimpleMLP(X_tr.shape[1], n_classes, hidden=128, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    cw = torch.tensor(_balanced_weights(y_tr, n_classes), dtype=torch.float32)
    Xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.int64))
    best_state = copy.deepcopy(model.state_dict())
    best_score = -1.0
    rng = np.random.default_rng(seed)

    has_val = X_val is not None and y_val is not None and len(y_val) > 0
    if has_val:
        Xv = torch.from_numpy(X_val.astype(np.float32))
        val_labels = np.unique(y_val)

    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(Xt))
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(Xt[idx])
            loss = F.cross_entropy(logits, yt[idx], weight=cw)
            loss.backward()
            opt.step()
        sched.step()
        if has_val and ((ep + 1) % 3 == 0 or ep == epochs - 1):
            model.eval()
            with torch.no_grad():
                pred = model(Xv).argmax(dim=1).numpy()
            score = float(f1_score(y_val, pred, labels=val_labels, average="macro", zero_division=0))
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
    if has_val:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_proba_mlp(model: SimpleMLP, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size].astype(np.float32))
            out.append(torch.softmax(model(xb), dim=1).numpy())
    return np.concatenate(out, axis=0)


def fit_logreg_tuned(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cs: tuple[float, ...] = (0.1, 1.0, 10.0, 50.0),
) -> tuple[LogisticRegression, float]:
    best_m, best_s, best_c = None, -1.0, 1.0
    val_labels = np.unique(y_val)
    for c in cs:
        m = LogisticRegression(C=c, max_iter=1500, class_weight="balanced", random_state=42)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_val)
        sc = float(f1_score(y_val, pred, labels=val_labels, average="macro", zero_division=0))
        if sc > best_s:
            best_s, best_m, best_c = sc, m, c
    return best_m, best_c


def fit_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    n_classes: int = 3,
    n_estimators: int = 600,
    seed: int = 42,
) -> lgb.LGBMClassifier:
    kwargs = dict(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    if n_classes == 2:
        model = lgb.LGBMClassifier(objective="binary", **kwargs)
    else:
        model = lgb.LGBMClassifier(objective="multiclass", num_class=n_classes, **kwargs)
    if X_val is not None and y_val is not None and len(y_val) > 0:
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
    else:
        model.fit(X_tr, y_tr)
    return model


def window_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    windows: np.ndarray,
    n_classes: int,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[float]:
    uniq = np.unique(windows)
    idx_by_w = [np.flatnonzero(windows == w) for w in uniq]
    rng = np.random.default_rng(seed)
    scores = []
    labels = list(range(n_classes))
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        sel = np.concatenate([idx_by_w[d] for d in draw])
        present = [c for c in labels if (y_true[sel] == c).any()]
        scores.append(float(f1_score(y_true[sel], y_pred[sel], labels=present, average="macro", zero_division=0)))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def metrics_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    windows: np.ndarray | None = None,
    present_only: bool = True,
) -> dict:
    n_c = len(class_names)
    labels = list(range(n_c))
    f1s = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    ious = jaccard_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    present = [c for c in labels if (y_true == c).any()] if present_only else labels
    macro_f1 = float(np.mean([f1s[c] for c in present])) if present else float("nan")
    macro_iou = float(np.mean([ious[c] for c in present])) if present else float("nan")
    out = {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(macro_f1, 4),
        "macro_iou": round(macro_iou, 4),
        "per_class_f1": {class_names[c]: (round(float(f1s[c]), 4) if (y_true == c).any() else None) for c in labels},
        "support": {class_names[c]: int((y_true == c).sum()) for c in labels},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if windows is not None:
        out["macro_f1_ci95_window"] = window_bootstrap_ci(y_true, y_pred, windows, n_c)
    return out


def align_proba(probs: np.ndarray, classes_present: np.ndarray, n_classes: int) -> np.ndarray:
    full = np.zeros((len(probs), n_classes), dtype=np.float32)
    for j, c in enumerate(classes_present):
        full[:, int(c)] = probs[:, j]
    return full


def suite_a_bges() -> tuple[dict, dict]:
    """Run Suite A on BG/ES 2025 parcels; return `(results, fitted_models_for_zero_shot)`."""
    print("\n=== SUITE A: BG/ES 2025 External Benchmark ===", flush=True)
    z = np.load(CACHE_DIR / "bges_2025_parcels.npz", allow_pickle=False)
    emb = z["emb"]
    split = z["split"]
    win = z["window"]
    group = z["group"]
    crop = z["crop"]
    have = z["s2_have_count"]
    country = np.array([str(w)[:2] for w in win])
    ok = np.isfinite(emb).all(axis=1) & (have >= 9)

    results: dict = {}

    # A1: 3-class GROUP (exact match with RF 0.693 / TempCNN 0.790 / U-Net 0.852)
    y3 = np.array([GROUP_3.get(str(g), -1) for g in group], dtype=np.int64)
    m3 = ok & (y3 >= 0)
    tr = m3 & (split == "train")
    va = m3 & (split == "val")
    te = m3 & (split == "test")
    print(f"A1 3-class parcels: train={int(tr.sum())}, val={int(va.sum())}, test={int(te.sum())}", flush=True)

    models_3 = {}
    res_3 = {}
    olive_test_mask = te & (group == "olive")
    print(f"  Spanish olive test parcels inside 3-class test: {int(olive_test_mask.sum())}", flush=True)

    # LogReg
    lr_m, best_c = fit_logreg_tuned(emb[tr], y3[tr], emb[va], y3[va])
    p_lr = lr_m.predict_proba(emb[te])
    models_3["logreg"] = lr_m

    # MLP
    mlp_m = fit_mlp(emb[tr], y3[tr], 3, emb[va], y3[va], epochs=60, lr=2e-3, batch_size=256)
    p_mlp = predict_proba_mlp(mlp_m, emb[te])
    models_3["mlp"] = mlp_m

    # RF
    rf_m = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_m.fit(emb[tr], y3[tr])
    p_rf = rf_m.predict_proba(emb[te])
    models_3["rf"] = rf_m

    # LightGBM
    lgbm_m = fit_lgbm(emb[tr], y3[tr], emb[va], y3[va], n_classes=3, n_estimators=600)
    p_lgbm = lgbm_m.predict_proba(emb[te])
    models_3["lightgbm"] = lgbm_m

    for name, probs in [("logreg", p_lr), ("mlp", p_mlp), ("rf", p_rf), ("lightgbm", p_lgbm)]:
        pred = probs.argmax(axis=1)
        md = metrics_dict(y3[te], pred, CLASSES_3, windows=win[te])
        if name == "logreg":
            md["best_C"] = best_c
        # Country breakdown
        by_c = {}
        for cc in ("BG", "ES"):
            cmask = country[te] == cc
            by_c[cc] = metrics_dict(y3[te][cmask], pred[cmask], CLASSES_3)["per_class_f1"]
        md["by_country_f1"] = by_c
        # Separate 125 Spanish olive parcel report
        ol_in_te = (group[te] == "olive")
        ol_pred = pred[ol_in_te]
        ol_counts = {CLASSES_3[c]: int((ol_pred == c).sum()) for c in range(3)}
        md["spanish_olive_125"] = {
            "n": int(ol_in_te.sum()),
            "recalled_as_zeytinlik_meyvelik": ol_counts["zeytinlik_meyvelik"],
            "recall": round(float(ol_counts["zeytinlik_meyvelik"] / max(int(ol_in_te.sum()), 1)), 4),
            "predicted_counts": ol_counts,
        }
        res_3[name] = md
        print(
            f"  [3-cls] {name:8s}: macro_F1={md['macro_f1']:.4f} CI={md['macro_f1_ci95_window']} "
            f"acc={md['accuracy']:.4f} bag={md['per_class_f1']['bag']:.3f} "
            f"zeyt_mey={md['per_class_f1']['zeytinlik_meyvelik']:.3f} "
            f"yillik={md['per_class_f1']['yillik_tarla_sebze']:.3f} "
            f"| ES_olive_rec={md['spanish_olive_125']['recall']:.3f} ({ol_counts['zeytinlik_meyvelik']}/{md['spanish_olive_125']['n']})",
            flush=True,
        )
    results["bges_3class"] = res_3

    # A2: 16 Crop Groups (exact match vs TempCNN 0.558 / RF 0.475)
    g16_map = {g: i for i, g in enumerate(GROUPS_16)}
    y16 = np.array([g16_map.get(str(g), -1) for g in group], dtype=np.int64)
    m16 = ok & (y16 >= 0)
    tr16 = m16 & (split == "train")
    va16 = m16 & (split == "val")
    te16 = m16 & (split == "test")
    print(f"\nA2 16-group parcels: train={int(tr16.sum())}, val={int(va16.sum())}, test={int(te16.sum())}", flush=True)

    models_16 = {}
    res_16 = {}
    lr16, best_c16 = fit_logreg_tuned(emb[tr16], y16[tr16], emb[va16], y16[va16])
    models_16["logreg"] = lr16
    mlp16 = fit_mlp(emb[tr16], y16[tr16], 16, emb[va16], y16[va16], epochs=70, lr=2e-3, batch_size=256)
    models_16["mlp"] = mlp16
    rf16 = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1)
    rf16.fit(emb[tr16], y16[tr16])
    models_16["rf"] = rf16
    lgb16 = fit_lgbm(emb[tr16], y16[tr16], emb[va16], y16[va16], n_classes=16, n_estimators=600)
    models_16["lightgbm"] = lgb16

    for name, mdl in models_16.items():
        probs = predict_proba_mlp(mdl, emb[te16]) if name == "mlp" else mdl.predict_proba(emb[te16])
        pred = probs.argmax(axis=1)
        md = metrics_dict(y16[te16], pred, GROUPS_16, windows=win[te16])
        if name == "logreg":
            md["best_C"] = best_c16
        res_16[name] = md
        pf = md["per_class_f1"]
        print(
            f"  [16-grp] {name:8s}: macro_F1={md['macro_f1']:.4f} CI={md['macro_f1_ci95_window']} acc={md['accuracy']:.4f} "
            f"| olive={pf['olive']} vine={pf['vineyard']} orch={pf['orchard']} cit={pf['citrus']} "
            f"gh={pf['greenhouse']} s_veg={pf['summer_vegetable']} fal={pf['fallow']} grs={pf['grassland']}",
            flush=True,
        )
    results["bges_16group"] = res_16

    # A3: BG Fine Vegetable Classes (focus on tomato, pepper, watermelon, melon, wheat, sunflower)
    bg_tr = ok & (country == "BG") & (split == "train")
    bg_va = ok & (country == "BG") & (split == "val")
    bg_te = ok & (country == "BG") & (split == "test")
    tr_crops, tr_cnt = np.unique(crop[bg_tr], return_counts=True)
    keep_crops = sorted([str(c) for c, n in zip(tr_crops, tr_cnt) if n >= 10])
    cmap = {c: i for i, c in enumerate(keep_crops)}
    yc = np.array([cmap.get(str(c), -1) for c in crop], dtype=np.int64)
    mtr = bg_tr & (yc >= 0)
    mva = bg_va & (yc >= 0)
    mte = bg_te & (yc >= 0)
    lr_bg, _ = fit_logreg_tuned(emb[mtr], yc[mtr], emb[mva], yc[mva])
    pred_bg = lr_bg.predict(emb[mte])
    md_bg = metrics_dict(yc[mte], pred_bg, keep_crops)
    focus_crops = ["tomato", "pepper", "watermelon", "melon", "eggplant", "potato", "sunflower", "winter_wheat", "wheat_unspecified", "vineyard", "peach_nectarine"]
    bg_focus = {c: {"f1": md_bg["per_class_f1"].get(c), "support": md_bg["support"].get(c, 0)} for c in focus_crops if c in md_bg["support"]}
    results["bg_fine_logreg"] = {
        "n_classes": len(keep_crops),
        "n_test": md_bg["n"],
        "accuracy": md_bg["accuracy"],
        "macro_f1": md_bg["macro_f1"],
        "focus_crops": bg_focus,
    }
    print(f"\nA3 BG fine crops ({len(keep_crops)} cls, n_test={md_bg['n']}): macro_F1={md_bg['macro_f1']:.4f} | focus={bg_focus}", flush=True)

    # A4: Cross-Country Zero-Shot Transfer (BG -> ES and ES -> BG) on 3 classes
    print("\nA4 Cross-Country Zero-Shot Transfer (3 classes):", flush=True)
    xfer = {}
    for src_c, dst_c in [("BG", "ES"), ("ES", "BG")]:
        m_src = m3 & (country == src_c) & (split != "test")
        m_src_tr = m3 & (country == src_c) & (split == "train")
        m_src_va = m3 & (country == src_c) & (split == "val")
        m_dst = m3 & (country == dst_c)
        lr_x, _ = fit_logreg_tuned(emb[m_src_tr], y3[m_src_tr], emb[m_src_va], y3[m_src_va])
        mlp_x = fit_mlp(emb[m_src_tr], y3[m_src_tr], 3, emb[m_src_va], y3[m_src_va], epochs=60, lr=2e-3)
        rf_x = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1)
        rf_x.fit(emb[m_src], y3[m_src])
        key = f"{src_c}_to_{dst_c}"
        xfer[key] = {}
        for mname, pred_x in [
            ("logreg", lr_x.predict(emb[m_dst])),
            ("mlp", predict_proba_mlp(mlp_x, emb[m_dst]).argmax(axis=1)),
            ("rf", rf_x.predict(emb[m_dst])),
        ]:
            md_x = metrics_dict(y3[m_dst], pred_x, CLASSES_3, windows=win[m_dst])
            xfer[key][mname] = md_x
            print(
                f"  [{key}] {mname:6s}: macro_F1={md_x['macro_f1']:.4f} acc={md_x['accuracy']:.4f} "
                f"bag={md_x['per_class_f1']['bag']:.3f} zeyt_mey={md_x['per_class_f1']['zeytinlik_meyvelik']:.3f} "
                f"yillik={md_x['per_class_f1']['yillik_tarla_sebze']:.3f}",
                flush=True,
            )
    results["cross_country_3class"] = xfer

    # A5: Few-Shot Learning Curve (3 classes, 5 random draws per k)
    print("\nA5 Few-Shot Learning Curve (BG/ES 3-class):", flush=True)
    rng = np.random.default_rng(42)
    X_tr3, y_tr3 = emb[tr], y3[tr]
    X_va3, y_va3 = emb[va], y3[va]
    X_te3, y_te3 = emb[te], y3[te]
    cls_idx = [np.flatnonzero(y_tr3 == c) for c in range(3)]
    fs_curve = []
    for k_shot in [5, 10, 20, 50, 100]:
        lr_scores, mlp_scores = [], []
        for draw in range(5):
            sel = np.concatenate([rng.choice(idx, size=k_shot, replace=False) for idx in cls_idx])
            m_lr_fs = LogisticRegression(C=10.0, max_iter=1500, class_weight="balanced", random_state=42 + draw)
            m_lr_fs.fit(X_tr3[sel], y_tr3[sel])
            lr_scores.append(float(f1_score(y_te3, m_lr_fs.predict(X_te3), average="macro", zero_division=0)))
            m_mlp_fs = fit_mlp(X_tr3[sel], y_tr3[sel], 3, epochs=45, lr=3e-3, batch_size=min(64, len(sel)), seed=42 + draw)
            mlp_scores.append(float(f1_score(y_te3, predict_proba_mlp(m_mlp_fs, X_te3).argmax(axis=1), average="macro", zero_division=0)))
        row = {
            "n_per_class": k_shot,
            "logreg_mean": round(float(np.mean(lr_scores)), 4),
            "logreg_std": round(float(np.std(lr_scores)), 4),
            "mlp_mean": round(float(np.mean(mlp_scores)), 4),
            "mlp_std": round(float(np.std(mlp_scores)), 4),
        }
        fs_curve.append(row)
        print(f"  k={k_shot:3d}/cls | LogReg={row['logreg_mean']:.4f}±{row['logreg_std']:.4f} | MLP={row['mlp_mean']:.4f}±{row['mlp_std']:.4f}", flush=True)
    fs_curve.append(
        {
            "n_per_class": "full",
            "logreg_mean": res_3["logreg"]["macro_f1"],
            "logreg_std": 0.0,
            "mlp_mean": res_3["mlp"]["macro_f1"],
            "mlp_std": 0.0,
        }
    )
    results["few_shot_3class"] = fs_curve

    # Pick best 3-class and 16-class models by VAL macro F1 (NOT test!)
    best_3_name = max(
        models_3.keys(),
        key=lambda n: float(
            f1_score(
                y3[va],
                (predict_proba_mlp(models_3[n], emb[va]) if n == "mlp" else models_3[n].predict_proba(emb[va])).argmax(axis=1),
                average="macro",
                zero_division=0,
            )
        ),
    )
    best_16_name = max(
        models_16.keys(),
        key=lambda n: float(
            f1_score(
                y16[va16],
                (predict_proba_mlp(models_16[n], emb[va16]) if n == "mlp" else models_16[n].predict_proba(emb[va16])).argmax(axis=1),
                average="macro",
                zero_division=0,
            )
        ),
    )
    # Also compute optimal val-F1 threshold for binary `olive` detection using the 16-group model
    olive_idx = GROUPS_16.index("olive")
    p_ol_va = (predict_proba_mlp(models_16[best_16_name], emb[va16]) if best_16_name == "mlp" else models_16[best_16_name].predict_proba(emb[va16]))[:, olive_idx]
    y_ol_va = (y16[va16] == olive_idx).astype(int)
    best_th, best_f1_ol = 0.5, -1.0
    for th in np.linspace(0.05, 0.90, 86):
        sc = float(f1_score(y_ol_va, (p_ol_va >= th).astype(int), zero_division=0))
        if sc > best_f1_ol:
            best_f1_ol, best_th = sc, float(th)

    # Also train a dedicated binary olive LogReg + LightGBM calibrated on val (direct comparison vs Astra's RF screen!)
    y_ol_tr = (y16[tr16] == olive_idx).astype(int)
    y_ol_te = (y16[te16] == olive_idx).astype(int)
    bin_lr = LogisticRegression(C=10.0, max_iter=1500, class_weight="balanced", random_state=42)
    bin_lr.fit(emb[tr16], y_ol_tr)
    p_b_va = bin_lr.predict_proba(emb[va16])[:, 1]
    p_b_te = bin_lr.predict_proba(emb[te16])[:, 1]
    bin_th, bin_va_f1 = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 91):
        sc = float(f1_score(y_ol_va, (p_b_va >= th).astype(int), zero_division=0))
        if sc > bin_va_f1:
            bin_va_f1, bin_th = sc, float(th)
    from sklearn.metrics import average_precision_score, precision_score, recall_score
    bin_pred_te = (p_b_te >= bin_th).astype(int)
    results["bges_binary_olive_logreg"] = {
        "val_threshold": round(bin_th, 4),
        "val_f1": round(bin_va_f1, 4),
        "test_n": int(len(y_ol_te)),
        "test_olives": int(y_ol_te.sum()),
        "test_ap": round(float(average_precision_score(y_ol_te, p_b_te)), 4),
        "test_precision": round(float(precision_score(y_ol_te, bin_pred_te, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_ol_te, bin_pred_te, zero_division=0)), 4),
        "test_f1": round(float(f1_score(y_ol_te, bin_pred_te, zero_division=0)), 4),
        "test_tp": int(((y_ol_te == 1) & (bin_pred_te == 1)).sum()),
        "test_fp": int(((y_ol_te == 0) & (bin_pred_te == 1)).sum()),
        "test_fn": int(((y_ol_te == 1) & (bin_pred_te == 0)).sum()),
    }
    print(f"\nBinary Spanish olive LogReg (AEF 2025 vs Astra S2 RF AP=0.495 F1=0.400): {results['bges_binary_olive_logreg']}", flush=True)

    fitted = {
        "best_3_name": best_3_name,
        "best_3_model": models_3[best_3_name],
        "best_16_name": best_16_name,
        "best_16_model": models_16[best_16_name],
        "olive_16_idx": olive_idx,
        "olive_16_val_th": round(best_th, 4),
        "bin_olive_lr": bin_lr,
        "bin_olive_th": round(bin_th, 4),
        "logreg_3": models_3["logreg"],
        "logreg_16": models_16["logreg"],
    }
    return results, fitted


def _predict_any(name: str, model, X: np.ndarray) -> np.ndarray:
    return predict_proba_mlp(model, X) if name == "mlp" else model.predict_proba(X)


def suite_b_zero_shot_urla(fitted: dict) -> dict:
    """Zero-shot BG/ES -> Urla transfer (NO Urla weak labels in training!)."""
    print("\n=== SUITE B: Zero-Shot BG/ES -> Urla Transfer ===", flush=True)
    df_v1 = pd.read_csv(OUT_DIR / "urla_v1_aef_2025.csv")
    df_leads = pd.read_csv(OUT_DIR / "urla_leads_aef_2025.csv")

    b3_name, b3_m = fitted["best_3_name"], fitted["best_3_model"]
    b16_name, b16_m = fitted["best_16_name"], fitted["best_16_model"]
    bin_lr, bin_th = fitted["bin_olive_lr"], fitted["bin_olive_th"]
    ol_idx = fitted["olive_16_idx"]
    ol_th = fitted["olive_16_val_th"]

    # B1: Zero-shot on Urla's 48 weak farm fields (rehearsal only!)
    crops_df = df_v1[df_v1["is_crop"] & (df_v1["valid_px"] > 0)].copy()
    Xc = crops_df[EMB_COLS].to_numpy(dtype=np.float32)
    yc = crops_df["class_idx"].to_numpy(dtype=np.int64)
    p3 = _predict_any(b3_name, b3_m, Xc)
    md_zs_3 = metrics_dict(yc, p3.argmax(axis=1), CLASSES_3)
    p3_lr = fitted["logreg_3"].predict_proba(Xc)
    md_zs_lr = metrics_dict(yc, p3_lr.argmax(axis=1), CLASSES_3)
    print(f"  Zero-shot Urla 48 weak farms ({b3_name}): macro_F1={md_zs_3['macro_f1']:.4f} f1={md_zs_3['per_class_f1']}", flush=True)
    print(f"  Zero-shot Urla 48 weak farms (logreg):   macro_F1={md_zs_lr['macro_f1']:.4f} f1={md_zs_lr['per_class_f1']}", flush=True)

    # B2: Astra olive leads (exclude U001-U012 from any summary stats used for decisions; log non-blind cleanly)
    ok_leads = df_leads[EMB_COLS].notna().all(axis=1)
    leads_ok = df_leads.loc[ok_leads].copy()
    Xl = leads_ok[EMB_COLS].to_numpy(dtype=np.float32)
    p3_l = _predict_any(b3_name, b3_m, Xl)
    p16_l = _predict_any(b16_name, b16_m, Xl)
    p_bin_l = bin_lr.predict_proba(Xl)[:, 1]
    leads_ok["aef_p3_bag"] = np.round(p3_l[:, 0], 4)
    leads_ok["aef_p3_zeytinlik_meyvelik"] = np.round(p3_l[:, 1], 4)
    leads_ok["aef_p3_yillik"] = np.round(p3_l[:, 2], 4)
    leads_ok["aef_pred3"] = [CLASSES_3[i] for i in p3_l.argmax(axis=1)]
    leads_ok["aef_p16_olive"] = np.round(p16_l[:, ol_idx], 4)
    leads_ok["aef_top16"] = [GROUPS_16[i] for i in p16_l.argmax(axis=1)]
    leads_ok["aef_bin_olive_prob"] = np.round(p_bin_l, 4)
    leads_ok["aef_bin_olive_fires"] = (p_bin_l >= bin_th)
    leads_ok["aef_16_olive_fires"] = (p16_l[:, ol_idx] >= ol_th)

    save_cols = [
        "lead_id", "field_id", "source_group", "blind_holdout", "mahalle", "hint",
        "valid_px", "stability_24_25", "rf4_s2_screen", "rf10_s2_screen", "s2_rank_index",
        "aef_p3_bag", "aef_p3_zeytinlik_meyvelik", "aef_p3_yillik", "aef_pred3",
        "aef_p16_olive", "aef_top16", "aef_bin_olive_prob", "aef_bin_olive_fires", "aef_16_olive_fires",
    ]
    leads_ok[save_cols].to_csv(OUT_DIR / "urla_leads_zero_shot_scores.csv", index=False)

    # Summarize non-blind leads only (keep U001-U012 untouched for final test!)
    nb = leads_ok[~leads_ok["blind_holdout"]]
    grp_summary = {}
    for gname, gdf in nb.groupby("source_group"):
        grp_summary[gname] = {
            "n": int(len(gdf)),
            "bin_olive_fires": int(gdf["aef_bin_olive_fires"].sum()),
            "bin_olive_max_prob": round(float(gdf["aef_bin_olive_prob"].max()), 4),
            "bin_olive_med_prob": round(float(gdf["aef_bin_olive_prob"].median()), 4),
            "p16_olive_fires": int(gdf["aef_16_olive_fires"].sum()),
            "p16_olive_max_prob": round(float(gdf["aef_p16_olive"].max()), 4),
            "pred3_counts": gdf["aef_pred3"].value_counts().to_dict(),
        }
    print(f"  Non-blind olive lead groups (bin_th={bin_th}, 16_th={ol_th}):", flush=True)
    for k, v in grp_summary.items():
        print(f"    {k:18s}: n={v['n']:2d} bin_fires={v['bin_olive_fires']:2d} max_p={v['bin_olive_max_prob']:.3f} pred3={v['pred3_counts']}", flush=True)

    # Direct Z01-Z05 & C01 highlight
    z_top = nb[nb["lead_id"].isin(["Z01", "Z02", "Z03", "Z04", "Z05", "C01"])][
        ["lead_id", "mahalle", "hint", "stability_24_25", "rf4_s2_screen", "aef_pred3", "aef_p3_zeytinlik_meyvelik", "aef_top16", "aef_bin_olive_prob", "aef_bin_olive_fires"]
    ].to_dict(orient="records")
    return {
        "best_3_model_from_val": b3_name,
        "best_16_model_from_val": b16_name,
        "olive_binary_val_threshold": bin_th,
        "olive_16_val_threshold": ol_th,
        "urla_48_weak_farms_zero_shot_best3": md_zs_3,
        "urla_48_weak_farms_zero_shot_logreg": md_zs_lr,
        "non_blind_leads_summary": grp_summary,
        "direct_olive_leads_Z01_Z05_C01": z_top,
    }


def _run_grouped_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    class_names: list[str],
    crop_indices: list[int] | None = None,
    eval_mask: np.ndarray | None = None,
) -> dict:
    n_c = len(class_names)
    uniq_folds = np.unique(folds)
    all_out = {}
    for mname in ("logreg", "mlp", "rf", "lightgbm"):
        oof_prob = np.zeros((len(y), n_c), dtype=np.float32)
        for fk in uniq_folds:
            tr = folds != fk
            te = folds == fk
            if mname == "logreg":
                m = LogisticRegression(C=10.0, max_iter=1500, class_weight="balanced", random_state=42)
                m.fit(X[tr], y[tr])
                oof_prob[te] = align_proba(m.predict_proba(X[te]), m.classes_, n_c)
            elif mname == "mlp":
                m = fit_mlp(X[tr], y[tr], n_c, epochs=50, lr=3e-3, batch_size=min(64, int(tr.sum())), seed=42 + int(fk))
                oof_prob[te] = predict_proba_mlp(m, X[te])
            elif mname == "rf":
                m = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42 + int(fk), n_jobs=-1)
                m.fit(X[tr], y[tr])
                oof_prob[te] = align_proba(m.predict_proba(X[te]), m.classes_, n_c)
            elif mname == "lightgbm":
                # Use small min_child_samples for Urla's 171 fields
                present_tr = np.unique(y[tr])
                if len(present_tr) < 2:
                    continue
                remap = {c: i for i, c in enumerate(present_tr)}
                y_tr_r = np.array([remap[c] for c in y[tr]], dtype=np.int64)
                kwargs = dict(
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=15,
                    min_child_samples=5,
                    class_weight="balanced",
                    random_state=42 + int(fk),
                    n_jobs=-1,
                    verbose=-1,
                )
                m = lgb.LGBMClassifier(objective="multiclass", num_class=len(present_tr), **kwargs)
                m.fit(X[tr], y_tr_r)
                oof_prob[te] = align_proba(m.predict_proba(X[te]), present_tr, n_c)

        em = eval_mask if eval_mask is not None else np.ones(len(y), dtype=bool)
        md_all = metrics_dict(y[em], oof_prob[em].argmax(axis=1), class_names)
        entry = {"all_classes": md_all}
        if crop_indices is not None:
            cm = em & np.isin(y, crop_indices)
            crop_names = [class_names[i] for i in crop_indices]
            p_crop = oof_prob[cm][:, crop_indices].argmax(axis=1)
            y_crop = np.array([crop_indices.index(int(v)) for v in y[cm]], dtype=np.int64)
            entry["crop_conditional"] = metrics_dict(y_crop, p_crop, crop_names)
        all_out[mname] = entry
    return all_out


def _infer_full_urla(
    model,
    model_kind: str,
    raw_tif: Path,
    stab_tif: Path,
    out_map_tif: Path | None,
    out_conf_tif: Path | None,
    boundary_path: Path,
    mahalle_path: Path,
) -> dict:
    """Chunked 10 m inference across 100% of Urla district + neighborhood & stability stats."""
    sys.path.insert(0, str(SCRIPT_DIR))
    import aef_cog

    with rasterio.open(raw_tif) as d25, rasterio.open(stab_tif) as ds:
        h, w = d25.shape
        tr = d25.transform
        crs = d25.crs
        geo_u = json.loads(boundary_path.read_text(encoding="utf-8-sig"))
        geoms_u = [shapely_transform(TO_UTM, shape(f["geometry"])) for f in geo_u["features"]]
        inside_u = geometry_mask(geoms_u, out_shape=(h, w), transform=tr, invert=True)

        pred_map = np.full((h, w), 255, dtype=np.uint8)
        conf_map = np.full((h, w), np.nan, dtype=np.float32)

        chunk_rows = 256
        for r0 in range(0, h, chunk_rows):
            r1 = min(h, r0 + chunk_rows)
            win = rasterio.windows.Window(0, r0, w, r1 - r0)
            raw = d25.read(window=win)
            valid = aef_cog.valid_pixel_mask_int8(raw) & inside_u[r0:r1]
            if not valid.any():
                continue
            rr, cc = np.nonzero(valid)
            X = aef_cog.dequantize_int8(raw[:, rr, cc]).T  # (M, 64)
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            ok = (norms[:, 0] > 0) & np.isfinite(norms[:, 0])
            if not ok.any():
                continue
            Xn = (X[ok] / norms[ok]).astype(np.float32)
            if model_kind == "mlp":
                probs = predict_proba_mlp(model, Xn)
            else:
                probs = model.predict_proba(Xn)
            full_p = align_proba(probs, model.classes_, 9) if hasattr(model, "classes_") else probs
            pred_map[r0 + rr[ok], cc[ok]] = full_p.argmax(axis=1).astype(np.uint8)
            conf_map[r0 + rr[ok], cc[ok]] = full_p.max(axis=1).astype(np.float32)

        stab = ds.read(1)

    if out_map_tif is not None:
        with rasterio.open(
            out_map_tif, "w", driver="GTiff", height=h, width=w, count=1, dtype="uint8",
            crs=crs, transform=tr, nodata=255, tiled=True, blockxsize=256, blockysize=256, compress="zstd",
        ) as out:
            out.write(pred_map, 1)
            out.set_band_description(1, "corine9_class")
    if out_conf_tif is not None:
        with rasterio.open(
            out_conf_tif, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32",
            crs=crs, transform=tr, nodata=np.nan, tiled=True, blockxsize=256, blockysize=256, compress="zstd",
        ) as out:
            out.write(conf_map, 1)
            out.set_band_description(1, "max_class_prob")

    # District area (ha) and confidence >= 0.70 area + stability stats
    area_ha = {}
    area_conf70_ha = {}
    stab_stats = {}
    for c, name in enumerate(CORINE_9):
        m = (pred_map == c) & inside_u
        area_ha[name] = round(float(m.sum() * 0.01), 1)
        area_conf70_ha[name] = round(float((m & (conf_map >= 0.70)).sum() * 0.01), 1)
        sv = stab[m & np.isfinite(stab)]
        if len(sv):
            stab_stats[name] = {
                "mean": round(float(sv.mean()), 4),
                "median": round(float(np.median(sv)), 4),
                "p10": round(float(np.percentile(sv, 10)), 4),
                "p90": round(float(np.percentile(sv, 90)), 4),
                "pct_gt_095": round(100.0 * float((sv > 0.95).mean()), 1),
                "pct_lt_090": round(100.0 * float((sv < 0.90).mean()), 1),
            }
        else:
            stab_stats[name] = None

    # Neighborhood table (all 37)
    geo_m = json.loads(mahalle_path.read_text(encoding="utf-8-sig"))
    mah_rows = []
    for f in geo_m["features"]:
        mname = str(f["properties"].get("name") or "").removesuffix(" Mahallesi")
        g = shapely_transform(TO_UTM, shape(f["geometry"]))
        mask_m = geometry_mask([g], out_shape=(h, w), transform=tr, invert=True) & inside_u
        valid_m = mask_m & (pred_map != 255)
        row = {
            "mahalle": mname,
            "toplam_ha": round(float(mask_m.sum() * 0.01), 1),
            "gecerli_ha": round(float(valid_m.sum() * 0.01), 1),
            "kapsam_pct": round(100.0 * float(valid_m.sum()) / max(int(mask_m.sum()), 1), 1),
        }
        for c, name in enumerate(CORINE_9):
            row[f"{name}_ha"] = round(float((valid_m & (pred_map == c)).sum() * 0.01), 1)
        row["guven70_tarim_ha"] = round(float((valid_m & (pred_map <= 2) & (conf_map >= 0.70)).sum() * 0.01), 1)
        mah_rows.append(row)

    return {
        "valid_district_ha": round(float((pred_map != 255).sum() * 0.01), 1),
        "district_area_ha": area_ha,
        "district_area_conf70_ha": area_conf70_ha,
        "mean_confidence": round(float(np.nanmean(conf_map[pred_map != 255])), 4),
        "stability_24_25_by_class": stab_stats,
        "mahalle_rows": mah_rows,
    }


def suite_c_urla_cv_and_map() -> dict:
    print("\n=== SUITE C: Urla v1/v2 Spatial CV Rehearsal & 100% Urla 2025 Map ===", flush=True)
    df_v1 = pd.read_csv(OUT_DIR / "urla_v1_aef_2025.csv")
    df_v1_ok = df_v1[df_v1["valid_px"] > 0].reset_index(drop=True)
    X1 = df_v1_ok[EMB_COLS].to_numpy(dtype=np.float32)
    y1 = df_v1_ok["class_idx"].to_numpy(dtype=np.int64)
    f1 = df_v1_ok["fold"].to_numpy(dtype=np.int64)
    in_unet = df_v1_ok["in_unet_eval"].to_numpy(dtype=bool)
    v1_names = ["bag", "zeytinlik_meyvelik", "yillik_tarla_sebze", "tarim_disi"]

    cv_v1_all = _run_grouped_cv(X1, y1, f1, v1_names, crop_indices=[0, 1, 2])
    cv_v1_unet_subset = _run_grouped_cv(X1, y1, f1, v1_names, crop_indices=[0, 1, 2], eval_mask=in_unet)
    print("Urla v1 5-fold spatial CV (UNVERIFIED weak labels - rehearsal only):", flush=True)
    for mname in ("logreg", "mlp", "rf", "lightgbm"):
        a4 = cv_v1_unet_subset[mname]["all_classes"]
        a3 = cv_v1_unet_subset[mname]["crop_conditional"]
        print(
            f"  [v1 U-Net subset n={a4['n']}] {mname:8s} | 4-cls F1={a4['macro_f1']:.4f} (zeyt={a4['per_class_f1']['zeytinlik_meyvelik']:.3f}) "
            f"| 3-crop F1={a3['macro_f1']:.4f} (bag={a3['per_class_f1']['bag']:.3f}, zeyt={a3['per_class_f1']['zeytinlik_meyvelik']:.3f}, yillik={a3['per_class_f1']['yillik_tarla_sebze']:.3f})",
            flush=True,
        )

    # Urla v2 (9 CORINE classes)
    df_v2 = pd.read_csv(OUT_DIR / "urla_v2_aef_2025.csv")
    df_v2_ok = df_v2[df_v2["valid_px"] > 0].reset_index(drop=True)
    X2 = df_v2_ok[EMB_COLS].to_numpy(dtype=np.float32)
    y2 = df_v2_ok["class_idx"].to_numpy(dtype=np.int64)
    f2 = df_v2_ok["fold"].to_numpy(dtype=np.int64)
    cv_v2 = _run_grouped_cv(X2, y2, f2, CORINE_9, crop_indices=[0, 1, 2])
    print("Urla v2 9-class 5-fold spatial CV (UNVERIFIED weak labels - rehearsal only):", flush=True)
    for mname in ("logreg", "mlp", "rf", "lightgbm"):
        a9 = cv_v2[mname]["all_classes"]
        a3 = cv_v2[mname]["crop_conditional"]
        print(
            f"  [v2 9-cls n={a9['n']}] {mname:8s} | 9-cls F1={a9['macro_f1']:.4f} (zeyt={a9['per_class_f1']['zeytinlik_meyvelik']:.3f}) "
            f"| 3-crop F1={a3['macro_f1']:.4f} (bag={a3['per_class_f1']['bag']:.3f}, zeyt={a3['per_class_f1']['zeytinlik_meyvelik']:.3f}, yillik={a3['per_class_f1']['yillik_tarla_sebze']:.3f})",
            flush=True,
        )

    # Full 100% Urla 2025 district maps using BG/ES 2025 CORINE-9 pixel samples
    bges_px = np.load(CACHE_DIR / "bges_2025_corine9_pixels.npz", allow_pickle=False)
    Xb = bges_px["emb"]
    yb = bges_px["y"].astype(np.int64)
    sb = bges_px["split"]
    assert list(bges_px["classes"]) == CORINE_9
    b_tr = sb == "train"
    b_va = sb == "val"

    # Model 1: Adapted (BG/ES train + Urla v2 weak labels — upsampling Urla crop fields gently so they aren't drowned by 36k BG/ES pixels)
    rng = np.random.default_rng(42)
    # Sample ~150 pixels per Urla v2 segment class from Urla v2 raster mask for fair balance
    X_adapt = np.concatenate([Xb[b_tr], np.repeat(X2, 20, axis=0)], axis=0)
    y_adapt = np.concatenate([yb[b_tr], np.repeat(y2, 20, axis=0)], axis=0)
    m_adapt = fit_lgbm(X_adapt, y_adapt, Xb[b_va], yb[b_va], n_classes=9, n_estimators=400, seed=42)

    # Model 2: Zero-Urla-Crop-Label (BG/ES verified crops + Urla non-farm only: orman=4, maki=5, yapilasmis=7, su=8)
    nf_mask = np.isin(y2, [4, 5, 7, 8])
    X_nocrop = np.concatenate([Xb[b_tr], np.repeat(X2[nf_mask], 15, axis=0)], axis=0)
    y_nocrop = np.concatenate([yb[b_tr], np.repeat(y2[nf_mask], 15, axis=0)], axis=0)
    m_nocrop = fit_lgbm(X_nocrop, y_nocrop, Xb[b_va], yb[b_va], n_classes=9, n_estimators=400, seed=42)

    boundary_path = DRIVE_BASE / "urla_survey_20261109/inventory/urla_boundary_osm.geojson"
    mahalle_path = DRIVE_BASE / "urla_survey_20261109/inventory/neighborhood_boundaries_osm.geojson"
    raw_tif = CACHE_DIR / "urla_aef_2025_int8.tif"
    stab_tif = CACHE_DIR / "urla_stability_2024_2025.tif"

    print("\nInferring 100% Urla 2025 CORINE-9 map (Model 1: BG/ES + Urla v2 weak-adapted)...", flush=True)
    t0 = time.time()
    map_adapt = _infer_full_urla(
        m_adapt, "lgbm", raw_tif, stab_tif,
        CACHE_DIR / "urla_aef_2025_corine9_map.tif",
        CACHE_DIR / "urla_aef_2025_corine9_conf.tif",
        boundary_path, mahalle_path,
    )
    print(f"  Done in {time.time()-t0:.1f}s | area_ha={map_adapt['district_area_ha']}", flush=True)

    print("Inferring 100% Urla 2025 CORINE-9 map (Model 2: ZERO Urla crop labels)...", flush=True)
    t0 = time.time()
    map_nocrop = _infer_full_urla(
        m_nocrop, "lgbm", raw_tif, stab_tif,
        None, None, boundary_path, mahalle_path,
    )
    print(f"  Done in {time.time()-t0:.1f}s | area_ha={map_nocrop['district_area_ha']}", flush=True)

    # Save neighborhood table for Model 1 (adapted)
    df_mah = pd.DataFrame(map_adapt.pop("mahalle_rows")).sort_values("gecerli_ha", ascending=False)
    df_mah.to_csv(OUT_DIR / "urla_aef_2025_mahalle.csv", index=False)
    map_nocrop.pop("mahalle_rows")

    # Compare both maps (100% district coverage!) vs TUIK 2025
    tuik = pd.read_csv(DRIVE_BASE / "results/mahalle_tuik/tuik_urla.csv")
    tuik_ha = tuik.groupby("sinif")["2025_dekar"].sum() / 10.0  # dekar -> ha
    tuik_rows = []
    for label, mres in [("AEF2025_adapted_v2", map_adapt), ("AEF2025_zero_urla_crops", map_nocrop)]:
        for s in ("bag", "zeytinlik_meyvelik", "yillik_tarla_sebze"):
            th = float(tuik_ha.get(s, 0.0))
            mh = float(mres["district_area_ha"][s])
            mc = float(mres["district_area_conf70_ha"][s])
            tuik_rows.append(
                {
                    "harita": label,
                    "kapsam_yuzde": 100.0,
                    "sinif": s,
                    "harita_ha": mh,
                    "harita_guven70_ha": mc,
                    "tuik_2025_ha": round(th, 1),
                    "harita_bolu_tuik": round(mh / th, 2) if th > 0 else None,
                    "guven70_bolu_tuik": round(mc / th, 2) if th > 0 else None,
                }
            )
    df_tuik = pd.DataFrame(tuik_rows)
    df_tuik.to_csv(OUT_DIR / "urla_aef_2025_vs_tuik2025.csv", index=False)
    print("\n100% Urla 2025 vs TUIK 2025:\n" + df_tuik.to_string(index=False), flush=True)
    print("\n2024-2025 Cosine Stability by class (Model 1 adapted):", json.dumps(map_adapt["stability_24_25_by_class"], indent=2), flush=True)

    return {
        "urla_v1_cv_all_171": cv_v1_all,
        "urla_v1_cv_unet_eval_subset_117": cv_v1_unet_subset,
        "urla_v2_cv_328": cv_v2,
        "full_urla_2025_adapted_v2": map_adapt,
        "full_urla_2025_zero_urla_crops": map_nocrop,
        "tuik_comparison": tuik_rows,
    }


def write_report(summary: dict) -> None:
    sa = summary["suite_a"]
    sb = summary["suite_b"]
    sc = summary["suite_c"]
    lines = [
        "# Yol 2: AlphaEarth Foundations (10 m, 64-D, CC BY 4.0) Benchmark & 100% Urla 2025 Raporu",
        "",
        "> **Not:** Urla v1/v2 etiketleri **doğrulanmamıştır (zayıf etiket)**. Urla çapraz doğrulama ve uyarlanmış harita puanları yalnızca **prova (rehearsal)** niteliğindedir. `U001–U012` kör doğrulama blokları hiçbir eğitim, eşik veya model seçiminde kullanılmamıştır.",
        "",
        "## 1. Suite A — BG/ES 2025 Dış Test Karşılaştırması (3 Ürün Grubu)",
        "",
        "Önceki Sentinel-2 referansları (`n=2.931`): RF **0.693**, TempCNN **0.790** [0.669–0.877], PASTIS U-Net **0.692**, PASTIS+BG/ES U-Net **0.852**.",
        "",
        "| Model | n | Doğruluk | Makro F1 | %95 GA (Pencere) | Bağ F1 | Zeytinlik-Meyvelik F1 | Yıllık F1 | ES 125 Zeytin Duyarlılık |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for m, d in sa["bges_3class"].items():
        ol = d["spanish_olive_125"]
        lines.append(
            f"| AEF 2025 + {m} | {d['n']} | {d['accuracy']:.4f} | **{d['macro_f1']:.4f}** | "
            f"{d['macro_f1_ci95_window'][0]:.3f}–{d['macro_f1_ci95_window'][1]:.3f} | "
            f"{d['per_class_f1']['bag']:.3f} | {d['per_class_f1']['zeytinlik_meyvelik']:.3f} | "
            f"{d['per_class_f1']['yillik_tarla_sebze']:.3f} | {ol['recall']:.3f} ({ol['recalled_as_zeytinlik_meyvelik']}/{ol['n']}) |"
        )
    lines += [
        "",
        "### 16 Ürün Grubu (Önceki: RF 0.475, TempCNN 0.558)",
        "| Model | Makro F1 | %95 GA | Olive | Vineyard | Orchard | Citrus | Greenhouse | Summer Veg | Fallow | Grassland |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, d in sa["bges_16group"].items():
        pf = d["per_class_f1"]
        lines.append(
            f"| AEF 2025 + {m} | **{d['macro_f1']:.4f}** | {d['macro_f1_ci95_window'][0]:.3f}–{d['macro_f1_ci95_window'][1]:.3f} | "
            f"{pf['olive']} | {pf['vineyard']} | {pf['orchard']} | {pf['citrus']} | {pf['greenhouse']} | "
            f"{pf['summer_vegetable']} | {pf['fallow']} | {pf['grassland']} |"
        )
    lines += [
        "",
        "### İkili İspanyol Zeytin Tespiti (vs Astra S2 RF AP=0.4947, F1=0.4000)",
        f"- **AEF 2025 + LogReg**: AP = **{sa['bges_binary_olive_logreg']['test_ap']}**, F1 = **{sa['bges_binary_olive_logreg']['test_f1']}**, "
        f"Precision = {sa['bges_binary_olive_logreg']['test_precision']}, Recall = {sa['bges_binary_olive_logreg']['test_recall']} "
        f"(TP={sa['bges_binary_olive_logreg']['test_tp']}, FP={sa['bges_binary_olive_logreg']['test_fp']}, FN={sa['bges_binary_olive_logreg']['test_fn']})",
        "",
        "### Ülkeler Arası Zero-Shot Aktarım (vs TempCNN BG→ES 0.469, ES→BG 0.481, bağ 0.04/0.00)",
        "| Yön | Model | Makro F1 | Bağ F1 | Zeytinlik-Meyvelik F1 | Yıllık F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dir_k, dmap in sa["cross_country_3class"].items():
        for m, d in dmap.items():
            lines.append(
                f"| {dir_k} | {m} | **{d['macro_f1']:.4f}** | {d['per_class_f1']['bag']:.3f} | "
                f"{d['per_class_f1']['zeytinlik_meyvelik']:.3f} | {d['per_class_f1']['yillik_tarla_sebze']:.3f} |"
            )
    lines += [
        "",
        "### Az-Etiket (Few-Shot) Öğrenme Eğrisi (BG/ES 3 Sınıf)",
        "| Sınıf Başına Örnek | LogReg Makro F1 | MLP Makro F1 |",
        "|---|---:|---:|",
    ]
    for r in sa["few_shot_3class"]:
        lines.append(f"| {r['n_per_class']} | {r['logreg_mean']:.4f} ± {r['logreg_std']:.4f} | {r['mlp_mean']:.4f} ± {r['mlp_std']:.4f} |")

    lines += [
        "",
        "## 2. Suite B — Zero-Shot BG/ES → Urla Aktarımı",
        f"- Val ile seçilen modeller: 3-sınıf `{sb['best_3_model_from_val']}`, 16-grup `{sb['best_16_model_from_val']}`, ikili zeytin eşiği `{sb['olive_binary_val_threshold']}`.",
        f"- Urla 48 zayıf tarım alanı zero-shot (prova): `{sb['best_3_model_from_val']}` makro F1 = **{sb['urla_48_weak_farms_zero_shot_best3']['macro_f1']}**, `logreg` makro F1 = **{sb['urla_48_weak_farms_zero_shot_logreg']['macro_f1']}**.",
        "",
        "| Aday Grubu (Kör Test Hariç) | n | İkili Zeytin Tetikleme | Maks. Olasılık | Medyan Olasılık | 3-Sınıf Tahmin Dağılımı |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for g, v in sb["non_blind_leads_summary"].items():
        lines.append(f"| {g} | {v['n']} | **{v['bin_olive_fires']}** | {v['bin_olive_max_prob']:.3f} | {v['bin_olive_med_prob']:.3f} | `{v['pred3_counts']}` |")

    lines += [
        "",
        "## 3. Suite C — Urla v1/v2 Mekânsal CV (Prova) & %100 Urla 2025 Haritası vs TÜİK 2025",
        "",
        "| Küme | Model | Tüm Sınıf Makro F1 | Zeytinlik-Meyvelik F1 (Tüm) | 3-Ürün Koşullu F1 | Bağ / Zeytinlik-Mey. / Yıllık (Koşullu) |",
        "|---|---|---:|---:|---:|---|",
    ]
    for m, d in sc["urla_v1_cv_unet_eval_subset_117"].items():
        a4, a3 = d["all_classes"], d["crop_conditional"]
        lines.append(
            f"| v1 U-Net altküme (n={a4['n']}) | {m} | {a4['macro_f1']:.4f} | {a4['per_class_f1']['zeytinlik_meyvelik']:.3f} | "
            f"{a3['macro_f1']:.4f} | {a3['per_class_f1']['bag']:.3f} / {a3['per_class_f1']['zeytinlik_meyvelik']:.3f} / {a3['per_class_f1']['yillik_tarla_sebze']:.3f} |"
        )
    for m, d in sc["urla_v2_cv_328"].items():
        a9, a3 = d["all_classes"], d["crop_conditional"]
        lines.append(
            f"| v2 9-sınıf (n={a9['n']}) | {m} | {a9['macro_f1']:.4f} | {a9['per_class_f1']['zeytinlik_meyvelik']:.3f} | "
            f"{a3['macro_f1']:.4f} | {a3['per_class_f1']['bag']:.3f} / {a3['per_class_f1']['zeytinlik_meyvelik']:.3f} / {a3['per_class_f1']['yillik_tarla_sebze']:.3f} |"
        )

    lines += [
        "",
        "### %100 Urla İlçe Toplamları (2025) vs TÜİK 2025",
        "| Harita | Kapsam | Sınıf | Harita (ha) | Güven≥%70 (ha) | TÜİK 2025 (ha) | Harita/TÜİK |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in sc["tuik_comparison"]:
        lines.append(f"| {r['harita']} | %{r['kapsam_yuzde']:.0f} | {r['sinif']} | {r['harita_ha']} | {r['harita_guven70_ha']} | {r['tuik_2025_ha']} | **{r['harita_bolu_tuik']}** |")

    (SCRIPT_DIR / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sa, fitted = suite_a_bges()
    sb = suite_b_zero_shot_urla(fitted)
    sc = suite_c_urla_cv_and_map()
    summary = {
        "suite_a": sa,
        "suite_b": sb,
        "suite_c": sc,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(summary)
    print(f"\nALL DONE in {summary['elapsed_sec']}s -> {OUT_DIR / 'summary.json'} and REPORT.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
