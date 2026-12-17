"""Reviewer-proof stress tests, interpretability, PU scoring, and MIBiG hard-negative validation."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from predict import max_tanimoto_batch, predict_smiles_list

RDLogger.DisableLog("rdApp.*")

DATA_DIR = Path("./data/processed")
RAW_SIDERITE = Path("./data/Sid_tmap20230306.csv")
MODELS_PATH = Path("./models/siderophore_models.joblib")
REF_PATH = Path("./models/train_reference.npz")
RESULTS_DIR = Path("./results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def featurize_ecfp_maccs(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    ecfp_list, maccs_list = [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            ecfp_list.append(np.zeros(2048, dtype=np.uint8))
            maccs_list.append(np.zeros(167, dtype=np.uint8))
            continue
        ecfp_list.append(MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8))
        maccs_list.append(np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8))
    return np.vstack(ecfp_list), np.vstack(maccs_list)


def get_butina_clusters(smiles_list: list[str], dist_thresh: float = 0.4) -> np.ndarray:
    fps = [MORGAN_GEN.GetFingerprint(Chem.MolFromSmiles(str(s))) for s in smiles_list]
    n = len(fps)
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend([1.0 - s for s in sims])
    clusters = Butina.ClusterData(dists, n, dist_thresh, isDistData=True)
    cids = np.empty(n, dtype=int)
    for cid, members in enumerate(clusters):
        for idx in members:
            cids[idx] = cid
    return cids


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def run_loco(df_matched: pd.DataFrame, X: np.ndarray) -> pd.DataFrame:
    """Leave-One-Ligand-Class-Out generalization on SIDERITE Ligand Type."""
    raw = pd.read_csv(RAW_SIDERITE, sep="\t")
    id_to_ligand = dict(zip(raw["Siderophore ID"], raw["Ligand Type"].fillna("Unknown")))

    pos_mask = df_matched["label"] == 1
    neg_idx = np.where(df_matched["label"] == 0)[0]
    df_matched = df_matched.copy()
    df_matched["ligand_type"] = df_matched["source_id"].map(id_to_ligand).fillna("Negative")
    # Group mixed/rare types cleanly
    counts = df_matched.loc[pos_mask, "ligand_type"].value_counts()
    major_classes = [c for c, cnt in counts.items() if cnt >= 25]

    rng = np.random.default_rng(42)
    neg_perm = rng.permutation(neg_idx)
    y = df_matched["label"].to_numpy()

    models = {
        "LogisticRegression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, C=0.5, random_state=42))]),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, eval_metric="logloss", random_state=42, n_jobs=-1),
    }

    rows = []
    for cls_name in major_classes:
        test_pos_idx = np.where((df_matched["label"] == 1) & (df_matched["ligand_type"] == cls_name))[0]
        n_test_pos = len(test_pos_idx)
        test_neg_idx = neg_perm[:n_test_pos]
        train_neg_idx = neg_perm[n_test_pos:]
        train_pos_idx = np.where((df_matched["label"] == 1) & (df_matched["ligand_type"] != cls_name))[0]

        tr_idx = np.concatenate([train_pos_idx, train_neg_idx])
        te_idx = np.concatenate([test_pos_idx, test_neg_idx])

        for mname, mproto in models.items():
            clf = clone(mproto)
            clf.fit(X[tr_idx], y[tr_idx])
            probs = clf.predict_proba(X[te_idx])[:, 1]
            preds = (probs >= 0.5).astype(int)
            pos_recall = float((preds[:n_test_pos] == 1).mean())
            rows.append({
                "HeldOut_LigandClass": cls_name,
                "n_test_pos": n_test_pos,
                "Model": mname,
                "AUROC": round(roc_auc_score(y[te_idx], probs), 4),
                "PR_AUC": round(average_precision_score(y[te_idx], probs), 4),
                "MCC": round(matthews_corrcoef(y[te_idx], preds), 4),
                "Pos_Recall_at_0.5": round(pos_recall, 4),
            })

    out = pd.DataFrame(rows)

    # Also run STRICT donor-motif exclusion (exclude ALL siderophores containing a given donor column > 0)
    strict_cols = ["Hydroxamate", "Catecholate", "Alpha-Hydroxycarboxylate", "Hydroxyphenyloxazoline", "Carboxylate"]
    id_to_row = raw.set_index("Siderophore ID")
    strict_rows = []
    for col in strict_cols:
        if col not in id_to_row.columns:
            continue
        has_motif = df_matched["source_id"].map(lambda sid: float(id_to_row.loc[sid, col]) > 0 if sid in id_to_row.index else False).to_numpy()
        test_pos_idx = np.where((df_matched["label"] == 1) & has_motif)[0]
        train_pos_idx = np.where((df_matched["label"] == 1) & (~has_motif))[0]
        n_test_pos = len(test_pos_idx)
        if n_test_pos < 20 or len(train_pos_idx) < 50:
            continue
        test_neg_idx = neg_perm[:n_test_pos]
        train_neg_idx = neg_perm[n_test_pos:]
        tr_idx = np.concatenate([train_pos_idx, train_neg_idx])
        te_idx = np.concatenate([test_pos_idx, test_neg_idx])
        for mname, mproto in models.items():
            clf = clone(mproto)
            clf.fit(X[tr_idx], y[tr_idx])
            probs = clf.predict_proba(X[te_idx])[:, 1]
            preds = (probs >= 0.5).astype(int)
            strict_rows.append({
                "HeldOut_LigandClass": f"STRICT_ALL_{col}",
                "n_test_pos": n_test_pos,
                "Model": mname,
                "AUROC": round(roc_auc_score(y[te_idx], probs), 4),
                "PR_AUC": round(average_precision_score(y[te_idx], probs), 4),
                "MCC": round(matthews_corrcoef(y[te_idx], preds), 4),
                "Pos_Recall_at_0.5": round(float((preds[:n_test_pos] == 1).mean()), 4),
            })
    if strict_rows:
        out = pd.concat([out, pd.DataFrame(strict_rows)], ignore_index=True)

    out.to_csv(RESULTS_DIR / "loco_results.csv", index=False)
    print("\n--- Leave-One-Ligand-Class-Out (LOCO) Results ---", flush=True)
    print(out.to_string(index=False), flush=True)
    return out


def run_oof_calibration_and_plots(df_matched: pd.DataFrame, X: np.ndarray) -> None:
    """Compute 5-fold Butina OOF ROC, PR, and calibration curves."""
    smiles = df_matched["smiles"].astype(str).tolist()
    y = df_matched["label"].to_numpy()
    cids = get_butina_clusters(smiles, dist_thresh=0.4)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    xgb_base = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, eval_metric="logloss", random_state=42, n_jobs=-1)
    models = {
        "LogisticRegression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, C=0.5, random_state=42))]),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "XGBoost": xgb_base,
        "XGBoost_Calibrated": CalibratedClassifierCV(xgb_base, method="sigmoid", cv=3),
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for mname, mproto in models.items():
        oof_probs = np.zeros(len(y), dtype=float)
        for tr_idx, te_idx in cv.split(X, y, cids):
            clf = clone(mproto)
            clf.fit(X[tr_idx], y[tr_idx])
            oof_probs[te_idx] = clf.predict_proba(X[te_idx])[:, 1]

        auroc = roc_auc_score(y, oof_probs)
        prauc = average_precision_score(y, oof_probs)
        brier = brier_score_loss(y, oof_probs)
        ece = expected_calibration_error(y, oof_probs)

        fpr, tpr, _ = roc_curve(y, oof_probs)
        axes[0].plot(fpr, tpr, label=f"{mname} (AUC={auroc:.3f})")

        prec, rec, _ = precision_recall_curve(y, oof_probs)
        axes[1].plot(rec, prec, label=f"{mname} (AP={prauc:.3f})")

        prob_true, prob_pred = calibration_curve(y, oof_probs, n_bins=10, strategy="uniform")
        axes[2].plot(prob_pred, prob_true, marker="o", label=f"{mname} (ECE={ece:.3f}, Brier={brier:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("OOF ROC Curve (Butina Tc>=0.6)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    axes[1].set_title("OOF Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)

    axes[2].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[2].set_title("Reliability / Calibration Curve")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Fraction of Positives")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "calibration_and_roc.png", dpi=150)
    plt.close()
    print(f"Saved {RESULTS_DIR / 'calibration_and_roc.png'}")


def extract_top_features() -> None:
    """Extract top MACCS/ECFP4 features from serialized LR and XGBoost."""
    bundle = joblib.load(MODELS_PATH)
    lr = bundle["models"]["LogisticRegression"]
    xgb = bundle["models"]["XGBoost"]
    lr_coefs = lr.coef_[0]
    xgb_imp = xgb.feature_importances_

    maccs_smarts = {i: MACCSkeys.smartsPatts[i][0] for i in MACCSkeys.smartsPatts}

    rows = []
    for idx in range(2048 + 167):
        ftype = "ECFP4" if idx < 2048 else "MACCS"
        bit_id = idx if idx < 2048 else idx - 2048
        desc = maccs_smarts.get(bit_id, f"Morgan_r2_bit_{bit_id}") if ftype == "MACCS" else f"Morgan_r2_bit_{bit_id}"
        rows.append({
            "feature_idx": idx,
            "feature_type": ftype,
            "bit_id": bit_id,
            "pattern_or_bit": desc,
            "lr_coef": float(lr_coefs[idx]),
            "xgb_importance": float(xgb_imp[idx]),
        })
    feat_df = pd.DataFrame(rows)
    top_xgb = feat_df.sort_values("xgb_importance", ascending=False).head(25)
    top_lr_pos = feat_df.sort_values("lr_coef", ascending=False).head(15)
    top_lr_neg = feat_df.sort_values("lr_coef", ascending=True).head(15)
    out = pd.concat([top_xgb, top_lr_pos, top_lr_neg]).drop_duplicates(subset=["feature_idx"])
    out.to_csv(RESULTS_DIR / "top_features.csv", index=False)
    print(f"Saved {RESULTS_DIR / 'top_features.csv'} ({len(out)} top features)")


def score_pu_candidates() -> None:
    pu_path = DATA_DIR / "coconut_pu_unlabeled.csv"
    if not pu_path.exists():
        return
    pu_df = pd.read_csv(pu_path)
    preds = predict_smiles_list(pu_df["smiles"].astype(str).tolist(), model_name="XGBoost")
    out = pd.concat([pu_df[["source_id", "inchikey14", "MW", "cLogP", "TPSA"]].reset_index(drop=True), preds], axis=1)
    out = out.sort_values("prob_siderophore", ascending=False)
    out.to_csv(RESULTS_DIR / "pu_candidates_scored.csv", index=False)
    print(f"PU Unlabeled Candidates (n={len(out)}): SIDEROPHORE_LIKE={int((out['prediction']=='SIDEROPHORE_LIKE').sum())}, UNCERTAIN={int((out['prediction']=='UNCERTAIN').sum())}, OOD={int((out['prediction']=='OUT_OF_DOMAIN / ABSTAIN').sum())}")


def evaluate_mibig() -> None:
    mibig_path = DATA_DIR / "mibig_hard_benchmark.csv"
    if not mibig_path.exists():
        print("mibig_hard_benchmark.csv not found; skipping MIBiG eval.")
        return
    df = pd.read_csv(mibig_path)
    unseen = df[~df["in_siderite_train"]].copy().reset_index(drop=True)

    bundle = joblib.load(MODELS_PATH)
    ref = np.load(REF_PATH, allow_pickle=False)
    ref_ecfp = ref["ecfp4"]

    ecfp, maccs = featurize_ecfp_maccs(unseen["smiles"].astype(str).tolist())
    X = np.hstack([ecfp, maccs]).astype(np.float32)
    X_scaled = bundle["scaler"].transform(X)
    y = unseen["label"].to_numpy(dtype=int)
    max_tc = max_tanimoto_batch(ecfp, ref_ecfp)

    rows = []
    for mname in ["LogisticRegression", "RandomForest", "XGBoost", "XGBoost_Calibrated"]:
        clf = bundle["models"][mname]
        probs = clf.predict_proba(X_scaled if mname == "LogisticRegression" else X)[:, 1]
        preds = (probs >= 0.5).astype(int)
        in_dom = max_tc >= 0.35
        rows.append({
            "Model": mname,
            "n_unseen_total": len(unseen),
            "n_unseen_pos": int(y.sum()),
            "n_unseen_neg": int((1 - y).sum()),
            "AUROC_all": round(roc_auc_score(y, probs), 4),
            "PRAUC_all": round(average_precision_score(y, probs), 4),
            "MCC_all": round(matthews_corrcoef(y, preds), 4),
            "HardNeg_FPR_at_0.5": round(float((preds[y == 0] == 1).mean()), 4),
            "InDomain_count": int(in_dom.sum()),
            "AUROC_in_domain": round(roc_auc_score(y[in_dom], probs[in_dom]), 4) if len(np.unique(y[in_dom])) == 2 else np.nan,
            "HardNeg_FPR_in_domain": round(float((preds[(y == 0) & in_dom] == 1).mean()), 4) if ((y == 0) & in_dom).sum() > 0 else 0.0,
        })
    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "mibig_validation.csv", index=False)
    print("\n--- MIBiG Unseen Siderophores vs. Microbial Non-Siderophore Hard Negatives ---")
    print(res_df.to_string(index=False))

    # Save per-compound predictions with XGBoost
    xgb_preds = predict_smiles_list(unseen["smiles"].astype(str).tolist(), model_name="XGBoost")
    pd.concat([unseen[["bgc_id", "compound_name", "activities", "label", "inchikey14"]], xgb_preds], axis=1).to_csv(
        RESULTS_DIR / "mibig_predictions.csv", index=False
    )


def main() -> None:
    df_matched = pd.read_csv(DATA_DIR / "siderite_vs_coconut_matched.csv")
    ecfp, maccs = featurize_ecfp_maccs(df_matched["smiles"].astype(str).tolist())
    X = np.hstack([ecfp, maccs]).astype(np.float32)

    run_loco(df_matched, X)
    run_oof_calibration_and_plots(df_matched, X)
    extract_top_features()
    score_pu_candidates()
    evaluate_mibig()


if __name__ == "__main__":
    main()
