"""Temporal 2025 evaluation, pathway/kingdom error analysis, and 2025 full retrain."""

from pathlib import Path
import shutil
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from predict import max_tanimoto_batch

RDLogger.DisableLog("rdApp.*")

PROC_DIR = Path("./data/processed")
MODELS_DIR = Path("./models")
RESULTS_DIR = Path("./results")
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def featurize(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, list]:
    ecfp_list, maccs_list, bvs = [], [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            ecfp_list.append(np.zeros(2048, dtype=np.uint8))
            maccs_list.append(np.zeros(167, dtype=np.uint8))
            bvs.append(None)
            continue
        bvs.append(MORGAN_GEN.GetFingerprint(mol))
        ecfp_list.append(MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8))
        maccs_list.append(np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8))
    return np.vstack(ecfp_list), np.vstack(maccs_list), bvs


def butina_groups(bvs: list, cutoff: float = 0.4) -> np.ndarray:
    n = len(bvs)
    dists = []
    for i in range(1, n):
        if bvs[i] is None:
            dists.extend([1.0] * i)
            continue
        sims = DataStructs.BulkTanimotoSimilarity(bvs[i], bvs[:i])
        dists.extend([1.0 - s for s in sims])
    clusters = Butina.ClusterData(dists, n, cutoff, isDistData=True)
    groups = np.zeros(n, dtype=int)
    for cid, cl in enumerate(clusters):
        for idx in cl:
            groups[idx] = cid
    return groups


def evaluate_temporal_2025() -> None:
    bundle = joblib.load(MODELS_DIR / "siderophore_models.joblib")
    ref_ecfp = np.load(MODELS_DIR / "train_reference.npz")["ecfp4"]
    scaler = bundle["scaler"]

    df_2025 = pd.read_csv(PROC_DIR / "siderite_2025_temporal_test.csv")
    ecfp, maccs, _ = featurize(df_2025["smiles"].astype(str).tolist())
    X = np.hstack([ecfp, maccs]).astype(np.float32)
    X_scaled = scaler.transform(X)
    y = df_2025["label"].to_numpy(dtype=int)
    max_tc = max_tanimoto_batch(ecfp, ref_ecfp)
    in_dom = max_tc >= 0.35

    rows = []
    pred_df = df_2025.copy()
    pred_df["max_tanimoto_2023"] = np.round(max_tc, 4)

    for mname, clf in bundle["models"].items():
        X_in = X_scaled if mname == "LogisticRegression" else X
        prob = clf.predict_proba(X_in)[:, 1]
        pred = (prob >= 0.5).astype(int)
        pred_df[f"prob_{mname}"] = np.round(prob, 4)

        for scope, mask in [("overall", np.ones(len(y), dtype=bool)), ("in_domain", in_dom)]:
            y_s, p_s, pr_s = y[mask], prob[mask], pred[mask]
            rows.append({
                "model": mname,
                "scope": scope,
                "n": int(mask.sum()),
                "n_pos": int(y_s.sum()),
                "AUROC": round(roc_auc_score(y_s, p_s), 4),
                "PR_AUC": round(average_precision_score(y_s, p_s), 4),
                "MCC": round(matthews_corrcoef(y_s, pr_s), 4),
                "F1": round(f1_score(y_s, pr_s), 4),
                "Brier": round(brier_score_loss(y_s, p_s), 4),
            })

    val_df = pd.DataFrame(rows)
    val_df.to_csv(RESULTS_DIR / "temporal_2025_validation.csv", index=False)
    pred_df.to_csv(RESULTS_DIR / "temporal_2025_predictions.csv", index=False)
    print("Temporal 2025 Validation (2023-trained models):")
    print(val_df.to_string(index=False))

    # Error analysis by Biosynthetic Type and Kingdom on positives
    pos_df = pred_df[pred_df["label"] == 1].copy()
    err_rows = []
    for col in ["Biosynthetic Type", "Bacteria", "Fungi"]:
        if col not in pos_df.columns:
            continue
        for val, grp in pos_df.groupby(pos_df[col].fillna("Unknown").astype(str)):
            if len(grp) < 3:
                continue
            for mname in ["LogisticRegression", "RandomForest", "XGBoost"]:
                p_col = f"prob_{mname}"
                recall = float((grp[p_col] >= 0.5).mean())
                fn_count = int((grp[p_col] < 0.5).sum())
                err_rows.append({
                    "stratify_by": col,
                    "group": val,
                    "n_pos": len(grp),
                    "model": mname,
                    "recall_at_0.5": round(recall, 4),
                    "false_negatives": fn_count,
                })
    err_out = pd.DataFrame(err_rows)
    err_out.to_csv(RESULTS_DIR / "error_analysis_by_pathway_kingdom.csv", index=False)
    print("Saved error_analysis_by_pathway_kingdom.csv")


def retrain_2025_full() -> None:
    shutil.copy2(MODELS_DIR / "siderophore_models.joblib", MODELS_DIR / "siderophore_models_2023.joblib")
    shutil.copy2(MODELS_DIR / "train_reference.npz", MODELS_DIR / "train_reference_2023.npz")
    print("Backed up 2023 models.")

    df = pd.read_csv(PROC_DIR / "siderite_2025_full_matched.csv")
    assert df["inchikey14"].nunique() == len(df), "Duplicate InChIKey[:14] in 2025 full dataset!"
    ecfp, maccs, bvs = featurize(df["smiles"].astype(str).tolist())
    y = df["label"].to_numpy(dtype=int)
    groups = butina_groups(bvs, cutoff=0.4)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    ik_arr = df["inchikey14"].to_numpy()
    for fold, (tr_idx, te_idx) in enumerate(cv.split(ecfp, y, groups)):
        assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx])), f"Butina leakage fold {fold}"
        assert set(ik_arr[tr_idx]).isdisjoint(set(ik_arr[te_idx])), f"InChIKey leakage fold {fold}"
    print("Verified 0 InChIKey[:14] duplicates and 0 Butina Tc>=0.6 leakage across 5 folds.")

    X = np.hstack([ecfp, maccs]).astype(np.float32)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lr = LogisticRegression(max_iter=2000, C=0.5, random_state=42).fit(X_scaled, y)
    rf = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=4).fit(X, y)
    xgb = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=2.0, eval_metric="logloss", random_state=42, n_jobs=4,
    ).fit(X, y)
    xgb_cal = CalibratedClassifierCV(
        XGBClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=2.0, eval_metric="logloss", random_state=42, n_jobs=4,
        ),
        method="isotonic",
        cv=3,
    ).fit(X, y)

    bundle = {
        "feature_type": "ECFP4+MACCS",
        "scaler": scaler,
        "models": {
            "LogisticRegression": lr,
            "RandomForest": rf,
            "XGBoost": xgb,
            "XGBoost_Calibrated": xgb_cal,
        },
        "default_model": "XGBoost",
        "n_train": len(df),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
    }
    joblib.dump(bundle, MODELS_DIR / "siderophore_models.joblib")
    np.savez_compressed(
        MODELS_DIR / "train_reference.npz",
        ecfp4=ecfp,
        inchikey14=ik_arr.astype(str),
        labels=y,
    )
    print(f"Retrained and saved 2025 production models (n={len(df)}).")


def main() -> None:
    evaluate_temporal_2025()
    retrain_2025_full()


if __name__ == "__main__":
    main()
