"""Evaluate final models on 1:50 imbalanced screen (leak-free) and external siderophores."""

from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from predict import max_tanimoto_batch, predict_smiles_list

RDLogger.DisableLog("rdApp.*")

DATA_DIR = Path("./data/processed")
RESULTS_DIR = Path("./results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def enrichment_factor(y_true: np.ndarray, y_prob: np.ndarray, frac: float) -> float:
    n = len(y_true)
    k = max(1, int(np.ceil(n * frac)))
    top_idx = np.argsort(y_prob)[::-1][:k]
    hits_top = y_true[top_idx].sum()
    base_rate = y_true.sum() / n
    return float((hits_top / k) / base_rate) if base_rate > 0 else 0.0


def precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    top_idx = np.argsort(y_prob)[::-1][:k]
    return float(y_true[top_idx].sum() / k)


def featurize_ecfp_maccs(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    ecfp_list, maccs_list, scaffolds = [], [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            ecfp_list.append(np.zeros(2048, dtype=np.uint8))
            maccs_list.append(np.zeros(167, dtype=np.uint8))
            scaffolds.append("")
            continue
        ecfp_list.append(MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8))
        maccs_list.append(np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8))
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        scaffolds.append(scaf if scaf else f"ACYCLIC_{smi}")
    return np.vstack(ecfp_list), np.vstack(maccs_list), scaffolds


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "siderite_vs_coconut_matched.csv")
    screen_df = pd.read_csv(DATA_DIR / "imbalanced_screen_1_50.csv")

    # Exclude any inchikey14 or scaffold present in imbalanced_screen_1_50.csv from training
    screen_iks = set(screen_df["inchikey14"].astype(str))
    _, _, screen_scafs = featurize_ecfp_maccs(screen_df["smiles"].astype(str).tolist())
    screen_scaf_set = set(s for s in screen_scafs if s)

    tr_ecfp, tr_maccs, tr_scafs = featurize_ecfp_maccs(train_df["smiles"].astype(str).tolist())
    keep_mask = np.array(
        [
            (str(ik) not in screen_iks) and (sc not in screen_scaf_set)
            for ik, sc in zip(train_df["inchikey14"], tr_scafs)
        ],
        dtype=bool,
    )
    print(f"Leak-free training subset for 1:50 screen: {keep_mask.sum()} / {len(train_df)} rows")

    X_tr = np.hstack([tr_ecfp[keep_mask], tr_maccs[keep_mask]]).astype(np.float32)
    y_tr = train_df.loc[keep_mask, "label"].to_numpy(dtype=int)
    ref_ecfp_tr = tr_ecfp[keep_mask]

    sc_ecfp, sc_maccs, _ = featurize_ecfp_maccs(screen_df["smiles"].astype(str).tolist())
    X_sc = np.hstack([sc_ecfp, sc_maccs]).astype(np.float32)
    y_sc = screen_df["label"].to_numpy(dtype=int)
    max_tcs = max_tanimoto_batch(sc_ecfp, ref_ecfp_tr)
    ood_rate = float((max_tcs < 0.35).mean())

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_sc_scaled = scaler.transform(X_sc)

    models = {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, C=0.5, random_state=42),
            X_tr_scaled,
            X_sc_scaled,
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1
            ),
            X_tr,
            X_sc,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),
            X_tr,
            X_sc,
        ),
    }

    screen_rows = []
    for model_name, (clf, xtr, xsc) in models.items():
        clf.fit(xtr, y_tr)
        p_sc = clf.predict_proba(xsc)[:, 1]
        screen_rows.append(
            {
                "model": model_name,
                "n_train_leakfree": int(keep_mask.sum()),
                "n_total": len(screen_df),
                "n_pos": int(y_sc.sum()),
                "AUROC": round(roc_auc_score(y_sc, p_sc), 4),
                "PR_AUC": round(average_precision_score(y_sc, p_sc), 4),
                "EF1%": round(enrichment_factor(y_sc, p_sc, 0.01), 2),
                "EF5%": round(enrichment_factor(y_sc, p_sc, 0.05), 2),
                "Precision@50": round(precision_at_k(y_sc, p_sc, 50), 4),
                "Precision@100": round(precision_at_k(y_sc, p_sc, 100), 4),
                "OOD_rate": round(ood_rate, 4),
            }
        )

    screen_out = pd.DataFrame(screen_rows)
    screen_out.to_csv(RESULTS_DIR / "imbalanced_screen_results.csv", index=False)
    print("1:50 Imbalanced Screen Results (leak-free):")
    print(screen_out.to_string(index=False))

    # External validation on 18 strictly unseen siderophores using full serialized model
    ext_df = pd.read_csv(DATA_DIR / "external_siderophores.csv")
    ext_preds = predict_smiles_list(ext_df["smiles"].astype(str).tolist(), model_name="XGBoost")
    if "name" in ext_df.columns:
        ext_preds.insert(0, "name", ext_df["name"])
    elif "source_id" in ext_df.columns:
        ext_preds.insert(0, "source_id", ext_df["source_id"])
    ext_preds.to_csv(RESULTS_DIR / "external_validation.csv", index=False)

    n_ext = len(ext_preds)
    n_pos_pred = int((ext_preds["prediction"] == "SIDEROPHORE_LIKE").sum())
    n_unc = int((ext_preds["prediction"] == "UNCERTAIN").sum())
    n_ood = int((ext_preds["prediction"] == "OUT_OF_DOMAIN / ABSTAIN").sum())
    print(
        f"\nExternal Siderophores (n={n_ext}, XGBoost): "
        f"SIDEROPHORE_LIKE={n_pos_pred}, UNCERTAIN={n_unc}, OOD={n_ood}"
    )


if __name__ == "__main__":
    main()
