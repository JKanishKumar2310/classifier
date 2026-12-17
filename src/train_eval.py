import os
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    f1_score,
    brier_score_loss,
)

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"
os.makedirs(os.path.join(RESULTS_DIR, "benchmarks"), exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, "figures"), exist_ok=True)
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def get_butina_clusters(smiles_list: list[str], dist_thresh: float = 0.4) -> np.ndarray:
    """Cluster molecules by Butina Tanimoto distance <= dist_thresh (Tc >= 1 - dist_thresh)."""
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            fps.append(DataStructs.ExplicitBitVect(2048))
        else:
            fps.append(MORGAN_GEN.GetFingerprint(mol))
    n = len(fps)
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend([1.0 - s for s in sims])
    clusters = Butina.ClusterData(dists, n, dist_thresh, isDistData=True)
    cluster_ids = np.empty(n, dtype=int)
    for cid, members in enumerate(clusters):
        for idx in members:
            cluster_ids[idx] = cid
    return cluster_ids


def get_scaffolds(smiles_list: list[str]) -> np.ndarray:
    """Return Bemis-Murcko scaffolds (giving acyclic molecules unique labels)."""
    scafs = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            scafs.append(str(smi))
            continue
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        scafs.append(scaf if scaf else f"ACYCLIC_{smi}")
    return np.array(scafs)


def featurize(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ecfp_list, maccs_list, desc_list = [], [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Unparseable SMILES encountered: {smi}")
        ecfp_list.append(MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.float32))
        maccs_list.append(np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32))
        desc = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.RingCount(mol),
            Descriptors.NumAromaticRings(mol),
            Descriptors.FractionCSP3(mol),
            Descriptors.HeavyAtomCount(mol),
        ]
        desc_list.append(np.array(desc, dtype=np.float32))
    return np.vstack(ecfp_list), np.vstack(maccs_list), np.vstack(desc_list)


def get_models():
    xgb_base = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=0.5, random_state=42)),
        ]),
        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, probability=False, random_state=42)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "XGBoost": xgb_base,
        "XGBoost_Calibrated": CalibratedClassifierCV(xgb_base, method="sigmoid", cv=3),
    }


def evaluate_dataset(name: str, csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    smiles = df["smiles"].astype(str).tolist()
    y = df["label"].astype(int).values

    splits = {
        "Butina_Tc0.6": get_butina_clusters(smiles, dist_thresh=0.4),
        "Murcko_Scaffold": get_scaffolds(smiles),
    }

    ecfp, maccs, desc = featurize(smiles)
    feature_sets = {
        "ECFP4+MACCS": np.hstack([ecfp, maccs]),
        "ECFP4+MACCS+RDKit2D": np.hstack([ecfp, maccs, desc]),
    }

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for split_name, groups in splits.items():
        for feat_name, X in feature_sets.items():
            for model_name, model_proto in get_models().items():
                aurocs, praucs, mccs, f1s, briers = [], [], [], [], []
                for train_idx, test_idx in cv.split(X, y, groups):
                    X_tr, X_te = X[train_idx], X[test_idx]
                    y_tr, y_te = y[train_idx], y[test_idx]

                    clf = clone(model_proto)
                    clf.fit(X_tr, y_tr)
                    if hasattr(clf, "predict_proba"):
                        probs = clf.predict_proba(X_te)[:, 1]
                    else:
                        scores = clf.decision_function(X_te)
                        probs = 1.0 / (1.0 + np.exp(-scores))
                    preds = (probs >= 0.5).astype(int)

                    aurocs.append(roc_auc_score(y_te, probs))
                    praucs.append(average_precision_score(y_te, probs))
                    mccs.append(matthews_corrcoef(y_te, preds))
                    f1s.append(f1_score(y_te, preds))
                    briers.append(brier_score_loss(y_te, probs))

                rows.append({
                    "Dataset": name,
                    "Split": split_name,
                    "Features": feat_name,
                    "Model": model_name,
                    "AUROC_mean": np.mean(aurocs),
                    "AUROC_std": np.std(aurocs),
                    "PRAUC_mean": np.mean(praucs),
                    "PRAUC_std": np.std(praucs),
                    "MCC_mean": np.mean(mccs),
                    "F1_mean": np.mean(f1s),
                    "Brier_mean": np.mean(briers),
                })
    return pd.DataFrame(rows)


def main():
    df_rand = evaluate_dataset(
        "Random_1:1", os.path.join(DATA_DIR, "siderite_vs_coconut_random.csv")
    )
    df_match = evaluate_dataset(
        "PropertyMatched_1:1", os.path.join(DATA_DIR, "siderite_vs_coconut_matched.csv")
    )
    results = pd.concat([df_rand, df_match], ignore_index=True)
    out_csv = os.path.join(RESULTS_DIR, "benchmarks", "benchmark_results.csv")
    results.to_csv(out_csv, index=False)
    print(results.to_string(index=False))

    plt.figure(figsize=(12, 5))
    sub = results[
        (results["Features"] == "ECFP4+MACCS") & (results["Split"] == "Butina_Tc0.6")
    ]
    sns.barplot(data=sub, x="Model", y="AUROC_mean", hue="Dataset")
    plt.ylim(0.85, 1.01)
    plt.title("5-Fold Butina Cluster (Tc >= 0.6) CV: AUROC (ECFP4+MACCS)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "figures", "auroc_comparison.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
