"""Y-randomization (label shuffling) sanity check on siderite_vs_coconut_matched.csv."""

from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RDLogger.DisableLog("rdApp.*")

DATA_PATH = Path("./data/processed/siderite_vs_coconut_matched.csv")
RESULTS_PATH = Path("./results/y_randomization.csv")
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def featurize(smiles_list: list[str]) -> tuple[np.ndarray, list, np.ndarray]:
    ecfp_list, maccs_list, bvs, murcko = [], [], [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            ecfp_list.append(np.zeros(2048, dtype=np.uint8))
            maccs_list.append(np.zeros(167, dtype=np.uint8))
            bvs.append(None)
            murcko.append(smi)
            continue
        bvs.append(MORGAN_GEN.GetFingerprint(mol))
        ecfp_list.append(MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8))
        maccs_list.append(np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8))
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        murcko.append(scaf if scaf else f"ACYCLIC_{smi}")
    X = np.hstack([np.vstack(ecfp_list), np.vstack(maccs_list)]).astype(np.float32)
    return X, bvs, np.array(murcko)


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


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X, bvs, murcko_groups = featurize(df["smiles"].astype(str).tolist())
    y_true = df["label"].to_numpy(dtype=int)
    butina_grp = butina_groups(bvs, cutoff=0.4)

    splits_dict = {
        "Murcko": list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y_true, murcko_groups)),
        "Butina_Tc0.6": list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y_true, butina_grp)),
    }

    rng = np.random.default_rng(42)
    n_iter = 20
    rows = []

    for split_name, splits in splits_dict.items():
        for model_name in ["LogisticRegression", "XGBoost"]:
            aurocs, praucs, mccs = [], [], []
            for _ in range(n_iter):
                y_shuf = rng.permutation(y_true)
                oof_prob = np.zeros(len(y_shuf), dtype=np.float32)
                for tr_idx, te_idx in splits:
                    if model_name == "LogisticRegression":
                        scaler = StandardScaler()
                        X_tr = scaler.fit_transform(X[tr_idx])
                        X_te = scaler.transform(X[te_idx])
                        clf = LogisticRegression(max_iter=1000, C=0.5, random_state=42)
                    else:
                        X_tr, X_te = X[tr_idx], X[te_idx]
                        clf = XGBClassifier(
                            n_estimators=150,
                            max_depth=5,
                            learning_rate=0.05,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_lambda=2.0,
                            eval_metric="logloss",
                            random_state=42,
                            n_jobs=4,
                        )
                    clf.fit(X_tr, y_shuf[tr_idx])
                    oof_prob[te_idx] = clf.predict_proba(X_te)[:, 1]
                oof_pred = (oof_prob >= 0.5).astype(int)
                aurocs.append(roc_auc_score(y_shuf, oof_prob))
                praucs.append(average_precision_score(y_shuf, oof_prob))
                mccs.append(matthews_corrcoef(y_shuf, oof_pred))

            rows.append({
                "split": split_name,
                "model": model_name,
                "n_iter": n_iter,
                "AUROC_mean": round(float(np.mean(aurocs)), 4),
                "AUROC_std": round(float(np.std(aurocs)), 4),
                "PRAUC_mean": round(float(np.mean(praucs)), 4),
                "PRAUC_std": round(float(np.std(praucs)), 4),
                "MCC_mean": round(float(np.mean(mccs)), 4),
                "MCC_std": round(float(np.std(mccs)), 4),
            })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_PATH, index=False)
    print("Y-Randomization Results:")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
