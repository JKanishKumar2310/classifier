"""Screen the full COCONUT_r.txt library (~406k compounds) using 16-core multiprocessing."""

import json
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(__file__).resolve().parent.parent
COCONUT_PATH = PROJECT_DIR / "data/COCONUT_r.txt"
MODELS_PATH = PROJECT_DIR / "models/siderophore_models.joblib"
REF_PATH = PROJECT_DIR / "models/train_reference.npz"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHELATION_SMARTS = {
    "hydroxamate": "[CX3](=[OX1])[NX3][OX2H1,OX1-]",
    "catecholate": "c1([OX2H1,OX1-])c([OX2H1,OX1-])cccc1",
    "alpha_hydroxycarboxylate": "[CX4]([OX2H1])[CX3](=[OX1])[OX2H1,OX1-]",
    "phenolate_heterocycle": "[OX2H1]c1ccccc1[c,C]2=[NX2][CX4,c][CX4,c][OX2,SX2,o,s]2",
    "hydroxypyridinone": "O=c1[nH,n]cccc1[OX2H1]",
    "diazeniumdiolate": "[#7]([OX2H1,OX1-])[#7]=[OX1]",
    "2_nitrosophenol": "c1([OX2H1,OX1-])c([NX2]=[OX1])cccc1",
    "alpha_hydroxyimidazole": "[CX4]([OX2H1])c1[n,c][n,c][n,c][n,c]1",
    "alpha_aminocarboxylate": "[NX3,NX4+;!$(NC=O)][CX4][CX3](=[OX1])[OX2H1,OX1-]",
}
_PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in CHELATION_SMARTS.items()}
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _featurize_chunk(lines: list[tuple[int, str]]):
    valid_meta = []
    ecfp_rows = []
    maccs_rows = []
    for idx, smi in lines:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        motifs = [name for name, pat in _PATTERNS.items() if pat and mol.HasSubstructMatch(pat)]
        ecfp_rows.append(_MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8))
        maccs_rows.append(np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8))
        valid_meta.append((idx, smi, ";".join(motifs)))
    if not valid_meta:
        return valid_meta, np.empty((0, 2048), dtype=np.uint8), np.empty((0, 167), dtype=np.uint8)
    return valid_meta, np.vstack(ecfp_rows), np.vstack(maccs_rows)


def main() -> None:
    t0 = time.time()
    bundle = joblib.load(MODELS_PATH)
    ref = np.load(REF_PATH, allow_pickle=False)
    ref_ecfp = ref["ecfp4"].astype(np.float32)
    ref_sums = ref_ecfp.sum(axis=1)

    xgb = bundle["models"]["XGBoost"]
    lr = bundle["models"]["LogisticRegression"]
    scaler = bundle["scaler"]

    with open(COCONUT_PATH) as f:
        all_lines = [(i, line.strip().split()[0]) for i, line in enumerate(f) if line.strip()]

    n_workers = min(16, cpu_count())
    batch_size = 25000
    n_parsed = 0
    n_xgb_50 = 0
    n_xgb_85_indomain = 0
    n_with_motifs = 0
    top_candidates = []

    with Pool(processes=n_workers) as pool:
        for start in range(0, len(all_lines), batch_size):
            batch = all_lines[start : start + batch_size]
            sub_size = max(1, len(batch) // n_workers)
            chunks = [batch[i : i + sub_size] for i in range(0, len(batch), sub_size)]
            results = pool.map(_featurize_chunk, chunks)

            meta_all = []
            ecfp_all = []
            maccs_all = []
            for meta, e, m in results:
                if len(meta) > 0:
                    meta_all.extend(meta)
                    ecfp_all.append(e)
                    maccs_all.append(m)
            if not meta_all:
                continue

            ecfp = np.vstack(ecfp_all)
            maccs = np.vstack(maccs_all)
            X = np.hstack([ecfp, maccs]).astype(np.float32)
            xgb_probs = xgb.predict_proba(X)[:, 1]
            lr_probs = lr.predict_proba(scaler.transform(X))[:, 1]

            n_parsed += len(meta_all)
            n_xgb_50 += int((xgb_probs >= 0.5).sum())

            # Compute exact max_tanimoto only for candidates with xgb_prob >= 0.5 or motifs (huge speedup, identical result for hits)
            cand_mask = (xgb_probs >= 0.5) | np.array([bool(m[2]) for m in meta_all])
            cand_indices = np.where(cand_mask)[0]
            if len(cand_indices) > 0:
                q_ecfp = ecfp[cand_indices].astype(np.float32)
                inter = q_ecfp @ ref_ecfp.T
                q_sums = q_ecfp.sum(axis=1, keepdims=True)
                denom = q_sums + ref_sums[None, :] - inter
                max_tcs = np.where(denom > 0, inter / denom, 0.0).max(axis=1)

                for local_i, max_tc in zip(cand_indices, max_tcs):
                    idx, smi, motifs = meta_all[local_i]
                    if motifs:
                        n_with_motifs += 1
                    xp = float(xgb_probs[local_i])
                    lp = float(lr_probs[local_i])
                    if xp >= 0.85 and max_tc >= 0.35 and motifs:
                        n_xgb_85_indomain += 1
                    if xp >= 0.80 and max_tc >= 0.35:
                        top_candidates.append({
                            "coconut_line_idx": idx,
                            "smiles": smi,
                            "xgb_prob": round(xp, 4),
                            "lr_prob": round(lp, 4),
                            "max_tanimoto": round(float(max_tc), 4),
                            "detected_motifs": motifs,
                        })

    cand_df = pd.DataFrame(top_candidates)
    if len(cand_df) > 0:
        cand_df = cand_df.sort_values(["xgb_prob", "max_tanimoto"], ascending=False).reset_index(drop=True)
    cand_df.to_csv(RESULTS_DIR / "coconut_top_candidates.csv", index=False)

    summary = {
        "total_coconut_lines": len(all_lines),
        "valid_parsed": n_parsed,
        "xgb_prob_ge_0.5": n_xgb_50,
        "compounds_with_chelating_motifs_or_hit": n_with_motifs,
        "in_domain_hits_xgb_ge_0.80_tc_ge_0.35": len(cand_df),
        "high_conf_hits_xgb_ge_0.85_tc_ge_0.35_with_motifs": n_xgb_85_indomain,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(RESULTS_DIR / "coconut_screen_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Full COCONUT screen complete:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
