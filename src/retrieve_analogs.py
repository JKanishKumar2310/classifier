"""Structural analog retrieval (kNN over SIDERITE and MIBiG 4.0) via ECFP4 Tanimoto."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from predict import MODELS_DIR, MORGAN_GEN, PROJECT_DIR, standardize_mol

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
SIDERITE_CSV = PROCESSED_DIR / "siderite_2025_full_matched.csv"
MIBIG_CSV = PROCESSED_DIR / "mibig_hard_benchmark.csv"


def _tanimoto_to_matrix(query_fp: np.ndarray, ref_mat: np.ndarray) -> np.ndarray:
    """Compute ECFP4 Tanimoto similarity between one 1D query FP and a 2D reference matrix."""
    q = query_fp.astype(np.float32)
    r = ref_mat.astype(np.float32)
    inter = r @ q
    union = float(q.sum()) + r.sum(axis=1) - inter
    return np.divide(inter, np.maximum(union, 1.0))


class AnalogRetriever:
    """In-memory kNN retriever over SIDERITE positives and MIBiG 4.0 compounds."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        siderite_csv: Path = SIDERITE_CSV,
        mibig_csv: Path = MIBIG_CSV,
        load_mibig: bool = True,
    ) -> None:
        self.models_dir = models_dir
        self.mibig_csv = mibig_csv

        ref = np.load(models_dir / "train_reference.npz", allow_pickle=True)
        df_sid = pd.read_csv(siderite_csv)
        pos_mask = (df_sid["label"] == 1).to_numpy()
        self.sid_df = df_sid.loc[pos_mask].reset_index(drop=True)

        ref_matches = False
        if len(df_sid) == len(ref["ecfp4"]):
            ref_matches = True
            if "inchikey14" in ref and "inchikey14" in df_sid.columns:
                ref_matches = np.array_equal(
                    df_sid["inchikey14"].astype(str).to_numpy(),
                    ref["inchikey14"].astype(str),
                )
            if ref_matches:
                self.sid_ecfp = ref["ecfp4"][pos_mask]
        elif "labels" in ref and "inchikey14" in ref:
            ref_pos_mask = ref["labels"] == 1
            ref_pos_iks = ref["inchikey14"][ref_pos_mask].astype(str)
            sid_pos_iks = self.sid_df["inchikey14"].astype(str).to_numpy()
            if len(ref_pos_iks) == len(sid_pos_iks) and np.array_equal(sid_pos_iks, ref_pos_iks):
                ref_matches = True
                self.sid_ecfp = ref["ecfp4"][ref_pos_mask]

        # The model can be trained on a different reference set (for example, 2023 data).
        # In that case, compute SIDERITE analog fingerprints directly from the reference CSV.
        if not ref_matches:
            fps = []
            valid_rows = []
            for idx, smi in enumerate(self.sid_df["smiles"].astype(str)):
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    fps.append(MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8))
                    valid_rows.append(idx)
            self.sid_df = self.sid_df.iloc[valid_rows].reset_index(drop=True)
            self.sid_ecfp = np.vstack(fps) if fps else np.empty((0, 2048), dtype=np.uint8)

        self.mibig_df = pd.DataFrame()
        self.mibig_ecfp = np.empty((0, self.sid_ecfp.shape[1]), dtype=np.uint8)
        if load_mibig:
            self._ensure_mibig_loaded()

    def _ensure_mibig_loaded(self) -> None:
        if len(self.mibig_df) > 0 or not self.mibig_csv.exists():
            return
        stat = self.mibig_csv.stat()
        df_mib = pd.read_csv(self.mibig_csv)
        cache_path = self.models_dir / "mibig_reference.npz"
        if cache_path.exists():
            cached = np.load(cache_path, allow_pickle=True)
            cache_valid = (
                "csv_size" in cached
                and "csv_mtime_ns" in cached
                and int(cached["csv_size"]) == stat.st_size
                and int(cached["csv_mtime_ns"]) == stat.st_mtime_ns
                and len(cached["valid_idx"]) <= len(df_mib)
                and len(cached["ecfp4"]) == len(cached["valid_idx"])
            )
            if cache_valid:
                self.mibig_df = df_mib.iloc[cached["valid_idx"]].reset_index(drop=True)
                self.mibig_ecfp = cached["ecfp4"]
                return

        fps = []
        valid_rows = []
        for idx, smi in enumerate(df_mib["smiles"].astype(str)):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                fps.append(MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8))
                valid_rows.append(idx)
        if valid_rows:
            self.mibig_df = df_mib.iloc[valid_rows].reset_index(drop=True)
            self.mibig_ecfp = np.vstack(fps)
            np.savez_compressed(
                cache_path,
                ecfp4=self.mibig_ecfp,
                valid_idx=np.array(valid_rows, dtype=np.int64),
                csv_size=np.int64(stat.st_size),
                csv_mtime_ns=np.int64(stat.st_mtime_ns),
            )

    def query(self, smiles: str, top_k: int = 5, include_mibig: bool = True) -> list[dict]:
        """Return top-k SIDERITE (and optional MIBiG) structural analogs for a SMILES."""
        mol, can_smi = standardize_mol(smiles)
        if mol is None:
            return []
        q_fp = MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)

        results: list[dict] = []
        sid_tcs = _tanimoto_to_matrix(q_fp, self.sid_ecfp)
        top_sid_idx = np.argsort(-sid_tcs)[:top_k]
        for idx in top_sid_idx:
            row = self.sid_df.iloc[int(idx)]
            results.append(
                {
                    "database": "SIDERITE_2025",
                    "id": str(row.get("Siderophore ID", row.get("source_id", ""))),
                    "name": str(row.get("Siderophore name", "")),
                    "tanimoto": round(float(sid_tcs[int(idx)]), 4),
                    "ligand_type": str(row.get("Ligand Type", "")),
                    "biosynthetic_type": str(row.get("Biosynthetic Type", "")),
                    "taxonomy_or_activities": str(row.get("Phylum", "")),
                    "inchikey14": str(row.get("inchikey14", "")),
                    "query_standardized_smiles": can_smi,
                }
            )

        if include_mibig:
            self._ensure_mibig_loaded()
        if include_mibig and len(self.mibig_df) > 0:
            mib_tcs = _tanimoto_to_matrix(q_fp, self.mibig_ecfp)
            top_mib_idx = np.argsort(-mib_tcs)[:top_k]
            for idx in top_mib_idx:
                row = self.mibig_df.iloc[int(idx)]
                results.append(
                    {
                        "database": "MIBiG_4.0",
                        "id": str(row.get("bgc_id", "")),
                        "name": str(row.get("compound_name", "")),
                        "tanimoto": round(float(mib_tcs[int(idx)]), 4),
                        "ligand_type": "siderophore" if int(row.get("label", 0)) == 1 else "non_siderophore",
                        "biosynthetic_type": str(row.get("npb_split", "")),
                        "taxonomy_or_activities": str(row.get("activities", "")),
                        "inchikey14": str(row.get("inchikey14", "")),
                        "query_standardized_smiles": can_smi,
                    }
                )

        results.sort(key=lambda r: r["tanimoto"], reverse=True)
        return results[:top_k] if not include_mibig else results


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve top-k SIDERITE and MIBiG structural analogs.")
    parser.add_argument("--smiles", type=str, required=True, help="Query SMILES string.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of neighbors per database.")
    parser.add_argument("--siderite-only", action="store_true", help="Query only SIDERITE positives.")
    args = parser.parse_args()

    retriever = AnalogRetriever(load_mibig=not args.siderite_only)
    hits = retriever.query(args.smiles, top_k=args.top_k, include_mibig=not args.siderite_only)
    if not hits:
        print("Invalid or unparseable SMILES.")
        return
    df = pd.DataFrame(hits).drop(columns=["query_standardized_smiles"])
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
