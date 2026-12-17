"""CLI and importable predictor for siderophore-likeness with OOD & motif guardrails."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

METAL_DISCONNECTOR = rdMolStandardize.MetalDisconnector()
LARGEST_FRAG = rdMolStandardize.LargestFragmentChooser()
UNCHARGER = rdMolStandardize.Uncharger()
TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
TAUT_ENUM.SetMaxTautomers(50)
TAUT_ENUM.SetMaxTransforms(50)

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
CHELATION_PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in CHELATION_SMARTS.items()}

# Query-atom positions that coordinate Fe(III), per motif SMARTS above.
MOTIF_DONOR_ATOMS = {
    "hydroxamate": [1, 3],
    "catecholate": [1, 3],
    "alpha_hydroxycarboxylate": [1, 4],
    "alpha_aminocarboxylate": [0, 4],
    "phenolate_heterocycle": [0, 8],
    "hydroxypyridinone": [0, 7],
    "2_nitrosophenol": [1, 3],
    "diazeniumdiolate": [1, 3],
    # alpha_hydroxyimidazole uses generic [n,c] ring atoms; ring N donor is resolved per match below.
    "alpha_hydroxyimidazole": [1],
}
CARBOXYLATE_SMARTS = Chem.MolFromSmarts("[CX3](=[OX1])[OX2H1,OX1-]")
FREE_OXYGEN_SMARTS = Chem.MolFromSmarts("[OX2H1,OX1-]")

CHELATION_2D_FEATURE_NAMES = (
    ["donor_atoms", "total_motif_hits"]
    + [f"motif_count_{name}" for name in CHELATION_SMARTS]
    + ["MW", "cLogP", "TPSA", "HBD", "HBA", "RotBonds", "AromaticRings"]
)


def chelating_donor_atoms(mol: Chem.Mol) -> tuple[int, dict]:
    """Estimate Fe(III) denticity as a count of unique donor atoms.

    Each coordinating atom is counted once, even when several motif SMARTS
    match the same group (a catechol also matches two phenolates; an
    alpha-hydroxy acid also matches a carboxylate).
    """
    donors: set[int] = set()
    counts: dict[str, int] = {}
    for name, pat in CHELATION_PATTERNS.items():
        if pat is None:
            continue
        matches = mol.GetSubstructMatches(pat)
        if not matches:
            continue
        counts[name] = len(matches)
        for match in matches:
            for pos in MOTIF_DONOR_ATOMS.get(name, []):
                if pos < len(match):
                    donors.add(match[pos])
            if name == "alpha_hydroxyimidazole":
                ring_ns = [
                    idx
                    for idx in match[3:]
                    if idx < mol.GetNumAtoms() and mol.GetAtomWithIdx(idx).GetAtomicNum() == 7
                ]
                if ring_ns:
                    unprot_ns = [idx for idx in ring_ns if mol.GetAtomWithIdx(idx).GetTotalNumHs() == 0]
                    donors.add(unprot_ns[0] if unprot_ns else ring_ns[0])
    extra_carboxylate = 0
    for match in mol.GetSubstructMatches(CARBOXYLATE_SMARTS):
        # Atom index 2 is the carboxylate [OX2H1,OX1-] donor oxygen (not carbonyl C/O).
        if match[2] not in donors:
            donors.add(match[2])
            extra_carboxylate += 1
    if extra_carboxylate:
        counts["free_carboxylate"] = extra_carboxylate
    extra_phenolate = 0
    for match in mol.GetSubstructMatches(FREE_OXYGEN_SMARTS):
        atom = mol.GetAtomWithIdx(match[0])
        if any(nbr.GetIsAromatic() for nbr in atom.GetNeighbors()) and match[0] not in donors:
            donors.add(match[0])
            extra_phenolate += 1
    if extra_phenolate:
        counts["free_phenolate"] = extra_phenolate
    return len(donors), counts


def compute_chelation_2d_features(mol: Chem.Mol) -> np.ndarray:
    """Return fixed-order chelation, motif-count, and 2D physicochemical features."""
    donor_atoms, counts = chelating_donor_atoms(mol)
    motif_counts = [float(counts.get(name, 0)) for name in CHELATION_SMARTS]
    total_motif_hits = float(sum(motif_counts))
    phys = [
        float(Descriptors.MolWt(mol)),
        float(Descriptors.MolLogP(mol)),
        float(rdMolDescriptors.CalcTPSA(mol)),
        float(Lipinski.NumHDonors(mol)),
        float(Lipinski.NumHAcceptors(mol)),
        float(Lipinski.NumRotatableBonds(mol)),
        float(Lipinski.NumAromaticRings(mol)),
    ]
    return np.array([float(donor_atoms), total_motif_hits, *motif_counts, *phys], dtype=np.float32)


def standardize_mol(smiles: str) -> tuple[Chem.Mol | None, str]:
    """Deterministically standardize a SMILES string."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None, ""
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None, ""
    try:
        mol = METAL_DISCONNECTOR.Disconnect(mol)
        mol = LARGEST_FRAG.choose(mol)
        mol = UNCHARGER.uncharge(mol)
        mol = TAUT_ENUM.Canonicalize(mol)
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=False)
        recheck = Chem.MolFromSmiles(can_smi)
        if recheck is None:
            return None, ""
        return recheck, can_smi
    except (Chem.MolSanitizeException, ValueError, RuntimeError, TypeError):
        return None, ""


def detect_chelating_motifs(mol: Chem.Mol) -> list[str]:
    """Return list of matched siderophore chelating motif names."""
    return [name for name, pat in CHELATION_PATTERNS.items() if pat and mol.HasSubstructMatch(pat)]


def max_tanimoto_batch(query_ecfp: np.ndarray, ref_ecfp: np.ndarray) -> np.ndarray:
    """Compute max ECFP4 Tanimoto similarity of each query row to reference set."""
    q = query_ecfp.astype(np.float32)
    r = ref_ecfp.astype(np.float32)
    inter = q @ r.T
    q_sum = q.sum(axis=1, keepdims=True)
    r_sum = r.sum(axis=1, keepdims=True).T
    union = q_sum + r_sum - inter
    tc = np.divide(inter, np.maximum(union, 1.0))
    return tc.max(axis=1)


def predict_smiles_list(
    smiles_list: list[str],
    model_name: str | None = None,
    models_dir: Path = MODELS_DIR,
    top_k: int = 0,
) -> pd.DataFrame:
    """Predict siderophore-likeness with OOD, abstention, and motif checks."""
    bundle = joblib.load(models_dir / "siderophore_models.joblib")
    ref_data = np.load(models_dir / "train_reference.npz")
    ref_ecfp = ref_data["ecfp4"]
    if "labels" in ref_data:
        pos_mask = ref_data["labels"] == 1
        if np.any(pos_mask):
            ref_ecfp = ref_ecfp[pos_mask]

    if model_name is None:
        model_name = bundle.get("default_model", "XGBoost")
    if model_name not in bundle["models"]:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(bundle['models'].keys())}")
    clf = bundle["models"][model_name]
    scaler = bundle["scaler"]
    feature_type = bundle.get("feature_type", "ECFP4+MACCS")
    use_chelation_2d = feature_type == "ECFP4+MACCS+Chelation2D"

    records = []
    valid_indices = []
    ecfp_rows = []
    maccs_rows = []
    chelation_rows = []

    for idx, raw_smi in enumerate(smiles_list):
        mol, can_smi = standardize_mol(raw_smi)
        if mol is None:
            records.append(
                {
                    "input_smiles": raw_smi,
                    "standardized_smiles": "",
                    "prob_siderophore": np.nan,
                    "max_tanimoto": 0.0,
                    "prediction": "INVALID_SMILES",
                    "detected_motifs": "",
                    "donor_atoms": 0,
                    "caveat": "Invalid or unparseable SMILES",
                }
            )
            continue

        fp = MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
        maccs = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)
        motifs = detect_chelating_motifs(mol)
        donor_count, _ = chelating_donor_atoms(mol)

        valid_indices.append(idx)
        ecfp_rows.append(fp)
        maccs_rows.append(maccs)
        if use_chelation_2d:
            chelation_rows.append(compute_chelation_2d_features(mol))
        records.append(
            {
                "input_smiles": raw_smi,
                "standardized_smiles": can_smi,
                "prob_siderophore": 0.0,
                "max_tanimoto": 0.0,
                "prediction": "",
                "detected_motifs": ";".join(motifs),
                "donor_atoms": int(donor_count),
                "caveat": "" if motifs else "No canonical chelating motif detected",
            }
        )

    if valid_indices:
        ecfp_mat = np.vstack(ecfp_rows)
        maccs_mat = np.vstack(maccs_rows)
        blocks = [ecfp_mat, maccs_mat]
        if use_chelation_2d:
            blocks.append(np.vstack(chelation_rows))
        X = np.hstack(blocks).astype(np.float32)
        if model_name == "LogisticRegression":
            X = scaler.transform(X)

        probs = clf.predict_proba(X)[:, 1]
        max_tcs = max_tanimoto_batch(ecfp_mat, ref_ecfp)

        for pos, rec_idx in enumerate(valid_indices):
            p = float(probs[pos])
            tc = float(max_tcs[pos])
            records[rec_idx]["prob_siderophore"] = round(p, 4)
            records[rec_idx]["max_tanimoto"] = round(tc, 4)

            if tc < 0.35:
                records[rec_idx]["prediction"] = "OUT_OF_DOMAIN / ABSTAIN"
            elif 0.35 <= p <= 0.65:
                records[rec_idx]["prediction"] = "UNCERTAIN"
            elif p > 0.65:
                records[rec_idx]["prediction"] = "SIDEROPHORE_LIKE"
            else:
                records[rec_idx]["prediction"] = "NON_SIDEROPHORE"

    if top_k > 0:
        from retrieve_analogs import AnalogRetriever

        retriever = AnalogRetriever(models_dir=models_dir, load_mibig=False)
        for rec in records:
            can_smi = rec["standardized_smiles"]
            if not can_smi:
                rec["nearest_siderophore"] = ""
                rec["nearest_siderophore_tc"] = 0.0
                rec["nearest_ligand_type"] = ""
                rec["top_k_analogs"] = ""
                continue
            sid_hits = retriever.query(can_smi, top_k=top_k, include_mibig=False)
            if sid_hits:
                rec["nearest_siderophore"] = sid_hits[0]["name"]
                rec["nearest_siderophore_tc"] = sid_hits[0]["tanimoto"]
                rec["nearest_ligand_type"] = sid_hits[0]["ligand_type"]
                rec["top_k_analogs"] = "; ".join(
                    f"{h['name']} ({h['ligand_type']}, Tc={h['tanimoto']:.3f})" for h in sid_hits
                )
            else:
                rec["nearest_siderophore"] = ""
                rec["nearest_siderophore_tc"] = 0.0
                rec["nearest_ligand_type"] = ""
                rec["top_k_analogs"] = ""

    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict siderophore-likeness from SMILES.")
    parser.add_argument("--smiles", type=str, help="Single SMILES string to predict.")
    parser.add_argument("--input-csv", type=str, help="Input CSV file with SMILES column.")
    parser.add_argument("--smiles-col", type=str, default="smiles", help="SMILES column name.")
    parser.add_argument("--output-csv", type=str, help="Output CSV path.")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["XGBoost_Calibrated", "XGBoost", "RandomForest", "LogisticRegression"],
        help="Model to use for prediction (defaults to bundle default_model).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory containing siderophore_models.joblib and train_reference.npz.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Optional number of nearest SIDERITE structural analogs to retrieve per query.",
    )
    args = parser.parse_args()

    if args.smiles:
        df_out = predict_smiles_list(
            [args.smiles], model_name=args.model, models_dir=args.models_dir, top_k=args.top_k
        )
        print(df_out.to_string(index=False))
        if args.output_csv:
            df_out.to_csv(args.output_csv, index=False)
    elif args.input_csv:
        df_in = pd.read_csv(args.input_csv)
        if args.smiles_col not in df_in.columns:
            raise ValueError(f"Column '{args.smiles_col}' not found in {args.input_csv}")
        df_out = predict_smiles_list(
            df_in[args.smiles_col].astype(str).tolist(),
            model_name=args.model,
            models_dir=args.models_dir,
            top_k=args.top_k,
        )
        if args.output_csv:
            df_out.to_csv(args.output_csv, index=False)
            print(f"Saved {len(df_out)} predictions to {args.output_csv}")
        else:
            print(df_out.head(20).to_string(index=False))
    else:
        parser.error("Provide either --smiles or --input-csv.")


if __name__ == "__main__":
    main()
