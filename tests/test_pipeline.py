"""Automated unit tests for SIDERITE SMILES ML pipeline & OOD guardrails."""

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from predict import (
    MODELS_DIR,
    chelating_donor_atoms,
    detect_chelating_motifs,
    predict_smiles_list,
    standardize_mol,
)


class TestSiderophorePipeline(unittest.TestCase):
    def test_processed_datasets_clean_and_disjoint(self):
        for fname in ["siderite_vs_coconut_random.csv", "siderite_vs_coconut_matched.csv"]:
            df = pd.read_csv(PROJECT_DIR / "data/processed" / fname)
            self.assertEqual(len(df), 1250)
            self.assertEqual(df["inchikey14"].nunique(), 1250)
            self.assertTrue(all(Chem.MolFromSmiles(s) is not None for s in df["smiles"]))
            pos_iks = set(df[df["label"] == 1]["inchikey14"])
            neg_iks = set(df[df["label"] == 0]["inchikey14"])
            self.assertTrue(pos_iks.isdisjoint(neg_iks))

    def test_standardization_strips_metal_and_salts(self):
        mol, canon = standardize_mol("CC(=O)N(O)CCC.[Na+].[Cl-]")
        self.assertIsNotNone(mol)
        self.assertNotIn("Na", canon)
        self.assertNotIn("Cl", canon)
        self.assertEqual(len(Chem.MolToInchiKey(mol)[:14]), 14)

    def test_known_siderophore_and_ood_abstention(self):
        # Enterobactin (catecholate), Deferoxamine B (hydroxamate), Caffeine (OOD non-siderophore), invalid
        smiles = [
            "O=C(NCC1COC(=O)C(NC(=O)c2cccc(O)c2O)C(=O)OCC(NC(=O)c2cccc(O)c2O)C(=O)OCC1NC(=O)c1cccc(O)c1O)c1cccc(O)c1O",
            "CC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCN",
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "NOT_A_VALID_SMILES",
        ]
        out = predict_smiles_list(smiles, model_name="XGBoost")
        self.assertEqual(out.loc[0, "prediction"], "SIDEROPHORE_LIKE")
        self.assertIn("catecholate", out.loc[0, "detected_motifs"])
        self.assertEqual(out.loc[1, "prediction"], "SIDEROPHORE_LIKE")
        self.assertIn("hydroxamate", out.loc[1, "detected_motifs"])
        self.assertEqual(out.loc[2, "prediction"], "OUT_OF_DOMAIN / ABSTAIN")
        self.assertEqual(out.loc[3, "prediction"], "INVALID_SMILES")

    def test_smarts_motif_detector(self):
        mol = Chem.MolFromSmiles("CC(=O)N(O)C")
        self.assertIn("hydroxamate", detect_chelating_motifs(mol))
        # Diazeniumdiolate (Gladiobactin-like)
        mol_diaz = Chem.MolFromSmiles("CC(=O)N(O)N=O")
        self.assertIn("diazeniumdiolate", detect_chelating_motifs(mol_diaz))
        # 2-Nitrosophenol (Ferroverdin B-like)
        mol_nitroso = Chem.MolFromSmiles("Oc1ccccc1N=O")
        self.assertIn("2_nitrosophenol", detect_chelating_motifs(mol_nitroso))

    def test_portable_paths_and_calibrated_default(self):
        self.assertEqual(MODELS_DIR, PROJECT_DIR / "models")
        out = predict_smiles_list([
            "O=C(NCC1COC(=O)C(NC(=O)c2cccc(O)c2O)C(=O)OCC(NC(=O)c2cccc(O)c2O)C(=O)OCC1NC(=O)c1cccc(O)c1O)c1cccc(O)c1O"
        ])
        self.assertEqual(out.loc[0, "prediction"], "SIDEROPHORE_LIKE")

    def test_analog_retrieval(self):
        from retrieve_analogs import AnalogRetriever

        enterobactin = "O=C(NC1COC(=O)C(NC(=O)c2cccc(O)c2O)COC(=O)C(NC(=O)c2cccc(O)c2O)COC1=O)c1cccc(O)c1O"
        out = predict_smiles_list([enterobactin], top_k=3)
        self.assertIn("nearest_siderophore", out.columns)
        self.assertGreaterEqual(out.loc[0, "nearest_siderophore_tc"], 0.9)

        retriever = AnalogRetriever()
        analogs = retriever.query(enterobactin, top_k=3, include_mibig=True)
        self.assertTrue(any(a["database"] == "SIDERITE_2025" for a in analogs))
        self.assertTrue(any(a["database"] == "MIBiG_4.0" for a in analogs))

    def test_chelating_donor_atoms(self):
        cases = [
            # Enterobactin: 3 catecholates -> 6 donor atoms
            ("O=C(NC1COC(=O)C(NC(=O)c2cccc(O)c2O)COC(=O)C(NC(=O)c2cccc(O)c2O)COC1=O)c1cccc(O)c1O", 6),
            # Deferoxamine B: 3 hydroxamates -> 6 donor atoms
            ("CC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCN", 6),
            # Citric acid: alpha-hydroxycarboxylate (2) + 2 free carboxylates (2) -> 4
            ("O=C(O)CC(O)(CC(=O)O)C(=O)O", 4),
            # Salicylic acid: phenolate + carboxylate -> 2
            ("O=C(O)c1ccccc1O", 2),
            # 2-nitrosophenol -> 2
            ("Oc1ccccc1N=O", 2),
            # 1-hydroxypyridin-2-one -> 1
            ("O=c1ccccn1O", 1),
            # Glycine (alpha-aminocarboxylate) -> 2
            ("NCC(=O)O", 2),
        ]
        for smi, expected in cases:
            mol = Chem.MolFromSmiles(smi)
            self.assertIsNotNone(mol)
            n_donors, _ = chelating_donor_atoms(mol)
            self.assertEqual(n_donors, expected, msg=f"Failed for {smi}")

    def test_xgboost_default_and_positive_only_max_tanimoto(self):
        enterobactin = "O=C(NC1COC(=O)C(NC(=O)c2cccc(O)c2O)COC(=O)C(NC(=O)c2cccc(O)c2O)COC1=O)c1cccc(O)c1O"
        caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
        out_default = predict_smiles_list([enterobactin, caffeine])
        out_xgb = predict_smiles_list([enterobactin, caffeine], model_name="XGBoost")
        self.assertIn("donor_atoms", out_default.columns)
        self.assertEqual(out_default.loc[0, "donor_atoms"], 6)
        self.assertAlmostEqual(
            float(out_default.loc[0, "prob_siderophore"]),
            float(out_xgb.loc[0, "prob_siderophore"]),
            places=6,
        )
        # Positive-only max_tanimoto: caffeine should be OOD (< 0.35)
        self.assertLess(float(out_default.loc[1, "max_tanimoto"]), 0.35)

    def test_train_cli_end_to_end(self):
        from train import train_pipeline

        pos_smiles = [
            "CC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCNC(=O)CCC(=O)N(O)CCCCCN",  # deferoxamine B
            "O=C(NC1COC(=O)C(NC(=O)c2cccc(O)c2O)COC(=O)C(NC(=O)c2cccc(O)c2O)COC1=O)c1cccc(O)c1O",  # enterobactin
            "O=C(O)CC(O)(CC(=O)O)C(=O)O",  # citric acid
            "COc1ccc(O)c(N=O)c1",  # 2-nitrosophenol ligand
            "O=c1[nH]cccc1O",  # hydroxypyridinone
            "CC(=O)N(O)N=O",  # diazeniumdiolate
            "CN1CC(C2=NC(c3ccccc3O)CS2)SC1C(=O)O",  # pyochelin
            "CC(=O)N(O)CCCCC(NC(=O)CC(O)(CC(=O)NC(CCCCN(O)C(C)=O)C(=O)O)C(=O)O)C(=O)O",  # aerobactin
        ]
        neg_smiles = [
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # ibuprofen
            "CC(=O)Nc1ccc(O)cc1",  # acetaminophen
            "OCC1OC(O)C(O)C(O)C1O",  # glucose
            "c1ccc2ccccc2c1",  # naphthalene
            "CC1=CC(=O)CC(C)(C)C1",  # isophorone
            "COc1cc(C=O)ccc1O",  # vanillin
            "Cc1ccc2[nH]ccc2c1",  # 5-methylindole
            "CCCCCCCCCCCC(=O)O",  # lauric acid
        ]
        caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            pos_csv = tmp_path / "pos.csv"
            neg_csv = tmp_path / "neg.csv"
            out_dir = tmp_path / "models"
            pd.DataFrame({"smiles": pos_smiles}).to_csv(pos_csv, index=False)
            pd.DataFrame({"smiles": neg_smiles}).to_csv(neg_csv, index=False)

            model_path, ref_path, cv_df = train_pipeline(
                pos_csv=pos_csv,
                neg_csv=neg_csv,
                output_dir=out_dir,
                skip_cv=False,
            )
            self.assertTrue(model_path.exists())
            self.assertTrue(ref_path.exists())
            self.assertIsNotNone(cv_df)
            self.assertFalse(cv_df.empty)
            self.assertIn("XGBoost", set(cv_df["model"]))

            preds = predict_smiles_list(
                [pos_smiles[0], neg_smiles[0], caffeine],
                models_dir=out_dir,
            )
            self.assertEqual(len(preds), 3)
            self.assertIn("donor_atoms", preds.columns)
            self.assertEqual(int(preds.loc[0, "donor_atoms"]), 6)
            self.assertEqual(preds.loc[2, "prediction"], "OUT_OF_DOMAIN / ABSTAIN")


if __name__ == "__main__":
    unittest.main()
