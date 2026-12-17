# Siderophore-Like Chemical Structure Classification from SMILES: A Leak-Free, Domain-Aware Benchmark

## 1. Motivation & Literature Gap
While genomic/BGC predictors (`antiSMASH`, `DeepBGC`, `GECCO`) identify siderophore biosynthetic gene clusters from DNA sequences, structure-based screening in **SIDERITE** (He et al., *iMeta* 2024, `10.1002/imt2.192`) relied on rule-based functional-group matching and Tanimoto similarity. No standardized, scaffold-split supervised ML benchmark existed for classifying SMILES as **siderophore-like** vs. **non-siderophore** natural products.

## 2. Data Curation & Anti-Leakage Protocol
- **Positives:** 625 unique standardized SIDERITE structures (`MetalDisconnector`, `LargestFragmentChooser`, `Uncharger`, `TautomerEnumerator`, deduplicated by `InChIKey[:14]`).
- **Negatives (1:1):**
  - `siderite_vs_coconut_random.csv` (n=1,250): Random COCONUT natural products.
  - `siderite_vs_coconut_matched.csv` (n=1,250): 1:1 nearest-neighbor COCONUT negatives matched on standardized `MW`, `cLogP`, `TPSA`, `HBD`, `HBA`, and `RotBonds` to prevent physicochemical shortcut learning.
- **Validation Splits:** 5-fold Bemis-Murcko scaffold `GroupKFold` and 5-fold Butina clustering (`Tc >= 0.6`) with verified zero `InChIKey[:14]` overlap across folds and external sets.

## 3. Core Benchmark Results (Scaffold CV)
- **Random 1:1 (Murcko scaffold CV):** `LogisticRegression` (`ECFP4+MACCS+RDKit2D`) achieved AUROC `0.9973`, PR-AUC `0.9974`, MCC `0.9529`, Brier `0.0187`; `XGBoost` (`ECFP4+MACCS`) achieved AUROC `0.9967`, PR-AUC `0.9969`, MCC `0.9383`, Brier `0.0222`.
- **Property-Matched 1:1 (Murcko scaffold CV):** `LogisticRegression` (`ECFP4+MACCS`) achieved AUROC `0.9983`, PR-AUC `0.9984`, MCC `0.9587`, Brier `0.0141`; `XGBoost` (`ECFP4+MACCS+RDKit2D`) achieved AUROC `0.9970`, PR-AUC `0.9971`, MCC `0.9523`, Brier `0.0188`.
- **1:50 Imbalanced Screen (`results/imbalanced_screen_results.csv`, n=5,100: 100 pos / 5,000 neg, leak-free training n=800):**
  - `LogisticRegression`: AUROC `0.9862`, PR-AUC `0.8555`, **EF1% `50.0`**, EF5% `17.8`, Precision@50 `0.98`, Precision@100 `0.81`, OOD rate `0.7916`.
  - `XGBoost`: AUROC `0.9732`, PR-AUC `0.8086`, EF1% `47.0`, EF5% `17.2`, Precision@50 `0.92`, Precision@100 `0.78`, OOD rate `0.7916`.
  - `RandomForest`: AUROC `0.9680`, PR-AUC `0.7870`, EF1% `47.0`, EF5% `17.0`, Precision@50 `0.92`, Precision@100 `0.79`, OOD rate `0.7916`.

## 4. Stress Tests: LOCO Generalization & MIBiG Hard Negatives
- **Leave-One-Ligand-Class-Out (`results/loco_results.csv`):**
  - Holding out all `Hydroxamate` (n=437) drops `XGBoost` MCC to `0.6505` (recall `0.6659`, AUROC `0.9328`) vs. `LogisticRegression` MCC `0.7642` (recall `0.8009`, AUROC `0.9744`), showing tree models rely more on class-specific motifs.
  - `Catecholate` (n=191, `XGBoost` MCC `0.7889`), `Alpha-Hydroxycarboxylate` (n=127, `RF` MCC `0.8740`), and `Hydroxyphenyloxazoline` (n=96, `XGBoost` MCC `0.9296`) generalize more strongly.
- **MIBiG Microbial Hard Negatives (`results/mibig_validation.csv`, n=2,109 unseen: 36 siderophores vs. 2,073 non-siderophore microbial NPs):**
  - `RandomForest`: AUROC `0.9177`, PR-AUC `0.6780`, MCC `0.5234`, **HardNeg FPR `0.0212`** (in-domain AUROC `0.9907`, HardNeg FPR `0.0150`).
  - `LogisticRegression`: AUROC `0.9600`, PR-AUC `0.6713`, MCC `0.4481`, HardNeg FPR `0.0357` (in-domain AUROC `0.9882`, HardNeg FPR `0.0451`).
  - `XGBoost`: AUROC `0.9220`, PR-AUC `0.5878`, MCC `0.3772`, HardNeg FPR `0.0497` (in-domain AUROC `0.9916`, HardNeg FPR `0.0300`).

## 5. Full 406k COCONUT Screen (`results/coconut_screen_summary.json`)
- Rescreened **406,593** COCONUT_r.txt entries (**406,590** valid parsed) in `88.28s` with the 2025 production model using `screen_coconut.py`:
  - `xgb_prob >= 0.5`: **3,895** compounds
  - `in_domain` (`max_tanimoto >= 0.35`) & `xgb_prob >= 0.80`: **743** candidates in `results/coconut_top_candidates.csv`
  - **High-confidence candidates** (`xgb_prob >= 0.85`, `max_tanimoto >= 0.35`, with canonical chelating motifs): **388** compounds
- **Tier-1 consensus triage (`results/coconut_tier1_triaged.csv`):** requiring `xgb_prob >= 0.80`, `lr_prob >= 0.80`, and `max_tanimoto >= 0.35` retains **449** candidates, **194** of them in the structural-novelty sweet spot (`0.35 <= max_Tc <= 0.60`). LOTUS taxonomy annotation assigns 98 microbial, 30 fungal, 22 plant, and 9 animal/marine sources (290 unannotated).

## 6. Phase 3 Final: Y-Randomization, 2025 Temporal Validation & Production Retrain
- **Y-Randomization (`results/y_randomization.csv`):** 20 label-shuffled iterations on `siderite_vs_coconut_matched.csv` (`ECFP4+MACCS`) collapsed to chance: `Murcko` + `LR` AUROC `0.5037 ± 0.0208` (MCC `0.0056 ± 0.0328`), `XGBoost` `0.4959 ± 0.0213` (MCC `-0.0091 ± 0.0351`); `Butina_Tc0.6` + `LR` `0.4921 ± 0.0224` (MCC `-0.0089 ± 0.0411`), `XGBoost` `0.5053 ± 0.0220` (MCC `0.0034 ± 0.0368`).
- **2025 Temporal Validation (`results/temporal_2025_validation.csv`):** 2023-trained `XGBoost` on 742 unseen 2025 compounds (`371 pos / 371 neg`) achieved overall AUROC `0.9910`, PR-AUC `0.9892`, MCC `0.9329`, F1 `0.9659`, Brier `0.0270`; in-domain (`max_Tc >= 0.35`, n=553) AUROC `0.9929`, PR-AUC `0.9931`, MCC `0.9625`, F1 `0.9849`, Brier `0.0151`. Pathway/kingdom error analysis is in `results/error_analysis_by_pathway_kingdom.csv`.
- **2025 Production Retrain:** Retrained `LogisticRegression`, `RandomForest`, `XGBoost`, and `XGBoost_Calibrated` on `data/processed/siderite_2025_full_matched.csv` (`n=1,982`; 991 pos / 991 neg) with 0 `InChIKey[:14]` duplicates and 0 Butina `Tc>=0.6` leakage (`models/siderophore_models.joblib`).

## 7. Verification, Multi-Modal Validation & Scope
- All **5** unit tests in `tests/test_pipeline.py` pass (`unittest`), verifying RDKit salt/metal stripping, zero `InChIKey[:14]` leakage, model loading, OOD abstention, SMARTS motif detection, and invalid SMILES handling.
- **OOD Threshold Sweep & Hard-Negative Ablation:** Empirical cutoff sweeps (`ood_threshold_sweep.csv`) confirm `max_tanimoto >= 0.35` as the precision-coverage sweet spot (`Temporal_2025` MCC `0.9625`; `MIBiG_Unseen` MCC `0.7248`, FPR `0.0304`), and augmenting training with `NPBDetect_train` microbial hard negatives (`mibig_hardneg_ablation.csv`, `n_train: 1,250 -> 2,648`) cuts `NPBDetect_test_unseen` FPR from `0.0476 -> 0.0089` (`XGBoost`) and `0.0268 -> 0.0030` (`LogisticRegression`).
- **Multi-Modal Novel Lead Validation:** Integrating 3-model ML consensus (`siderite_style_clustering.png`, `NOVEL_SIDEROPHORE_SHORTLIST.md`, `VALIDATION_AND_NOVELTY.md`) with 3-step genomic BGC verification (`FINAL_VALIDATION_MATRIX.md`, `genomic_bgc_validation.md`) gives **Vanoxonin** (`NPA020953`, *Saccharopolyspora hirsuta*; `EntC-B-A-E` catecholate + IdeR-regulated hydroxamate/SIP loci; 5 Fe-binding atoms) as the top lead, with **Leptazoline D** (`NPA026852`) as a secondary NRPS-linked lead.
- **Re-validation and corrections (`NOVEL_LEADS_REVALIDATION.md`):** all novelty and model numbers reproduce (0 InChIKey overlap with SIDERITE 2023/2025; scores within 0.01). Two claims were corrected after the independent re-check. (i) All eleven uncharacterized leads carry 2–5 unique Fe(III)-binding atoms (`predict.chelating_donor_atoms`), below the 6 needed for a 1:1 complex, so they are chelator-motif hits, not proven siderophores. **Clavamate B** (`NPA035850`) is demoted: 2 binding atoms, and its candidate locus is the known nocardamine/desferrioxamine E `desABCD` cluster, whereas the clavamate-specific genes are unidentified in the source paper. (ii) No new genes were found: every core gene is an annotated homolog of a known conserved siderophore family and every locus is public sequence. The donor-count routine in `rank_novel_candidates.py` double-counted overlapping motifs; it now counts each atom once.
- **Scope & Limitations:** Models classify *iron-chelating ligand motifs and physicochemical profiles* rather than *in vivo* biological siderophore transport/regulation; OOD abstention (`max_tanimoto < 0.35`) is essential for prospective natural-product screening. Full scope, dataset biases, and engineering caveats are documented in [LIMITATIONS.md](../LIMITATIONS.md).
