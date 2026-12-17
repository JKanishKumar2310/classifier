# Limitations & Scope

This document summarizes the data, evaluation, modeling, biological, and engineering limitations of the Siderophore-Like SMILES Classification pipeline.

---

## A. Label & Data Limitations

1. **No Verified Negative Siderophore Benchmark:**
   - Positive samples come from **SIDERITE** (2023 release: 649 records → 625 unique standardized `InChIKey[:14]`; 2025 release: 1,018 records → 991 unique standardized `InChIKey[:14]`).
   - Negative samples are drawn from **COCONUT** (`COCONUT_r.txt`, excluding known SIDERITE structures and rule-based ligand matches), which is an *unlabeled* natural-product background rather than experimentally verified non-siderophores. Some COCONUT negatives may be uncharacterized siderophores (positive-unlabeled noise).
2. **1:1 Training Balance vs. Real-World Prevalence:**
   - Training datasets (`siderite_vs_coconut_matched.csv`, `n=1,250`; `siderite_2025_full_matched.csv`, `n=1,982`) use a 1:1 positive-to-negative ratio, whereas the MIBiG hard-negative augmented training set (`aug_train`, `n=2,648`) has `23.6%` positives (`625/2,648`). In real-world natural-product libraries, siderophore prevalence is `<1%`.
   - On the 1:50 imbalanced screen (`imbalanced_screen_1_50.csv`, `n=5,100`: 100 pos / 5,000 neg), `XGBoost` achieved `Precision@50 = 0.92`, `Precision@100 = 0.78`, and `EF1% = 47.0` (`LogisticRegression`: `Precision@50 = 0.98`, `Precision@100 = 0.81`, `EF1% = 50.0`; `results/imbalanced_screen_results.csv`), but raw 1:1 or 23.6% probability thresholds should not be interpreted as calibrated posterior probabilities under extreme class imbalance without prior-odds adjustment (see Section C.3 and `results/v2_calibration_and_ensemble_benchmark.csv`).
3. **Physicochemical Shortcut Bias in Random Negatives:**
   - Random COCONUT negatives allow models to exploit global physicochemical differences (MW, TPSA, HBD/HBA). Property-matching (`siderite_vs_coconut_matched.csv`) reduces MCC by ~0.03–0.06 and increases Brier score (`results/benchmarks/benchmark_results.csv`).

---

## B. Evaluation & Out-of-Distribution (OOD) Limitations

1. **Chemical Space Coverage & Abstention (`max_tanimoto < 0.35`):**
   - The applicability domain is gated by maximum ECFP4 Tanimoto similarity (`max_tanimoto >= 0.35`) to the training set. Compounds below `0.35` are flagged `OUT_OF_DOMAIN / ABSTAIN`.
   - In the 1:50 imbalanced screen, `79.16%` of compounds fell outside the `0.35` domain (`OOD_rate = 0.7916`). On `external_siderophores.csv` (`n=18`), 15/18 compounds were abstained as OOD.
   - **Empirical OOD Threshold Sweep (`E3`, `results/benchmarks/ood_threshold_sweep.csv`):** Sweeping `max_tanimoto` cutoffs `[0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]` confirms `Tc = 0.35` as the empirical sweet spot:
     - `Temporal_2025` (`n=742`): retains `74.53%` (`553/742`), AUROC `0.9929`, PR-AUC `0.9929`, MCC `0.9625`, FPR `0.0136`.
     - `MIBiG_Unseen` (`n=2,109`): retains `23.09%` (`487/2,109`), AUROC `0.9914`, PR-AUC `0.8290`, MCC `0.7248`, FPR `0.0304` (vs. MCC `0.5767`, FPR `0.0480` at `0.30`; MCC `0.8466`, FPR `0.0199` at `0.40`).
2. **Leave-One-Ligand-Class-Out (LOCO) Generalization (`results/loco_results.csv`, `results/v2_calibration_and_ensemble_benchmark.csv`):**
   - Holding out an entire chelating class degrades unregularized tree models: e.g., holding out `Hydroxamate` (`n=437`) drops `XGBoost` MCC to `0.6505` (recall `0.6659`, AUROC `0.9328`) vs. `LogisticRegression` MCC `0.7642` (recall `0.8009`, AUROC `0.9744`). Tree models rely more heavily on class-specific substructures and cannot reliably extrapolate to completely novel chelator chemistries without explicit regularization.
   - In the `ECFP4+MACCS+Chelation2D` calibration benchmark (`results/v2_calibration_and_ensemble_benchmark.csv`, `LOCO_Hydroxamate_Strict`, `n=874`, `437 pos`), combining Elkan-Noto PU weighting (`c=0.9381`) and/or `LOCO`-aware regularization (`colsample_bytree=0.20`, `max_depth=4`, `reg_lambda=5`, `reg_alpha=1`, LR `C=0.1`) with OOF Platt scaling (`Native_50.0%` / `Prior_50pct`) raises `LOCO_Hydroxamate_Recall` from `0.6796` (`Standard_v2 Uncalibrated XGBoost`, `MCC=0.7085`) to `0.9863` (`PU_Weighted Platt_OOF XGBoost`, `MCC=0.9521`, `AUROC=0.9939`, `ECE=0.0175`; and `LOCO_Reg Platt_OOF Prior_50pct Consensus_SoftVote`, `MCC=0.9499`, `AUROC=0.9951`), while `PU_Weighted_LOCO_Reg Platt_OOF XGBoost` maintains `Temporal_2025` `AUROC=0.9921`, `MCC=0.9383`, `ECE=0.0193`, and `LOCO_Hydroxamate_Recall=0.9817`.
3. **Microbial Hard Negatives (`results/benchmarks/mibig_validation.csv`):**
   - On 2,109 unseen MIBiG microbial natural products (36 siderophores vs. 2,073 non-siderophore microbial NPs), `RandomForest` achieved AUROC `0.9177`, PR-AUC `0.6780`, MCC `0.5234`, and `HardNeg FPR = 0.0212` (`LogisticRegression`: AUROC `0.9600`, `HardNeg FPR = 0.0357`; `XGBoost`: AUROC `0.9220`, `HardNeg FPR = 0.0497`).
   - **MIBiG Hard-Negative Training Ablation (`A3/B4`, `results/benchmarks/mibig_hardneg_ablation.csv`):** Adding `NPBDetect_train` microbial non-siderophore hard negatives (`n_train: 1,250 -> 2,648`, 0 `InChIKey[:14]` overlap with test sets) evaluated on strictly unseen `NPBDetect_test_unseen` (`n=690`, 18 pos) and `Temporal_2025_test` (`n=742`, 371 pos) substantially reduces false positives:
     - `XGBoost`: `NPBDetect_test` FPR drops `0.0476 -> 0.0089`, MCC jumps `0.5271 -> 0.6948`, PR-AUC `0.7721 -> 0.8700`; `Temporal_2025` AUROC `0.9903`, FPR `0.0108`.
     - `LogisticRegression`: `NPBDetect_test` FPR drops `0.0268 -> 0.0030`, MCC jumps `0.6666 -> 0.8538`; `Temporal_2025` AUROC `0.9864`, FPR `0.0108`.

---

## C. Representation & Modeling Limitations

1. **2D Topological Fingerprints Only:**
   - Models use `ECFP4` (2048-bit, radius=2) + `MACCS` keys. They do not capture 3D coordination geometry, stereochemistry (`isomericSmiles=False`), or chelate ring strain.
   - Denticity is estimated separately from SMARTS motif matches (`predict.chelating_donor_atoms`), counting each donor atom once. The estimate is not a measured coordination number, and a count below 6 does not rule out a second ligand or an oligomeric complex. A count of 6 or more is only a necessary condition, not a proof of siderophore function.
   - The model score does not use the donor count. Compounds with a single hydroxamate can score above 0.99, so the score must not be read as evidence of Fe(III) binding.
2. **SMARTS Chelation Motif Coverage:**
   - Early versions of `predict.py` and `screen_coconut.py` only checked 5 canonical motifs (`catecholate`, `hydroxamate`, `alpha_hydroxycarboxylate`, `phenolate_oxazoline_thiazoline`, `hydroxypyridinone`).
   - *(Updated in Phase 4 to include `diazeniumdiolate`, `2_nitrosophenol`, `alpha_hydroxyimidazole`, and `alpha_aminocarboxylate`.)*
3. **Default Model Calibration & Prevalence Mismatch (`results/v2_calibration_and_ensemble_benchmark.csv`):**
   - Uncalibrated `XGBoost` probabilities can be overconfident; Phase 4 updates the default in `src/predict.py` to `XGBoost_Calibrated`.
   - Furthermore, v2 hard-negative training (`aug_train`, `23.6%` positives) creates a prior mismatch against `NPBDetect_test_unseen` (`2.6%` pos), `External_Blind_PubChem_unseen` (`17.0%` pos), `Temporal_2025` (`50.0%` pos), and `Table_S7` (`83.3%` CAS-positive plant polyphenols that lack microbial siderophore scaffolds, causing high `ECE` under native probabilities).
   - In `results/v2_calibration_and_ensemble_benchmark.csv`, applying a `Prior_1pct` logit offset to `Standard_v2 Platt_OOF Consensus_SoftVote` (`LR + RF + XGBoost`) eliminates microbial hard-negative false positives (`HardNeg_FPR = 0.0000`) on both `NPBDetect_test_unseen` (`MCC=0.8793`, `Brier=0.0069`, `ECE=0.0096`, `AUROC=0.9955`) and `External_Blind_PubChem_unseen` (`MCC=0.8625`, `Brier=0.0338`, `ECE=0.0426`, `AUROC=0.9874`), outperforming `XGBoost_CalibratedCV` (`MCC=0.7305`/`0.6810`, `FPR=0.0089`/`0.0682`). Under balanced `Prior_50pct`, `Standard_v2 TempScaling RandomForest` achieves `External_Blind_PubChem_unseen` `MCC=1.0000` (`FPR=0.0000`, `Temporal_2025` `MCC=0.8922`, `NPBDetect_test_unseen` `MCC=0.7847`), and `TempScaling XGBoost` improves `Temporal_2025` (`MCC 0.8876 -> 0.9200`, `ECE 0.0443 -> 0.0284`) and `Table_S7` (`ECE 0.7004 -> 0.5809`, `MCC 0.1155 -> 0.2870`). `Consensus_RankAvg_Batch` achieves the highest `Table_S7` `MCC` (`0.4663`, `ECE=0.3333` under `Standard_v2`) and `Temporal_2025` `MCC` (`0.9488` under `LOCO_Reg`), but batch-rank scores inflate `Brier`/`ECE` on imbalanced splits and should not replace prior-adjusted `SoftVote` for calibrated screening.

---

## D. Biological Scope

- **Ligand-Motif Classifier, Not a Functional Oracle:**
  - The models classify *iron-chelating ligand motifs and physicochemical profiles* from SMILES. They do **not** predict *in vivo* siderophore biosynthesis, iron-regulated expression, secretion, or TonB-dependent receptor uptake.
  - Passive iron chelators or non-siderophore metallophores with similar motifs may be scored as `SIDEROPHORE_LIKE`.
- **The genomic step proves a cluster exists, not that the compound comes from it:**
  - Every core gene in the validated loci is an annotated homolog of a known conserved family, and every locus is cut from a public genome. No new gene or protein family was found.
  - The Clavamate B candidate locus in *S. clavuligerus* ATCC 27064 is the known nocardamine/desferrioxamine E (`desABCD`) cluster. The clavamate source paper reports that the clavamate-specific genes are in a locus that is still unidentified.
  - Promoter-box scans and co-localized transport genes show that a cluster is iron-regulated and complete. They do not link a named compound to that cluster. A knockout, a heterologous expression, or a metabolite-to-gene correlation is needed for that link.
- **Sequence Homology, Monomer Specificity & 3T Transporter Audit (`results/blastp_domain_verification.csv`, `results/antismash_3t_monomer_audit.csv`):**
  - DIAMOND `--ultra-sensitive` alignment (`E <= 1e-5`) against UniProt/SwissProt (`576,073` seqs) confirms `30/31` locus proteins (`31/31` Pfam-A HMMER verified, including `LBWT_RS30465` and `LBWT_RS30530`; only negative-control `CRV15_RS07595` is `NO_HIT` at `E <= 1e-5`).
  - antiSMASH 8.0.4 KnownClusterBlast, NRPS Stachelhaus, and SideroScope 3T triad (`TonB` + `Peripla_BP_2` + `FecCD`) auditing across all 14 regions reinforces that genomic proximity is not scaffold proof:
    - *Leptazoline D (`NPA026852`)*: `NZ_AP014640.1.region001` carries the only complete `3/3` 3T triad (`LBWT_RS30450`, `LBWT_RS30530`, `LBWT_RS30550/30555`) and is the sole region called positive by `NPBDetect` (`0.6341`, `Pred=1`), yet contains `0` `Cy` domains and predicts a puwainaphycin/minutissamide-like lipopeptide (`LBWT_RS30465` = `Asp`, `1.00`), ruling out Leptazoline D's 2-hydroxyphenyl-oxazoline scaffold from this locus.
    - *Vanoxonin (`NPA020953`)*: Peptide core matches `ACFY3T_RS09860` (`Thr` `1.00` + `acohOrn/ohOrn` `0.90`) rather than `ACFY3T_RS09810` (`Stach=none`), complemented by the `dhbCBAE` operon (`ACFY3T_RS26110..26125`) outside `terpene` `region001` on `NZ_JBIAZY010000019.1` (`1/3` 3T `Peripla_BP_2` + `MFS_1` + `SIP`; `NPBDetect` `0.4883`, `Pred=0`).
    - *14-hydroxyterezine D (`NPA003171`)*: No *A. sydowii* region matches a Trp-Ala DKP NRPS (`NW_024467860.R6` and `NW_024467863.R2` encode `SidC`/`SidD` hydroxamate siderophores hitting `BGC0002710.2` at `25%`, `0/3` 3T, `NPBDetect` `<= 0.2845`, `Pred=0`).

---

## E. Engineering & Reproducibility

1. **Portable Paths:**
   - Phase 4 replaces hardcoded `./...` paths in `src/predict.py` and `src/screen_coconut.py` with relative `Path(__file__).resolve().parent.parent` resolution and a `--models-dir` CLI flag.
2. **Y-Randomization Sanity Check (`results/benchmarks/y_randomization.csv`):**
   - 20 label-shuffled iterations on `siderite_vs_coconut_matched.csv` collapsed to chance (`Murcko` + `LR` AUROC `0.5037 ± 0.0208`, `XGBoost` `0.4959 ± 0.0213`; `Butina_Tc0.6` + `LR` `0.4921 ± 0.0224`, `XGBoost` `0.5053 ± 0.0220`).
3. **Temporal Validation (`results/benchmarks/temporal_2025_validation.csv`):**
   - 2023-trained `XGBoost` evaluated on 742 unseen 2025 compounds (`371 pos / 371 neg`) achieved overall AUROC `0.9910`, PR-AUC `0.9892`, MCC `0.9329`, Brier `0.0270` (in-domain `n=553`: AUROC `0.9929`, MCC `0.9625`, Brier `0.0151`).
