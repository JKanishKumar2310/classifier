# Full Results and Accuracy Report

This file collects all accuracy, calibration, robustness, and error-analysis results for the siderophore classifier. All numbers are copied from the CSV result files in `results/` and `archive/results/`.

## 1. Production Model Summary

| Item | Value |
| --- | --- |
| Model bundle | `models/siderophore_models.joblib` |
| Default model | XGBoost |
| Feature set | ECFP4 (2,048) + MACCS (167) + Chelation2D (18) = 2,233 features |
| Training file | `data/processed/siderite_2025_v2_train.csv` |
| Training rows | 4,048 (991 positive / 3,057 negative) |
| Models in bundle | LogisticRegression, RandomForest, XGBoost, XGBoost_Calibrated |
| Decision thresholds | OOD abstain if max Tanimoto < 0.35; uncertain if probability 0.35–0.65; siderophore-like if > 0.65; non-siderophore if < 0.35 |

## 2. Key Accuracy at a Glance

These are the main v2 benchmark numbers for the selected best variant, `v2_HardNeg_Chelation2D` (`XGBoost`), from `results/benchmarks/v2_upgrade_benchmark.csv`:

| Evaluation set | n | Positives | AUROC | PR-AUC | MCC | Brier | ECE | HardNeg FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Temporal_2025 | 742 | 371 | 0.9899 | 0.9889 | 0.8876 | 0.0447 | 0.0443 | 0.0135 |
| NPBDetect_test_unseen | 690 | 18 | 0.9942 | 0.8831 | 0.7951 | 0.0088 | 0.0071 | 0.0045 |
| Table_S7 | 48 | 40 | 0.8094 | 0.9607 | 0.1155 | 0.6239 | 0.7004 | 0.0000 |
| External_Blind_PubChem | 119 | 65 | 0.9923 | 0.9941 | 0.8819 | 0.0433 | 0.0419 | 0.0926 |
| External_Blind_PubChem_unseen (calibrated) | 53 | 9 | 0.9747 | 0.9211 | 0.6810 | 0.0650 | 0.0725 | 0.0682 |

Production model retrained on all 4,048 v2 rows uses the same feature pipeline: ECFP4 + MACCS + Chelation2D. Its test numbers are not a separate holdout; the benchmark above measures the training recipe on strictly leak-free splits.

## 3. Reference Accuracy Summary from Archived Validation

- 2023 random 1:1 Murcko scaffold CV: LogisticRegression (ECFP4+MACCS+RDKit2D) AUROC 0.9973, PR-AUC 0.9974, MCC 0.9529, Brier 0.0187; XGBoost (ECFP4+MACCS) AUROC 0.9967, PR-AUC 0.9969, MCC 0.9383, Brier 0.0222.
- 2023 property-matched 1:1 Murcko scaffold CV: LogisticRegression (ECFP4+MACCS) AUROC 0.9983, PR-AUC 0.9984, MCC 0.9587, Brier 0.0141; XGBoost (ECFP4+MACCS+RDKit2D) AUROC 0.9970, PR-AUC 0.9971, MCC 0.9523, Brier 0.0188.
- 2025 temporal validation, 2023-trained XGBoost, all 742 compounds: AUROC 0.9910, PR-AUC 0.9892, MCC 0.9329, F1 0.9659, Brier 0.0270. In-domain (n=553): AUROC 0.9929, PR-AUC 0.9931, MCC 0.9625, F1 0.9849, Brier 0.0151.
- MIBiG unseen validation: RandomForest had the lowest hard-negative FPR (0.0212, in-domain 0.0150); LogisticRegression had AUROC 0.9600; XGBoost AUROC 0.9220.
- Best calibration/ensemble result: `Prior_1pct` logit offset on `Consensus_SoftVote` (LR + RF + XGBoost) reached HardNeg FPR 0.0000, MCC 0.8793, Brier 0.0069, ECE 0.0096, AUROC 0.9955 on `NPBDetect_test_unseen`, and MCC 0.8625, Brier 0.0338, AUROC 0.9874 on `External_Blind_PubChem_unseen`. Full table: `archive/results/v2_calibration_and_ensemble_benchmark.csv`.
- Full 406,593-compound COCONUT screen: 388 high-confidence candidates (probability ≥ 0.85, Tanimoto ≥ 0.35, chelating motif present); 743 candidates at probability ≥ 0.80 and Tanimoto ≥ 0.35; 449 tier-1 consensus candidates, 194 in the structural novelty sweet spot.

## 4. v2 Upgrade Benchmark (leak-free 2023→2025 + MIBiG + Table S7 + External Blind)

Source: `results/benchmarks/v2_upgrade_benchmark.csv` — 60 rows, 14 columns.

Main v2 comparison. Includes AUROC, PR-AUC, MCC, Brier, ECE, and hard-negative false-positive rate (FPR). `n_train_overlap` shows overlap with training data; Temporal_2025, NPBDetect_test_unseen, and Table_S7 have zero overlap.

| variant | feature_type | n_train | eval_set | n_eval | n_pos_eval | n_train_overlap | model | AUROC | PR_AUC | MCC | Brier | ECE | HardNeg_FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | Temporal_2025 | 742 | 371 | 0 | LogisticRegression | 0.9892 | 0.9897 | 0.9202 | 0.0333 | 0.0263 | 0.0162 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | Temporal_2025 | 742 | 371 | 0 | RandomForest | 0.9919 | 0.9896 | 0.9492 | 0.0384 | 0.0931 | 0.0108 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | Temporal_2025 | 742 | 371 | 0 | XGBoost | 0.991 | 0.9892 | 0.9329 | 0.027 | 0.0181 | 0.0216 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | Temporal_2025 | 742 | 371 | 0 | XGBoost_Calibrated | 0.9907 | 0.9877 | 0.938 | 0.0263 | 0.0186 | 0.027 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | NPBDetect_test_unseen | 690 | 18 | 0 | LogisticRegression | 0.9963 | 0.9332 | 0.6666 | 0.0191 | 0.0417 | 0.0268 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | NPBDetect_test_unseen | 690 | 18 | 0 | RandomForest | 0.9876 | 0.823 | 0.6361 | 0.0427 | 0.1569 | 0.0179 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | NPBDetect_test_unseen | 690 | 18 | 0 | XGBoost | 0.9856 | 0.7721 | 0.5271 | 0.0427 | 0.063 | 0.0476 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | NPBDetect_test_unseen | 690 | 18 | 0 | XGBoost_Calibrated | 0.9868 | 0.7937 | 0.4991 | 0.047 | 0.0957 | 0.0551 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | Table_S7 | 48 | 40 | 0 | LogisticRegression | 0.6531 | 0.922 | 0.2148 | 0.5187 | 0.5883 | 0.0 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | Table_S7 | 48 | 40 | 0 | RandomForest | 0.5344 | 0.8887 | 0.0933 | 0.5356 | 0.6226 | 0.0 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | Table_S7 | 48 | 40 | 0 | XGBoost | 0.5344 | 0.8899 | 0.1848 | 0.6326 | 0.6729 | 0.0 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | Table_S7 | 48 | 40 | 0 | XGBoost_Calibrated | 0.4969 | 0.8739 | 0.1848 | 0.5742 | 0.6292 | 0.0 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | External_Blind_PubChem | 119 | 65 | 58 | LogisticRegression | 0.9855 | 0.9902 | 0.8208 | 0.0736 | 0.0812 | 0.1852 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | External_Blind_PubChem | 119 | 65 | 58 | RandomForest | 0.9957 | 0.9966 | 0.9325 | 0.0497 | 0.123 | 0.0556 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | External_Blind_PubChem | 119 | 65 | 58 | XGBoost | 0.9875 | 0.9893 | 0.8403 | 0.0569 | 0.0649 | 0.1852 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | External_Blind_PubChem | 119 | 65 | 58 | XGBoost_Calibrated | 0.9866 | 0.9888 | 0.8403 | 0.0626 | 0.081 | 0.1852 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | External_Blind_PubChem_unseen | 61 | 9 | 58 | LogisticRegression | 0.9274 | 0.8551 | 0.5926 | 0.1127 | 0.1277 | 0.1538 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | External_Blind_PubChem_unseen | 61 | 9 | 58 | RandomForest | 0.9872 | 0.948 | 0.8147 | 0.0686 | 0.1768 | 0.0385 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | External_Blind_PubChem_unseen | 61 | 9 | 58 | XGBoost | 0.9765 | 0.8935 | 0.6693 | 0.0825 | 0.1049 | 0.1538 |
| Baseline_v1_2023 | ECFP4+MACCS | 1250 | External_Blind_PubChem_unseen | 61 | 9 | 58 | XGBoost_Calibrated | 0.9722 | 0.8968 | 0.6693 | 0.0942 | 0.1473 | 0.1538 |
| v2_HardNeg | ECFP4+MACCS | 2648 | Temporal_2025 | 742 | 371 | 0 | LogisticRegression | 0.9864 | 0.9871 | 0.8782 | 0.052 | 0.0562 | 0.0108 |
| v2_HardNeg | ECFP4+MACCS | 2648 | Temporal_2025 | 742 | 371 | 0 | RandomForest | 0.99 | 0.9874 | 0.83 | 0.0574 | 0.0934 | 0.0108 |
| v2_HardNeg | ECFP4+MACCS | 2648 | Temporal_2025 | 742 | 371 | 0 | XGBoost | 0.9903 | 0.9885 | 0.9005 | 0.0402 | 0.0419 | 0.0108 |
| v2_HardNeg | ECFP4+MACCS | 2648 | Temporal_2025 | 742 | 371 | 0 | XGBoost_Calibrated | 0.9896 | 0.9841 | 0.9103 | 0.0342 | 0.0324 | 0.0135 |
| v2_HardNeg | ECFP4+MACCS | 2648 | NPBDetect_test_unseen | 690 | 18 | 0 | LogisticRegression | 0.9969 | 0.9337 | 0.8538 | 0.0056 | 0.0064 | 0.003 |
| v2_HardNeg | ECFP4+MACCS | 2648 | NPBDetect_test_unseen | 690 | 18 | 0 | RandomForest | 0.9943 | 0.8689 | 0.7861 | 0.0114 | 0.0426 | 0.003 |
| v2_HardNeg | ECFP4+MACCS | 2648 | NPBDetect_test_unseen | 690 | 18 | 0 | XGBoost | 0.9946 | 0.87 | 0.6948 | 0.0109 | 0.0144 | 0.0089 |
| v2_HardNeg | ECFP4+MACCS | 2648 | NPBDetect_test_unseen | 690 | 18 | 0 | XGBoost_Calibrated | 0.9941 | 0.8507 | 0.712 | 0.0124 | 0.0228 | 0.0104 |
| v2_HardNeg | ECFP4+MACCS | 2648 | Table_S7 | 48 | 40 | 0 | LogisticRegression | 0.7156 | 0.9397 | 0.0933 | 0.6948 | 0.7387 | 0.0 |
| v2_HardNeg | ECFP4+MACCS | 2648 | Table_S7 | 48 | 40 | 0 | RandomForest | 0.5906 | 0.8955 | 0.0 | 0.7099 | 0.7583 | 0.0 |
| v2_HardNeg | ECFP4+MACCS | 2648 | Table_S7 | 48 | 40 | 0 | XGBoost | 0.6594 | 0.9187 | 0.0933 | 0.7359 | 0.7656 | 0.0 |
| v2_HardNeg | ECFP4+MACCS | 2648 | Table_S7 | 48 | 40 | 0 | XGBoost_Calibrated | 0.6406 | 0.9124 | 0.1155 | 0.7027 | 0.7413 | 0.0 |
| v2_HardNeg | ECFP4+MACCS | 2648 | External_Blind_PubChem | 119 | 65 | 66 | LogisticRegression | 0.9929 | 0.995 | 0.916 | 0.0403 | 0.0449 | 0.0741 |
| v2_HardNeg | ECFP4+MACCS | 2648 | External_Blind_PubChem | 119 | 65 | 66 | RandomForest | 0.9977 | 0.9981 | 0.9192 | 0.0355 | 0.0913 | 0.0 |
| v2_HardNeg | ECFP4+MACCS | 2648 | External_Blind_PubChem | 119 | 65 | 66 | XGBoost | 0.9932 | 0.9947 | 0.9152 | 0.0374 | 0.0445 | 0.0556 |
| v2_HardNeg | ECFP4+MACCS | 2648 | External_Blind_PubChem | 119 | 65 | 66 | XGBoost_Calibrated | 0.9934 | 0.9949 | 0.8493 | 0.0383 | 0.0449 | 0.1296 |
| v2_HardNeg | ECFP4+MACCS | 2648 | External_Blind_PubChem_unseen | 53 | 9 | 66 | LogisticRegression | 0.9571 | 0.9165 | 0.8094 | 0.0547 | 0.0667 | 0.0455 |
| v2_HardNeg | ECFP4+MACCS | 2648 | External_Blind_PubChem_unseen | 53 | 9 | 66 | RandomForest | 1.0 | 1.0 | 0.79 | 0.032 | 0.1078 | 0.0 |
| v2_HardNeg | ECFP4+MACCS | 2648 | External_Blind_PubChem_unseen | 53 | 9 | 66 | XGBoost | 0.9672 | 0.9038 | 0.7919 | 0.0546 | 0.0727 | 0.0227 |
| v2_HardNeg | ECFP4+MACCS | 2648 | External_Blind_PubChem_unseen | 53 | 9 | 66 | XGBoost_Calibrated | 0.9697 | 0.9079 | 0.5958 | 0.0574 | 0.0982 | 0.1136 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | Temporal_2025 | 742 | 371 | 0 | LogisticRegression | 0.9865 | 0.9872 | 0.8733 | 0.0529 | 0.0541 | 0.0108 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | Temporal_2025 | 742 | 371 | 0 | RandomForest | 0.9898 | 0.9889 | 0.8371 | 0.0542 | 0.089 | 0.0108 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | Temporal_2025 | 742 | 371 | 0 | XGBoost | 0.9899 | 0.9889 | 0.8876 | 0.0447 | 0.0443 | 0.0135 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | Temporal_2025 | 742 | 371 | 0 | XGBoost_Calibrated | 0.9902 | 0.9889 | 0.8897 | 0.0407 | 0.0376 | 0.0162 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | NPBDetect_test_unseen | 690 | 18 | 0 | LogisticRegression | 0.9965 | 0.9207 | 0.8206 | 0.0065 | 0.007 | 0.003 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | NPBDetect_test_unseen | 690 | 18 | 0 | RandomForest | 0.9945 | 0.882 | 0.7238 | 0.01 | 0.0423 | 0.0045 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | NPBDetect_test_unseen | 690 | 18 | 0 | XGBoost | 0.9942 | 0.8831 | 0.7951 | 0.0088 | 0.0071 | 0.0045 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | NPBDetect_test_unseen | 690 | 18 | 0 | XGBoost_Calibrated | 0.993 | 0.8717 | 0.7305 | 0.0106 | 0.0185 | 0.0089 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | Table_S7 | 48 | 40 | 0 | LogisticRegression | 0.8031 | 0.9623 | 0.169 | 0.6004 | 0.6685 | 0.0 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | Table_S7 | 48 | 40 | 0 | RandomForest | 0.8219 | 0.9575 | 0.0 | 0.6397 | 0.7177 | 0.0 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | Table_S7 | 48 | 40 | 0 | XGBoost | 0.8094 | 0.9607 | 0.1155 | 0.6239 | 0.7004 | 0.0 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | Table_S7 | 48 | 40 | 0 | XGBoost_Calibrated | 0.8312 | 0.9653 | 0.1155 | 0.5705 | 0.6631 | 0.0 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | External_Blind_PubChem | 119 | 65 | 66 | LogisticRegression | 0.994 | 0.9956 | 0.8836 | 0.0465 | 0.0519 | 0.1111 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | External_Blind_PubChem | 119 | 65 | 66 | RandomForest | 0.9977 | 0.9982 | 0.9347 | 0.03 | 0.0747 | 0.0 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | External_Blind_PubChem | 119 | 65 | 66 | XGBoost | 0.9923 | 0.9941 | 0.8819 | 0.0433 | 0.0419 | 0.0926 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | External_Blind_PubChem | 119 | 65 | 66 | XGBoost_Calibrated | 0.9932 | 0.9946 | 0.8819 | 0.0415 | 0.0449 | 0.0926 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | External_Blind_PubChem_unseen | 53 | 9 | 66 | LogisticRegression | 0.9672 | 0.9242 | 0.7159 | 0.0688 | 0.0821 | 0.0909 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | External_Blind_PubChem_unseen | 53 | 9 | 66 | RandomForest | 1.0 | 1.0 | 0.8625 | 0.0292 | 0.0797 | 0.0 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | External_Blind_PubChem_unseen | 53 | 9 | 66 | XGBoost | 0.9621 | 0.8988 | 0.681 | 0.0659 | 0.074 | 0.0682 |
| v2_HardNeg_Chelation2D | ECFP4+MACCS+Chelation2D | 2648 | External_Blind_PubChem_unseen | 53 | 9 | 66 | XGBoost_Calibrated | 0.9747 | 0.9211 | 0.681 | 0.065 | 0.0725 | 0.0682 |

## 5. Temporal 2025 Validation (overall and in-domain)

Source: `results/benchmarks/temporal_2025_validation.csv` — 8 rows, 9 columns.

2023-trained models tested on 742 unseen 2025 compounds. `in_domain` means max Tanimoto ≥ 0.35.

| model | scope | n | n_pos | AUROC | PR_AUC | MCC | F1 | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | overall | 742 | 371 | 0.9892 | 0.9897 | 0.9202 | 0.9586 | 0.0333 |
| LogisticRegression | in_domain | 553 | 333 | 0.9952 | 0.9963 | 0.9699 | 0.988 | 0.0141 |
| RandomForest | overall | 742 | 371 | 0.9919 | 0.9896 | 0.9492 | 0.974 | 0.0384 |
| RandomForest | in_domain | 553 | 333 | 0.9923 | 0.9923 | 0.9588 | 0.9834 | 0.0265 |
| XGBoost | overall | 742 | 371 | 0.991 | 0.9892 | 0.9329 | 0.9659 | 0.027 |
| XGBoost | in_domain | 553 | 333 | 0.9929 | 0.9931 | 0.9625 | 0.9849 | 0.0151 |
| XGBoost_Calibrated | overall | 742 | 371 | 0.9902 | 0.9882 | 0.9299 | 0.9649 | 0.0434 |
| XGBoost_Calibrated | in_domain | 553 | 333 | 0.9924 | 0.9927 | 0.9662 | 0.9864 | 0.03 |

## 6. MIBiG 4.0 Unseen Hard-Negative Validation

Source: `results/benchmarks/mibig_validation.csv` — 4 rows, 11 columns.

Unseen microbial natural products from MIBiG 4.0 / NPBDetect (2,109 compounds: 36 siderophores and 2,073 non-siderophore negatives).

| Model | n_unseen_total | n_unseen_pos | n_unseen_neg | AUROC_all | PRAUC_all | MCC_all | HardNeg_FPR_at_0.5 | InDomain_count | AUROC_in_domain | HardNeg_FPR_in_domain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 2109 | 36 | 2073 | 0.96 | 0.6713 | 0.4481 | 0.0357 | 492 | 0.9882 | 0.0451 |
| RandomForest | 2109 | 36 | 2073 | 0.9177 | 0.678 | 0.5234 | 0.0212 | 492 | 0.9907 | 0.015 |
| XGBoost | 2109 | 36 | 2073 | 0.922 | 0.5878 | 0.3772 | 0.0497 | 492 | 0.9916 | 0.03 |
| XGBoost_Calibrated | 2109 | 36 | 2073 | 0.9324 | 0.5942 | 0.4006 | 0.0589 | 492 | 0.9906 | 0.0408 |

## 7. MIBiG Hard-Negative Ablation

Source: `results/benchmarks/mibig_hardneg_ablation.csv` — 8 rows, 10 columns.

Effect of adding NPBDetect microbial hard negatives to training (`n_train` 1,250 → 2,648).

| training_set | n_train | model | eval_set | n_eval | n_pos_eval | AUROC | PR_AUC | MCC | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline_COCONUT_only | 1250 | LogisticRegression | NPBDetect_test_unseen | 690 | 18 | 0.9963 | 0.9332 | 0.6666 | 0.0268 |
| Baseline_COCONUT_only | 1250 | LogisticRegression | Temporal_2025_test | 742 | 371 | 0.9892 | 0.9897 | 0.9202 | 0.0162 |
| Baseline_COCONUT_only | 1250 | XGBoost | NPBDetect_test_unseen | 690 | 18 | 0.9856 | 0.7721 | 0.5271 | 0.0476 |
| Baseline_COCONUT_only | 1250 | XGBoost | Temporal_2025_test | 742 | 371 | 0.991 | 0.9892 | 0.9329 | 0.0216 |
| Augmented_COCONUT_plus_NPBDetect_train | 2648 | LogisticRegression | NPBDetect_test_unseen | 690 | 18 | 0.9969 | 0.9337 | 0.8538 | 0.003 |
| Augmented_COCONUT_plus_NPBDetect_train | 2648 | LogisticRegression | Temporal_2025_test | 742 | 371 | 0.9864 | 0.9871 | 0.8782 | 0.0108 |
| Augmented_COCONUT_plus_NPBDetect_train | 2648 | XGBoost | NPBDetect_test_unseen | 690 | 18 | 0.9946 | 0.87 | 0.6948 | 0.0089 |
| Augmented_COCONUT_plus_NPBDetect_train | 2648 | XGBoost | Temporal_2025_test | 742 | 371 | 0.9903 | 0.9885 | 0.9005 | 0.0108 |

## 8. Core 2023 Scaffold and Butina Cross-Validation Benchmark

Source: `results/benchmarks/benchmark_results.csv` — 40 rows, 11 columns.

5-fold cross-validation results for the original 2023 models on random and property-matched datasets. Metrics are mean ± standard deviation across folds.

| Dataset | Split | Features | Model | AUROC_mean | AUROC_std | PRAUC_mean | PRAUC_std | MCC_mean | F1_mean | Brier_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random_1:1 | Butina_Tc0.6 | ECFP4+MACCS | LogisticRegression | 0.9965696000000002 | 0.003786420874651979 | 0.9969348931077299 | 0.003341006821968832 | 0.9496779548685541 | 0.9737442800402363 | 0.019855738338083028 |
| Random_1:1 | Butina_Tc0.6 | ECFP4+MACCS | SVM_RBF | 0.9870976 | 0.01032243617756969 | 0.9890043516222127 | 0.00830800805401216 | 0.864297384762591 | 0.9223565893678304 | 0.10476299706032946 |
| Random_1:1 | Butina_Tc0.6 | ECFP4+MACCS | RandomForest | 0.9961088 | 0.002607369739795271 | 0.9964609683887093 | 0.0022644931578102013 | 0.9378595557027511 | 0.9668543856029274 | 0.03281797799735149 |
| Random_1:1 | Butina_Tc0.6 | ECFP4+MACCS | XGBoost | 0.9979136000000001 | 0.0015072509545527042 | 0.9979377945873267 | 0.001458025506468647 | 0.9474763216145583 | 0.9732641038899471 | 0.018934379145503045 |
| Random_1:1 | Butina_Tc0.6 | ECFP4+MACCS | XGBoost_Calibrated | 0.9959935999999999 | 0.0025364032486968656 | 0.996269641553854 | 0.002264654224112889 | 0.9489439237263559 | 0.9742631551038821 | 0.0284269982537153 |
| Random_1:1 | Butina_Tc0.6 | ECFP4+MACCS+RDKit2D | LogisticRegression | 0.9966592000000001 | 0.0037242061382259566 | 0.9969971553004463 | 0.0033001272133448755 | 0.954447010613392 | 0.9761669523148118 | 0.019535476807504892 |
| Random_1:1 | Butina_Tc0.6 | ECFP4+MACCS+RDKit2D | SVM_RBF | 0.9873280000000001 | 0.010345219417682728 | 0.9892190098715471 | 0.008277411497561487 | 0.8675237410802541 | 0.9240600712580754 | 0.10382596195341087 |
| Random_1:1 | Butina_Tc0.6 | ECFP4+MACCS+RDKit2D | RandomForest | 0.9956351999999999 | 0.0028714254578518276 | 0.9960794080772569 | 0.002522744110912472 | 0.9330175441562261 | 0.9644038762481326 | 0.032586592532242074 |
| Random_1:1 | Butina_Tc0.6 | ECFP4+MACCS+RDKit2D | XGBoost | 0.9968383999999999 | 0.002839350460932974 | 0.9970490910389074 | 0.0024947867518888282 | 0.942864612827733 | 0.9707012335144558 | 0.021468028984963895 |
| Random_1:1 | Butina_Tc0.6 | ECFP4+MACCS+RDKit2D | XGBoost_Calibrated | 0.9936896000000001 | 0.005717546662686732 | 0.9946834089805094 | 0.004397038295337802 | 0.9394144423345636 | 0.9693847372574549 | 0.031084917414645318 |
| Random_1:1 | Murcko_Scaffold | ECFP4+MACCS | LogisticRegression | 0.9971533838864101 | 0.0012978923430829736 | 0.9972952315650012 | 0.0010930672220521268 | 0.9510966659022184 | 0.9747119035108056 | 0.018974582105875014 |
| Random_1:1 | Murcko_Scaffold | ECFP4+MACCS | SVM_RBF | 0.9939331366477295 | 0.004371459694147021 | 0.9944516817158867 | 0.003876053884961046 | 0.875655765033742 | 0.9296770628656306 | 0.09815691345568014 |
| Random_1:1 | Murcko_Scaffold | ECFP4+MACCS | RandomForest | 0.9947392355269468 | 0.003939912996661302 | 0.9955034588510534 | 0.002891683244510246 | 0.9359322195379359 | 0.9662396993016766 | 0.030967646630320957 |
| Random_1:1 | Murcko_Scaffold | ECFP4+MACCS | XGBoost | 0.9967402953535058 | 0.0015669196785686782 | 0.9968724464002172 | 0.0013231981695339809 | 0.938251298252171 | 0.9682820086936719 | 0.022209487110376357 |
| Random_1:1 | Murcko_Scaffold | ECFP4+MACCS | XGBoost_Calibrated | 0.9937091296255659 | 0.002682778083363604 | 0.9943478842716698 | 0.0019925223441483817 | 0.9443844495790262 | 0.9717811494316091 | 0.0315717673024049 |
| Random_1:1 | Murcko_Scaffold | ECFP4+MACCS+RDKit2D | LogisticRegression | 0.9973066913742799 | 0.001215714543468538 | 0.9974382159659264 | 0.001030287596072666 | 0.9528712499975553 | 0.9754484139899434 | 0.01869585206732154 |
| Random_1:1 | Murcko_Scaffold | ECFP4+MACCS+RDKit2D | SVM_RBF | 0.9942642284153805 | 0.004175896663035141 | 0.994747463737896 | 0.00370673486548235 | 0.8727030293872524 | 0.9279186665557072 | 0.09744882515142078 |
| Random_1:1 | Murcko_Scaffold | ECFP4+MACCS+RDKit2D | RandomForest | 0.9954979835661864 | 0.0020847067027747915 | 0.9959166806321853 | 0.0017260705860831771 | 0.945195734849575 | 0.9712430375219558 | 0.030852713844207978 |
| Random_1:1 | Murcko_Scaffold | ECFP4+MACCS+RDKit2D | XGBoost | 0.9956211217581418 | 0.002963095647386987 | 0.9959390343494349 | 0.0022883231690871758 | 0.9447732704754397 | 0.9715088652088262 | 0.021946928277611733 |
| Random_1:1 | Murcko_Scaffold | ECFP4+MACCS+RDKit2D | XGBoost_Calibrated | 0.9924066352945001 | 0.004117091520247413 | 0.9933325430353289 | 0.003062512832645369 | 0.9396945001456454 | 0.9693477226187133 | 0.03181653467954947 |
| PropertyMatched_1:1 | Butina_Tc0.6 | ECFP4+MACCS | LogisticRegression | 0.9985152000000002 | 0.0009726315643654885 | 0.9985867551956972 | 0.0009308346328390548 | 0.9571672497898064 | 0.9782179760739732 | 0.015601311158388854 |
| PropertyMatched_1:1 | Butina_Tc0.6 | ECFP4+MACCS | SVM_RBF | 0.9887872000000002 | 0.010172449191812188 | 0.9905756122127988 | 0.00762746048629329 | 0.8672266223127194 | 0.9243043728357765 | 0.10586963630342142 |
| PropertyMatched_1:1 | Butina_Tc0.6 | ECFP4+MACCS | RandomForest | 0.9973376 | 0.0023127301269278747 | 0.9973473693562763 | 0.0022997935123276483 | 0.9273866349026096 | 0.9606996605968614 | 0.03641152120284545 |
| PropertyMatched_1:1 | Butina_Tc0.6 | ECFP4+MACCS | XGBoost | 0.9962367999999999 | 0.0037184826152612135 | 0.9965033466884755 | 0.003465002566938634 | 0.9433062848013147 | 0.9704557378683922 | 0.023494215961545706 |
| PropertyMatched_1:1 | Butina_Tc0.6 | ECFP4+MACCS | XGBoost_Calibrated | 0.9945088000000002 | 0.005422941725668833 | 0.9949728795242508 | 0.004879581812998018 | 0.9429951291991026 | 0.9706535736491577 | 0.03512309483801098 |
| PropertyMatched_1:1 | Butina_Tc0.6 | ECFP4+MACCS+RDKit2D | LogisticRegression | 0.9984896000000001 | 0.0010002034992940298 | 0.9985638054634528 | 0.0009618269392222506 | 0.9571672497898064 | 0.9782179760739732 | 0.015438907127827407 |
| PropertyMatched_1:1 | Butina_Tc0.6 | ECFP4+MACCS+RDKit2D | SVM_RBF | 0.9890816000000001 | 0.009958580975219298 | 0.9908200075123311 | 0.007511726131195917 | 0.8672266223127194 | 0.9243043728357765 | 0.10575907994264526 |
| PropertyMatched_1:1 | Butina_Tc0.6 | ECFP4+MACCS+RDKit2D | RandomForest | 0.9970943999999999 | 0.002667687058108587 | 0.9971291093009637 | 0.002624713756480831 | 0.9314560465636459 | 0.9634193116574634 | 0.036278512937483375 |
| PropertyMatched_1:1 | Butina_Tc0.6 | ECFP4+MACCS+RDKit2D | XGBoost | 0.9962112 | 0.003838591741772032 | 0.9964551714460065 | 0.003613681140107764 | 0.9466982528570107 | 0.972000927571362 | 0.023133943835273386 |
| PropertyMatched_1:1 | Butina_Tc0.6 | ECFP4+MACCS+RDKit2D | XGBoost_Calibrated | 0.9948032000000001 | 0.005457875572051855 | 0.9952783240390509 | 0.004855244209550531 | 0.9414048026175375 | 0.9698448832022534 | 0.03453194084742807 |
| PropertyMatched_1:1 | Murcko_Scaffold | ECFP4+MACCS | LogisticRegression | 0.9982883996131309 | 0.0011591127154558043 | 0.9984100510533785 | 0.0010976044520547123 | 0.9586882403678949 | 0.9790418883123646 | 0.014077430218458175 |
| PropertyMatched_1:1 | Murcko_Scaffold | ECFP4+MACCS | SVM_RBF | 0.995566553694357 | 0.0019180777928879587 | 0.9959117953927844 | 0.0016828440310446592 | 0.8930531470709668 | 0.9408511676940574 | 0.09932712900302422 |
| PropertyMatched_1:1 | Murcko_Scaffold | ECFP4+MACCS | RandomForest | 0.9965357748356212 | 0.003085302190124367 | 0.9966951960817205 | 0.002847279639737348 | 0.9365317580299722 | 0.9659844234682584 | 0.032428207878338125 |
| PropertyMatched_1:1 | Murcko_Scaffold | ECFP4+MACCS | XGBoost | 0.9967904778159771 | 0.0025241911631186933 | 0.997004245906534 | 0.00227377510735654 | 0.9525496778169507 | 0.9757211739534533 | 0.019548846129328012 |
| PropertyMatched_1:1 | Murcko_Scaffold | ECFP4+MACCS | XGBoost_Calibrated | 0.9950732629491462 | 0.0039628486653673295 | 0.9953072668661134 | 0.003566131292841249 | 0.9475846506512415 | 0.9732680761503983 | 0.03348418905253793 |
| PropertyMatched_1:1 | Murcko_Scaffold | ECFP4+MACCS+RDKit2D | LogisticRegression | 0.9983524053348939 | 0.0011250520590593601 | 0.9984676468267253 | 0.001067393108536002 | 0.9586882403678949 | 0.9790418883123646 | 0.014128877222537995 |
| PropertyMatched_1:1 | Murcko_Scaffold | ECFP4+MACCS+RDKit2D | SVM_RBF | 0.9956694739066474 | 0.0018672597498380194 | 0.9960025733701743 | 0.001637263540553167 | 0.8930531470709668 | 0.9408511676940574 | 0.09926966098182635 |
| PropertyMatched_1:1 | Murcko_Scaffold | ECFP4+MACCS+RDKit2D | RandomForest | 0.9962556847828736 | 0.0031949024304357737 | 0.996456745968872 | 0.002921590963013402 | 0.9335305188371734 | 0.9642522845170987 | 0.03323885485764899 |
| PropertyMatched_1:1 | Murcko_Scaffold | ECFP4+MACCS+RDKit2D | XGBoost | 0.9970070400442136 | 0.0018247580728756828 | 0.9971303930448265 | 0.0017690512313407879 | 0.9523133437381122 | 0.9757448267447 | 0.01880984241142869 |
| PropertyMatched_1:1 | Murcko_Scaffold | ECFP4+MACCS+RDKit2D | XGBoost_Calibrated | 0.995105340583067 | 0.00345896844965907 | 0.9955511795548633 | 0.0029639836026023954 | 0.9475130340307206 | 0.9733610733164644 | 0.03292651716717656 |

## 9. Applicability-Domain (OOD) Threshold Sweep

Source: `results/benchmarks/ood_threshold_sweep.csv` — 14 rows, 8 columns.

Effect of the maximum Tanimoto cutoff on coverage and accuracy.

| dataset | tc_cutoff | n_in_domain | in_domain_frac | AUROC | PR_AUC | MCC | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Temporal_2025 | 0.2 | 724 | 0.9757 | 0.9913 | 0.9897 | 0.9368 | 0.0197 |
| Temporal_2025 | 0.25 | 679 | 0.9151 | 0.9913 | 0.9903 | 0.9412 | 0.0189 |
| Temporal_2025 | 0.3 | 618 | 0.8329 | 0.9925 | 0.9919 | 0.9509 | 0.015 |
| Temporal_2025 | 0.35 | 553 | 0.7453 | 0.9929 | 0.9929 | 0.9625 | 0.0136 |
| Temporal_2025 | 0.4 | 513 | 0.6914 | 0.9923 | 0.9931 | 0.9667 | 0.0158 |
| Temporal_2025 | 0.45 | 482 | 0.6496 | 0.9917 | 0.9932 | 0.9773 | 0.0176 |
| Temporal_2025 | 0.5 | 439 | 0.5916 | 0.99 | 0.9933 | 0.9734 | 0.0219 |
| MIBiG_Unseen | 0.2 | 1724 | 0.8174 | 0.9198 | 0.5974 | 0.392 | 0.0521 |
| MIBiG_Unseen | 0.25 | 1124 | 0.533 | 0.9271 | 0.6713 | 0.4835 | 0.0522 |
| MIBiG_Unseen | 0.3 | 718 | 0.3404 | 0.9465 | 0.7299 | 0.5767 | 0.048 |
| MIBiG_Unseen | 0.35 | 487 | 0.2309 | 0.9914 | 0.829 | 0.7248 | 0.0304 |
| MIBiG_Unseen | 0.4 | 375 | 0.1778 | 0.9942 | 0.8606 | 0.8466 | 0.0199 |
| MIBiG_Unseen | 0.45 | 270 | 0.128 | 0.9948 | 0.8874 | 0.8937 | 0.0163 |
| MIBiG_Unseen | 0.5 | 209 | 0.0991 | 0.9934 | 0.8886 | 0.8904 | 0.0216 |

## 10. Y-Randomization Control

Source: `results/benchmarks/y_randomization.csv` — 4 rows, 9 columns.

20 label-shuffled runs. Scores near 0.5 AUROC confirm that the models learn real structure-label signal, not leakage.

| split | model | n_iter | AUROC_mean | AUROC_std | PRAUC_mean | PRAUC_std | MCC_mean | MCC_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Murcko | LogisticRegression | 20 | 0.5037 | 0.0208 | 0.506 | 0.0184 | 0.0056 | 0.0328 |
| Murcko | XGBoost | 20 | 0.4959 | 0.0213 | 0.4978 | 0.0207 | -0.0091 | 0.0351 |
| Butina_Tc0.6 | LogisticRegression | 20 | 0.4921 | 0.0224 | 0.4952 | 0.017 | -0.0089 | 0.0411 |
| Butina_Tc0.6 | XGBoost | 20 | 0.5053 | 0.022 | 0.5088 | 0.0187 | 0.0034 | 0.0368 |

## 11. 1:50 Imbalanced Screening Benchmark

Source: `archive/results/imbalanced_screen_results.csv` — 3 rows, 11 columns.

5,100 compounds (100 positive / 5,000 negative). Reports AUROC, PR-AUC, enrichment factors (EF1%, EF5%), precision at 50/100, and out-of-domain rate.

| model | n_train_leakfree | n_total | n_pos | AUROC | PR_AUC | EF1% | EF5% | Precision@50 | Precision@100 | OOD_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 800 | 5100 | 100 | 0.9862 | 0.8555 | 50.0 | 17.8 | 0.98 | 0.81 | 0.7916 |
| RandomForest | 800 | 5100 | 100 | 0.968 | 0.787 | 47.0 | 17.0 | 0.92 | 0.79 | 0.7916 |
| XGBoost | 800 | 5100 | 100 | 0.9732 | 0.8086 | 47.0 | 17.2 | 0.92 | 0.78 | 0.7916 |

## 12. Leave-One-Ligand-Class-Out (LOCO) Stress Test

Source: `archive/results/loco_results.csv` — 33 rows, 7 columns.

Holding out an entire chelating class tests generalization to unseen siderophore chemistry. Reports AUROC, PR-AUC, MCC, and positive recall at 0.5.

| HeldOut_LigandClass | n_test_pos | Model | AUROC | PR_AUC | MCC | Pos_Recall_at_0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| Hydroxamate | 174 | LogisticRegression | 0.9973 | 0.9974 | 0.9311 | 0.9598 |
| Hydroxamate | 174 | RandomForest | 0.9998 | 0.9998 | 0.9605 | 0.9598 |
| Hydroxamate | 174 | XGBoost | 0.997 | 0.9969 | 0.9655 | 0.9828 |
| Alpha-Hydroxycarboxylate/__Hydroxamate | 78 | LogisticRegression | 0.9998 | 0.9998 | 0.9747 | 1.0 |
| Alpha-Hydroxycarboxylate/__Hydroxamate | 78 | RandomForest | 1.0 | 1.0 | 1.0 | 1.0 |
| Alpha-Hydroxycarboxylate/__Hydroxamate | 78 | XGBoost | 1.0 | 1.0 | 1.0 | 1.0 |
| Catecholate/__Hydroxamate | 57 | LogisticRegression | 1.0 | 1.0 | 1.0 | 1.0 |
| Catecholate/__Hydroxamate | 57 | RandomForest | 1.0 | 1.0 | 1.0 | 1.0 |
| Catecholate/__Hydroxamate | 57 | XGBoost | 1.0 | 1.0 | 1.0 | 1.0 |
| Hydroxamate/__Hydroxyphenyloxazoline | 55 | LogisticRegression | 1.0 | 1.0 | 1.0 | 1.0 |
| Hydroxamate/__Hydroxyphenyloxazoline | 55 | RandomForest | 1.0 | 1.0 | 1.0 | 1.0 |
| Hydroxamate/__Hydroxyphenyloxazoline | 55 | XGBoost | 1.0 | 1.0 | 1.0 | 1.0 |
| Catecholate | 40 | LogisticRegression | 1.0 | 1.0 | 1.0 | 1.0 |
| Catecholate | 40 | RandomForest | 1.0 | 1.0 | 0.9753 | 0.975 |
| Catecholate | 40 | XGBoost | 1.0 | 1.0 | 1.0 | 1.0 |
| Alpha-Hydroxycarboxylate/__Catecholate/__Hydroxamate | 30 | LogisticRegression | 1.0 | 1.0 | 1.0 | 1.0 |
| Alpha-Hydroxycarboxylate/__Catecholate/__Hydroxamate | 30 | RandomForest | 1.0 | 1.0 | 1.0 | 1.0 |
| Alpha-Hydroxycarboxylate/__Catecholate/__Hydroxamate | 30 | XGBoost | 1.0 | 1.0 | 1.0 | 1.0 |
| STRICT_ALL_Hydroxamate | 437 | LogisticRegression | 0.9744 | 0.9735 | 0.7642 | 0.8009 |
| STRICT_ALL_Hydroxamate | 437 | RandomForest | 0.955 | 0.9537 | 0.6691 | 0.6979 |
| STRICT_ALL_Hydroxamate | 437 | XGBoost | 0.9328 | 0.9325 | 0.6505 | 0.6659 |
| STRICT_ALL_Catecholate | 191 | LogisticRegression | 0.9835 | 0.9854 | 0.7782 | 0.7696 |
| STRICT_ALL_Catecholate | 191 | RandomForest | 0.9721 | 0.9727 | 0.6604 | 0.6073 |
| STRICT_ALL_Catecholate | 191 | XGBoost | 0.9879 | 0.9884 | 0.7889 | 0.7749 |
| STRICT_ALL_Alpha-Hydroxycarboxylate | 127 | LogisticRegression | 0.9914 | 0.991 | 0.8525 | 0.8898 |
| STRICT_ALL_Alpha-Hydroxycarboxylate | 127 | RandomForest | 0.9915 | 0.9922 | 0.874 | 0.8661 |
| STRICT_ALL_Alpha-Hydroxycarboxylate | 127 | XGBoost | 0.9826 | 0.9835 | 0.8031 | 0.7953 |
| STRICT_ALL_Hydroxyphenyloxazoline | 96 | LogisticRegression | 0.9961 | 0.9961 | 0.9275 | 0.9479 |
| STRICT_ALL_Hydroxyphenyloxazoline | 96 | RandomForest | 0.9909 | 0.9919 | 0.8452 | 0.8333 |
| STRICT_ALL_Hydroxyphenyloxazoline | 96 | XGBoost | 0.9876 | 0.9899 | 0.9296 | 0.9271 |
| STRICT_ALL_Carboxylate | 24 | LogisticRegression | 0.9861 | 0.9896 | 0.8452 | 0.8333 |
| STRICT_ALL_Carboxylate | 24 | RandomForest | 0.9878 | 0.9893 | 0.7071 | 0.6667 |
| STRICT_ALL_Carboxylate | 24 | XGBoost | 0.9948 | 0.9954 | 0.9199 | 0.9167 |

## 13. External Non-SIDERITE Chelator Validation (18 compounds)

Source: `archive/results/external_validation.csv` — 18 rows, 8 columns.

Individual predictions for external chelators and siderophores. Includes probability, max Tanimoto, prediction, detected motifs, and caveat.

| source_id | input_smiles | standardized_smiles | prob_siderophore | max_tanimoto | prediction | detected_motifs | caveat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PubChem:Deferasirox | O=C(O)c1ccc(-n2nc(-c3ccccc3O)nc2-c2ccccc2O)cc1 | O=C(O)c1ccc(-n2nc(-c3ccccc3O)nc2-c2ccccc2O)cc1 | 0.9929 | 0.3333 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Deferiprone | Cc1c(O)c(=O)ccn1C | Cc1c(O)c(=O)ccn1C | 0.2065 | 0.2778 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Ciclopirox | Cc1cc(C2CCCCC2)n(O)c(=O)c1 | Cc1cc(C2CCCCC2)n(O)c(=O)c1 | 0.9816 | 0.2619 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Dexrazoxane | CC(CN1CC(=O)NC(=O)C1)N1CC(=O)NC(=O)C1 | CC(CN1CC(=O)NC(=O)C1)N1CC(=O)NC(=O)C1 | 0.0184 | 0.2 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Triapine | NC(=S)NN=Cc1ncccc1N | NC(=S)NN=Cc1ncccc1N | 0.0159 | 0.2034 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Deferitrin | CC1(C(=O)O)CSC(c2ccc(O)cc2O)=N1 | CC1(C(=O)O)CSC(c2ccc(O)cc2O)=N1 | 0.7293 | 0.5652 | SIDEROPHORE_LIKE | phenolate_heterocycle |  |
| PubChem:Eltrombopag | Cc1ccc(-n2[nH]c(C)c(N=Nc3cccc(-c4cccc(C(=O)O)c4)c3O)c2=O)cc1C | Cc1ccc(-n2[nH]c(C)c(N=Nc3cccc(-c4cccc(C(=O)O)c4)c3O)c2=O)cc1C | 0.407 | 0.2344 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:O-Trensox | O=C(NCCN(CCNC(=O)c1cc(S(=O)(=O)O)c2cccnc2c1O)CCNC(=O)c1cc(S(=O)(=O)O)c2cccnc2c1O)c1cc(S(=O)(=O)O)c2cccnc2c1O | O=C(NCCN(CCNC(=O)c1cc(S(=O)(=O)O)c2cccnc2c1O)CCNC(=O)c1cc(S(=O)(=O)O)c2cccnc2c1O)c1cc(S(=O)(=O)O)c2cccnc2c1O | 0.2554 | 0.3396 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Clioquinol | Oc1c(I)cc(Cl)c2cccnc12 | Oc1c(I)cc(Cl)c2cccnc12 | 0.3634 | 0.2115 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:8-Hydroxyquinoline | Oc1cccc2cccnc12 | Oc1cccc2cccnc12 | 0.9446 | 0.3095 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Kojic acid | O=c1cc(CO)occ1O | O=c1cc(CO)occ1O | 0.0868 | 0.2444 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Maltol | Cc1occc(=O)c1O | Cc1occc(=O)c1O | 0.0166 | 0.2549 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Ethylmaltol | CCc1occc(=O)c1O | CCc1occc(=O)c1O | 0.0088 | 0.2407 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Tropolone | O=c1cccccc1O | O=c1cccccc1O | 0.9618 | 0.4783 | SIDEROPHORE_LIKE |  | No canonical chelating motif detected |
| PubChem:Hinokitiol | CC(C)c1cccc(=O)c(O)c1 | CC(C)c1cccc(=O)c(O)c1 | 0.0613 | 0.2667 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Salicylaldehyde isonicotinoyl hydrazone | O=C(NN=Cc1ccccc1O)c1ccncc1 | O=C(NN=Cc1ccccc1O)c1ccncc1 | 0.9619 | 0.2683 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Pyridoxal isonicotinoyl hydrazone | C=c1[nH]cc(CO)c(=CNNC(=O)c2ccncc2)c1=O | C=c1[nH]cc(CO)c(=CNNC(=O)c2ccncc2)c1=O | 0.1108 | 0.1846 | OUT_OF_DOMAIN / ABSTAIN |  | No canonical chelating motif detected |
| PubChem:Mycobactin T | CCCCCCCCCCCCCCCCCCCC(=O)N(O)CCCCC(NC(=O)C1COC(c2ccccc2O)=N1)C(=O)OC(C)CC(=O)NC1CCCCN(O)C1=O | CCCCCCCCCCCCCCCCCCCC(=O)N(O)CCCCC(NC(=O)C1COC(c2ccccc2O)=N1)C(=O)OC(C)CC(=O)NC1CCCCN(O)C1=O | 0.9994 | 0.8283 | SIDEROPHORE_LIKE | hydroxamate;phenolate_heterocycle |  |

## 14. Error Analysis by Biosynthetic Type and Kingdom

Source: `archive/results/error_analysis_by_pathway_kingdom.csv` — 36 rows, 6 columns.

Recall at 0.5 and false-negative counts for the 2025 temporal validation set, grouped by biosynthetic pathway and organism type.

| stratify_by | group | n_pos | model | recall_at_0.5 | false_negatives |
| --- | --- | --- | --- | --- | --- |
| Biosynthetic Type | Hybrid NRPS/NIS | 4 | LogisticRegression | 1.0 | 0 |
| Biosynthetic Type | Hybrid NRPS/NIS | 4 | RandomForest | 1.0 | 0 |
| Biosynthetic Type | Hybrid NRPS/NIS | 4 | XGBoost | 1.0 | 0 |
| Biosynthetic Type | Hybrid NRPS/PKS | 78 | LogisticRegression | 0.9359 | 5 |
| Biosynthetic Type | Hybrid NRPS/PKS | 78 | RandomForest | 0.9487 | 4 |
| Biosynthetic Type | Hybrid NRPS/PKS | 78 | XGBoost | 0.9487 | 4 |
| Biosynthetic Type | NIS | 115 | LogisticRegression | 0.9913 | 1 |
| Biosynthetic Type | NIS | 115 | RandomForest | 0.9913 | 1 |
| Biosynthetic Type | NIS | 115 | XGBoost | 1.0 | 0 |
| Biosynthetic Type | NRPS | 120 | LogisticRegression | 0.9167 | 10 |
| Biosynthetic Type | NRPS | 120 | RandomForest | 0.9583 | 5 |
| Biosynthetic Type | NRPS | 120 | XGBoost | 0.9333 | 8 |
| Biosynthetic Type | Other | 3 | LogisticRegression | 1.0 | 0 |
| Biosynthetic Type | Other | 3 | RandomForest | 0.6667 | 1 |
| Biosynthetic Type | Other | 3 | XGBoost | 1.0 | 0 |
| Biosynthetic Type | PKS | 7 | LogisticRegression | 0.7143 | 2 |
| Biosynthetic Type | PKS | 7 | RandomForest | 0.5714 | 3 |
| Biosynthetic Type | PKS | 7 | XGBoost | 0.7143 | 2 |
| Biosynthetic Type | Putative NIS | 13 | LogisticRegression | 0.9231 | 1 |
| Biosynthetic Type | Putative NIS | 13 | RandomForest | 0.9231 | 1 |
| Biosynthetic Type | Putative NIS | 13 | XGBoost | 0.9231 | 1 |
| Biosynthetic Type | Putative NRPS | 29 | LogisticRegression | 0.8276 | 5 |
| Biosynthetic Type | Putative NRPS | 29 | RandomForest | 1.0 | 0 |
| Biosynthetic Type | Putative NRPS | 29 | XGBoost | 0.931 | 2 |
| Bacteria | 0.0 | 31 | LogisticRegression | 0.871 | 4 |
| Bacteria | 0.0 | 31 | RandomForest | 1.0 | 0 |
| Bacteria | 0.0 | 31 | XGBoost | 0.9355 | 2 |
| Bacteria | 1.0 | 339 | LogisticRegression | 0.941 | 20 |
| Bacteria | 1.0 | 339 | RandomForest | 0.9558 | 15 |
| Bacteria | 1.0 | 339 | XGBoost | 0.9558 | 15 |
| Fungi | 0.0 | 340 | LogisticRegression | 0.9412 | 20 |
| Fungi | 0.0 | 340 | RandomForest | 0.9559 | 15 |
| Fungi | 0.0 | 340 | XGBoost | 0.9559 | 15 |
| Fungi | 1.0 | 30 | LogisticRegression | 0.8667 | 4 |
| Fungi | 1.0 | 30 | RandomForest | 1.0 | 0 |
| Fungi | 1.0 | 30 | XGBoost | 0.9333 | 2 |

## 15. Per-Compound Predictions and Candidate Files

- `results/predictions/external_blind_pubchem.csv` — 119 per-compound external blind PubChem predictions (65 positive, 54 negative). Columns include probabilities for XGBoost, LogisticRegression, RandomForest, in-domain flag, prediction, label, and training-seen flag.
- `results/predictions/table_s7_predictions.csv` — 48 per-compound Table S7 predictions (40 CAS-positive plant polyphenols).
- `results/candidates/novel_siderophore_candidates.csv` — 45 novel candidate compounds with v1 model scores and annotations.
- `archive/results/novel_siderophore_candidates_v2.csv` — the same candidates rescored with v2 models.
- `archive/results/temporal_2025_predictions.csv` — per-compound predictions for all 742 temporal test compounds.
- `archive/results/mibig_predictions.csv` — per-compound MIBiG predictions.
- `archive/results/pu_candidates_scored.csv` — scored positive-unlabeled COCONUT candidate pool.
- `archive/results/coconut_screen_summary.json` — full 406,593-compound screening counts and runtime.
- `archive/results/v2_calibration_and_ensemble_benchmark.csv` — 984 rows covering calibration methods, prior adjustment, ensemble strategies, and LOCO recall.
- `archive/results/FINAL_VALIDATION_MATRIX.md`, `NOVEL_SIDEROPHORE_SHORTLIST.md`, `PAPER_SUMMARY.md`, `LIMITATIONS.md` — detailed validation, candidate, and limitation notes.

## 16. How to Reproduce

```bash
cd "/path/to/project"
.venv/bin/python src/prepare_data.py
.venv/bin/python src/prepare_temporal_2025.py
.venv/bin/python src/prepare_mibig_hard.py
.venv/bin/python src/train_v2.py      # full benchmark + production retrain + rescore
.venv/bin/python -m unittest discover -s tests -v
```

Note: `src/prepare_*.py` rebuilds processed datasets and needs the raw files in `data/raw/`. `src/train_v2.py` rewrites `results/benchmarks/v2_upgrade_benchmark.csv`, `models/siderophore_models.joblib`, and `models/train_reference.npz`.

## 17. Scope Notes

- Reported metrics measure classification of ligand motifs and physicochemical profiles from SMILES, not biological siderophore function in a living organism.
- The Table_S7 plant polyphenol set has high Brier and ECE values. Probabilities are not calibrated for that chemical class.
- COCONUT negatives are unlabeled natural-product background, not experimentally verified non-siderophores. Some may be uncharacterized siderophores.
- In the 1:50 screen, 79.16% of compounds were outside the Tanimoto ≥ 0.35 applicability domain and were abstained.
- Full limitations: `docs/LIMITATIONS.md`.
