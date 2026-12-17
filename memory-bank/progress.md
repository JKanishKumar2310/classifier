# Progress

## Working Features
- Data preparation pipeline for 2023, 2025 temporal, and MIBiG hard-negative tables.
- Training CLI for combined or separate positive/negative CSVs.
- Production v2 model bundle and reference fingerprints.
- Prediction CLI with abstention, uncertainty band, motif annotation, and donor counts.
- Analog retrieval across SIDERITE 2025 and MIBiG 4.0.
- Unit and end-to-end test suite (9 tests pass).
- Benchmark and candidate result files.

## Current Status
- Project is complete and organized.
- Main report numbers: Temporal_2025 AUROC 0.9899, MCC 0.8876; NPBDetect_test_unseen AUROC 0.9942, MCC 0.7951.
- Full COCONUT screen done: 406,593 compounds; 388 high-confidence candidates in the archive report.

## Known Issues
- Table S7 plant polyphenols have poor calibration (ECE about 0.70).
- COCONUT negatives are unlabeled background, not verified non-siderophores.
- External blind set has some training overlap; unseen subset is smaller.
- Raw files are an earlier copy; careful not to overwrite them.

## Backlog
- No open tasks from the user. Possible future work: add a script to rebuild the antiSMASH input GBKs.
