# Independent Validation & Novel-Siderophore Hunt

Two questions were addressed with data generated outside the SIDERITE/COCONUT
pipeline:

1. **Is the model accurate on different data?** — a blind external set was built
   live from PubChem (`src/external_blind_validation.py`).
2. **Can it surface a novel siderophore?** — COCONUT hits absent from SIDERITE
   were re-ranked against the current 2025 reference and filtered for full
   at least 6 unique Fe(III)-binding atoms (`src/rank_novel_candidates.py`).

Artifacts: `external_blind_pubchem.csv`, `external_blind_metrics.json`,
`coconut_candidates_novelty_annotated.csv`, `novel_siderophore_shortlist.csv`.

---

## 1. Blind external validation (PubChem, live fetch)

131 compound names were queried from PubChem PUG-REST; **119 resolved and
parsed** (65 named siderophores/siderophore-antibiotic conjugates, 40
non-siderophore natural products/drugs, 14 synthetic or non-microbial iron
chelators). Structures were standardized exactly as in `predict.py`, scored by
the 2025 production `XGBoost` model, and flagged by the same OOD rule
(`max_Tanimoto < 0.35`).

**Independence check:** 61 of 119 structures share an InChIKey[:14] with the
training reference. For siderophores specifically, **59 of 65 were already
seen** during training, so the headline metrics mostly measure recognition,
not generalization. The truly unseen split is reported separately.

### Metrics (XGBoost, positive = siderophore, threshold 0.5)

| Scope | n | n pos | AUROC | PR-AUC | MCC | Accuracy | Sensitivity | Specificity | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All compounds | 119 | 65 | 0.9906 | 0.9913 | 0.9179 | 0.9580 | 1.000 | 0.9074 | 0.0405 |
| In-domain (`max_Tc >= 0.35`) | 82 | 64 | 0.9948 | 0.9985 | 0.8922 | 0.9634 | 1.000 | 0.8333 | 0.0307 |
| **Truly unseen (no InChIKey match)** | 58 | 6 | 0.9840 | 0.8833 | 0.7926 | 0.9483 | 1.000 | 0.9423 | 0.0555 |

All 65 siderophores scored `prob >= 0.5` (median prob 0.998). The six unseen
siderophores were all recovered: ferrichrome A (0.978), mycobactin (1.000),
pyoverdine (0.998), mirubactin (0.998), ferrimycin A1 (0.983), and cefiderocol
(0.576, correctly left `OUT_OF_DOMAIN` at `max_Tc = 0.24`).

### Where it fails

Five negatives were called positive at 0.5:

| Compound | Group | prob | max_Tc | Interpretation |
| :--- | :--- | ---: | ---: | :--- |
| deferasirox | chelator drug | 0.997 | 0.33 | synthetic Fe(III) chelator — chelation, not biosynthesis |
| salicylic acid | chelator | 0.977 | 1.00 | phenolic Fe ligand |
| tetracycline | non-siderophore NP | 0.894 | 0.71 | genuine Fe(III) chelator (polyketide) |
| 8-hydroxyquinoline | chelator | 0.879 | 0.31 | bidentate metal chelator |
| citric acid | chelator | 0.773 | 1.00 | α-hydroxycarboxylate, a siderophore ligand class |

This confirms the documented scope: the classifier detects **chelating ligand
chemistry**, so strong synthetic/plant chelators can be flagged. Microbial
natural products were clean: 39/40 non-siderophore natural products scored < 0.5,
with only tetracycline (a real chelator) flagged.

**Verdict:** accuracy is high and reproducible on data the model has never
seen (6/6 unseen siderophores, AUROC 0.984 on the unseen split), but the
65-compound positive set is mostly SIDERITE chemistry, so this is a
consistency check rather than an independent generalization proof. The
existing 2025 temporal test (742 unseen compounds, AUROC 0.991) remains the
strongest unseen-data evidence.

---

## 2. Novel-siderophore candidate hunt

The COCONUT screen yielded 198 ensemble-strong hits (`xgb >= 0.80`,
`lr >= 0.80`, at least one chelating motif) that are **absent from SIDERITE
2025 by InChIKey**. Of these, 21 combine a distant-but-related chemical space
(nearest known siderophore `Tc = 0.30–0.60`) with at least 6 unique Fe(III)-
binding atoms (`predict.chelating_donor_atoms`, each atom counted once).

*Correction:* an earlier version of this count summed SMARTS matches, so
overlapping groups (catechol = 2 + two phenolates, alpha-hydroxy acid +
carboxylate) were counted twice. The filter now counts each donor atom once.
The 21 hits include plant tannin fragments (hexahydroxydiphenic acid,
dehydrodigallic acid) that bind iron but are not microbial siderophores.

Most of the 21 are known desferrioxamine/coprogen/frichrome analogs that are
already described in PubChem (e.g. acyl-desferrioxamines, NBRI16716B
congeners, dimerumic acid analogs), plus plant tannin fragments
(hexahydroxydiphenic acid, dehydrodigallic acid) that are chelators but not
microbial siderophores. The genuinely interesting **new scaffolds** are:

| Candidate | Producer (LOTUS) | prob (xgb/lr) | Nearest known siderophore | Tc | Fe-binding atoms | PubChem |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| 2-(2,3-dihydroxyphenyl)-1,3-benzoxazole-4-carboxylic acid | *Streptomyces* (Actinobacteria) | 0.986 / 1.000 | 2,3-dihydroxybenzoic acid | 0.49 | 3 | CID 163111332 |
| 2-(2,3-dihydroxyphenyl)-N-hydroxy-N-[2-(3H-imidazol-4-yl)ethyl]-1,3-thiazole-4-carboxamide | *Vibrio anguillarum* (Proteobacteria) | 0.997 / 1.000 | pulicatin F (anguibactin class) | 0.38 | 4 | — |
| 2,3,9-trihydroxyphenazine-1-carboxylic acid | *Pseudomonas fluorescens* (Proteobacteria) | 0.971 / 0.968 | quinolobactin | 0.37 | 3 | CID 136756816 |
| Streptoxamine (C39H56N6O13) | microbial (LOTUS) | 0.991 / 1.000 | amodesmycin A | 0.45 | 6 | CID 146684359 |
| NK13650B (C25H32N6O12) | Fungi (LOTUS) | 0.922 / 0.980 | staphyloferrin A | 0.37 | not re-checked | CID 75291050 |

Notable points:

- **Benzoxazole catecholate**: a catechol–benzoxazole–carboxylate scaffold not
  present in SIDERITE. *Streptomyces* is a canonical siderophore producer, so
  this is the most scaffold-novel lead, though its 3 binding atoms (one catechol
  plus one carboxylate) mean it would need to oligomerize or act as a weak
  bidentate ligand.
- **Anguibactin-like thiazole**: contains a catechol-thiazole plus an
  imidazole hydroxamate, and was annotated to *V. anguillarum*, the anguibactin
  producer. A 2026 study characterized Fe(III) binding of exactly this
  arylthiazoline motif, so it is likely a close shunt/analog of a known
  siderophore rather than a new compound.
- **Phenazine derivative** from *P. fluorescens*: phenazines chelate metals but
  are usually antimicrobial pigments; whether it functions as a siderophore is
  unproven.
- **Streptoxamine / NK13650B** were only weakly annotated (<= 2 PubChem
  literature links) and are not described as siderophores in the sources
  checked, so they are the best *experimentally untested* leads.

### Caveats

- A candidate being absent from SIDERITE does **not** make it novel to science:
  many COCONUT compounds are known desferrioxamine or coprogen analogs that
  simply were not in SIDERITE. Candidates must be checked against PubChem and
  primary literature before any novelty claim.
- The plant polyphenol hits (hexahydroxydiphenic acid, dehydrodigallic acid)
  are almost certainly chelator false positives, consistent with Section 1.
- None of these predictions has been experimentally validated; iron-chelation
  assays (CAS/Chrome Azurol S) and BGC linkage are the required next step.
- The NPAtlas/MIBiG leads in `NOVEL_SIDEROPHORE_SHORTLIST.md` were re-checked in
  `NOVEL_LEADS_REVALIDATION.md`. All eleven uncharacterized leads carry only 2–5
  Fe-binding atoms, below the 6 needed for one Fe(III) ion. Clavamate B is
  demoted (2 atoms; its candidate locus is the known nocardamine cluster).
  Vanoxonin stays first with 5 atoms and two candidate loci.
