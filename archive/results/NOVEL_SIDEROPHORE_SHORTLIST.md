# Novel Siderophore Candidate Shortlist (Vetted Across NPAtlas, MIBiG 4.0 & COCONUT)

Every candidate below passed:
- **Zero overlap (`InChIKey[:14]`)** with SIDERITE 2023 (`625`), SIDERITE 2025 (`991`), and MIBiG 4.0 labeled siderophores (`122`). This is a database check only; it does not prove the compound is new to science, and it does not prove the compound is a siderophore.
- **3-model consensus:** `XGBoost_Calibrated >= 0.80`, `LogisticRegression >= 0.80`, `RandomForest >= 0.65`.
- **In-domain novelty gate:** `0.35 <= max_tanimoto <= 0.75` (`sweet_spot`: `0.35–0.60`).
- **Multi-dentate / drug-like filter:** `MW >= 280` and explicit chelating SMARTS motif hits.
- **Manual web + EuropePMC literature verification** (separating true uncharacterized leads from real siderophores missed by SIDERITE/MIBiG).

---

## Part A: Top Genuinely Novel / Uncharacterized Candidates for Validation

**Read this first.** None of the compounds below is an experimentally confirmed
siderophore. The list is ranked by *structural capacity to bind Fe(III)*, then by
model score. Capacity is the count of unique Fe(III)-binding atoms
(`predict.chelating_donor_atoms`); a free siderophore needs **6** for a 1:1
complex. The count decides the rank: compounds with 2 atoms cannot chelate iron
alone, whatever the model probability says. Full re-check:
`results/NOVEL_LEADS_REVALIDATION.md`.

| Rank | Candidate | Source ID | Producer Organism | MW | Fe-binding atoms | Motifs (Hits) | Max Tc | XGB_Cal | LR | RF | Literature Status & Validation Angle |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **Vanoxonin** | `NPAtlas:NPA020953` | *Saccharopolyspora hirsuta* MG245-CF2 | 427.41 | **5** | `hydroxamate;catecholate` (2) | 0.5857 | 0.9977 | 1.0000 | 0.9692 | Contains both 2,3-dihydroxybenzoyl (catecholate) and $N^\omega$-acetyl-$N^\omega$-hydroxyornithine (hydroxamate). Known as a **vanadium-binding** thymidylate synthase inhibitor; **untested as an Fe(III) siderophore**. Best lead: two candidate loci, but 5 atoms is one short of 6. |
| **2** | **Leptazoline D** | `NPAtlas:NPA026852` | *Leptolyngbya* sp. (cyanobacterium) | 354.36 | **2** | `phenolate_heterocycle` (1) | 0.4906 | 0.8755 | 0.8712 | 0.8376 | 2-hydroxyphenyl-oxazoline group (core motif of pyochelin/acinetobactin/mycobactin). Isolated in a pancreatic-cancer screen; **iron-binding never assayed**. The motif alone gives 2 atoms; a complete NRPS + TonB + FecCD cluster exists in the proxy genome. |
| **3** | **14-hydroxyterezine D** | `NPAtlas:NPA003171` | *Aspergillus sydowii* PFW1-13 | 341.41 | **2** | `hydroxamate` (1) | 0.4648 | 0.9524 | 0.9543 | 0.6986 | Fungal cyclic hydroxamate diketopiperazine; the hydroxamate is inside the ring. Assayed only for cytotoxicity/antimicrobial activity; **no iron-chelation test**. |
| **4** | **Clavamate B** *(and Clavamate A)* — **demoted** | `NPAtlas:NPA035850` *(NPA035849)* | *Streptomyces clavuligerus* ATCC 27064 | 736.86 | **2** | `hydroxamate` (1) | 0.5200 | 0.9745 | 0.9921 | 0.8681 | Two of the three hydroxamates are closed as N–O esters, so only one free hydroxamate binds. It also fails the SIDERITE ligand rule in the vetted table. The candidate locus is the **known nocardamine/desferrioxamine E cluster**, and the source paper says the clavamate genes lie elsewhere. Not a validated lead. |
| **5** | **Neoenactin B2 / B1** *(and Lipoxamycin)* | `NPAtlas:NPA020826` / `NPA020827` | *Streptomyces olivoreticuli* | 386.53 | **2** | `hydroxamate` (1) | 0.4444 / 0.3898 | 0.9977 | 0.9710 / 0.9464 | 0.9117 | Antifungal $N$-hydroxyamide antibiotics (`lipoxamycin` family) with one free hydroxamate; **studied as antifungals rather than native siderophores**. |

### Exact Standardized SMILES for Top 5 Novel Candidates (table order)
1. **Vanoxonin (`NPA020953`):** `CC(=O)N(O)CCCC(NC(=O)C(NC(=O)c1cccc(O)c1O)C(C)O)C(=O)O`
2. **Leptazoline D (`NPA026852`):** `CC1OC(c2ccccc2O)=NC1C(O)C(O)C(=O)NC(CO)CO`
3. **14-hydroxyterezine D (`NPA003171`):** `CC(C)=CCc1cccc2c(CC3C(=O)NC(C)C(=O)N3O)c[nH]c12`
4. **Clavamate B (`NPA035850`):** `CC1=CC(C)CC(=O)ON2CCCCCNC(=O)CCC(=O)N(CCCCCNC(=O)CCC(=O)N(O)CCCCCNC(=O)CCC2=O)OC1=O`
5. **Neoenactin B2 (`NPA020826`):** `CC(C)CCCCC(=O)CCCCCCC(=O)CCN(O)C(=O)C(N)CO`

---

## Part B: Real Microbial Siderophores Missed by SIDERITE/MIBiG (Blind Recall Proof)

These compounds had **zero** overlap with SIDERITE 2023/2025 or MIBiG's `siderophore` labels, yet literature search confirmed they are **genuine siderophores**:
- **Solanibactin A** (`NPAtlas:NPA036279`, *Rhizoctonia solani*, `3` hydroxamates, `Tc=0.4677`, `XGB_Cal=0.9977`, `LR=0.9999`) — cryptic fungal vicibactin-like siderophore discovered via HiTES.
- **Azotobactin D** (`MIBiG4:BGC0002433`, *Azotobacter vinelandii* DJ, `2` motifs, `Tc=0.6889`, `XGB_Cal=0.9977`, `LR=1.0000`) — known siderophore whose MIBiG 4.0 entry lacked the `siderophore` activity tag.
- **Streptoxamine** (`NPAtlas:NPA028165`, *Streptomyces* sp. HKHCa2, `3` hydroxamates, `Tc=0.4479`, `XGB_Cal=0.9324`).
- **Pseudoalteropeptide A** (`NPAtlas:NPA029161`, *Pseudoalteromonas piscicida*, `2` hydroxamates, `Tc=0.5412`, `XGB_Cal=1.0000`).
- **Isopyoverdin** (`NPA005819`), **Mycosphazine A** (`NPA034539`), **Petrobactin** (`NPA010109`), and **Pyoverdin Pf 3/8/1 & 3/4/3**.
