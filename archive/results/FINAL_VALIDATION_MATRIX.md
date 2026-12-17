# Final Multi-Modal Siderophore Validation Matrix

Combined evidence across **ML consensus**, **SIDERITE-style Tanimoto clustering**, **literature vetting**, and **3-step genomic validation** (Step 1: upstream iron-regulated promoter boxes; Step 2: Pfam-A HMMER domain verification of core biosynthetic enzymes; Step 3: co-localized transport/export genes), benchmarked against positive and negative controls.

> **Correction, after independent re-validation (`results/NOVEL_LEADS_REVALIDATION.md`).**
> Two earlier statements in this file were wrong and are corrected below.
>
> 1. **The Clavamate locus is the known nocardamine cluster.** The saved locus in
>    *S. clavuligerus* ATCC 27064 carries the complete canonical `desABCD` set
>    (PLP decarboxylase + Lys/Orn N(5)-oxygenase + GNAT acyltransferase +
>    IucA/IucC NIS synthetase + SIP). That is the desferrioxamine E / nocardamine
>    gene cluster, which this strain is already published to make. The clavamate
>    source paper (ACS Chem. Biol. 2023, PMC10171914) reports that the nocardamine
>    cluster and its neighbours hold no genes for the clavamate-specific features
>    and that the responsible locus is still unknown. The genes are real and the
>    promoter boxes reproduce, but the compound-to-cluster link does not hold.
> 2. **Clavamate B has only 2 Fe(III)-binding atoms.** Two of its three
>    hydroxamates are closed as N–O esters, so it cannot chelate Fe(III) on its
>    own. It was ranked #1 on model score alone. It is now demoted below
>    Vanoxonin.
>
> Fe-binding atom counts below are the unique donor atoms from
> `predict.chelating_donor_atoms` (each atom counted once). Six are needed for a
> 1:1 Fe(III) complex.

*(Note: Sequence-level domain verification used **EBI HMMER v1 Pfam-A (`hmmscan`)** across 30 extracted proteins; NCBI remote `blastp` batch jobs remained in `Status=WAITING` on NCBI's public queue.)*

---

## 1. Integrated Candidate Scorecard

| Candidate (`ID`) | Producer Strain / Genome | ML Consensus (`XGB_Cal / LR / RF`) | SIDERITE Clustering | Step 1: Promoter Iron Box (`-350..+50 bp`) | Step 2: Core Biosynthetic Domains (Pfam-A HMMER) | Step 3: Co-localized Transport & Export | Overall Status |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **Clavamate B** (`NPA035850`) | *Streptomyces clavuligerus* ATCC 27064 (`NZ_CP027858.1:4428000..4452000`) | **0.975 / 0.992 / 0.868** | **PASS** (31-member *Nocardamine/Avaroferrin* clade @ `Tc>=0.45`, `max_Tc=0.520`) | **PASS (2 IdeR/DtxR boxes, reproduced):** `TGAGGTTAGCCTAACCTAA` (94.7% id, -91 bp); `ATAGGTTAGCCTAACCTCA` (89.5% id, -77 bp); best locus-wide hit `TTAGGTTAGGCAAACCTAA` (1 mismatch) | **PASS genes, FAIL link:** the locus holds the complete canonical `desABCD` set (`Pyridoxal_deC` + `Lys_Orn_oxgnase` + `Acetyltransf_8` + `IucA_IucC`, `RS18725`-`RS18740`) — this is the known **nocardamine/desferrioxamine E** cluster, not a new one | **PASS:** `CRV15_RS18745` `SIP` (`PF04954`, `8.0e-38`) | **Demoted.** Known cluster; compound–cluster link unsupported (clavamate genes are in an unidentified locus per the source paper); only **2 Fe-binding atoms** (2 hydroxamates are N–O esters) |
| **Vanoxonin** (`NPA020953`) | *Saccharopolyspora hirsuta* NPDC000060 (`GCF_042899495.1`: `NZ_JBIAZY010000019` + `NZ_JBIAZY010000005`) | **0.998 / 1.000 / 0.969** | **PASS** (71-member *Rhodochelin/Myxochelin* clade @ `Tc>=0.35`, `max_Tc=0.586`) | **PASS (IdeR/DtxR box on L2):** `TTAGGTTAGGCTCCGCTCA` (78.9% id, 4 mm, upstream `ACFY3T_RS09850`/`9855`) | **PASS (Catecholate `EntC-B-A-E` + Hydroxamate):** `DhbC` `Chorismate_bind` (`5.2e-80`); `DhbB` `Isochorismatase` (`7.4e-40`); `DhbA` `adh_short` (`3.8e-61`); `DhbE` `AMP-binding` (`8.7e-81`); L2 `Lys_Orn_oxgnase` (`8.5e-110`) + `MbtH` (`4.6e-26`) | **PASS:** `ACFY3T_RS26190` `MFS_1` (`7.4e-53`); L2 `RS09870` `MFS_1` (`5.3e-44`) + `RS09875` `SIP` (`2.9e-40`) | **#1 Validated Novel Lead** (5 Fe-binding atoms; test $\text{Fe}^{3+}$ vs. $\text{V}^{5+}$ CAS assay) |
| **Leptazoline D** (`NPA026852`) | *Leptolyngbya boryana* (`GCF_002142475.1`, `NZ_AP014640:224000..286000`) | 0.876 / 0.871 / 0.838 | **PASS** (29-member *Fimsbactin/Vulnibactin* clade @ `Tc>=0.35`, `max_Tc=0.491`) | **BORDERLINE (5-mm only):** `CTTAATGAGAACCTTTATC` (Fur, 73.7% id) & `TTGGGTTTGCCAAGCCTCA` (IdeR, 73.7% id); 0 hits `<=4` mm | **PASS (NRPS A-C-T):** 7 NRPS genes + TE; `LBWT_RS30465` confirmed `AMP-binding` (`7.9e-87`), `Condensation` (`6.4e-70`), `PP-binding` (`7.2e-16`), `Thioesterase` (`4.7e-42`) | **PASS:** `LBWT_RS30450` `TonB_dep_Rec_b-barrel` (`2.1e-40`) + `Plug` (`1.9e-21`); `RS30550` `FecCD` (`7.4e-98`); `RS30520` `MFS_1` (`1.0e-23`) | **Secondary lead** (2 Fe-binding atoms, so no standalone Fe(III) complex; strain proxy `L. boryana`; verify exact producing strain) |
| **14-hydroxyterezine D** (`NPA003171`) | *Aspergillus sydowii* CBS 593.65 (`GCF_001890705.1`, `NW_024467860` + `NW_024467863`) | 0.952 / 0.954 / 0.699 | **WEAK** (2-member *Astepyrazinoxide* clade, `max_Tc=0.465`) | **N/A (Eukaryote):** `0` bacterial Fur/IdeR boxes; `NW_024467861` shows fungal `SreA` GATA motifs (`ATC[A/T]GATAA`) | **PASS (Fungal SidC NRPS):** `ASPSYDRAFT_145445` `AMP-binding` (`2.9e-172`) + `Condensation` (`3.3e-50`) + `PP-binding` (`2.4e-18`); `171722` `Acetyltransf_8` (`3.3e-48`) | **PASS (Separate locus):** `ASPSYDRAFT_152363` `MFS_1` (`4.8e-18`, siderophore transporter) | **Secondary Fungal Lead** (2 Fe-binding atoms; a background fungal siderophore cluster exists, but *terezine* itself is an indole DKP) |
| **Neoenactin B2/B1** (`NPA020826`/`27`) | *Streptomyces olivoreticuli* | **0.998 / 0.971 / 0.912** | **FAIL** (`0` SIDERITE neighbors @ `Tc>=0.35`, `max_Tc=0.382`) | Not scanned | — | — | **Downgraded** (2 Fe-binding atoms; bidentate antifungal) |
| **Azotobactin D** *(Positive Ctrl)* | *Azotobacter vinelandii* DJ (`CP001157.1:2560619..2622439`) | **0.998 / 1.000 / 0.923** | **PASS** (88-member Pyoverdine clade, `max_Tc=0.765`) | **Indirect (`PvdS` ECF sigma):** `Avin_25660` (`PvdS`), 0 direct Fur boxes inside structural window | **PASS (NRPS + PvdA):** `Avin_25560` `Condensation` (`5.9e-289`) + `AMP-binding` (`3.6e-158`) + `PP-binding` (`2.7e-31`); `Avin_25600` `Lys_Orn_oxgnase` (`3.3e-109`) | **PASS:** `Avin_25550` `TonB_dep_Rec_b-barrel` (`5.8e-55`) + `Plug` (`1.3e-17`) | **Positive Control Confirmed** (6 Fe-binding atoms) |
| **Clavulanic Acid BGC** *(Negative Ctrl)* | *Streptomyces clavuligerus* ATCC 27064 (`NZ_CP027858.1:1895000..1925000`) | N/A | N/A | **0** Fur/IdeR boxes | **0** `IucA_IucC`, **0** `NRPS`, **0** `EntC-B-A`, **0** `Lys_Orn_oxgnase` (`CRV15_RS07545` = `TauD` `3.4e-19`) | **0** `TonB`, **0** `FecCD`, **0** `SIP`, **0** `MFS` | **Negative Control Clean** (`0` siderophore triad calls) |

---

## 2. Key Scientific Takeaways
1. **The genes are not new, and the Clavamate link is wrong.**
   - Every core gene is an annotated homolog of a conserved family (NIS synthetase, Lys/Orn N(5)-oxygenase, GNAT acyltransferase, PLP decarboxylase, MbtH, TonB, FecCD, SIP, DhbC/B/A/E). The loci are cut from public genomes.
   - The Clavamate candidate locus is the known **nocardamine/desferrioxamine E (`desABCD`)** cluster of *S. clavuligerus*. The source paper says the clavamate-specific genes lie elsewhere and are still unknown.
2. **Vanoxonin (`NPA020953`) is the best-supported lead.** It maps to **both** halves of its hybrid structure in *S. hirsuta* (`GCF_042899495.1`): a complete **`EntC-EntB-EntA-EntE` catecholate pathway** (`Chorismate_bind` + `Isochorismatase` + `adh_short` + `AMP-binding` + `MFS_1`) AND an **IdeR-regulated hydroxamate/NRPS/SIP locus** (`Lys_Orn_oxgnase` + `Acetyltransf_8` + `MbtH` + `SIP` + `MFS_1`). It carries 5 Fe-binding atoms, one short of the 6 needed for Fe(III), so it needs a second ligand or a higher oligomer.
3. **Leptazoline D (`NPA026852`)** shows a complete **`TonB` + `NRPS (A-C-T-TE)` + `FecCD` + `MFS_1`** siderophore cluster in the proxy genome *Leptolyngbya boryana* (`NZ_AP014640`), lacking only a `<=4`-mismatch Fur box (two 5-mismatch hits at `73.7%` identity). Its phenol-oxazoline group gives only 2 Fe-binding atoms, so the compound cannot bind Fe(III) alone.
4. **Negative control (`Clavulanic Acid BGC`) returned 0 false-positive siderophore triad hits**, confirming specificity of the genomic pipeline. The positive control (azotobactin D) is recovered through the MIBiG BGC0002433 locus.
5. **Remaining gap (wet lab only):** Experimental CAS $\text{OD}_{630}$ assay, iron-starvation induction ($\le 0.5\ \mu\text{M}$ vs. $50\text{–}100\ \mu\text{M}\ \text{FeCl}_3$), and growth-rescue testing remain to be done at the bench.
