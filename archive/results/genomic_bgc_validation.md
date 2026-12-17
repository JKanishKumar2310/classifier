# Genomic BGC Validation Report (Promoter Iron Boxes, Core Enzymes & Co-localized Transporters)

> **Senior Bioinformatician Note on Gram-Negative vs. Gram-Positive Rules:**
> - **Promoters:** Gram-negative Proteobacteria (*Azotobacter*, *Pseudomonas*, *Vibrio*) use the AT-rich 19-bp **Fur box** (`5'-GATAATGATAATCATTATC-3'`), whereas high-GC Gram-positive Actinomycetes (*Streptomyces clavuligerus*, *Saccharopolyspora hirsuta*) use the 19-bp **IdeR/DtxR iron box** (`5'-TTAGGTTAGGCTAACCTAA-3'`).
> - **Transport:** Gram-negative clusters carry **TonB-dependent outer-membrane receptors**; Actinomycetes lack an outer membrane and instead use **lipoprotein substrate-binding proteins (`FhuD`-like) + ABC permeases + MFS exporters + siderophore-interacting proteins (`SIP`)**.

## Clavamate B / A (Nocardamine-crosstalk locus) — `NZ_CP027858.1:4428000..4452000`
- **Organism:** Streptomyces clavuligerus ATCC 27064 (Gram+ Actinomycete)
- **Cluster identity:** the window holds the full canonical `desABCD` set (PLP decarboxylase + Lys/Orn N(5)-oxygenase + GNAT acyltransferase + IucA/IucC NIS synthetase + SIP). This is the known **nocardamine / desferrioxamine E** cluster that this strain is published to produce. The clavamate-specific genes are in an unidentified locus (ACS Chem. Biol. 2023, PMC10171914). See `NOVEL_LEADS_REVALIDATION.md`.
- **Total CDS in window:** 19
- **Check 2 & 3 — Core Biosynthetic Enzymes & Co-localized Transporters:**
  - **CORE_HYDROXAMATE_TAILORING** (`n=3`): CRV15_RS18730 (GNAT family N-acetyltransferase); CRV15_RS18735 (lysine N(6)-hydroxylase/L-ornithine N(5)-oxygenase family protein); CRV15_RS18740 (pyridoxal phosphate-dependent decarboxylase family protein)
  - **CORE_NIS_SYNTHETASE (IucA/IucC)** (`n=1`): CRV15_RS18725 (IucA/IucC family protein)
  - **REGULATOR** (`n=1`): CRV15_RS18770 (SACE_7040 family transcriptional regulator)
  - **TRANSPORT_OR_REDUCTION (ABC/Fhu/SIP)** (`n=1`): CRV15_RS18745 (siderophore-interacting protein)
- **Check 1 — Upstream Iron-Box Hits (`<= 4/19` mismatches, `-350..+50 bp`):** `2` hits
  - `IdeR_DtxR_box` (94.7% id, `1` mm, offset `-91` bp): `TGAGGTTAGCCTAACCTAA` upstream of **CRV15_RS18740** (`pyridoxal phosphate-dependent decarboxylase family protein`)
  - `IdeR_DtxR_box` (89.5% id, `2` mm, offset `-77` bp): `ATAGGTTAGCCTAACCTCA` upstream of **CRV15_RS18745** (`siderophore-interacting protein`)

## S. clavuligerus Tandem IucA/IucC Locus 1 — `NZ_CP027858.1:1..32000`
- **Organism:** Streptomyces clavuligerus ATCC 27064 (Gram+ Actinomycete)
- **Total CDS in window:** 27
- **Check 2 & 3 — Core Biosynthetic Enzymes & Co-localized Transporters:**
  - **CORE_HYDROXAMATE_TAILORING** (`n=2`): CRV15_RS00015 (GNAT family N-acetyltransferase); CRV15_RS00040 (aminotransferase class V-fold PLP-dependent enzyme)
  - **CORE_NIS_SYNTHETASE (IucA/IucC)** (`n=2`): CRV15_RS00085 (IucA/IucC family protein); CRV15_RS00090 (IucA/IucC family protein)
  - **EXPORT_MFS_TRANSPORTER** (`n=1`): CRV15_RS00130 (MFS transporter)
  - **REGULATOR** (`n=1`): CRV15_RS00145 (LysR family transcriptional regulator)
- **Check 1 — Upstream Iron-Box Hits (`<= 4/19` mismatches, `-350..+50 bp`):** `3` hits
  - `IdeR_DtxR_box` (94.7% id, `1` mm, offset `-27` bp): `TTAGGTTAGGCAAACCTAA` upstream of **CRV15_RS00115** (`DUF2470 domain-containing protein`)
  - `IdeR_DtxR_box` (84.2% id, `3` mm, offset `-163` bp): `TTAGGTTAGGCATCCCTAA` upstream of **CRV15_RS00095** (`ATP-grasp domain-containing protein`)
  - `IdeR_DtxR_box` (84.2% id, `3` mm, offset `-259` bp): `TTAGGTTAGGCATCCCTAA` upstream of **CRV15_RS00100** (`(2Fe-2S)-binding protein`)

## S. clavuligerus IucA/IucC Locus 2 — `NZ_CP027858.1:1285000..1312000`
- **Organism:** Streptomyces clavuligerus ATCC 27064 (Gram+ Actinomycete)
- **Total CDS in window:** 21
- **Check 2 & 3 — Core Biosynthetic Enzymes & Co-localized Transporters:**
  - **CORE_HYDROXAMATE_TAILORING** (`n=1`): CRV15_RS05130 (GNAT family N-acetyltransferase)
  - **CORE_NIS_SYNTHETASE (IucA/IucC)** (`n=1`): CRV15_RS05135 (IucA/IucC family protein)
  - **REGULATOR** (`n=2`): CRV15_RS05115 (transcriptional regulator NrdR); CRV15_RS05120 (transcriptional repressor LexA)
- **Check 1 — Upstream Iron-Box Hits (`<= 4/19` mismatches, `-350..+50 bp`):** `0` hits

## Azotobactin D (BGC0002433 Positive Control) — `CP001157.1:2560619..2622439`
- **Organism:** Azotobacter vinelandii DJ (Gram- Proteobacterium)
- **Total CDS in window:** 12
- **Check 2 & 3 — Core Biosynthetic Enzymes & Co-localized Transporters:**
  - **CORE_HYDROXAMATE_TAILORING** (`n=2`): Avin_25600 (L-ornithine N5-oxygenase-PvdA-like protein); Avin_25640 (Diaminobutyrate-2-oxoglutarate aminotransferase)
  - **CORE_NRPS** (`n=6`): Avin_25560 (Non-ribosomal peptide synthase, PvdD-like protein); Avin_25570 (Non-ribosomal peptide synthase, PvdD/PvdJ-like protein); Avin_25580 (Non-ribosomal peptide synthase, PvdJ(2)-like protein); Avin_25620 (Thioesterase); Avin_25630 (MbtH-like protein)
  - **REGULATOR** (`n=2`): Avin_25610 (pyoverdine biosynthesis regulatory protein-TauD/TfdA family protein); Avin_25660 (RNA polymerase sigma factor, ECF subfamily, PvdS-like protein)
  - **TRANSPORT_TONB_RECEPTOR** (`n=1`): Avin_25550 (TonB-dependent siderophore receptor/ferripyoverdine receptor)
- **Check 1 — Upstream Iron-Box Hits (`<= 4/19` mismatches, `-350..+50 bp`):** `0` hits

## Producer Genome Availability Check for Remaining Leads
- ***Saccharopolyspora hirsuta* (`Vanoxonin`):** NCBI nuccore hits = `289` (IDs: `['2826768744', '2826768728', '2826768719', '2826768715', '2826768711']`)
- ***Leptolyngbya* (`Leptazoline D`):** NCBI complete genome hits = `27` (IDs: `['2199738022', '2593769326', '2946872914', '2911512895', '2906373975']`)
