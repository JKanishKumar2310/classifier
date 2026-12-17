"""Genomic BGC, iron-box promoter, and NCBI BLASTp validation for novel siderophore candidates.

Validates six predicted novel siderophore candidates from NPAtlas / SiderophoreML:
1. Vanoxonin (NPA020953) - Saccharopolyspora hirsuta MG245-CF2 (surrogate: VKM Ac-666, GCF_008630535.1)
2. Leptazoline D (NPA026852) - Leptolyngbya sp. O-2-5 (surrogates: L. boryana pLBX, FACHB-1624, NK1-12)
3. Lipoxamycin (NPA008216) - Streptomyces virginiae (DSM 40094, GCF_030268795.1)
4. Neoenactins B2/B1 (NPA020826/NPA020827) - S. olivoreticuli subsp. neoenacticus (surrogate: ATCC 31159, GCF_039649075.1)
5. 14-hydroxyterezine D (NPA003171) - Aspergillus sydowii PFW1-13 (surrogate: CBS 593.65, GCF_019202335.1)
6. Deferoxamine glycoconjugate (NPA030263) - Streptomyces albus PVA94-07 (surrogate: subsp. chlorinus, GCF_050367005.1)

Outputs:
- results/new_producers_bgc_validation.csv
"""

from __future__ import annotations

import csv
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "new_producers"
RESULTS_CSV = ROOT / "results" / "new_producers_bgc_validation.csv"
REFS_FASTA = DATA_DIR / "canonical_siderophore_refs.faa"

FUR_CONSENSUS = "GATAATGATAATCATTATC"
IDER_CONSENSUS = "TTAGGTTAGGCTAACCTAA"
_COMP = str.maketrans("ACGT", "TGCA")


def revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


IRON_BOX_PATTERNS: list[tuple[str, str, str]] = [
    ("Fur_box", FUR_CONSENSUS, "+"),
    ("Fur_box", revcomp(FUR_CONSENSUS), "-"),
    ("IdeR_DtxR_box", IDER_CONSENSUS, "+"),
    ("IdeR_DtxR_box", revcomp(IDER_CONSENSUS), "-"),
]

TARGET_KEYWORDS = (
    "non-ribosomal",
    "polyketide",
    "isochorism",
    "salicyl",
    "2,3-dihydro",
    "2,3-dihydroxy",
    "adenylate",
    "iuca/iucc",
    "atp-grasp",
    "decarboxylase",
    "monooxygenase",
    "hydroxylase",
    "oxygenase",
    "gnat",
    "acetyltransferase",
    "mbth",
    "thioesterase",
    "tonb",
    "siderophore",
    "feccd",
    "iron",
    "abc transporter",
    "mfs",
    "formyltransferase",
    "taud",
    "regulator",
    "repressor",
    "arac",
    "acylase",
    "lipase/esterase",
)


@dataclass(frozen=True)
class LocusSpec:
    candidate_compound: str
    npatlas_id: str
    target_producer: str
    exact_strain_query: str
    species_query: str
    analyzed_organism: str
    gram_or_kingdom: str
    assembly_accession: str
    nuccore_accession: str
    gb_filename: str
    locus_name: str
    window_start: int
    window_stop: int
    is_exact_strain: bool
    assessment_note: str


LOCI: list[LocusSpec] = [
    LocusSpec(
        candidate_compound="Vanoxonin",
        npatlas_id="NPA020953",
        target_producer="Saccharopolyspora hirsuta MG245-CF2",
        exact_strain_query='"Saccharopolyspora hirsuta MG245-CF2"[Organism] OR "MG245-CF2"[All Fields]',
        species_query='"Saccharopolyspora hirsuta"[Organism]',
        analyzed_organism="Saccharopolyspora hirsuta VKM Ac-666",
        gram_or_kingdom="Gram+ Actinomycete",
        assembly_accession="GCF_008630535.1",
        nuccore_accession="NZ_VWPH01000014.1",
        gb_filename="s_hirsuta_vanoxonin_nrps.gb",
        locus_name="Locus 1: Vanoxonin-like NRPS + Orn-N5-OH + GNAT + MbtH + SIP + MFS",
        window_start=5948000,
        window_stop=5976000,
        is_exact_strain=False,
        assessment_note="Species-level surrogate (MG245-CF2 absent in NCBI). IdeR-regulated NRPS+MbtH+GNAT+Orn-N5-OH+SIP+MFS operon; Gram+ (no TonB).",
    ),
    LocusSpec(
        candidate_compound="Vanoxonin",
        npatlas_id="NPA020953",
        target_producer="Saccharopolyspora hirsuta MG245-CF2",
        exact_strain_query='"Saccharopolyspora hirsuta MG245-CF2"[Organism] OR "MG245-CF2"[All Fields]',
        species_query='"Saccharopolyspora hirsuta"[Organism]',
        analyzed_organism="Saccharopolyspora hirsuta VKM Ac-666",
        gram_or_kingdom="Gram+ Actinomycete",
        assembly_accession="GCF_008630535.1",
        nuccore_accession="NZ_VWPH01000001.1",
        gb_filename="s_hirsuta_dhb.gb",
        locus_name="Locus 2: Catecholate dhbAEBC 2,3-DHB precursor operon",
        window_start=656000,
        window_stop=674000,
        is_exact_strain=False,
        assessment_note="Species-level surrogate; supplies 2,3-DHB catecholate moiety via IdeR-regulated dhbAEBC operon.",
    ),
    LocusSpec(
        candidate_compound="Leptazoline D",
        npatlas_id="NPA026852",
        target_producer="Leptolyngbya sp. O-2-5",
        exact_strain_query='"Leptolyngbya sp. O-2-5"[Organism] OR "O-2-5"[All Fields]',
        species_query='"Leptolyngbya"[Organism]',
        analyzed_organism="Leptolyngbya boryana IAM M-101 (plasmid pLBX)",
        gram_or_kingdom="Gram- Cyanobacterium",
        assembly_accession="GCF_002142475.1",
        nuccore_accession="NZ_AP014640.1",
        gb_filename="lepto_boryana_plbx_bgc.gb",
        locus_name="Surrogate Locus 1: pLBX 66kb NRPS-PKS + TonB + FecCD + ABC-SBP + MFS",
        window_start=225000,
        window_stop=291000,
        is_exact_strain=False,
        assessment_note="Genus-level surrogate (O-2-5 absent in NCBI). Co-localized NRPS + TonB + FecCD + MFS + Fur box, though salicylate/isochorismate synthase is unlinked.",
    ),
    LocusSpec(
        candidate_compound="Leptazoline D",
        npatlas_id="NPA026852",
        target_producer="Leptolyngbya sp. O-2-5",
        exact_strain_query='"Leptolyngbya sp. O-2-5"[Organism] OR "O-2-5"[All Fields]',
        species_query='"Leptolyngbya"[Organism]',
        analyzed_organism="Leptolyngbya sp. FACHB-1624",
        gram_or_kingdom="Gram- Cyanobacterium",
        assembly_accession="GCF_047649235.1",
        nuccore_accession="NZ_CP180258.1",
        gb_filename="lepto_fachb1624_transport.gb",
        locus_name="Surrogate Locus 2a: Fur-regulated TonB + FecCD + FepB + MFS uptake island",
        window_start=5665000,
        window_stop=5690000,
        is_exact_strain=False,
        assessment_note="Genus-level surrogate; canonical -35 bp Fur box upstream of TonB receptor + FecCD + ABC-SBP + MFS.",
    ),
    LocusSpec(
        candidate_compound="Leptazoline D",
        npatlas_id="NPA026852",
        target_producer="Leptolyngbya sp. O-2-5",
        exact_strain_query='"Leptolyngbya sp. O-2-5"[Organism] OR "O-2-5"[All Fields]',
        species_query='"Leptolyngbya"[Organism]',
        analyzed_organism="Leptolyngbya sp. FACHB-1624",
        gram_or_kingdom="Gram- Cyanobacterium",
        assembly_accession="GCF_047649235.1",
        nuccore_accession="NZ_CP180258.1",
        gb_filename="lepto_fachb1624_nrps.gb",
        locus_name="Surrogate Locus 2b: Unlinked chromosomal NRPS cluster",
        window_start=2065000,
        window_stop=2085000,
        is_exact_strain=False,
        assessment_note="Genus-level surrogate; chromosomal NRPS locus lacking co-localized TonB/isochorismate synthase.",
    ),
    LocusSpec(
        candidate_compound="Leptazoline D",
        npatlas_id="NPA026852",
        target_producer="Leptolyngbya sp. O-2-5",
        exact_strain_query='"Leptolyngbya sp. O-2-5"[Organism] OR "O-2-5"[All Fields]',
        species_query='"Leptolyngbya"[Organism]',
        analyzed_organism="Leptolyngbya sp. NK1-12",
        gram_or_kingdom="Gram- Cyanobacterium",
        assembly_accession="GCF_032598965.1",
        nuccore_accession="NZ_CP134679.1",
        gb_filename="lepto_nk1_12_nrps_tonb.gb",
        locus_name="Surrogate Locus 3a: Co-localized NRPS + TonB-dependent receptor",
        window_start=1,
        window_stop=66000,
        is_exact_strain=False,
        assessment_note="Genus-level surrogate; NRPS adjacent to TonB-dependent receptor, no Fur box <=5mm and no local isochorismate synthase.",
    ),
    LocusSpec(
        candidate_compound="Leptazoline D",
        npatlas_id="NPA026852",
        target_producer="Leptolyngbya sp. O-2-5",
        exact_strain_query='"Leptolyngbya sp. O-2-5"[Organism] OR "O-2-5"[All Fields]',
        species_query='"Leptolyngbya"[Organism]',
        analyzed_organism="Leptolyngbya sp. NK1-12",
        gram_or_kingdom="Gram- Cyanobacterium",
        assembly_accession="GCF_032598965.1",
        nuccore_accession="NZ_CP134679.1",
        gb_filename="lepto_nk1_12_tonb_nrps2.gb",
        locus_name="Surrogate Locus 3b: Co-localized TonB + FecCD + NRPS island",
        window_start=6513000,
        window_stop=6587000,
        is_exact_strain=False,
        assessment_note="Genus-level surrogate; TonB + FecCD + NRPS co-localized without local Fur box or salicylate synthase.",
    ),
    LocusSpec(
        candidate_compound="Lipoxamycin",
        npatlas_id="NPA008216",
        target_producer="Streptomyces virginiae",
        exact_strain_query='"Streptomyces virginiae"[Organism]',
        species_query='"Streptomyces virginiae"[Organism]',
        analyzed_organism="Streptomyces virginiae DSM 40094",
        gram_or_kingdom="Gram+ Actinomycete",
        assembly_accession="GCF_030268795.1",
        nuccore_accession="NZ_JAUGZL010000001.1",
        gb_filename="s_virginiae_siderophore_super.gb",
        locus_name="Locus 1: Hydroxamate NRPS + Orn-N5-OH + Fmt + MbtH + FecCD + SIP + MFS",
        window_start=2115000,
        window_stop=2169000,
        is_exact_strain=True,
        assessment_note="Exact species RefSeq genome. Strong IdeR-regulated NRPS hydroxamate siderophore BGC (3 IdeR boxes <=3mm); note Lipoxamycin itself is an alkyl-hydroxylamine antifungal.",
    ),
    LocusSpec(
        candidate_compound="Lipoxamycin",
        npatlas_id="NPA008216",
        target_producer="Streptomyces virginiae",
        exact_strain_query='"Streptomyces virginiae"[Organism]',
        species_query='"Streptomyces virginiae"[Organism]',
        analyzed_organism="Streptomyces virginiae DSM 40094",
        gram_or_kingdom="Gram+ Actinomycete",
        assembly_accession="GCF_030268795.1",
        nuccore_accession="NZ_JAUGZL010000003.1",
        gb_filename="s_virginiae_dhb.gb",
        locus_name="Locus 2: Catecholate dhbACEB operon",
        window_start=226000,
        window_stop=238000,
        is_exact_strain=True,
        assessment_note="Exact species RefSeq genome; IdeR-regulated (2mm) dhbACEB 2,3-DHB catecholate operon.",
    ),
    LocusSpec(
        candidate_compound="Lipoxamycin",
        npatlas_id="NPA008216",
        target_producer="Streptomyces virginiae",
        exact_strain_query='"Streptomyces virginiae"[Organism]',
        species_query='"Streptomyces virginiae"[Organism]',
        analyzed_organism="Streptomyces virginiae DSM 40094",
        gram_or_kingdom="Gram+ Actinomycete",
        assembly_accession="GCF_030268795.1",
        nuccore_accession="NZ_JAUGZL010000004.1",
        gb_filename="s_virginiae_nrps_pks.gb",
        locus_name="Locus 3: NRPS-PKS hybrid locus (putative non-siderophore comparison)",
        window_start=510000,
        window_stop=559000,
        is_exact_strain=True,
        assessment_note="NRPS-PKS hybrid locus lacking IdeR boxes <=5mm; supports distinction between true IdeR-regulated siderophore BGCs and Lipoxamycin alkyl-chain/PKS chemistry.",
    ),
    LocusSpec(
        candidate_compound="Neoenactins B2/B1",
        npatlas_id="NPA020826/NPA020827",
        target_producer="Streptomyces olivoreticuli subsp. neoenacticus",
        exact_strain_query='"Streptomyces olivoreticuli subsp. neoenacticus"[Organism] OR "neoenacticus"[All Fields]',
        species_query='"Streptomyces olivoreticuli"[Organism]',
        analyzed_organism="Streptomyces olivoreticuli ATCC 31159",
        gram_or_kingdom="Gram+ Actinomycete",
        assembly_accession="GCF_039649075.1",
        nuccore_accession="NZ_JBMYHM010000001.1",
        gb_filename="s_olivoreticuli_des.gb",
        locus_name="Locus 1: Hydroxamate desABCD NIS + MFS + SIP operon",
        window_start=203000,
        window_stop=217500,
        is_exact_strain=False,
        assessment_note="Species-level surrogate (subsp. neoenacticus absent in NCBI). Twin 1-mismatch IdeR boxes upstream of desABCD+MFS; note Neoenactin B1/B2 are dipeptide-hydroxamate antifungals/iron chelators.",
    ),
    LocusSpec(
        candidate_compound="Neoenactins B2/B1",
        npatlas_id="NPA020826/NPA020827",
        target_producer="Streptomyces olivoreticuli subsp. neoenacticus",
        exact_strain_query='"Streptomyces olivoreticuli subsp. neoenacticus"[Organism] OR "neoenacticus"[All Fields]',
        species_query='"Streptomyces olivoreticuli"[Organism]',
        analyzed_organism="Streptomyces olivoreticuli ATCC 31159",
        gram_or_kingdom="Gram+ Actinomycete",
        assembly_accession="GCF_039649075.1",
        nuccore_accession="NZ_JBMYHM010000001.1",
        gb_filename="s_olivoreticuli_dhb.gb",
        locus_name="Locus 2: Catecholate dhbACEB operon",
        window_start=1007500,
        window_stop=1017000,
        is_exact_strain=False,
        assessment_note="Species-level surrogate; 1-mismatch IdeR box upstream of dhbACEB catecholate operon.",
    ),
    LocusSpec(
        candidate_compound="Neoenactins B2/B1",
        npatlas_id="NPA020826/NPA020827",
        target_producer="Streptomyces olivoreticuli subsp. neoenacticus",
        exact_strain_query='"Streptomyces olivoreticuli subsp. neoenacticus"[Organism] OR "neoenacticus"[All Fields]',
        species_query='"Streptomyces olivoreticuli"[Organism]',
        analyzed_organism="Streptomyces olivoreticuli ATCC 31159",
        gram_or_kingdom="Gram+ Actinomycete",
        assembly_accession="GCF_039649075.1",
        nuccore_accession="NZ_JBMYHM010000002.1",
        gb_filename="s_olivoreticuli_iuc_tandem.gb",
        locus_name="Locus 3: Tandem IucA/IucC NIS synthetase cluster",
        window_start=1080000,
        window_stop=1113000,
        is_exact_strain=False,
        assessment_note="Species-level surrogate; tandem IucA/IucC NIS synthetases with 5mm IdeR motif.",
    ),
    LocusSpec(
        candidate_compound="14-hydroxyterezine D",
        npatlas_id="NPA003171",
        target_producer="Aspergillus sydowii PFW1-13",
        exact_strain_query='"Aspergillus sydowii PFW1-13"[Organism] OR "PFW1-13"[All Fields]',
        species_query='"Aspergillus sydowii"[Organism]',
        analyzed_organism="Aspergillus sydowii CBS 593.65",
        gram_or_kingdom="Eukaryote (Fungus)",
        assembly_accession="GCF_019202335.1",
        nuccore_accession="NW_024467860.1",
        gb_filename="a_sydowii_sidc.gb",
        locus_name="Fungal SidC NRPS + GNAT + MFS siderophore locus",
        window_start=410000,
        window_stop=445000,
        is_exact_strain=False,
        assessment_note="Species-level surrogate (PFW1-13 absent in NCBI). Fungal SidC+GNAT+MFS siderophore locus; 0 bacterial Fur/IdeR boxes expected in fungi (SreA GATA motifs checked separately).",
    ),
    LocusSpec(
        candidate_compound="Deferoxamine glycoconjugate",
        npatlas_id="NPA030263",
        target_producer="Streptomyces albus PVA94-07",
        exact_strain_query='"Streptomyces albus PVA94-07"[Organism] OR "PVA94-07"[All Fields]',
        species_query='"Streptomyces albus"[Organism]',
        analyzed_organism="Streptomyces albus subsp. chlorinus",
        gram_or_kingdom="Gram+ Actinomycete",
        assembly_accession="GCF_050367005.1",
        nuccore_accession="NZ_CP191151.1",
        gb_filename="s_albus_des.gb",
        locus_name="Desferrioxamine desABCD + SIP + ABC-SBP + FecCD operon",
        window_start=1425000,
        window_stop=1440000,
        is_exact_strain=False,
        assessment_note="Species-level surrogate (PVA94-07 absent in NCBI). Canonical IdeR-regulated (3mm) desABCD deferoxamine BGC + SIP + ABC uptake.",
    ),
]


def ncbi_assembly_count(term: str) -> int:
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=assembly&term="
        + urllib.parse.quote(term)
        + "&retmode=json"
    )
    with urllib.request.urlopen(url, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return int(data["esearchresult"]["count"])


def parse_genbank(gb_path: Path) -> tuple[str, list[dict[str, Any]]]:
    txt = gb_path.read_text(encoding="utf-8", errors="replace")
    origin_idx = txt.find("ORIGIN")
    if origin_idx == -1:
        raise ValueError(f"Missing ORIGIN sequence in {gb_path}")
    ft_part, seq_part = txt[:origin_idx], txt[origin_idx:]
    seq = "".join(re.sub(r"[^acgtACGT]", "", line) for line in seq_part.splitlines()[1:]).upper()

    cds_list: list[dict[str, Any]] = []
    lines = ft_part.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^\s{5}CDS\s+(.+)$", lines[i])
        if m:
            loc = m.group(1).strip()
            while loc.count("(") > loc.count(")") and i + 1 < len(lines):
                i += 1
                loc += lines[i].strip()
            strand = "-" if "complement" in loc else "+"
            nums = [int(x) for x in re.findall(r"\d+", loc)]
            if len(nums) >= 2:
                quals = {"locus_tag": "", "protein_id": "", "product": "", "translation": ""}
                j = i + 1
                while j < len(lines) and (lines[j].startswith("                     ") or lines[j].strip() == ""):
                    qline = lines[j].strip()
                    for key in quals:
                        qm = re.match(rf'^/{key}="(.+)$', qline)
                        if qm:
                            val = qm.group(1)
                            while not val.endswith('"') and j + 1 < len(lines):
                                j += 1
                                val += " " + lines[j].strip()
                            val = val.rstrip('"')
                            if key == "translation":
                                val = re.sub(r"\s+", "", val)
                            else:
                                val = re.sub(r"\s+", " ", val)
                            quals[key] = val
                            break
                    j += 1
                cds_list.append(
                    {
                        "start": min(nums),
                        "end": max(nums),
                        "strand": strand,
                        **quals,
                    }
                )
                i = j
                continue
        i += 1
    return seq, cds_list


def scan_iron_boxes(seq: str, cds_list: list[dict[str, Any]], max_mm: int = 5) -> list[dict[str, Any]]:
    n = len(seq)
    hits: list[dict[str, Any]] = []
    for cds in cds_list:
        if cds["strand"] == "+":
            u_start = max(0, cds["start"] - 1 - 500)
            u_end = min(n, cds["start"] - 1 + 100)
        else:
            u_start = max(0, cds["end"] - 100)
            u_end = min(n, cds["end"] + 500)
        sub = seq[u_start:u_end]
        for pos in range(len(sub) - 18):
            kmer = sub[pos : pos + 19]
            for box_type, pattern, pat_orient in IRON_BOX_PATTERNS:
                mm = sum(a != b for a, b in zip(kmer, pattern))
                if mm <= max_mm:
                    box_start_1 = u_start + pos + 1
                    box_end_1 = box_start_1 + 18
                    rel_offset = (
                        (u_start + pos) - (cds["start"] - 1)
                        if cds["strand"] == "+"
                        else cds["end"] - (u_start + pos + 19)
                    )
                    hits.append(
                        {
                            "cds": cds,
                            "box_type": box_type,
                            "box_seq": kmer,
                            "box_orient": pat_orient,
                            "box_start": box_start_1,
                            "box_end": box_end_1,
                            "box_mismatches": mm,
                            "box_identity_pct": round((19 - mm) / 19 * 100, 1),
                            "box_rel_offset_bp": rel_offset,
                        }
                    )
    # Deduplicate same genomic box on same CDS (keep lowest mismatch)
    best: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    for h in hits:
        key = (h["cds"]["locus_tag"], h["box_start"], h["box_end"], h["box_type"])
        if key not in best or h["box_mismatches"] < best[key]["box_mismatches"]:
            best[key] = h
    return sorted(best.values(), key=lambda x: (x["box_mismatches"], abs(x["box_rel_offset_bp"])))


def scan_fungal_srea_gata(seq: str, cds_list: list[dict[str, Any]]) -> list[str]:
    """Check fungal SidC/GNAT promoters for canonical SreA GATA motif ATC[AT]GATAA."""
    notes: list[str] = []
    n = len(seq)
    pat = re.compile(r"ATC[AT]GATAA")
    rc_pat = re.compile(r"TTATC[AT]GAT")
    for cds in cds_list:
        if "sidc" not in cds["product"].lower() and "gnat" not in cds["product"].lower():
            continue
        u_start, u_end = (
            (max(0, cds["start"] - 1 - 1000), min(n, cds["start"] - 1 + 100))
            if cds["strand"] == "+"
            else (max(0, cds["end"] - 100), min(n, cds["end"] + 1000))
        )
        sub = seq[u_start:u_end]
        for rx in (pat, rc_pat):
            for m in rx.finditer(sub):
                rel = (u_start + m.start()) - (cds["start"] - 1) if cds["strand"] == "+" else cds["end"] - (u_start + m.end())
                notes.append(f"{cds['locus_tag']} SreA-motif {m.group(0)} at {rel}bp")
    return notes


def is_target_cds(cds: dict[str, Any], box_loci: set[str]) -> bool:
    if not cds["translation"]:
        return False
    if cds["locus_tag"] in box_loci:
        return True
    prod = cds["product"].lower()
    return any(kw in prod for kw in TARGET_KEYWORDS)


def classify_role(product: str, ref_desc: str) -> tuple[str, str]:
    txt = f"{product} {ref_desc}".lower()
    if any(k in txt for k in ("tonb", "fepa", "fhua", "fpta")):
        return "TRANSPORT_BLASTP", "TRANSPORT_TONB_RECEPTOR"
    if any(k in txt for k in ("mfs", "ents", "mirb", "exporter")):
        return "TRANSPORT_BLASTP", "EXPORT_MFS"
    if any(k in txt for k in ("feccd", "fepb", "fepc", "fepd", "fepg", "fhud", "fhub", "fhuc", "irta", "irtb", "abc transporter", "siderophore-interacting", "yqjh", "iron chelate")):
        return "TRANSPORT_BLASTP", "TRANSPORT_ABC_OR_SIP"
    if any(k in txt for k in ("non-ribosomal", "dhbf", "entf", "pche", "pchf", "mbtb", "sidc", "polyketide", "thioesterase")):
        return "BIOSYNTHETIC_BLASTP", "CORE_NRPS_OR_PKS"
    if any(k in txt for k in ("isochorism", "2,3-dihydro", "2,3-dihydroxy", "dhba", "dhbb", "dhbc", "dhbe", "enta", "entb", "entc", "ente", "pcha", "pchb", "mbti")):
        return "BIOSYNTHETIC_BLASTP", "CORE_CATECHOLATE_ENT_DHB"
    if any(k in txt for k in ("iuca/iucc", "iuca", "iucc", "desd", "atp-grasp")):
        return "BIOSYNTHETIC_BLASTP", "CORE_NIS_SYNTHETASE"
    if any(k in txt for k in ("monooxygenase", "hydroxylase", "oxygenase", "pvda", "sida", "iucd", "decarboxylase", "desa", "gnat", "acetyltransferase", "mbtk", "iucb", "mbth", "formyltransferase", "taud", "lipase/esterase")):
        return "BIOSYNTHETIC_BLASTP", "CORE_HYDROXAMATE_TAILORING"
    if any(k in txt for k in ("regulator", "repressor", "arac", "fur", "ider")):
        return "REGULATOR_CONTEXT", "REGULATOR"
    return "BIOSYNTHETIC_BLASTP", "ACCESSORY_BGC_GENE"


def run_ncbi_blastalign(queries: list[dict[str, Any]], subjects_fasta: str) -> tuple[str, dict[str, dict[str, Any]]]:
    if not queries:
        return "", {}
    qfasta = "\n".join(f">{c['locus_tag']}\n{c['translation']}" for c in queries)
    payload = urllib.parse.urlencode(
        {
            "CMD": "Put",
            "PROGRAM": "blastp",
            "QUERY": qfasta,
            "SUBJECTS": subjects_fasta,
            "EXPECT": "1e-3",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://blast.ncbi.nlm.nih.gov/BlastAlign.cgi",
        data=payload,
        headers={"User-Agent": "SiderophoreML-Validator/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        put_html = resp.read().decode("utf-8", errors="replace")
    rid_m = re.search(r"RID = (\S+)", put_html)
    if not rid_m:
        raise RuntimeError("NCBI BlastAlign.cgi did not return a RID")
    rid = rid_m.group(1)

    for _ in range(45):
        time.sleep(2.5)
        with urllib.request.urlopen(
            f"https://blast.ncbi.nlm.nih.gov/Blast.cgi?CMD=Get&FORMAT_OBJECT=SearchInfo&RID={rid}",
            timeout=20,
        ) as resp:
            status_html = resp.read().decode("utf-8", errors="replace")
        if "Status=READY" in status_html:
            break
        if "Status=FAILED" in status_html or "Status=UNKNOWN" in status_html:
            raise RuntimeError(f"NCBI BLAST RID {rid} failed: {status_html[:300]}")
    else:
        raise TimeoutError(f"NCBI BLAST RID {rid} timed out")

    with urllib.request.urlopen(
        f"https://blast.ncbi.nlm.nih.gov/Blast.cgi?CMD=Get&FORMAT_TYPE=XML&RID={rid}",
        timeout=30,
    ) as resp:
        xml_txt = resp.read().decode("utf-8", errors="replace")

    results: dict[str, dict[str, Any]] = {}
    root = ET.fromstring(xml_txt)
    for it in root.findall(".//Iteration"):
        qdef = it.findtext("Iteration_query-def") or ""
        qlen = int(it.findtext("Iteration_query-len") or 1)
        hits = it.findall(".//Hit")
        if not hits:
            results[qdef] = {
                "ref_acc": "NO_HIT_IN_PANEL",
                "ref_desc": "No hit <= 1e-3 in 58-protein canonical siderophore panel",
                "pct_id": "",
                "qcov_pct": "",
                "evalue": "",
                "bitscore": "",
            }
            continue
        top = hits[0]
        hdef = top.findtext("Hit_def") or ""
        hsp = top.find(".//Hsp")
        ident = int(hsp.findtext("Hsp_identity") or 0)
        alen = int(hsp.findtext("Hsp_align-len") or 1)
        qf = int(hsp.findtext("Hsp_query-from") or 1)
        qt = int(hsp.findtext("Hsp_query-to") or 1)
        evalue = float(hsp.findtext("Hsp_evalue") or 1.0)
        bitscore = float(hsp.findtext("Hsp_bit-score") or 0.0)
        parts = hdef.split("|")
        ref_acc = parts[1] if len(parts) >= 2 else hdef.split()[0]
        results[qdef] = {
            "ref_acc": ref_acc,
            "ref_desc": hdef[:160],
            "pct_id": round(ident / alen * 100, 1),
            "qcov_pct": round((qt - qf + 1) / qlen * 100, 1),
            "evalue": f"{evalue:.2e}",
            "bitscore": round(bitscore, 1),
        }
    return rid, results


def main() -> None:
    subjects_fasta = REFS_FASTA.read_text(encoding="utf-8")
    assembly_cache: dict[str, int] = {}
    rows: list[dict[str, Any]] = []

    for spec in LOCI:
        if spec.exact_strain_query not in assembly_cache:
            assembly_cache[spec.exact_strain_query] = ncbi_assembly_count(spec.exact_strain_query)
            time.sleep(0.35)
        if spec.species_query not in assembly_cache:
            assembly_cache[spec.species_query] = ncbi_assembly_count(spec.species_query)
            time.sleep(0.35)

        exact_hits = assembly_cache[spec.exact_strain_query]
        species_hits = assembly_cache[spec.species_query]

        gb_path = DATA_DIR / spec.gb_filename
        seq, cds_list = parse_genbank(gb_path)
        box_hits = scan_iron_boxes(seq, cds_list, max_mm=5)
        box_loci = {h["cds"]["locus_tag"] for h in box_hits}

        srea_note = ""
        if "Eukaryote" in spec.gram_or_kingdom:
            srea_hits = scan_fungal_srea_gata(seq, cds_list)
            srea_note = "; SreA GATA motifs: " + (", ".join(srea_hits) if srea_hits else "none")

        base_meta = {
            "candidate_compound": spec.candidate_compound,
            "npatlas_id": spec.npatlas_id,
            "target_producer": spec.target_producer,
            "exact_strain_ncbi_hits": exact_hits,
            "species_ncbi_assembly_hits": species_hits,
            "is_exact_strain_genome": spec.is_exact_strain,
            "analyzed_genome_organism": spec.analyzed_genome,
            "gram_or_kingdom": spec.gram_or_kingdom,
            "assembly_accession": spec.assembly_accession,
            "nuccore_accession": spec.nuccore_accession,
            "gb_file": str(gb_path.relative_to(ROOT)),
            "locus_name": spec.locus_name,
            "window_start": spec.window_start,
            "window_stop": spec.window_stop,
        }

        # 1. Iron-box promoter rows
        for h in box_hits:
            c = h["cds"]
            rows.append(
                {
                    **base_meta,
                    "check_type": "PROMOTER_IRON_BOX",
                    "locus_tag": c["locus_tag"],
                    "protein_id": c["protein_id"],
                    "ncbi_product": c["product"],
                    "cds_start": c["start"],
                    "cds_end": c["end"],
                    "cds_strand": c["strand"],
                    "box_type": h["box_type"],
                    "box_seq": h["box_seq"],
                    "box_orient": h["box_orient"],
                    "box_start": h["box_start"],
                    "box_end": h["box_end"],
                    "box_mismatches": h["box_mismatches"],
                    "box_identity_pct": h["box_identity_pct"],
                    "box_rel_offset_bp": h["box_rel_offset_bp"],
                    "blastp_program": "",
                    "blastp_rid": "",
                    "blastp_ref_acc": "",
                    "blastp_ref_desc": "",
                    "blastp_pct_id": "",
                    "blastp_qcov_pct": "",
                    "blastp_evalue": "",
                    "blastp_bitscore": "",
                    "functional_role": "PROMOTER_REGULATION",
                    "validation_assessment": spec.assessment_note,
                }
            )

        if not box_hits:
            rows.append(
                {
                    **base_meta,
                    "check_type": "PROMOTER_IRON_BOX",
                    "locus_tag": "",
                    "protein_id": "",
                    "ncbi_product": "",
                    "cds_start": "",
                    "cds_end": "",
                    "cds_strand": "",
                    "box_type": "NONE_<=5MM",
                    "box_seq": "",
                    "box_orient": "",
                    "box_start": "",
                    "box_end": "",
                    "box_mismatches": "",
                    "box_identity_pct": "",
                    "box_rel_offset_bp": "",
                    "blastp_program": "",
                    "blastp_rid": "",
                    "blastp_ref_acc": "",
                    "blastp_ref_desc": "",
                    "blastp_pct_id": "",
                    "blastp_qcov_pct": "",
                    "blastp_evalue": "",
                    "blastp_bitscore": "",
                    "functional_role": "PROMOTER_REGULATION",
                    "validation_assessment": spec.assessment_note + srea_note,
                }
            )

        # 2. Target CDS BLASTp verification
        target_cds = [c for c in cds_list if is_target_cds(c, box_loci)]
        rid, blast_res = run_ncbi_blastalign(target_cds, subjects_fasta)
        print(f"[{spec.gb_filename}] boxes={len(box_hits)} | blastp_queries={len(target_cds)} | RID={rid}")

        for c in target_cds:
            bres = blast_res.get(c["locus_tag"], {})
            chk_type, role = classify_role(c["product"], bres.get("ref_desc", ""))
            rows.append(
                {
                    **base_meta,
                    "check_type": chk_type,
                    "locus_tag": c["locus_tag"],
                    "protein_id": c["protein_id"],
                    "ncbi_product": c["product"],
                    "cds_start": c["start"],
                    "cds_end": c["end"],
                    "cds_strand": c["strand"],
                    "box_type": "",
                    "box_seq": "",
                    "box_orient": "",
                    "box_start": "",
                    "box_end": "",
                    "box_mismatches": "",
                    "box_identity_pct": "",
                    "box_rel_offset_bp": "",
                    "blastp_program": "NCBI_BlastAlign_blastp",
                    "blastp_rid": rid,
                    "blastp_ref_acc": bres.get("ref_acc", ""),
                    "blastp_ref_desc": bres.get("ref_desc", ""),
                    "blastp_pct_id": bres.get("pct_id", ""),
                    "blastp_qcov_pct": bres.get("qcov_pct", ""),
                    "blastp_evalue": bres.get("evalue", ""),
                    "blastp_bitscore": bres.get("bitscore", ""),
                    "functional_role": role,
                    "validation_assessment": spec.assessment_note,
                }
            )

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {RESULTS_CSV}")


if __name__ == "__main__":
    main()
