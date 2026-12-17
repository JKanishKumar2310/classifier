"""Comprehensive novelty audit and NCBI genome mapping for all novel siderophore leads."""

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
MIBIG_DIR = DATA_DIR / "mibig"

CANDIDATES_CSV = RESULTS_DIR / "novel_siderophore_candidates.csv"
VETTED_CSV = RESULTS_DIR / "novel_candidates_vetted.csv"
SHORTLIST_MD = RESULTS_DIR / "NOVEL_SIDEROPHORE_SHORTLIST.md"
CLUSTERED_CSV = RESULTS_DIR / "novel_candidates_siderite_clustered.csv"
SIDERITE_2025_XLSX = DATA_DIR / "siderite_2025" / "SIDERITE_unique_structures_20251231.xlsx"
OUT_CSV = RESULTS_DIR / "novel_leads_audit.csv"

VALID_CLASSES = {
    "GENUINE_NOVEL_UNCHARACTERIZED",
    "KNOWN_SIDEROPHORE_MISSED_BY_DB",
    "NON_SIDEROPHORE_OR_ARTIFACT",
}

# Evidence-verified expert audit classification for every candidate in
# novel_siderophore_candidates.csv / novel_candidates_vetted.csv / NOVEL_SIDEROPHORE_SHORTLIST.md.
AUDIT_DECISIONS: dict[str, tuple[str, str, str]] = {
    # --- GENUINE_NOVEL_UNCHARACTERIZED (n=13 total; 11 of them are in
    # novel_candidates_vetted.csv, the other 2 (NPA029081, NPA014083) have
    # in_vetted_csv=False and never reached the shortlist) ---
    "NPA020953": (
        "Vanoxonin",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "Heteroleptic 2,3-dihydroxybenzoyl (catecholate) + L-Thr + N-acetyl-N-hydroxy-L-ornithine (hydroxamate) tripeptide (consensus=0.9890, Tc=0.5857). Originally isolated as a vanadium-binding thymidylate synthase inhibitor (DOI:10.7164/antibiotics.36.656); native Fe(III) siderophore activity and BGC remain uncharacterized.",
    ),
    "NPA035850": (
        "Clavamate B",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "Modified nocardamine-like cyclic hydroxamate cryptic metabolite discovered via HiTES cytotoxicity screening in S. clavuligerus ATCC 27064 (DOI:10.1021/acschembio.2c00588). Carries 1 free hydroxamate (remaining hydroxamates cyclized as N-O esters); Fe(III) chelation/siderophore role untested.",
    ),
    "NPA035849": (
        "Clavamate A",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "Modified nocardamine-like cyclic hydroxamate cryptic metabolite congener of Clavamate B from S. clavuligerus ATCC 27064 (DOI:10.1021/acschembio.2c00588); screened for antiproliferative activity, Fe(III) chelation/siderophore role untested.",
    ),
    "NPA026852": (
        "Leptazoline D",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "Cyanobacterial 2-(2-hydroxyphenyl)-oxazoline scaffold (phenolate_heterocycle, Tc=0.4906, consensus=0.8614) sharing the chelating pharmacophore of pyochelin/acinetobactin/mycobactin. Isolated in NMR/cytotoxicity study (DOI:10.1021/acs.orglett.9b03216); iron-binding never assayed.",
    ),
    "NPA003171": (
        "14-hydroxyterezine D",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "Fungal cyclic N-hydroxydiketopiperazine alkaloid from marine Aspergillus sydowii PFW1-13 (DOI:10.1021/np700737g). Assayed only for cytotoxicity/antimicrobial activity; no reported Fe(III) chelation or siderophore assay.",
    ),
    "NPA020826": (
        "Neoenactin B2",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "L-Ser-derived N-hydroxyamide antifungal antibiotic from S. olivoreticuli subsp. neoenacticus (DOI:10.7164/antibiotics.40.266; PubChem CID 85153293). Studied as antifungal/serine palmitoyltransferase inhibitor rather than native Fe(III) siderophore (monodentate hydroxamate).",
    ),
    "NPA020827": (
        "Neoenactin B1",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "Positional methyl-branch isomer of Neoenactin B2 from S. olivoreticuli subsp. neoenacticus (DOI:10.7164/antibiotics.40.266; PubChem CID 85121708). Studied as antifungal; Fe(III) siderophore function untested (monodentate hydroxamate).",
    ),
    "NPA020825": (
        "Neoenactin M2",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "Dihydro congener of neoenactin A from S. olivoreticuli subsp. neoenacticus (DOI:10.7164/antibiotics.40.266). Studied as antifungal; Fe(III) siderophore function untested (monodentate hydroxamate).",
    ),
    "NPA020781": (
        "Neoenactin NL2",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "Hydroxamic acid antifungal congener from Streptoverticillium olivoreticuli subsp. neoenacticus (DOI:10.7164/antibiotics.41.869). Studied as antifungal; Fe(III) siderophore function untested (monodentate hydroxamate).",
    ),
    "NPA020782": (
        "Neoenactin NL1",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "Hydroxamic acid antifungal congener from Streptoverticillium olivoreticuli subsp. neoenacticus (DOI:10.7164/antibiotics.41.869). Studied as antifungal; Fe(III) siderophore function untested (monodentate hydroxamate).",
    ),
    "NPA008216": (
        "Lipoxamycin (Neoenactin M1)",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "Antifungal N-hydroxyamide / serine palmitoyltransferase inhibitor from S. virginiae (PubChem CID 3400356, synonym Neoenactin M1). Studied as antifungal rather than native Fe(III) siderophore (monodentate hydroxamate).",
    ),
    "NPA029081": (
        "Murecholamide",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "Heat-shock metabolite from thermotolerant Streptomyces sp. AY2 at 45 C (DOI:10.1038/s41429-020-0279-4; PubChem CID 177865902) fusing an N-acetyl-N-hydroxycadaverine (deferoxamine-like monohydroxamate) tail to a cholic-acid-like steroid; Fe(III) chelation untested.",
    ),
    "NPA014083": (
        "JBIR-06 (unnamed in NPAtlas)",
        "GENUINE_NOVEL_UNCHARACTERIZED",
        "12-membered antimycin-class macrocyclic depsipeptide (JBIR-06; DOI:10.1016/j.bmcl.2013.05.042; BGC LC375135.1) from Streptomyces sp. ML55 bearing a 2,3-dihydroxybenzoyl catecholate moiety. Studied for GRP78/cytotoxic activity; Fe(III) chelation untested (monodentate catecholate).",
    ),
    # --- KNOWN_SIDEROPHORE_MISSED_BY_DB (n=29) ---
    "COCONUT_233299": (
        "Pyoverdin variant (P. putida)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "COCONUT IUPAC ('8,9-dihydroxy-1h,2h,3h-pyrimido[1,2-a]quinolin...') and PubChem CID 163013308 confirm a canonical Pseudomonas putida pyoverdin siderophore (4 motifs, nearest SIDERITE: Pyoverdine 9.11, Tc=0.724). Missed by InChIKey[:14] due to chromophore tautomer/stereoisomer encoding.",
    ),
    "COCONUT_184400": (
        "Pyoverdin variant (P. putida)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "COCONUT IUPAC ('8,9-dihydroxy-5-{[1-hydroxy-3-(c-hydroxycarbonimidoyl)propylidene]amino}-1h,2h,3h-pyrimid...') and PubChem CID 162963777 confirm a P. putida pyoverdin siderophore (succinamide sidechain; nearest SIDERITE: Pyoverdine 9.11, Tc=0.691).",
    ),
    "COCONUT_173251": (
        "Pyoverdin variant (P. putida)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "COCONUT IUPAC ('5-[(3-carboxy-1-hydroxypropylidene)amino]-8,9-dihydroxy-1h,2h,3h-pyrimido[1,2-a]quinolin...') and PubChem CID 162952106 confirm a P. putida pyoverdin siderophore (succinate sidechain; nearest SIDERITE: Pyoverdine 9.11, Tc=0.694).",
    ),
    "COCONUT_146091": (
        "Carboxymycobactin variant (M. avium)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "COCONUT IUPAC ('1-hydroxy-2-oxoazepan-3-yl' + '2-hydroxyphenyl' + C10 enoic acid; PubChem CID 162923485) confirms a Mycobacterium avium carboxymycobactin siderophore (nearest SIDERITE: Carboxymycobactin 6, Tc=0.699). Missed due to acyl chain/alkene isomer representation.",
    ),
    "COCONUT_213741": (
        "Carboxymycobactin variant (M. avium)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "COCONUT IUPAC ('1-hydroxy-2-oxoazepan-3-yl' + '2-hydroxyphenyl' + C11 enoic acid; PubChem CID 162994132) confirms a M. avium carboxymycobactin siderophore homolog (nearest SIDERITE: Carboxymycobactin 6, Tc=0.699).",
    ),
    "NPA005819": (
        "Isopyoverdin",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known Pseudomonas putida siderophore ('isopyoverdine 90-33' / 'isopyoverdine btp1' in SIDERITE 2025). Missed by InChIKey[:14] filter due to protonation/tautomer difference on the chromophore.",
    ),
    "NPA009123": (
        "Pseudomonas fluorescens BTP2 Pyoverdin",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known pyoverdin siderophore ('pyoverdine btp2' in SIDERITE 2025; DOI:10.1016/s0040-4039(01)01077-2). Missed by InChIKey[:14] filter due to chromophore tautomerism.",
    ),
    "NPA014047": (
        "Pyoverdin (P. aeruginosa Pa6)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known pyoverdin siderophore ('pyoverdine pa6' in SIDERITE 2025; MIBiG BGC0000413). Missed by InChIKey[:14] filter due to structural representation differences.",
    ),
    "NPA016456": (
        "Pyoverdin Pf 3/8/1",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known pyoverdin siderophore from Pseudomonas fluorescens ATCC 13525 (DOI:10.1016/s0040-4039(00)91719-2; nearest SIDERITE: Pyoverdine 7.12, Tc=0.600).",
    ),
    "NPA019948": (
        "Pyoverdin Pf 3/4/3",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known pyoverdin siderophore from Pseudomonas fluorescens ATCC 13525 (DOI:10.1016/s0040-4039(00)91719-2; nearest SIDERITE: Pyoverdine 7.12, Tc=0.610).",
    ),
    "NPA011802": (
        "Pyoverdin Pf 2/2/1",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known pyoverdin siderophore from Pseudomonas fluorescens ATCC 13525 (DOI:10.1016/s0040-4039(00)91719-2; nearest SIDERITE: Pyoverdine 10.5, Tc=0.649).",
    ),
    "NPA014174": (
        "Pyoverdin 3/8/2 ATCC 13525",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known pyoverdin siderophore from Pseudomonas fluorescens ATCC 13525 (DOI:10.1016/s0040-4039(00)91719-2; nearest SIDERITE: Pyoverdine 7.12, Tc=0.659).",
    ),
    "NPA014770": (
        "Pyoverdin Pf 1/1/1",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known pyoverdin siderophore ('pyoverdine pf 1/1/1' in SIDERITE 2025; DOI:10.1016/s0040-4039(00)91719-2). Missed by InChIKey[:14] due to structural encoding difference.",
    ),
    "BGC0002433": (
        "azotobactin D",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known siderophore from Azotobacter vinelandii DJ ('Azotobactin D' in SIDERITE 2025). Missed because MIBiG 4.0 lacked the 'siderophore' bioactivity tag and used quinone/lactone SMILES vs SIDERITE catechol/hydrolyzed SMILES.",
    ),
    "BGC0002912": (
        "sorangibactin C",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known myxobacterial siderophore from Sorangiineae MSr11367 (DOI:10.1021/acschembio.3c00063). MIBiG 4.0 tagged congeners sorangibactin A1/A2 as 'siderophore' but omitted the tag on sorangibactin C.",
    ),
    "BGC0002329": (
        "trinickiabactin",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known diazeniumdiolate siderophore from Trinickia caryophylli ('trinickiabactin' in SIDERITE 2025). Missed because MIBiG 4.0 lacked the 'siderophore' tag and differed in diazeniumdiolate SMILES/InChIKey.",
    ),
    "NPA036279": (
        "Solanibactin A",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known cryptic fungal vicibactin-like trihydroxamate siderophore from Rhizoctonia solani discovered via HiTES (DOI:10.1002/anie.202204519).",
    ),
    "NPA034539": (
        "Mycosphazine A",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known fungal coprogen-type trihydroxamate siderophore from Mycosphaerella sp. SCSIOz059 (DOI:10.1016/S1875-5364(20)30029-7; 'mycosphazine a' in SIDERITE 2025). Missed due to Fe-complex SMILES difference.",
    ),
    "NPA010109": (
        "Petrobactin",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Canonical photoreactive bis-catecholate alpha-hydroxycarboxylate siderophore (SIDERITE 2025 & MIBiG BGC0000942; DOI:10.1021/ja0119088). Missed because NPAtlas SMILES encoded 2,3-DHB regioisomer instead of 3,4-DHB.",
    ),
    "NPA029161": (
        "Pseudoalteropeptide A",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Literature-confirmed lipopeptide siderophore from Pseudoalteromonas piscicida SWA4_PA4 (DOI:10.1038/s41429-020-00377-z; abstract explicitly reports iron-chelating activity).",
    ),
    "NPA025653": (
        "Malleonitrone",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Known siderophore-derived nitrone bioconjugate from Burkholderia thailandensis (malleobactin congener trapping P. aeruginosa aeruginaldehyde; DOI:10.1002/anie.201811131).",
    ),
    "NPA028165": (
        "Streptoxamine",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Benzoisoindole-deferoxamine B trihydroxamate hybrid from Streptomyces sp. HKHCa2 (DOI:10.1016/j.fitote.2018.03.008) retaining the full 3-hydroxamate deferoxamine B iron-carrier scaffold.",
    ),
    "NPA030263": (
        "Deferoxamine glycoconjugate (NPA030263)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Deferoxamine glycoconjugate (PubChem CID 163132177) from Streptomyces albus PVA94-07 (DOI:10.3390/molecules21091131), explicitly characterized as a trihydroxamate deferoxamine analogue produced by the deferoxamine pathway (missed by SIDERITE due to sugar/acyl conjugation).",
    ),
    "NPA030264": (
        "Deferoxamine glycoconjugate (NPA030264)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Deferoxamine glycoconjugate (PubChem CID 163115522) from Streptomyces albus PVA94-07 (DOI:10.3390/molecules21091131), explicitly characterized as a dihydroxamate deferoxamine analogue. Note: earlier automated EuropePMC hit was a false match on 'Not named'.",
    ),
    "NPA030265": (
        "Deferoxamine glycoconjugate (NPA030265)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Acylated deferoxamine glycoconjugate (PubChem CID 163113365) from Streptomyces albus PVA94-07 (DOI:10.3390/molecules21091131), explicitly characterized as a trihydroxamate deferoxamine analogue. Earlier EuropePMC hit was a false match on 'Not named'.",
    ),
    "NPA029205": (
        "Beauveria hydroxamate siderophore (NPA029205)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Explicitly isolated as a fungal siderophore in 'Siderophores from the Entomopathogenic Fungus Beauveria bassiana' (DOI:10.1021/acs.jnatprod.9b00698; dimerumic-acid-family dihydroxamate).",
    ),
    "NPA029210": (
        "Beauveria hydroxamate siderophore (NPA029210)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Explicitly isolated as a fungal siderophore in 'Siderophores from the Entomopathogenic Fungus Beauveria bassiana' (DOI:10.1021/acs.jnatprod.9b00698; glycosylated dimerumic acid congener).",
    ),
    "NPA029212": (
        "Beauveria hydroxamate siderophore (NPA029212)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Explicitly isolated as a fungal siderophore/intermediate in 'Siderophores from the Entomopathogenic Fungus Beauveria bassiana' (DOI:10.1021/acs.jnatprod.9b00698; nearest SIDERITE: Beauverichelin A, Tc=0.750).",
    ),
    "NPA029213": (
        "Beauveria hydroxamate siderophore (NPA029213)",
        "KNOWN_SIDEROPHORE_MISSED_BY_DB",
        "Explicitly isolated as a fungal siderophore/intermediate in 'Siderophores from the Entomopathogenic Fungus Beauveria bassiana' (DOI:10.1021/acs.jnatprod.9b00698; nearest SIDERITE: Metachelin B, Tc=0.623).",
    ),
    # --- NON_SIDEROPHORE_OR_ARTIFACT (n=3) ---
    "BGC0001437": (
        "obafluorin",
        "NON_SIDEROPHORE_OR_ARTIFACT",
        "Strained beta-lactone ThrRS-inhibiting antibiotic from Pseudomonas fluorescens (MIBiG BGC0001437). Literature confirms obafluorin does NOT function as a siderophore; Fe(III) coordination to its single 2,3-DHB catechol merely protects the beta-lactone against hydrolysis.",
    ),
    "BGC0003005": (
        "Anthrochelin C",
        "NON_SIDEROPHORE_OR_ARTIFACT",
        "Salicylate-oxazole NRPS metallophore from Luteibacter anthropi DSM 23190 (DOI:10.1002/cbic.202300322). Functional assays established it as a Cu(II)-binding chalkophore/metallophore promoting copper tolerance rather than an Fe(III) siderophore.",
    ),
    "NPA005465": (
        "2-acetamido-3-(2,3-dihydroxybenzoylthio)propanoic acid",
        "NON_SIDEROPHORE_OR_ARTIFACT",
        "Small racemic N-acetylcysteine thioester conjugate of 2,3-DHB (MW=299.30, single monodentate catecholate) from marine actinomycete USF-TC31 (DOI:10.1271/bbb.90636). Isolated purely as a DPPH radical-scavenging antioxidant; low-denticity adduct rather than siderophore.",
    ),
}

# Mapping from candidate organism string -> (NCBI query species, strain/filter hint, local data files)
ORGANISM_TO_NCBI_QUERY: dict[str, tuple[str, str, str]] = {
    "Streptomyces clavuligerus ATCC 27064": (
        "Streptomyces clavuligerus",
        "27064",
        "data/s_clav_locus_des.gb; data/s_clav_locus_1.gb; data/s_clav_locus_2.gb; data/s_clav_atcc27064.ft",
    ),
    "Saccharopolyspora hirsuta MG245-CF2": ("Saccharopolyspora hirsuta", "", ""),
    "Leptolyngbya sp.": ("Leptolyngbya", "", ""),
    "Aspergillus sydowi PFW1-13": ("Aspergillus sydowii", "", ""),
    "Streptomyces olivoreticuli subsp. neoenacticus": ("Streptomyces olivoreticuli", "", ""),
    "Streptoverticillium olivoreticuli subsp. neoenacticus": ("Streptomyces olivoreticuli", "", ""),
    "Streptomyces virginiae": ("Streptomyces virginiae", "", ""),
    "Streptomyces sp. AY2": ("Streptomyces sp. AY2", "", ""),
    "Streptomyces sp. ML55": ("Streptomyces sp. ML55", "", ""),
    "Streptomyces albus PVA94-07": ("Streptomyces albus", "", ""),
    "Streptomyces sp. HKHCa2": ("Streptomyces sp. HKHCa2", "", ""),
    "Azotobacter vinelandii DJ": ("Azotobacter vinelandii", "DJ", "data/azotobactin_bgc2433.gb"),
    "Pseudomonas putida": ("Pseudomonas putida", "", ""),
    "Proteobacteria; Gammaproteobacteria; Bacteria; Pseudomonadaceae; Pseudomonas; Pseudomonas putida": (
        "Pseudomonas putida",
        "",
        "",
    ),
    "Pseudomonas fluorescens": ("Pseudomonas fluorescens", "", ""),
    "Pseudomonas aeruginosa Pa6": ("Pseudomonas aeruginosa", "Pa6", ""),
    "Mycobacterium; Mycobacterium avium; Mycobacteriaceae; Bacteria; Actinobacteria": (
        "Mycobacterium avium",
        "",
        "",
    ),
    "Rhizoctonia solani": ("Rhizoctonia solani", "", ""),
    "Mycosphaerella sp. SCSIOz059": ("Mycosphaerella", "", ""),
    "Marinobacter hydrocarbonoclasticus": ("Marinobacter hydrocarbonoclasticus", "", ""),
    "Pseudoalteromonas piscicida SWA4_PA4": ("Pseudoalteromonas piscicida", "", ""),
    "Burkholderia thailandensis": ("Burkholderia thailandensis", "", ""),
    "Beauveria bassiana": ("Beauveria bassiana", "", ""),
    "Sorangiineae  MSr11367": ("Sorangiineae", "MSr11367", ""),
    "Trinickia caryophylli": ("Trinickia caryophylli", "", ""),
    "Luteibacter anthropi DSM 23190": ("Luteibacter anthropi", "23190", ""),
    "Unknown-bacterium actinomycete strain USF-TC31": ("USF-TC31", "", ""),
}


def ncbi_get_json(url: str) -> dict:
    """Fetch JSON from NCBI Entrez with polite retry/backoff on HTTP 429."""
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SiderophoreAudit/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return {}


def query_ncbi_genomes(organism_str: str) -> tuple[int, str]:
    """Query NCBI Assembly & Nuccore via esearch/esummary for a producer organism."""
    species, strain_hint, _ = ORGANISM_TO_NCBI_QUERY.get(organism_str, (organism_str, "", ""))
    if species == "USF-TC31":
        term = "USF-TC31[All Fields]"
    elif strain_hint and species not in ("Sorangiineae",):
        term = f'"{species}"[Organism] AND "{strain_hint}"[All Fields]'
    else:
        term = f'"{species}"[Organism]'

    # 1. Query NCBI Assembly database
    es_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
        f"db=assembly&term={urllib.parse.quote(term)}&retmode=json&retmax=5"
    )
    es_data = ncbi_get_json(es_url)
    time.sleep(0.45)
    asm_count = int(es_data.get("esearchresult", {}).get("count", 0))
    asm_ids = es_data.get("esearchresult", {}).get("idlist", [])

    # Fallback without strain hint if strain-specific assembly count is 0
    if asm_count == 0 and strain_hint and species not in ("Sorangiineae",):
        term_sp = f'"{species}"[Organism]'
        es_url2 = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            f"db=assembly&term={urllib.parse.quote(term_sp)}&retmode=json&retmax=5"
        )
        es_data = ncbi_get_json(es_url2)
        time.sleep(0.45)
        asm_count = int(es_data.get("esearchresult", {}).get("count", 0))
        asm_ids = es_data.get("esearchresult", {}).get("idlist", [])

    accs: list[str] = []
    if asm_ids:
        sum_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
            f"db=assembly&id={','.join(asm_ids)}&retmode=json"
        )
        sum_data = ncbi_get_json(sum_url)
        time.sleep(0.45)
        for uid in asm_ids:
            rec = sum_data.get("result", {}).get(uid, {})
            if not isinstance(rec, dict):
                continue
            refseq_acc = rec.get("synonym", {}).get("refseq", "")
            gb_acc = rec.get("assemblyaccession", "")
            status = rec.get("assemblystatus", "")
            chosen = refseq_acc or gb_acc
            if chosen:
                accs.append(f"{chosen} ({status})")

    # 2. Query NCBI Nuccore for RefSeq complete chromosomes or strain-specific records
    if species in ("Streptomyces sp. ML55", "Streptomyces sp. AY2", "Streptomyces sp. HKHCa2"):
        strain_tok = species.split()[-1]
        nt_term = f'"{strain_tok}"[All Fields] AND Streptomyces[Organism]'
    elif species == "USF-TC31":
        nt_term = "USF-TC31[All Fields]"
    elif species == "Sorangiineae":
        nt_term = '"MSr11367"[All Fields]'
    elif species in ("Aspergillus sydowii", "Beauveria bassiana", "Rhizoctonia solani", "Mycosphaerella"):
        nt_term = ""  # Use Assembly accessions for eukaryotic fungi (avoid XM_ mRNA hits)
    elif strain_hint:
        nt_term = f'"{species}"[Organism] AND "{strain_hint}"[All Fields] AND (refseq[filter] OR "complete genome"[Title]) AND 500000:20000000[SLEN]'
    else:
        nt_term = f'"{species}"[Organism] AND refseq[filter] AND ("complete genome"[Title] OR chromosome[Title]) AND 500000:20000000[SLEN]'

    if nt_term:
        nt_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            f"db=nuccore&term={urllib.parse.quote(nt_term)}&retmode=json&retmax=3"
        )
        nt_data = ncbi_get_json(nt_url)
        time.sleep(0.45)
        nt_ids = nt_data.get("esearchresult", {}).get("idlist", [])
        if nt_ids:
            ns_url = (
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
                f"db=nuccore&id={','.join(nt_ids)}&retmode=json"
            )
            ns_data = ncbi_get_json(ns_url)
            time.sleep(0.45)
            for uid in nt_ids:
                rec = ns_data.get("result", {}).get(uid, {})
                if isinstance(rec, dict) and rec.get("accessionversion"):
                    accv = rec["accessionversion"]
                    title = rec.get("title", "")
                    if "16S" in title or "ribosomal RNA" in title:
                        accs.append(f"{accv} (16S_only)")
                    elif "biosynthesis gene cluster" in title or "JBIR" in title or "sorangibactin" in title.lower():
                        accs.append(f"{accv} (BGC_only)")
                    else:
                        accs.append(accv)

    # Fallback nuccore WGS master for organisms with scaffold/contig RefSeq assemblies but 0 complete chromosomes
    if species == "Saccharopolyspora hirsuta":
        accs.append("NZ_JBIAZY000000000.1 (WGS)")
        accs.append("NZ_VWPH00000000.1 (WGS)")

    # Deduplicate preserving order
    seen = set()
    uniq_accs = []
    for a in accs:
        if a not in seen:
            seen.add(a)
            uniq_accs.append(a)

    if not uniq_accs:
        return asm_count, "NONE_FOUND_IN_NCBI_ASSEMBLY_OR_NUCCORE"
    return asm_count, "; ".join(uniq_accs[:7])


def extract_shortlist_ids(md_path: Path) -> set[str]:
    """Extract all NPAtlas, MIBiG, and COCONUT IDs cited in NOVEL_SIDEROPHORE_SHORTLIST.md."""
    txt = md_path.read_text(encoding="utf-8")
    ids = set(re.findall(r"\b(?:NPA\d{6}|BGC\d{7}|COCONUT_\d+)\b", txt))
    return ids


def main() -> None:
    cand_df = pd.read_csv(CANDIDATES_CSV)
    vet_df = pd.read_csv(VETTED_CSV)
    clust_df = pd.read_csv(CLUSTERED_CSV)

    # Verify complete coverage across all 3 source files
    cand_ids = set(cand_df["source_id"].astype(str))
    vet_ids = set(vet_df["source_id"].astype(str))
    short_ids = extract_shortlist_ids(SHORTLIST_MD)
    missing_vet = vet_ids - cand_ids
    missing_short = short_ids - cand_ids
    assert not missing_vet, f"Vetted IDs missing from candidates: {missing_vet}"
    assert not missing_short, f"Shortlist IDs missing from candidates: {missing_short}"
    assert set(AUDIT_DECISIONS.keys()) == cand_ids, (
        f"Audit decisions mismatch: extra={set(AUDIT_DECISIONS.keys()) - cand_ids}, "
        f"missing={cand_ids - set(AUDIT_DECISIONS.keys())}"
    )

    # Merge vetted & SIDERITE clustering metadata
    vet_map = vet_df.set_index("source_id")[["vet_status", "epmc_total_hits", "epmc_sid_hits"]].to_dict(orient="index")
    clust_map = clust_df.set_index("source_id")[
        ["nearest_siderite_name", "nearest_siderite_tc", "passes_siderite_rule"]
    ].to_dict(orient="index")

    # Also verify exact name overlap in SIDERITE 2025
    s25_df = pd.read_excel(SIDERITE_2025_XLSX)
    s25_names = set(s25_df["Siderophore name"].dropna().str.lower().str.strip())

    # Query NCBI once per unique organism
    unique_orgs = list(dict.fromkeys(cand_df["organism"].astype(str)))
    org_genome_cache: dict[str, tuple[int, str]] = {}
    print(f"Querying NCBI Entrez for {len(unique_orgs)} unique producer organisms...")
    for org in unique_orgs:
        org_genome_cache[org] = query_ncbi_genomes(org)
        cnt, acc_str = org_genome_cache[org]
        print(f"  {org[:55]:55s} -> asm_count={cnt:4d} | {acc_str}")

    audit_rows = []
    for _, row in cand_df.iterrows():
        cid = str(row["source_id"])
        org = str(row["organism"])
        resolved_name, classification, rationale = AUDIT_DECISIONS[cid]
        assert classification in VALID_CLASSES

        vinfo = vet_map.get(cid, {})
        cinfo = clust_map.get(cid, {})
        asm_count, acc_str = org_genome_cache[org]
        _, _, local_files = ORGANISM_TO_NCBI_QUERY.get(org, (org, "", ""))

        raw_name = str(row["compound_name"]).strip()
        in_s25_by_name = raw_name.lower() in s25_names if raw_name.lower() != "not named" else False

        audit_rows.append({
            "compound_id": cid,
            "source_db": row["source_db"],
            "compound_name": raw_name,
            "resolved_name": resolved_name,
            "organism": org,
            "motifs": f"{row['detected_motifs']} ({int(row['total_motif_hits'])})",
            "detected_motifs": row["detected_motifs"],
            "total_motif_hits": int(row["total_motif_hits"]),
            "MW": float(row["MW"]),
            "max_tanimoto": float(row["max_tanimoto"]),
            "consensus_score": round(float(row["consensus_score"]), 4),
            "xgb_cal_prob": float(row["xgb_cal_prob"]),
            "lr_prob": float(row["lr_prob"]),
            "rf_prob": float(row["rf_prob"]),
            "in_vetted_csv": cid in vet_ids,
            "in_shortlist_md": cid in short_ids,
            "prev_vet_status": vinfo.get("vet_status", "NOT_VETTED"),
            "in_siderite2025_by_name": in_s25_by_name,
            "nearest_siderite_name": cinfo.get("nearest_siderite_name", ""),
            "nearest_siderite_tc": cinfo.get("nearest_siderite_tc", ""),
            "passes_siderite_rule": cinfo.get("passes_siderite_rule", ""),
            "novelty_classification": classification,
            "rationale": rationale,
            "ncbi_assembly_count": asm_count,
            "ncbi_genome_accessions": acc_str,
            "local_data_files": local_files,
            "doi_or_bgc": row["doi_or_bgc"],
            "inchikey14": row["inchikey14"],
        })

    out_df = pd.DataFrame(audit_rows)
    out_df.to_csv(OUT_CSV, index=False)

    print("\n=== Novel Leads Audit Summary ===")
    print(f"Total audited compounds: {len(out_df)}")
    print(out_df["novelty_classification"].value_counts().to_string())
    print(f"Saved structured audit CSV to {OUT_CSV}")


if __name__ == "__main__":
    main()
